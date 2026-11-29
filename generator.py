"""Native Modly adapter for the full Hunyuan Shape 2.1 model.

This is not the Mini, Turbo, or Turbo Mini model. FP16 weights are loaded from
a lossless safetensors repack and quantized locally with MMGP/Quanto when INT8
or FP8 is first selected. The result is cached for direct mmap loading on later
runs. The adapter generates geometry only and exports GLB files.
"""

from __future__ import annotations

import io
import gc
import hashlib
import json
import os
import random
import shutil
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Callable, Optional

from PIL import Image

from services.generators.base import BaseGenerator


MODEL_FILE = "hunyuan_3d_v2.1.safetensors"
MODEL_BYTES = 7_365_943_290
MODEL_SHA256 = "5f21e98a6cb99b13b5e224abaee33929570fff7af2b6a0060001559a04ba9d72"
CACHE_FORMAT_VERSION = 1
# Bump when loading, namespace filtering or quantization semantics change.
# UI, logging and inference-only edits must not invalidate serialized weights.
CACHE_LOADER_VERSION = 1
CACHE_DIR_NAME = "_quantized_cache"
CACHE_MANIFEST_FILE = "manifest.json"
CACHE_COMPONENT_FILES = {
    "model": "transformer.safetensors",
    "conditioner": "conditioner.safetensors",
}
CACHE_MIN_FILE_BYTES = 1024
CACHE_WRITE_MARGIN_BYTES = 512 * 1024**2


def release_offloader(offloader) -> None:
    """Release MMGP without letting cleanup hide the original error."""

    if offloader is not None:
        try:
            offloader.release()
        except Exception as exc:
            print(f"[Hunyuan3D21] Warning while releasing MMGP: {exc}")


def trim_process_memory(*, aggressive: bool = True) -> None:
    """Release unused memory without evicting hot pages during model loading.

    ``EmptyWorkingSet`` and ``cuda.ipc_collect`` are useful at lifecycle
    boundaries, but invoking them between checkpoint components forces Windows
    and CUDA to fault pages back in almost immediately.  The lightweight mode
    keeps the speed-sensitive loading path to garbage collection and the CUDA
    allocator cache only.
    """

    gc.collect()
    try:
        import torch

        torch.set_default_device("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if aggressive:
                torch.cuda.ipc_collect()
    except Exception:
        pass

    if aggressive and sys.platform == "win32":
        try:
            import ctypes

            psapi = ctypes.windll.psapi
            kernel32 = ctypes.windll.kernel32
            psapi.EmptyWorkingSet(kernel32.GetCurrentProcess())
        except Exception:
            pass


class Hunyuan3D21LowVRAMGenerator(BaseGenerator):
    MODEL_ID = "hunyuan3d-21-lowvram"
    DISPLAY_NAME = "Hunyuan Shape 2.1 Full - Low VRAM"
    VRAM_GB = 8

    def __init__(self, model_dir: Path, outputs_dir: Path) -> None:
        super().__init__(model_dir, outputs_dir)
        self._shape_pipeline = None
        self._shape_offloader = None
        self._shape_precision = None
        self._shape_memory_profile = None
        self._rembg_session = None
        self._generation_lock = threading.RLock()

    def is_downloaded(self) -> bool:
        path = self.model_dir / MODEL_FILE
        return path.is_file() and path.stat().st_size == MODEL_BYTES

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.is_downloaded():
            self._download_weights()
        self._validate_model_file()
        self._validate_cuda()
        # Precision lives in the generation parameters, so the heavy pipeline is
        # constructed lazily in generate() and released again before generate()
        # returns.  This tiny sentinel only tells Modly that the node is ready.
        self._model = {"ready": True, "variant": "Hunyuan3D-2.1-full"}

    def unload(self) -> None:
        self._release_generation_memory()
        super().unload()

    def _release_generation_memory(self) -> None:
        """Drop every heavy CPU/GPU reference owned by this generator."""

        self._release_shape()
        self._release_background_remover()
        trim_process_memory()

    def _release_background_remover(self) -> None:
        """Do not overlap the CPU U2Net session with the 3D model weights."""

        if self._rembg_session is None:
            return
        self._rembg_session = None
        trim_process_memory(aggressive=False)

    @contextmanager
    def _auto_release_after_generation(self, progress_cb):
        """Guarantee low-RAM cleanup after success, cancellation, or failure."""

        succeeded = False
        try:
            yield
            succeeded = True
        finally:
            try:
                if succeeded:
                    self._report(progress_cb, 99, "Releasing models from RAM and VRAM...")
            finally:
                # Even a broken progress callback must not skip model cleanup.
                self._release_generation_memory()
                print("[Hunyuan3D21] Post-generation cleanup complete; model weights released from RAM/VRAM.")
            if succeeded:
                self._report(progress_cb, 100, "Done - models unloaded")

    def generate(
        self,
        image_bytes: bytes,
        params: dict,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Path:
        with self._generation_lock, self._auto_release_after_generation(progress_cb):
            if self._model is None:
                self.load()

            precision = self._normalize_precision(params.get("precision", "int8"))
            steps = max(1, min(100, int(params.get("num_inference_steps", 30))))
            octree = int(params.get("octree_resolution", 256))
            if octree not in {256, 320, 384}:
                octree = 256
            num_chunks = max(1000, min(12000, int(params.get("num_chunks", 4000))))
            guidance = max(1.0, min(10.0, float(params.get("guidance_scale", 5.0))))
            remove_background = self._as_bool(params.get("remove_background", "on"))
            seed = int(params.get("seed", -1))
            if seed < 0:
                seed = random.randint(0, 2**32 - 1)
            seed &= 0xFFFFFFFF

            self._report(progress_cb, 2, "Preparing image...")
            try:
                image = self._preprocess(image_bytes, remove_background)
            finally:
                # rembg is not used after preprocessing. Releasing its ONNX
                # session here prevents it from overlapping the much larger
                # Shape pipeline during loading and inference.
                self._release_background_remover()
                del image_bytes
            self._check_cancelled(cancel_event)

            self._report(progress_cb, 8, f"Loading full Hunyuan3D 2.1 ({precision.upper()})...")
            self._ensure_shape_pipeline(precision, memory_profile=params.get("memory_profile", "low_memory"))
            self._check_cancelled(cancel_event)

            shape_end = 88
            mesh = self._generate_shape(
                image=image,
                steps=steps,
                octree=octree,
                num_chunks=num_chunks,
                guidance=guidance,
                seed=seed,
                start_pct=18,
                end_pct=shape_end,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )
            del image

            # The mesh is fully materialized on the CPU at this point. Drop the
            # streamed model before trimesh allocates its GLB export buffers, so
            # the two memory peaks never overlap.
            self._report(progress_cb, 90, "Releasing generation model before export...")
            self._release_shape(aggressive=False)

            self.outputs_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
            final_path = self.outputs_dir / f"{stem}.glb"

            self._report(progress_cb, 94, "Exporting GLB...")
            mesh.export(str(final_path))

            if not final_path.exists() or final_path.stat().st_size < 1024:
                raise RuntimeError("Generation finished without producing a valid GLB file.")
            self._report(progress_cb, 98, "GLB complete...")
            return final_path

    def _download_weights(self) -> None:
        from huggingface_hub import snapshot_download

        print("[Hunyuan3D21] Downloading the full Hunyuan3D 2.1 safetensors repack...")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id="Comfy-Org/hunyuan3D_2.1_repackaged",
            allow_patterns=[MODEL_FILE],
            local_dir=str(self.model_dir),
        )

    def _validate_model_file(self) -> None:
        path = self.model_dir / MODEL_FILE
        if not path.exists():
            raise FileNotFoundError(f"Missing model weight file: {path}")
        if path.stat().st_size != MODEL_BYTES:
            raise RuntimeError(
                f"Incomplete model weight file or unexpected version ({path.stat().st_size} bytes; expected {MODEL_BYTES}). "
                "Delete only this file, then use Repair/Download in Modly."
            )

    def _validate_cuda(self) -> None:
        # MMGP must be imported before safetensors/model code so its low-RAM
        # loader hooks are active during construction.
        from mmgp import offload as _offload  # noqa: F401
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("This extension requires a compatible NVIDIA CUDA GPU, but PyTorch did not detect one.")
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        if total_gb < 7.0:
            raise RuntimeError(f"Only {total_gb:.1f} GB of VRAM was detected; this build requires about 8 GB.")
        print(f"[Hunyuan3D21] GPU: {torch.cuda.get_device_name(0)} ({total_gb:.1f} GB)")
        try:
            import psutil

            memory = psutil.virtual_memory()
            physical_gb = memory.total / 1024**3
            available_gb = memory.available / 1024**3
            pagefile_gb = psutil.swap_memory().total / 1024**3
            # The WinPortable recommendation is not a measured minimum for
            # this mmap/meta loader. load() runs before precision is selected,
            # so installed RAM/pagefile sizes cannot determine whether a
            # particular generation (especially with cached INT8) will fit.
            if physical_gb < 23:
                print(
                    f"[Hunyuan3D21] WARNING: Limited system memory: {physical_gb:.1f} GiB RAM "
                    f"({available_gb:.1f} GiB available), {pagefile_gb:.1f} GiB page file. "
                    "Continuing; use INT8 and Low memory mode. First-time quantization can "
                    "still exhaust memory. If generation fails for insufficient system memory, "
                    "close other applications and consider increasing the Windows page file. "
                    "A 32-48 GiB page file is a recommendation, not a startup requirement."
                )
        except ImportError:
            pass

    @staticmethod
    def _normalize_precision(value, allow_fp16=True) -> str:
        value = str(value).strip().lower()
        allowed = {"int8", "fp8"}
        if allow_fp16:
            allowed.add("fp16")
        return value if value in allowed else "int8"

    @staticmethod
    def _as_bool(value) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        return str(value).strip().lower() in {"1", "true", "yes", "on", "enabled"}

    @staticmethod
    def _shape_vendor_path() -> Path:
        return Path(__file__).resolve().parent / "vendor" / "hunyuan3d21" / "hy3dshape"

    def _activate_vendor(self) -> None:
        path = str(self._shape_vendor_path())
        if path not in sys.path:
            sys.path.insert(0, path)

    @staticmethod
    def _installed_version(distribution: str) -> str:
        """Return a stable cache key even in partially configured environments."""

        try:
            return importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:
            return "unknown"

    @classmethod
    def _quantized_cache_context(cls, ckpt: Path, config_path: Path, precision: str) -> dict:
        """Describe everything that can change the serialized quantized tensors."""

        source_stat = ckpt.stat()
        return {
            "format_version": CACHE_FORMAT_VERSION,
            "precision": precision,
            "source": {
                "file": ckpt.name,
                "size": source_stat.st_size,
                "mtime_ns": source_stat.st_mtime_ns,
                "expected_sha256": MODEL_SHA256,
            },
            "loader_version": CACHE_LOADER_VERSION,
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "runtime": {
                "mmgp": cls._installed_version("mmgp"),
                "optimum_quanto": cls._installed_version("optimum-quanto"),
                "torch": cls._installed_version("torch"),
            },
        }

    @staticmethod
    def _quantized_cache_dir(ckpt: Path, precision: str) -> Path:
        return ckpt.parent / CACHE_DIR_NAME / precision

    @classmethod
    def _quantized_cache_manifest_path(cls, ckpt: Path, precision: str) -> Path:
        return cls._quantized_cache_dir(ckpt, precision) / CACHE_MANIFEST_FILE

    @staticmethod
    def _atomic_write_json(path: Path, payload: dict) -> None:
        """Publish a manifest only after its complete contents reach disk."""

        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def _load_quantized_cache_plan(cls, ckpt: Path, config_path: Path, precision: str):
        """Return validated component paths, or ``None`` for a safe rebuild."""

        if precision == "fp16":
            return None

        manifest_path = cls._quantized_cache_manifest_path(ckpt, precision)
        if not manifest_path.is_file():
            return None

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = cls._quantized_cache_context(ckpt, config_path, precision)
            for key, value in expected.items():
                if manifest.get(key) != value:
                    raise ValueError(f"cache key '{key}' changed")

            cache_dir = manifest_path.parent
            component_metadata = manifest.get("components")
            if not isinstance(component_metadata, dict):
                raise ValueError("component metadata is missing")

            component_paths = {}
            for component, expected_file in CACHE_COMPONENT_FILES.items():
                metadata = component_metadata.get(component)
                if not isinstance(metadata, dict):
                    raise ValueError(f"metadata for {component} is missing")
                filename = metadata.get("file")
                expected_size = metadata.get("size")
                if filename != expected_file or Path(filename).name != filename:
                    raise ValueError(f"unsafe or unexpected filename for {component}")
                if not isinstance(expected_size, int) or expected_size < CACHE_MIN_FILE_BYTES:
                    raise ValueError(f"invalid file size for {component}")
                component_path = cache_dir / filename
                if not component_path.is_file() or component_path.stat().st_size != expected_size:
                    raise ValueError(f"cached {component} file is missing or incomplete")
                component_paths[component] = component_path
            return component_paths
        except (OSError, UnicodeError, ValueError, TypeError, json.JSONDecodeError) as exc:
            print(f"[Hunyuan3D21] Ignoring stale or incomplete {precision.upper()} cache: {exc}")
            return None

    @classmethod
    def _invalidate_quantized_cache_manifest(cls, ckpt: Path, precision: str) -> None:
        try:
            cls._quantized_cache_manifest_path(ckpt, precision).unlink(missing_ok=True)
        except OSError as exc:
            print(f"[Hunyuan3D21] Warning: could not invalidate quantized cache manifest: {exc}")

    @staticmethod
    def _serialized_tensor_bytes(modules) -> int:
        """Estimate output space without cloning parameter storage."""

        total = 0
        for module in modules:
            state_dict = module.state_dict()
            try:
                for tensor in state_dict.values():
                    try:
                        total += tensor.numel() * tensor.element_size()
                    except (AttributeError, RuntimeError, TypeError):
                        # Some quantized tensor wrappers expose their storage
                        # only while MMGP serializes them. The write still has
                        # its own failure-safe temporary file in that case.
                        continue
            finally:
                del state_dict
        return total

    @classmethod
    def _save_quantized_cache(
        cls,
        components: dict,
        ckpt: Path,
        config_path: Path,
        precision: str,
        offload,
    ) -> None:
        """Atomically persist Quanto tensors for direct mmap loading next time."""

        if precision == "fp16":
            return

        cache_dir = cls._quantized_cache_dir(ckpt, precision)
        cache_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = cache_dir / CACHE_MANIFEST_FILE

        # The manifest is the commit marker. Removing it first means a crash or
        # disk-full error can leave only harmless, unreferenced component files.
        manifest_path.unlink(missing_ok=True)
        estimated_bytes = cls._serialized_tensor_bytes(
            (components[component] for component in CACHE_COMPONENT_FILES)
        )
        free_bytes = shutil.disk_usage(cache_dir).free
        if estimated_bytes and free_bytes < estimated_bytes + CACHE_WRITE_MARGIN_BYTES:
            required_gib = (estimated_bytes + CACHE_WRITE_MARGIN_BYTES) / 1024**3
            available_gib = free_bytes / 1024**3
            raise OSError(
                f"not enough free disk space for the cache "
                f"({available_gib:.1f} GiB available; about {required_gib:.1f} GiB required)"
            )

        component_metadata = {}
        for component, filename in CACHE_COMPONENT_FILES.items():
            final_path = cache_dir / filename
            temporary = cache_dir / f".{Path(filename).stem}.{uuid.uuid4().hex}.tmp.safetensors"
            try:
                print(f"[Hunyuan3D21] Saving reusable {precision.upper()} {component} cache...")
                offload.save_model(
                    components[component],
                    str(temporary),
                    do_quantize=False,
                    verboseLevel=1,
                )
                size = temporary.stat().st_size
                if size < CACHE_MIN_FILE_BYTES:
                    raise OSError(f"serialized {component} cache is unexpectedly small")
                os.replace(temporary, final_path)
                component_metadata[component] = {"file": filename, "size": size}
            finally:
                temporary.unlink(missing_ok=True)

        manifest = cls._quantized_cache_context(ckpt, config_path, precision)
        manifest["components"] = component_metadata
        cls._atomic_write_json(manifest_path, manifest)
        print(f"[Hunyuan3D21] Reusable {precision.upper()} cache ready at {cache_dir}.")

    @staticmethod
    def _mmgp_budgets(memory_profile: str, free_vram_mb: float = 0) -> dict:
        """Keep the original budgets unless the user opts into larger blocks.

        MMGP 3.5 can use roughly twice its block budget. Reserve activation
        space plus 768 MiB for other allocations; cap the experimental increase.
        This is a conservative estimate, not an OOM guarantee.
        """
        budgets = {"*": 360, "transformer": 320, "shape_vae": 480, "conditioner": 360}
        if memory_profile == "balanced":
            for name, target, working in (
                ("transformer", 1200, 2500),
                ("shape_vae", 960, 3300),
                ("conditioner", 720, 2500),
            ):
                available = max(0, int((free_vram_mb - working - 768) / 2))
                budgets[name] = max(budgets[name], min(target, available))
        return budgets

    def _ensure_shape_pipeline(self, precision: str, memory_profile: str = "low_memory") -> None:
        memory_profile = "balanced" if memory_profile == "balanced" else "low_memory"
        if (self._shape_pipeline is not None and self._shape_precision == precision
                and self._shape_memory_profile == memory_profile):
            return
        self._release_shape()
        self._activate_vendor()

        from mmgp import offload, profile_type
        import torch

        torch.set_default_device("cpu")
        ckpt = self.model_dir / MODEL_FILE
        config = Path(__file__).resolve().parent / "configs" / "dit_config_2_1.yaml"
        print(f"[Hunyuan3D21] Building low-RAM pipeline from {ckpt.name}...")
        modules = {
            "transformer": None,
            "shape_vae": None,
            "conditioner": None,
        }
        try:
            pipeline = self._load_shape_pipeline_low_ram(ckpt, config, precision)
            modules.update(
                transformer=pipeline.model,
                shape_vae=pipeline.vae,
                conditioner=pipeline.conditioner,
            )
            free_vram_mb = 0
            if memory_profile == "balanced":
                try:
                    free_vram_mb = torch.cuda.mem_get_info()[0] / 1024**2
                except RuntimeError:
                    print("[Hunyuan3D21] Could not query free VRAM; keeping low-memory budgets.")
            budgets = self._mmgp_budgets(memory_profile, free_vram_mb)
            print(f"[Hunyuan3D21] MMGP memory profile: {memory_profile}; budgets: {budgets}")
            manager = offload.profile(
                modules,
                profile_no=profile_type.VerylowRAM_LowVRAM,
                # _load_shape_pipeline_low_ram already quantizes directly from
                # the mmap-backed checkpoint.  Asking profile() to quantize
                # again would retain an avoidable second view of the weights.
                quantizeTransformer=False,
                extraModelsToQuantize=[],
                budgets=budgets,
                workingVRAM={"transformer": 2500, "shape_vae": 3300, "conditioner": 2500},
                pinnedMemory=False,
                asyncTransfers=False,
                convertWeightsFloatTo=torch.float16,
                verboseLevel=1,
            )
        except Exception:
            pipeline = None
            trim_process_memory()
            raise

        pipeline.device = torch.device("cuda")
        pipeline.dtype = torch.float16
        self._shape_pipeline = pipeline
        self._shape_offloader = manager
        self._shape_precision = precision
        self._shape_memory_profile = memory_profile
        print(f"[Hunyuan3D21] Pipeline ready in {precision.upper()} with MMGP streaming.")

    @classmethod
    def _load_shape_pipeline_low_ram(cls, ckpt: Path, config_path: Path, precision: str):
        """Build Shape 2.1 without ever allocating its FP32 initialization.

        Tencent's ``from_single_file`` first constructs every parameter with
        PyTorch's FP32 default, copies the 6.86 GiB FP16 checkpoint into that
        allocation, and only then converts/quantizes it.  That temporary FP32
        model alone is roughly 13.7 GiB and causes heavy paging on 16 GiB PCs.

        MMGP exposes a loader designed for this case: instantiate parameters on
        the ``meta`` device, assign read-only mmap tensors from safetensors, and
        quantize each component in place. Once INT8/FP8 conversion succeeds, a
        persistent Quanto-aware cache is written atomically. Future runs mmap
        those tensors directly and skip conversion. No full FP32 or duplicate
        FP16 model is created. Buffers stay on CPU because non-persistent buffers
        are not present in the checkpoint.
        """

        import yaml
        from accelerate import init_empty_weights
        from functools import partial
        from mmgp import offload
        from optimum.quanto import qfloat8, qint8
        import torch

        from hy3dshape.pipelines import (
            Hunyuan3DDiTFlowMatchingPipeline,
            instantiate_from_config,
        )

        with config_path.open("r", encoding="utf-8") as stream:
            config = yaml.safe_load(stream)

        def instantiate_empty_components():
            # include_buffers=False is deliberate: position ids and other
            # non-persistent buffers are absent from safetensors and must be
            # materialized normally rather than left on the meta device.
            with init_empty_weights(include_buffers=False):
                return {
                    "model": instantiate_from_config(config["model"]),
                    "vae": instantiate_from_config(config["vae"]),
                    "conditioner": instantiate_from_config(config["conditioner"]),
                }

        components = {}
        module = None
        try:
            components = instantiate_empty_components()
            quantized = precision != "fp16"
            qtype = qfloat8 if precision == "fp8" else qint8
            cache_plan = cls._load_quantized_cache_plan(ckpt, config_path, precision)
            loaded_quantized_cache = False

            if cache_plan is not None:
                try:
                    for component, label in (("model", "transformer"), ("conditioner", "conditioner")):
                        print(f"[Hunyuan3D21] Loading cached {precision.upper()} {label} through mmap...")
                        module = components[component]
                        offload.load_model_data(
                            module,
                            str(cache_plan[component]),
                            do_quantize=False,
                            writable_tensors=False,
                            verboseLevel=1,
                        )
                        module.eval().requires_grad_(False)
                        module = None
                        trim_process_memory(aggressive=False)
                    loaded_quantized_cache = True
                    print(f"[Hunyuan3D21] Loaded reusable {precision.upper()} cache; runtime quantization skipped.")
                except Exception as exc:
                    print(f"[Hunyuan3D21] Cached weights failed to load; rebuilding safely: {exc}")
                    module = None
                    components.clear()
                    cls._invalidate_quantized_cache_manifest(ckpt, precision)
                    trim_process_memory()
                    components = instantiate_empty_components()

            if not loaded_quantized_cache:
                for component, label in (("model", "transformer"), ("conditioner", "conditioner")):
                    print(
                        f"[Hunyuan3D21] Loading {label} through mmap"
                        + (f" and quantizing to {precision.upper()}..." if quantized else "...")
                    )
                    module = components[component]
                    offload.load_model_data(
                        module,
                        str(ckpt),
                        do_quantize=quantized,
                        quantizationType=qtype,
                        # MMGP's generic modelPrefix also matches ".model."
                        # inside conditioner keys, then abandons filtering when
                        # it reaches the real top-level "model." namespace.
                        preprocess_sd=partial(cls._filter_shape_namespace, prefix=component),
                        writable_tensors=False,
                        verboseLevel=1,
                    )
                    module.eval().requires_grad_(False)
                    module = None
                    trim_process_memory(aggressive=False)

                if quantized:
                    try:
                        cls._save_quantized_cache(components, ckpt, config_path, precision, offload)
                    except Exception as exc:
                        # Cache creation is an optimization. A read-only model
                        # directory or full disk must never block generation.
                        cls._invalidate_quantized_cache_manifest(ckpt, precision)
                        print(f"[Hunyuan3D21] Warning: quantized cache was not saved: {exc}")

            print("[Hunyuan3D21] Loading shape VAE from the source checkpoint through mmap...")
            module = components["vae"]
            offload.load_model_data(
                module,
                str(ckpt),
                do_quantize=False,
                preprocess_sd=partial(cls._filter_shape_namespace, prefix="vae"),
                writable_tensors=False,
                verboseLevel=1,
            )
            module.eval().requires_grad_(False)
            module = None
            trim_process_memory(aggressive=False)

            image_processor = instantiate_from_config(config["image_processor"])
            scheduler = instantiate_from_config(config["scheduler"])
            pipeline = Hunyuan3DDiTFlowMatchingPipeline(
                model=components["model"],
                vae=components["vae"],
                conditioner=components["conditioner"],
                image_processor=image_processor,
                scheduler=scheduler,
                device=None,
                dtype=None,
            )
            # MMGP owns all actual transfers.  These attributes are consumed by
            # the pipeline when it creates inputs and random generators.
            pipeline.device = torch.device("cuda")
            pipeline.dtype = torch.float16
            return pipeline
        except Exception:
            module = None
            components.clear()
            trim_process_memory()
            raise

    @staticmethod
    def _filter_shape_namespace(state_dict, quantization_map, prefix: str):
        """Select one checkpoint namespace without a second dictionary view.

        MMGP gives this callback a private, temporary state dictionary. Mutating
        it in place drops mmap tensor handles for unrelated components as soon
        as possible and avoids briefly retaining both the full and filtered
        dictionaries during quantization.
        """

        marker = f"{prefix}."
        matching_keys = [key for key in state_dict if key.startswith(marker)]
        if not matching_keys:
            raise RuntimeError(f"The checkpoint does not contain the required '{marker}' namespace.")
        for key in tuple(state_dict):
            if not key.startswith(marker):
                del state_dict[key]
        for key in matching_keys:
            state_dict[key[len(marker) :]] = state_dict.pop(key)

        if quantization_map is None:
            pass
        else:
            matching_keys = [key for key in quantization_map if key.startswith(marker)]
            for key in tuple(quantization_map):
                if not key.startswith(marker):
                    del quantization_map[key]
            for key in matching_keys:
                quantization_map[key[len(marker) :]] = quantization_map.pop(key)
        return state_dict, quantization_map

    def _generate_shape(
        self,
        image: Image.Image,
        steps: int,
        octree: int,
        num_chunks: int,
        guidance: float,
        seed: int,
        start_pct: int,
        end_pct: int,
        progress_cb,
        cancel_event,
    ):
        import torch

        def on_step(step_idx, _timestep, _outputs):
            self._check_cancelled(cancel_event)
            pct = start_pct + int((step_idx + 1) / max(steps, 1) * (end_pct - start_pct - 8))
            self._report(progress_cb, min(pct, end_pct - 8), f"Generating 3D shape - step {step_idx + 1}/{steps}...")

        self._report(progress_cb, start_pct, "Generating 3D shape with the full 2.1 model...")
        generator = torch.Generator(device="cuda").manual_seed(seed)
        with torch.inference_mode():
            outputs = self._shape_pipeline(
                image=image,
                num_inference_steps=steps,
                octree_resolution=octree,
                guidance_scale=guidance,
                num_chunks=num_chunks,
                generator=generator,
                output_type="trimesh",
                enable_pbar=False,
                callback=on_step,
                callback_steps=1,
            )
        self._report(progress_cb, end_pct, "Mesh reconstruction complete...")
        if not outputs:
            raise RuntimeError("The 2.1 pipeline did not return a mesh.")
        return outputs[0]

    def _release_shape(self, *, aggressive: bool = True) -> None:
        release_offloader(self._shape_offloader)
        self._shape_offloader = None
        self._shape_pipeline = None
        self._shape_precision = None
        self._shape_memory_profile = None
        trim_process_memory(aggressive=aggressive)

    def _preprocess(self, image_bytes: bytes, remove_background: bool) -> Image.Image:
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
        image = image.convert("RGBA")
        alpha = image.getchannel("A")
        already_transparent = alpha.getextrema()[0] < 250
        if not remove_background or already_transparent:
            return image

        os.environ.setdefault("U2NET_HOME", str(self.model_dir / "_rembg"))
        import rembg

        if self._rembg_session is None:
            self._rembg_session = rembg.new_session("u2net", providers=["CPUExecutionProvider"])
        return rembg.remove(image.convert("RGB"), session=self._rembg_session).convert("RGBA")
