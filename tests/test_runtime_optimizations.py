"""Numerical regression checks using real PyTorch on CPU and CUDA when present."""

from contextlib import nullcontext
from pathlib import Path
import sys
import unittest
from unittest import mock

# Import MMGP before model code, as in the production loader.
from mmgp import offload
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/hunyuan3d21/hy3dshape"))
from hy3dshape.models.autoencoders.attention_blocks import CrossAttentionDecoder, FourierEmbedder
from hy3dshape.models.autoencoders.volume_decoders import VanillaVolumeDecoder
from hy3dshape.models.denoisers.moe_layers import MoEBlock


def make_decoder(device, dtype):
    torch.manual_seed(42)
    return CrossAttentionDecoder(
        num_latents=8, out_channels=1, fourier_embedder=FourierEmbedder(num_freqs=2),
        width=32, heads=4, qk_norm=True,
    ).eval().to(device=device, dtype=dtype)


class RuntimeOptimizationTests(unittest.TestCase):
    def setUp(self):
        # MMGP changes the process default device; isolate tests like the
        # adapter's cleanup does between generations.
        torch.set_default_device("cpu")
        self.addCleanup(torch.set_default_device, "cpu")

    def check_volume(self, device, dtype):
        decoder = make_decoder(device, dtype)
        latents = torch.randn(1, 8, 32, device=device, dtype=dtype)
        volume = VanillaVolumeDecoder()
        arguments = dict(num_chunks=7, octree_resolution=3, enable_pbar=False)
        attn = decoder.cross_attn_decoder.attn
        with torch.inference_mode():
            with mock.patch.object(decoder, "cache_kv", nullcontext):
                expected = volume(latents, decoder, **arguments)
            with mock.patch.object(attn.c_kv, "forward", wraps=attn.c_kv.forward) as project:
                actual = volume(latents, decoder, **arguments)
                self.assertEqual(project.call_count, 1)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertIsNone(attn.data)
            self.assertFalse(attn.kv_cache)
            # A second mesh must use its own latents, including on the same object.
            different_latents = latents + 0.5
            actual_second = volume(different_latents, decoder, **arguments)
            with mock.patch.object(decoder, "cache_kv", nullcontext):
                expected_second = volume(different_latents, decoder, **arguments)
            torch.testing.assert_close(actual_second, expected_second, rtol=0, atol=0)
            self.assertFalse(torch.equal(actual, actual_second))
            self.assertIsNone(attn.data)

    def test_volume_cpu_matches_uncached_across_meshes(self):
        self.check_volume("cpu", torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_volume_cuda_fp16_matches_uncached_across_meshes(self):
        self.check_volume("cuda", torch.float16)

    def test_volume_failure_releases_cache_and_restores_flag(self):
        decoder = make_decoder("cpu", torch.float32)
        latents = torch.randn(1, 8, 32, device="cpu")
        attn = decoder.cross_attn_decoder.attn
        forward = decoder.forward
        calls = 0

        def fail_second_chunk(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                self.assertIsNotNone(attn.data)
                raise RuntimeError("cancelled during reconstruction")
            return forward(*args, **kwargs)

        with mock.patch.object(decoder, "forward", side_effect=fail_second_chunk):
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                VanillaVolumeDecoder()(latents, decoder, num_chunks=7, octree_resolution=3, enable_pbar=False)
        self.assertIsNone(attn.data)
        self.assertFalse(attn.kv_cache)

    def check_moe(self, device, dtype):
        torch.manual_seed(123)
        model = MoEBlock(dim=32, num_experts=4, moe_top_k=2).eval().to(device=device, dtype=dtype)
        x = torch.randn(6, 32, device=device, dtype=dtype)
        # Expert 1 is unused; each token contributes to two experts.
        indices = torch.tensor([[0, 2], [2, 3], [0, 3], [3, 2], [2, 0], [0, 3]], device=device)
        weights = torch.rand(6, 2, device=device, dtype=dtype)
        with torch.inference_mode():
            actual = model.moe_infer(x, indices.flatten(), weights.reshape(-1, 1))
            expected = torch.zeros_like(x)
            for token in range(len(x)):
                for slot in range(2):
                    expert = model.experts[indices[token, slot].item()]
                    expected[token] += expert(x[token:token + 1])[0] * weights[token, slot]
        tolerance = 2e-3 if dtype == torch.float16 else 1e-6
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)

    def test_moe_cpu_matches_independent_token_reference(self):
        self.check_moe("cpu", torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_moe_cuda_fp16_matches_independent_token_reference(self):
        self.check_moe("cuda", torch.float16)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_volume_cache_with_mmgp_hooks(self):
        decoder = make_decoder("cpu", torch.float16)
        latents = torch.randn(1, 8, 32, device="cuda", dtype=torch.float16)
        manager = offload.all(
            {"shape_vae": decoder}, quantizeTransformer=False, budgets={"shape_vae": 0.01},
            pinnedMemory=False, asyncTransfers=False, convertWeightsFloatTo=torch.float16,
            verboseLevel=0,
        )
        try:
            arguments = dict(num_chunks=7, octree_resolution=3, enable_pbar=False)
            volume = VanillaVolumeDecoder()
            with torch.inference_mode():
                with mock.patch.object(decoder, "cache_kv", nullcontext):
                    expected = volume(latents, decoder, **arguments)
                actual = volume(latents, decoder, **arguments)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertIsNone(decoder.cross_attn_decoder.attn.data)
        finally:
            manager.release()


if __name__ == "__main__":
    unittest.main()
