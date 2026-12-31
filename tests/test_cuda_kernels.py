"""Optional device tests for wide batches, masks and partial CUDA tiles."""
import os
from types import SimpleNamespace as NS
import unittest


@unittest.skipUnless(os.environ.get("FUN_ASR_TEST_CUDA") == "1", "requires FUN_ASR_TEST_CUDA=1")
class KernelTests(unittest.TestCase):
    def test_attention_dynamic_strides_and_masks(self):
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from torch.nn.functional import scaled_dot_product_attention
        from fun_asr_nano_cuda.cuda import kernels, verify

        sample = verify.sample_factory("cuda")
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            for b, cap in ((1, 1), (3, 17), (11, 72), (23, 101), (32, 160), (64, 255), (128, 512)):
                with self.subTest(batch=b, capacity=cap):
                    q = sample(b, 8, 2, 128)
                    k, v = (sample(b, 8, cap, 128) for _ in range(2))
                    mask = torch.ones(b, 1, 1, cap, device="cuda", dtype=torch.bool)
                    mask[1::2, :, :, : cap // 3] = False
                    mask[2::3, :, :, cap // 2 :] = False
                    mask[-1] = False
                    expected = scaled_dot_product_attention(q, k, v, attn_mask=mask)
                    actual = kernels.attention().forward(q, k, v, mask)
                    torch.testing.assert_close(
                        actual, expected, rtol=torch.finfo(torch.bfloat16).eps, atol=1e-5
                    )
                    self.assertEqual(torch.count_nonzero(actual[-1]).item(), 0)
            with self.assertRaises(ValueError):
                kernels.attention().forward(q, k, v, mask[:-1])

    def test_fused_allows_small_tails_and_wide_groups(self):
        import torch
        from fun_asr_nano_cuda.cuda import kernels, qwen, verify

        with torch.inference_mode(), torch.device("cuda"):
            layer = qwen.Layer()
            for norm in (layer.input_layernorm, layer.self_attn.q_norm, layer.self_attn.k_norm):
                norm.weight.fill_(1)
            llm = NS(model=NS(layers=[layer], rotary_emb=qwen.Rotary()))
            for batch in (1, 3, 7, 13, 16, 23, 32, 64, 95, 128):
                with self.subTest(batch=batch):
                    verify.check_fused(kernels.fused(), batch, llm)
