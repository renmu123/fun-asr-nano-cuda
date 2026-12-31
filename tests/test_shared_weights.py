"""Verify inference-only sharing without loading an ASR checkpoint."""
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
import os
import unittest


@unittest.skipUnless(find_spec("torch") is not None, "requires PyTorch")
class SharedWeightTests(unittest.TestCase):
    def setUp(self):
        import torch
        from fun_asr_nano_cuda.cuda import model

        self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(torch.no_grad())
        self.ops = model
        self.net = torch.nn.Module()
        self.net.llm = llm = torch.nn.Module()
        llm.embed = torch.nn.Embedding(8, 4, dtype=torch.bfloat16)
        llm.get_input_embeddings = lambda: llm.embed
        llm.lm_head = torch.nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)
        self.embedding = llm.embed
        self.head = llm.lm_head
        self.head.weight.copy_(self.embedding.weight)

    def test_equal_weights_keep_both_checkpoint_keys_and_logits(self):
        import torch

        x = torch.ones(2, 4, dtype=torch.bfloat16)
        expected = self.head(x)
        self.assertIsNot(self.embedding.weight, self.head.weight)
        self.ops.move_for_inference(self.net, "cpu")
        self.assertIs(self.embedding.weight, self.head.weight)
        self.assertEqual(set(self.net.state_dict()), {"llm.embed.weight", "llm.lm_head.weight"})
        self.assertTrue(torch.equal(self.head(x), expected))

    def test_one_different_element_preserves_the_original_projection(self):
        import torch

        self.head.weight[-1, -1] = self.embedding.weight[-1, -1] + 1
        expected = self.head.weight.clone()
        self.ops.move_for_inference(self.net, "cpu")
        self.assertIsNot(self.embedding.weight, self.head.weight)
        self.assertTrue(torch.equal(self.head.weight, expected))

    def test_comparison_requires_exact_bits_shape_and_dtype(self):
        import torch

        left = torch.zeros(4, 2, dtype=torch.bfloat16)
        right = left.clone()
        right[-1, -1] = -0.0
        self.assertTrue(torch.equal(left, right))
        for other in (right, left.view(2, 4), left.float(), left.t().contiguous().t()):
            self.assertFalse(self.ops.identical_token_weights(left, other))

    @unittest.skipUnless(os.environ.get("FUN_ASR_TEST_CUDA") == "1", "requires FUN_ASR_TEST_CUDA=1")
    def test_share_after_device_transfer_and_bf16_conversion(self):
        import torch

        expected = self.head.weight.clone()
        self.ops.move_for_inference(self.net, "cuda")
        self.net.llm.to(torch.bfloat16)
        self.assertTrue(self.head.weight.is_cuda)
        self.assertIs(self.embedding.weight, self.head.weight)
        self.assertTrue(torch.equal(self.head.weight.cpu(), expected))
