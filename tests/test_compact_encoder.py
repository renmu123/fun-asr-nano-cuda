"""Exercise the inference loader with a tiny encoder and no model downloads."""
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
import os
import unittest
import weakref


@unittest.skipUnless(find_spec("torch") is not None, "requires PyTorch")
class CompactEncoderTests(unittest.TestCase):
    def setUp(self):
        import torch
        from fun_asr_nano_cuda.cuda.model import assign_checkpoint

        self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(torch.no_grad())
        self.assign = assign_checkpoint
        self.checkpoint = {k: v.bfloat16() for k, v in self.make_model().state_dict().items()}

    @staticmethod
    def make_model():
        from torch import nn

        model = nn.Module()
        model.audio_encoder = encoder = nn.Module()
        encoder.blocks = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4)),
                nn.Conv1d(4, 4, 3, padding=1, groups=4, bias=False),
            ]
        )
        encoder.after_norm = nn.LayerNorm(4)
        model.audio_adaptor = nn.Linear(4, 8)
        model.on_pretrained_model_loaded = lambda keys: setattr(model, "loaded_keys", keys)
        return model

    def load(self, compact=True, packed_device=None):
        model = self.make_model()
        self.assign(model, self.checkpoint.copy(), compact_encoder=compact, packed_device=packed_device)
        self.assertEqual(model.loaded_keys, set(self.checkpoint))
        return model.eval()

    def check_forward(self, device):
        import torch

        ref = self.load(False).to(device).audio_encoder
        net = self.load(packed_device=device)
        enc = net.audio_encoder
        blocks = [*enc.blocks, enc.after_norm]
        self.assertEqual(net.audio_adaptor.weight.device.type, "cpu")
        self.assertTrue(all(layer.packed.device.type == device for layer in blocks))
        addresses = [layer.packed.data_ptr() for layer in blocks]
        net.to(device)
        self.assertEqual([layer.packed.data_ptr() for layer in blocks], addresses)
        self.assertEqual(net.audio_adaptor.weight.dtype, torch.float32)
        keys = {
            k.removeprefix("audio_encoder.") for k in self.checkpoint if k.startswith("audio_encoder.")
        }
        self.assertEqual(set(ref.state_dict()), keys)
        expected_bytes = sum(p.nbytes for p in ref.parameters())
        for batch in (3, 1):
            x = torch.randn(batch, 4, 4, device=device)
            for layer, baseline in zip(blocks, [*ref.blocks, ref.after_norm], strict=True):
                expected = baseline(x)
                x = layer(x)
                self.assertEqual(x.dtype, torch.float32)
                self.assertTrue(torch.equal(x.view(torch.int32), expected.view(torch.int32)))
            # No expanded weights are left on the modules between batches.
            self.assertEqual(sum(t.nbytes for t in enc.state_dict().values()), expected_bytes // 2)
            self.assertTrue(all(t.dtype == torch.bfloat16 for t in enc.state_dict().values()))

    def test_storage_and_repeated_fp32_forward(self):
        self.check_forward("cpu")

    @unittest.skipUnless(os.environ.get("FUN_ASR_TEST_CUDA") == "1", "requires FUN_ASR_TEST_CUDA=1")
    def test_storage_and_repeated_fp32_forward_cuda(self):
        self.check_forward("cuda")

    def test_initial_state_views_released_before_assignment(self):
        model = self.make_model()
        views = []

        def remember_views(module, state, prefix, metadata):
            views.extend(weakref.ref(value) for value in state.values())

        def before_load(module, *args):
            self.assertTrue(views)
            self.assertTrue(all(ref() is None for ref in views))

        model.register_state_dict_post_hook(remember_views)
        model.register_load_state_dict_pre_hook(before_load)
        self.assign(model, self.checkpoint.copy(), compact_encoder=True)
        self.assertEqual(model.loaded_keys, set(self.checkpoint))

    def test_mixed_layer_preserves_original_fp32_values(self):
        import torch

        key = "audio_encoder.blocks.0.0.weight"
        value = self.checkpoint[key].float().fill_(1.0001)
        self.checkpoint[key] = value
        encoder = self.load().audio_encoder
        self.assertTrue(torch.equal(encoder.blocks[0][0].weight, value))
        self.assertEqual(encoder.blocks[0][0].bias.dtype, torch.float32)
        self.assertEqual(encoder.blocks[1].packed.dtype, torch.bfloat16)

    def test_noncontiguous_weights_keep_the_original_layout(self):
        key = "audio_encoder.blocks.0.0.weight"
        self.checkpoint[key] = self.checkpoint[key].t()
        actual = self.load().audio_encoder.blocks[0][0].weight
        self.assertEqual(actual.stride(), self.checkpoint[key].stride())
        self.assertTrue(actual.equal(self.checkpoint[key].float()))

    def test_failed_forward_releases_temporary_parameters(self):
        import torch

        block = self.load().audio_encoder.blocks[0]
        with self.assertRaises(RuntimeError):
            block(torch.ones(1, 5))
        self.assertIsNone(block.layer[0].weight)
        self.assertEqual(block(torch.ones(1, 4)).dtype, torch.float32)

    def test_invalid_checkpoint_rejected_before_packing(self):
        key = "audio_encoder.blocks.0.0.weight"
        self.checkpoint[key] = self.checkpoint[key].view(-1)
        with self.assertRaisesRegex(ValueError, "Shape mismatch"):
            self.load()
        del self.checkpoint[key]
        with self.assertRaisesRegex(ValueError, "Unexpected checkpoint keys"):
            self.load()
