"""Check deferred Nano storage and runtime buffers without downloading a model."""
from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch") is not None, "requires PyTorch")
class MetaInitTests(unittest.TestCase):
    def setUp(self):
        from fun_asr_nano_cuda.cuda import model

        self.ops = model
        self.classes = {"FunASRNano": self.model}

    @staticmethod
    def model(width=4):
        import torch
        from fun_asr_nano_cuda.cuda.qwen import Rotary

        net = torch.nn.Module()
        net.linear = torch.nn.Linear(width, width)
        net.rotary = Rotary()
        net.register_buffer("scale", torch.ones(width))
        net.on_pretrained_model_loaded = lambda keys: setattr(net, "loaded", keys)
        return net

    def test_only_nano_uses_meta_and_assignment_restores_real_tensors(self):
        import torch

        ref = self.model()
        with self.ops.nano_init(self.classes, meta_init=True):
            net = self.classes["FunASRNano"](width=4)
            self.assertTrue(all(p.is_meta for p in net.parameters()))
            self.assertTrue(net.scale.is_meta)
            self.assertFalse(torch.ones(1).is_meta)
            self.assertNotIn("rotary.inv_freq", net.state_dict())
            self.assertTrue(torch.equal(net.rotary.inv_freq, ref.rotary.inv_freq))
            self.ops.assign_checkpoint(net, ref.state_dict(), compact_encoder=False)
        self.assertIs(self.classes["FunASRNano"], self.model)
        self.assertEqual(net.loaded, set(ref.state_dict()))
        self.assertEqual(net.linear.weight.data_ptr(), ref.linear.weight.data_ptr())
        self.assertTrue(torch.equal(net.scale, ref.scale))
        x = torch.arange(4, dtype=torch.float32)
        self.assertTrue(torch.equal(net.linear(x), ref.linear(x)))

    def test_disabled_keeps_original_constructor(self):
        with self.ops.nano_init(self.classes, meta_init=False):
            self.assertIs(self.classes["FunASRNano"], self.model)
            net = self.classes["FunASRNano"]()
            self.assertFalse(net.linear.weight.is_meta)

    def test_missing_nonpersistent_buffer_cannot_reach_inference(self):
        import torch

        with self.ops.nano_init(self.classes, meta_init=True):
            net = self.classes["FunASRNano"]()
        net.register_buffer("runtime", torch.empty(1, device="meta"), persistent=False)
        with self.assertRaisesRegex(NotImplementedError, "runtime"):
            self.ops.assign_checkpoint(net, self.model().state_dict(), compact_encoder=False)
        self.assertFalse(hasattr(net, "loaded"))

    def test_constructor_failure_restores_registry_and_device(self):
        import torch

        def broken():
            self.assertTrue(torch.empty(1).is_meta)
            raise ValueError("invalid config")

        self.classes["FunASRNano"] = broken
        with self.assertRaisesRegex(ValueError, "invalid config"):
            with self.ops.nano_init(self.classes, meta_init=True):
                self.classes["FunASRNano"]()
        self.assertIs(self.classes["FunASRNano"], broken)
        self.assertFalse(torch.empty(1).is_meta)
