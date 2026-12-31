"""Exercise independent CUDA capabilities without importing the real torch package."""
from contextlib import redirect_stderr
from importlib.metadata import PackageNotFoundError
from io import StringIO
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from fun_asr_nano_cuda.cuda import Unsupported, startup
from fun_asr_nano_cuda.cuda.runtime import Runtime, architecture, attention_allowed


class CapabilityTests(unittest.TestCase):
    def test_patch_release_changes_only_affect_optional_import_hooks(self):
        with patch.object(sys, "version_info", (3, 13, 11)), patch(
            "importlib.metadata.version", return_value="2.9.2+cu130"
        ):
            self.assertTrue(startup.can_defer())
        with patch.object(sys, "version_info", (3, 13, 11)), patch(
            "importlib.metadata.version", return_value="2.10.0+cu130"
        ):
            self.assertFalse(startup.can_defer())

    def test_missing_torch_metadata_uses_normal_import(self):
        with patch.object(sys, "version_info", (3, 13, 5)), patch(
            "importlib.metadata.version", side_effect=PackageNotFoundError("torch")
        ):
            self.assertFalse(startup.can_defer())

    def test_regular_torch_import_skips_hooks(self):
        before = list(sys.meta_path)
        torch = NS()
        with patch.dict(sys.modules, torch=torch), patch.object(startup, "DeferredModules") as finder:
            self.assertIs(startup.load_torch(False), torch)
            finder.assert_not_called()
        self.assertEqual(before, sys.meta_path)

    def test_device_check_does_not_require_gpu_name_arch_or_flash_flag(self):
        torch = NS(
            version=NS(cuda="12.6"),
            cuda=NS(
                is_available=lambda: True,
                is_bf16_supported=lambda including_emulation: not including_emulation,
            ),
            nn=NS(functional=NS(scaled_dot_product_attention=lambda: None)),
        )
        startup.check_device(torch)
        torch.cuda.is_bf16_supported = lambda **kw: False
        with self.assertRaises(Unsupported):
            startup.check_device(torch)
        torch.version.cuda = None
        with self.assertRaises(Unsupported):
            startup.check_device(torch)

    def test_native_architecture_must_be_supported_by_the_compiler(self):
        for major, minor in [(8, 0), (8, 6), (8, 9), (9, 0), (12, 0)]:
            arch = architecture((major, minor), [80, 86, 89, 90, 120])
            self.assertEqual(arch, f"sm_{major}{minor}")
        for cap in [(12, 0), (7, 5)]:
            with self.assertRaises(ValueError):
                architecture(cap, [75, 80, 90])

    def test_attention_checks_shape_and_numeric_flags_independently(self):
        cuda = NS(
            matmul=NS(allow_tf32=False),
            math_sdp_enabled=lambda: True,
            fp16_bf16_reduction_math_sdp_allowed=lambda: False,
        )
        for args in [(1, 1), (7, 71), (16, 96), (33, 128), (64, 224), (128, 512)]:
            self.assertTrue(attention_allowed(cuda, *args))
        for args in [(0, 24), (129, 32), (3, 0), (32, 513)]:
            self.assertFalse(attention_allowed(cuda, *args))
        cuda.matmul.allow_tf32 = True
        self.assertFalse(attention_allowed(cuda, 32, 96))
        cuda.matmul.allow_tf32 = False
        with patch.object(cuda, "math_sdp_enabled", None):
            self.assertFalse(attention_allowed(cuda, 32, 96))
        del cuda.fp16_bf16_reduction_math_sdp_allowed
        self.assertFalse(attention_allowed(cuda, 32, 96))


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime()
        self.enterContext(redirect_stderr(StringIO()))

    def test_graph_reuse_counts_only_active_kernels(self):
        layout, state = (16, 80, False), object()
        self.runtime.remember_graph(layout, state, fused=True, attention=False)
        self.assertIs(self.runtime.lookup_graph(layout), state)
        self.assertEqual(self.runtime.used, {"graph": 1, "graph-reuse": 1, "fused": 1})
        self.runtime.skip("fused", "test")
        self.assertIsNone(self.runtime.lookup_graph(layout))

    def test_changed_graph_layout_evicts_previous_batch(self):
        layout = (16, 80, False)
        for other in ((16, 80, True), (16, 88, False), (7, 80, False)):
            self.runtime.remember_graph(layout, object(), fused=True, attention=False)
            self.assertIsNone(self.runtime.lookup_graph(other))
            self.assertIsNone(self.runtime.lookup_graph(layout))

    def test_prefill_check_only_discards_incompatible_graphs(self):
        layout, inputs = (8, 72, True), object()
        for other in ((8, 80, True), (8, 72, False), (5, 72, True)):
            self.runtime.remember_graph(layout, inputs, fused=True, attention=True)
            self.runtime.discard_incompatible_graph(layout)
            self.assertFalse(self.runtime.used)
            self.assertIs(self.runtime.lookup_graph(layout), inputs)
            self.runtime.discard_incompatible_graph(other)
            self.assertIsNone(self.runtime.lookup_graph(layout))
            self.assertEqual(self.runtime.used["graph-reuse"], 1)
            self.runtime.used.clear()

    def test_graph_can_be_discarded_before_growing_kv(self):
        layout = (32, 96, False)
        self.runtime.remember_graph(layout, object(), fused=True, attention=True)
        self.runtime.drop_graph()
        self.assertIsNone(self.runtime.lookup_graph(layout))

    def test_capturing_without_reuse_does_not_retain_a_graph(self):
        for option in ("graph", "graph-reuse"):
            runtime = Runtime({option})
            runtime.remember_graph((16, 80), object(), fused=True, attention=False)
            runtime.disabled.clear()
            self.assertIsNone(runtime.lookup_graph((16, 80)))

    def test_missing_nvrtc_is_not_retried_on_every_batch(self):
        broken = Mock(side_effect=OSError("NVRTC not found"))
        probe = Mock()
        for _ in range(3):
            self.assertIsNone(self.runtime.optional("fused", broken, 16, probe))
        broken.assert_called_once()
        probe.assert_not_called()
        self.assertEqual(self.runtime.disabled, {"fused"})

    def test_failed_numeric_probe_disables_only_one_module(self):
        failed = Mock(side_effect=ValueError("mismatch"))
        self.assertIsNone(self.runtime.optional("attention", Mock(), (32, 96), failed))
        self.assertEqual(self.runtime.disabled, {"attention"})
        fused = object()
        self.assertIs(self.runtime.optional("fused", lambda: fused, 16, Mock()), fused)
        self.assertEqual(self.runtime.used, {"fused": 1})

    def test_verify_once_per_layout(self):
        probe = Mock()
        module = object()
        for width in (32, 32, 11, 32):
            self.runtime.optional("fused", lambda: module, width, probe)
        self.assertEqual(probe.call_count, 2)
        self.assertEqual(self.runtime.used["fused"], 4)
