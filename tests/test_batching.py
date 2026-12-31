from contextlib import redirect_stderr
from io import StringIO
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fun_asr_nano_cuda import transcribe as cli


class FakeOOM(RuntimeError):
    pass


class BatchingTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(device="auto", batch_size=None, language="zh", hotword=["通义"])
        self.cuda = Mock(OutOfMemoryError=FakeOOM)
        self.cuda.mem_get_info.return_value = (6 * 1024**3, 12 * 1024**3)
        self.cuda.is_bf16_supported.return_value = True
        torch = SimpleNamespace(cuda=self.cuda, from_numpy=lambda x: x)
        self.batch = Mock(side_effect=lambda model, audio, *args: list(audio))
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "torch": torch,
                    "fun_asr_nano_cuda.batch": SimpleNamespace(generate_batch=self.batch),
                },
            )
        )
        # Encode each segment's source offset as its result, without loading weights.
        self.enterContext(
            patch.object(cli, "samples", lambda pcm, offset, size: offset // cli.BYTES_PER_MS)
        )
        self.load = self.enterContext(patch.object(cli, "load_asr"))
        self.single = self.load.return_value.generate
        self.single.side_effect = lambda input, **kwargs: [input]
        self.log = self.enterContext(redirect_stderr(StringIO()))
        self.ranges = [(0, 50), (100, 120), (200, 230), (300, 310), (400, 460), (500, 540)]

    def run_asr(self, device="cuda"):
        results = cli.recognize(None, self.ranges, device, self.args)
        self.assertEqual(results, [start for start, _ in self.ranges])

    def test_auto_limits(self):
        self.assertEqual(
            [cli.auto_batch_size(mb * 1024**2) for mb in [500, 1024, 2048, 4095, 8192]],
            [1, 2, 4, 8, 16],
        )
        self.assertIsNone(cli.batch_size_arg("auto"))
        self.assertEqual(cli.batch_size_arg("1"), 1)
        self.assertEqual(cli.batch_size_arg("128"), 128)
        for value in ("0", "-1", "129"):
            with self.assertRaises(cli.argparse.ArgumentTypeError):
                cli.batch_size_arg(value)

    def test_sorted_batch_and_single_tail_restore_input_order(self):
        self.args.batch_size = 5
        self.run_asr()
        self.assertEqual(self.batch.call_args.args[1:], ([300, 100, 200, 500, 0], "中文", ["通义"], "bf16"))
        self.assertEqual(self.single.call_args.kwargs["input"], 400)

    def test_oom_retries_only_unfinished_audio(self):
        self.args.batch_size = 3
        self.batch.side_effect = [[300, 100, 200], FakeOOM()]
        self.run_asr()
        self.assertEqual(self.batch.call_count, 2)
        self.assertEqual([call.kwargs["input"] for call in self.single.call_args_list], [500, 0, 400])
        self.cuda.empty_cache.assert_called_once()

    def test_oom_halves_batch_until_it_fits(self):
        self.args.batch_size = 4
        self.batch.side_effect = [FakeOOM(), [300, 100], [200, 500], [0, 400]]
        self.run_asr()
        self.assertEqual([len(c.args[1]) for c in self.batch.call_args_list], [4, 2, 2, 2])
        self.single.assert_not_called()

    def test_load_oom_in_auto_reloads_on_cpu(self):
        self.load.side_effect = [FakeOOM(), self.load.return_value]
        self.run_asr()
        self.assertEqual([call.args[0] for call in self.load.call_args_list], ["cuda", "cpu"])
        self.batch.assert_not_called()
        self.assertEqual(self.single.call_args.kwargs["llm_dtype"], "fp32")

    def test_explicit_cuda_does_not_silently_switch_to_cpu(self):
        self.args.device = "cuda"
        self.args.batch_size = 1
        self.single.side_effect = FakeOOM()
        with self.assertRaisesRegex(RuntimeError, "--device cpu"):
            self.run_asr()
        self.load.assert_called_once()

    def test_cpu_and_older_gpus_use_sequential_fp32(self):
        self.run_asr("cpu")
        self.cuda.is_bf16_supported.assert_not_called()
        self.cuda.is_bf16_supported.return_value = False
        self.run_asr()
        self.batch.assert_not_called()
        self.assertEqual(self.single.call_count, 12)
        self.assertTrue(all(c.kwargs["llm_dtype"] == "fp32" for c in self.single.call_args_list))

    def test_incompatible_batch_api_uses_original_model(self):
        self.batch.side_effect = AttributeError("API changed")
        self.run_asr()
        self.batch.assert_called_once()
        self.assertEqual(self.single.call_count, len(self.ranges))
