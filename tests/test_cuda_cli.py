"""Exercise worker isolation and retry decisions without ML packages or a GPU."""
from contextlib import redirect_stderr
from io import StringIO
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fun_asr_nano_cuda import cli
from fun_asr_nano_cuda.cuda import worker, Unsupported, UNSUPPORTED, RETRY_IMPORT, RETRY_LOADER


class RoutingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "input with spaces.mp4"
        self.source.touch()
        self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(patch.dict(os.environ, FUNASR_MODEL_DIR="", FUNASR_VAD_MODEL_DIR=""))
        self.call = self.enterContext(patch.object(subprocess, "call", return_value=0))
        self.standard = self.enterContext(patch.object(cli.transcribe, "standard"))

    def test_cpu_and_single_utterance_never_launch_cuda(self):
        for flag in (
            ["--engine", "standard"],
            ["--device", "cpu"],
            ["--batch-size", "1"],
        ):
            self.assertEqual(cli.run([str(self.source), *flag]), 0)
        self.assertEqual(self.standard.call_count, 3)
        self.call.assert_not_called()

    def test_wide_batches_and_separate_encoder_reach_worker(self):
        for extra in (
            ["--batch-size", "37"],
            ["--batch-size", "128", "--engine", "fast"],
            ["--batch-size", "32", "--encoder-batch-size", "96"],
        ):
            argv = [str(self.source), *extra]
            self.assertEqual(cli.run(argv), 0)
            self.assertEqual(self.call.call_args.args[0][-len(argv):], argv)
        self.assertEqual(self.call.call_count, 3)
        self.standard.assert_not_called()

    def test_invalid_encoder_width_never_runs(self):
        for extra in (
            ["--batch-size", "32", "--encoder-batch-size", "17"],
            ["--encoder-batch-size", "1"],
            ["--encoder-batch-size", "129"],
            ["--engine", "standard", "--encoder-batch-size", "32"],
        ):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                cli.run([str(self.source), *extra])
        self.call.assert_not_called()
        self.standard.assert_not_called()

    def test_retry_only_when_unsupported(self):
        self.enterContext(patch.object(cli, "eligible", return_value=True))
        argv = [str(self.source), "--offline", "--formats", "vtt", "json"]
        self.call.return_value = UNSUPPORTED
        self.assertEqual(cli.run(argv), 0)
        self.standard.assert_called_once()
        self.assertEqual(self.call.call_args.args[0][-len(argv) :], argv)
        self.standard.reset_mock()
        self.assertEqual(cli.run([*argv, "--engine", "fast"]), 1)
        self.call.return_value = 9
        self.assertEqual(cli.run(argv), 9)
        self.standard.assert_not_called()

    def test_partial_retries_keep_fast_decoder_and_original_options(self):
        self.call.side_effect = [RETRY_IMPORT, RETRY_LOADER, 0]
        argv = [str(self.source), "--engine", "fast", "--disable", "attention"]
        self.assertEqual(cli.run(argv), 0)
        commands = [c.args[0] for c in self.call.call_args_list]
        self.assertEqual(len(commands), 3)
        for command in commands:
            self.assertEqual(command[-len(argv) :], argv)
        self.assertIn("lazy-import", commands[1])
        self.assertNotIn("fast-load", commands[1])
        self.assertIn("fast-load", commands[2])
        self.standard.assert_not_called()

    def test_openmp_sleep_is_local_to_workers_including_retries(self):
        os.environ.pop("KMP_BLOCKTIME", None)
        self.call.side_effect = [RETRY_IMPORT, RETRY_LOADER, UNSUPPORTED]
        self.assertEqual(cli.run([str(self.source)]), 0)
        self.assertEqual(self.call.call_count, 3)
        for call in self.call.call_args_list:
            self.assertEqual(call.kwargs["env"]["KMP_BLOCKTIME"], "0")
        self.standard.assert_called_once()
        self.assertNotIn("KMP_BLOCKTIME", os.environ)

    def test_openmp_sleep_respects_user_setting_and_opt_out(self):
        os.environ["KMP_BLOCKTIME"] = "20"
        self.assertEqual(cli.run([str(self.source)]), 0)
        self.assertEqual(self.call.call_args.kwargs["env"]["KMP_BLOCKTIME"], "20")
        self.assertEqual(os.environ.pop("KMP_BLOCKTIME"), "20")
        self.assertEqual(cli.run([str(self.source), "--disable", "omp-sleep"]), 0)
        self.assertNotIn("KMP_BLOCKTIME", self.call.call_args.kwargs["env"])

    def test_disable_vad_and_reuse_independently_of_graph_capture(self):
        self.call.return_value = 0
        argv = [
            str(self.source),
            "--engine",
            "fast",
            "--disable",
            "cuda-vad",
            "--disable",
            "graph-reuse",
        ]
        self.assertEqual(cli.run(argv), 0)
        self.assertEqual(self.call.call_args.args[0][-len(argv) :], argv)
        self.standard.assert_not_called()

    def test_fast_vad_opt_out_keeps_cuda_encoder(self):
        self.call.return_value = 0
        argv = [str(self.source), "--engine", "fast", "--disable", "fast-vad"]
        self.assertEqual(cli.run(argv), 0)
        self.assertEqual(self.call.call_args.args[0][-len(argv) :], argv)
        self.standard.assert_not_called()

    def test_loader_options_can_be_disabled_independently(self):
        for feature in ("compact-encoder", "meta-init"):
            with self.subTest(feature=feature):
                argv = [str(self.source), "--engine", "fast", "--disable", feature]
                self.assertEqual(cli.run(argv), 0)
                self.assertEqual(self.call.call_args.args[0][-len(argv) :], argv)
        self.standard.assert_not_called()

    def test_bad_import_cannot_loop(self):
        self.call.return_value = RETRY_IMPORT
        self.assertEqual(cli.run([str(self.source)]), 0)
        self.assertEqual(self.call.call_count, 2)
        self.standard.assert_called_once()

    def test_offline_scope_and_no_retry_on_success(self):
        self.enterContext(patch.object(cli, "eligible", return_value=True))
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE="0"))

        self.assertEqual(cli.run([str(self.source), "--offline"]), 0)
        self.assertEqual(self.call.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
        self.assertEqual(self.call.call_args.kwargs["env"]["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "0")
        self.standard.assert_not_called()

    def test_worker_never_retries_failed_write(self):
        with patch.object(worker.cli, "parse_args"), patch.object(
            worker, "infer", return_value=([], [])
        ), patch.object(worker.cli, "write_results", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                worker.main()


class FastBatchTests(unittest.TestCase):
    def test_release_before_tail_or_end_even_if_last_group_is_full(self):
        plan = worker.graph_retention_plan
        self.assertEqual(plan([], 8), [])
        self.assertEqual(plan([range(1)], 8), [False])
        self.assertEqual(plan([range(8), range(8)], 8), [True, False])
        self.assertEqual(plan([range(8), range(8), range(1)], 8), [True, False, False])

    def test_release_tracks_decoder_groups_across_encoder_boundaries(self):
        # Decode widths are 4,4,2 | 4,4,2 | 2. The last two can share a graph.
        batches = [range(10), range(10), range(2)]
        self.assertEqual(
            worker.graph_retention_plan(batches, 4),
            [True, False, False, True, False, True, False],
        )

    def test_stable_order(self):
        self.assertEqual(
            worker.batch_plan([(0, 55), (60, 90), (100, 130), (170, 200)], 2), [[1, 2], [3, 0]]
        )

    def test_arbitrary_batch_and_tail_sizes(self):
        for width in (2, 9, 17, 32, 51, 64, 128):
            for tail in (0, 1, width - 1):
                n = 3 * width + tail
                plan = worker.batch_plan([(i, i + 1) for i in range(n)], width)
                self.assertEqual(list(map(len, plan)), [width] * 3 + ([tail] if tail else []))
                self.assertEqual([i for group in plan for i in group], list(range(n)))

    def test_only_supported_groups(self):
        for count, width in [(3, 1), (32, 129)]:
            with self.subTest(count=count, width=width), self.assertRaises(Unsupported):
                worker.batch_plan([(i, i + 1) for i in range(count)], width)

    def test_last_single_segment_does_not_discard_previous_batches(self):
        self.assertEqual(worker.batch_plan([(0, 500)], 16), [[0]])
        self.assertEqual(worker.batch_plan([(0, 3)] * 17, 16), [list(range(16)), [16]])
