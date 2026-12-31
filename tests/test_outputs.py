from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fun_asr_nano_cuda.subtitles import Cue
from fun_asr_nano_cuda import transcribe
from fun_asr_nano_cuda.cli import run


def standard(argv):
    return run(["--engine", "standard", *argv])


class OutputTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.media = root / "访谈 01.mp4"
        self.media.touch()
        self.enterContext(patch.dict(os.environ, FUNASR_MODEL_DIR="", FUNASR_VAD_MODEL_DIR=""))
        self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(redirect_stdout(StringIO()))
        self.decode = self.enterContext(patch.object(transcribe, "decode", return_value=16000))
        self.stamp = {"token": "你好", "start_time": 0.12, "end_time": 0.3, "score": 0.8}
        result = (
            [Cue(1000, 1500, "你好")],
            [{"start_ms": 1000, "end_ms": 1500, "text": "你好", "timestamps": [self.stamp]}],
        )
        self.asr = self.enterContext(patch.object(transcribe, "transcribe", return_value=result))

    def test_formats_share_one_transcription(self):
        standard([str(self.media), "--formats", "srt", "json"])
        self.decode.assert_called_once()
        self.asr.assert_called_once()
        self.assertTrue(self.asr.call_args.kwargs["keep_timestamps"])
        self.assertEqual(
            self.media.with_suffix(".srt").read_text(encoding="utf-8"),
            "1\n00:00:01,000 --> 00:00:01,500\n你好\n\n",
        )
        data = json.loads(self.media.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(data["segments"][0]["timestamps"], [self.stamp])
        self.assertEqual(data["words"][0]["start_ms"], 1120)
        self.assertEqual(data["cues"], [{"start_ms": 1000, "end_ms": 1500, "text": "你好"}])

    def test_separate_paths_without_json(self):
        srt = self.media.parent / "one" / "a.srt"
        vtt = self.media.parent / "two" / "b.VTT"
        standard([str(self.media), "-o", str(vtt), "-o", str(srt)])
        self.asr.assert_called_once()
        self.assertFalse(self.asr.call_args.kwargs["keep_timestamps"])
        self.assertIn("00:00:01.000", vtt.read_text(encoding="utf-8"))
        self.assertIn("00:00:01,000", srt.read_text(encoding="utf-8"))

    def test_punctuation_switch_only_changes_display_text(self):
        raw = "你好，世界！？"
        stamp = {"token": "？", "start_time": 0.42, "end_time": 0.42}
        part = {"start_ms": 1000, "end_ms": 1500, "text": raw, "timestamps": [stamp]}
        self.asr.return_value = ([Cue(1000, 1500, raw)], [part])
        for flags, expected in [([], "你好，世界"), (["--keep-trailing-punctuation"], raw)]:
            with self.subTest(flags=flags):
                standard([str(self.media), "--formats", "srt", "vtt", "json", "--force", *flags])
                for suffix in (".srt", ".vtt"):
                    text = self.media.with_suffix(suffix).read_text(encoding="utf-8")
                    self.assertEqual(text.strip().splitlines()[-1], expected)
                data = json.loads(self.media.with_suffix(".json").read_text(encoding="utf-8"))
                self.assertEqual(data["cues"], [{"start_ms": 1000, "end_ms": 1500, "text": expected}])
                self.assertEqual(data["segments"], [part])
                self.assertEqual(data["words"][0]["word"], "？")
                self.assertEqual(data["words"][0]["start_ms"], 1420)

    def test_only_punctuation_does_not_write_empty_subtitles(self):
        self.asr.return_value = ([Cue(0, 500, "……")], [])
        with self.assertRaisesRegex(RuntimeError, "标点"):
            standard([str(self.media)])
        self.assertFalse(self.media.with_suffix(".srt").exists())

    def test_existing_second_target_blocks_all_outputs(self):
        previous = self.media.with_suffix(".json")
        previous.write_text("old", encoding="utf-8")
        with self.assertRaises(SystemExit):
            standard([str(self.media), "--formats", "srt", "json"])
        self.decode.assert_not_called()
        self.assertFalse(self.media.with_suffix(".srt").exists())
        self.assertEqual(previous.read_text(encoding="utf-8"), "old")

    def test_invalid_combinations_fail_before_decoding(self):
        for flags in (
            ["--formats", "srt", "SRT"],
            ["--formats", "vtt", "-o", "a.srt"],
            ["-o", "a.vtt", "-o", "a.vtt/sub.srt"],
            ["-o", "a.srt", "-o", "b.txt"],
        ):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                standard([str(self.media), *flags])
        self.decode.assert_not_called()
