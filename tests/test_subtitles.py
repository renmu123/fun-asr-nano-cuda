import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fun_asr_nano_cuda.subtitles import Cue, hide_trailing_punctuation, render, render_json, segment
from fun_asr_nano_cuda.transcribe import write_subtitles


class SubtitleTests(unittest.TestCase):
    def test_trailing_punctuation_per_line(self):
        cues = [
            Cue(0, 500, "…"),
            Cue(500, 2400, "价格 3.14，打折……\nWait, really?!"),
            Cue(2500, 4000, "他说：“好的！”"),
            Cue(4000, 5000, "增长 50%"),
        ]
        self.assertEqual(
            hide_trailing_punctuation(cues),
            [
                Cue(500, 2400, "价格 3.14，打折\nWait, really"),
                Cue(2500, 4000, "他说：“好的”"),
                Cue(4000, 5000, "增长 50%"),
            ],
        )

    def test_nano_seconds_plus_vad_offset(self):
        result = {
            "text": "你好。今天好吗？",
            "timestamps": [
                {"token": token, "start_time": t}
                for token, t in [
                    ("你好", 0.1),
                    ("。", 0.6),
                    ("今天", 1.26),
                    ("好", 1.7),
                    ("吗", 2.2),
                    ("？", 2.3),
                ]
            ],
        }
        lines, estimated = segment(result, 31500, 34000)
        self.assertFalse(estimated)
        self.assertEqual(lines, [Cue(31500, 32760, "你好。"), Cue(32760, 34000, "今天好吗？")])

    def test_utf8_fragments_preserve_text(self):
        result = {
            "text": "郗先生说你好。",
            "timestamps": [
                {"token": t, "start_time": i * 0.2}
                for i, t in enumerate(["�", "�", "先生", "说", "你好", "。"])
            ],
        }
        self.assertEqual(segment(result, 0, 1700)[0], [Cue(0, 1700, result["text"])])

    def test_fallback_is_contiguous_and_keeps_words(self):
        text = "Call at 10:30 tomorrow. " * 6
        lines, estimated = segment({"text": text}, 500, 16500)
        self.assertTrue(estimated)
        self.assertEqual(" ".join(line.text for line in lines), text.strip())
        self.assertEqual((lines[0].start, lines[-1].end), (500, 16500))
        self.assertTrue(all(a.end == b.start for a, b in zip(lines, lines[1:])))
        self.assertTrue(all(line.end > line.start for line in lines))

    def test_empty_text(self):
        self.assertEqual(segment({"text": "  "}, 0, 1000)[0], [])

    def test_formats(self):
        cues = [Cue(3600123, 3601234, "中文 & English")]
        self.assertEqual(render(cues), "1\n01:00:00,123 --> 01:00:01,234\n中文 &amp; English\n\n")
        self.assertEqual(
            render(cues, True), "WEBVTT\n\n01:00:00.123 --> 01:00:01.234\n中文 &amp; English\n\n"
        )

    def test_json_preserves_raw_alignment_and_offsets_once(self):
        parts = [
            {
                "start_ms": 200,
                "end_ms": 1800,
                "text": "你好",
                "timestamps": [
                    {"token": "你好", "start_time": 0.12, "end_time": 0.48, "score": 0.0},
                ],
            },
            {
                "start_ms": 31000,
                "end_ms": 34000,
                "text": "A & B.",
                "timestamps": [
                    {"token": " B", "start_time": 1.23456, "end_time": 1.62, "score": 0.98},
                    {"token": ".", "start_time": 1.62, "end_time": 1.62},
                ],
                "ctc_timestamps": [{"token": " b", "start_time": 1.2, "end_time": 1.5}],
            },
        ]
        original = json.loads(json.dumps(parts))
        data = json.loads(render_json("nano", [Cue(31000, 34000, "A & B.")], parts))
        self.assertEqual(data["segments"], original)
        self.assertEqual(data["cues"], [{"start_ms": 31000, "end_ms": 34000, "text": "A & B."}])
        self.assertEqual(
            data["words"],
            [
                {"segment_index": 0, "word": "你好", "start_ms": 320, "end_ms": 680, "score": 0},
                {"segment_index": 1, "word": " B", "start_ms": 32235, "end_ms": 32620, "score": 0.98},
                {"segment_index": 1, "word": ".", "start_ms": 32620, "end_ms": 32620},
            ],
        )

    def test_json_does_not_invent_words_for_estimated_cues(self):
        part = {"text": "第一句。第二句。", "timestamps": [], "start_ms": 500, "end_ms": 5500}
        cues, estimated = segment(part, part["start_ms"], part["end_ms"])
        self.assertTrue(estimated)
        data = json.loads(render_json("nano", cues, [part]))
        self.assertEqual(len(data["cues"]), 2)
        self.assertEqual(data["words"], [])
        self.assertEqual(data["segments"][0]["timestamps"], [])

    def test_overwrite_is_opt_in(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "已有.srt"
            write_subtitles(target, "旧", False)
            with self.assertRaises(FileExistsError):
                write_subtitles(target, "新", False)
            self.assertEqual(target.read_text(encoding="utf-8"), "旧")
            write_subtitles(target, "新", True)
            self.assertEqual(target.read_text(encoding="utf-8"), "新")
