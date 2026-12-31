import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fun_asr_nano_cuda.transcribe import parse_args


class ModelPathTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.media = self.root / "test.mp4"
        self.media.touch()
        self.nano = self.root / "语音 Nano"
        self.vad = self.root / "VAD"
        for folder in (self.nano, self.vad):
            folder.mkdir()
            for file in ("config.yaml", "configuration.json", "model.pt"):
                (folder / file).touch()
        (self.vad / "am.mvn").touch()
        (self.nano / "Qwen3-0.6B").mkdir()
        for file in ("Qwen3-0.6B/config.json", "Qwen3-0.6B/tokenizer.json", "multilingual.tiktoken"):
            (self.nano / file).touch()
        self.enterContext(
            patch.dict(os.environ, FUNASR_MODEL_DIR="", FUNASR_VAD_MODEL_DIR="", FUNASR_CACHE_DIR="")
        )

    def test_default_cache_and_srt(self):
        args = parse_args([str(self.media)])
        self.assertEqual((args.model_dir, args.vad_model_dir, args.cache_dir), (None, None, None))
        self.assertEqual(args.outputs, {"srt": self.media.with_suffix(".srt")})

    def test_cli_overrides_environment_per_option(self):
        os.environ.update(
            FUNASR_MODEL_DIR="unavailable",
            FUNASR_VAD_MODEL_DIR=str(self.vad),
            FUNASR_CACHE_DIR="unused",
        )
        args = parse_args(
            [str(self.media), "--model-dir", str(self.nano), "--cache-dir", str(self.root), "--offline"]
        )
        self.assertEqual(
            (args.model_dir, args.vad_model_dir, args.cache_dir), (self.nano, self.vad, self.root)
        )
        self.assertTrue(args.offline)

    def test_independent_override(self):
        os.environ["FUNASR_MODEL_DIR"] = str(self.nano)
        os.environ["FUNASR_CACHE_DIR"] = str(self.root)
        args = parse_args([str(self.media)])
        self.assertEqual(args.model_dir, self.nano)
        self.assertIsNone(args.vad_model_dir)
        self.assertEqual(args.cache_dir, self.root)

    def test_bad_paths_fail_before_download(self):
        (self.nano / "Qwen3-0.6B/tokenizer.json").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "tokenizer.json"):
            parse_args([str(self.media), "--model-dir", str(self.nano)])
        with self.assertRaisesRegex(FileNotFoundError, "am.mvn"):
            parse_args([str(self.media), "--vad-model-dir", str(self.nano)])
        with self.assertRaisesRegex(FileNotFoundError, "model.pt"):
            parse_args([str(self.media), "--vad-model-dir", str(self.vad / "model.pt")])
