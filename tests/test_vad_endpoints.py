"""Streaming endpoint rules without a model download or GPU."""

from types import SimpleNamespace
import unittest

from fun_asr_nano_cuda.cuda.endpoints import segment_scores, supported_options


def options(**overrides):
    config = dict(
        detect_mode=1,
        sample_rate=16000,
        frame_length_ms=25,
        frame_in_ms=10,
        sil_pdf_ids=[0],
        silence_pdf_num=1,
        do_extend=True,
        output_frame_probs=False,
        decibel_thres=-100,
        snr_thres=-100,
        noise_frame_num_used_for_snr=100,
        fe_prior_thres=0.0001,
        window_size_ms=200,
        sil_to_speech_time_thres=150,
        speech_to_sil_time_thres=150,
        lookback_time_start_point=200,
        lookahead_time_end_point=100,
        max_single_segment_time=20000,
        speech_2_noise_ratio=1.0,
        speech_noise_thres=0.6,
    )
    config.update(overrides)
    return SimpleNamespace(**config)


def detect(*blocks):
    return list(segment_scores(blocks, options(), 0.6))


class EndpointTests(unittest.TestCase):
    def test_energy_and_snr_must_be_ineffective_for_normalized_pcm(self):
        self.assertTrue(supported_options(options()))
        for key, value in [
            ("decibel_thres", -55),
            ("snr_thres", -10),
            ("sample_rate", 8000),
            ("sil_pdf_ids", [1]),
            ("output_frame_probs", True),
            ("do_extend", False),
            ("detect_mode", 0),
            ("noise_frame_num_used_for_snr", 0),
        ]:
            with self.subTest(key=key):
                self.assertFalse(supported_options(options(**{key: value})))

    def test_no_speech_and_minimum_votes(self):
        self.assertEqual(detect([], [0.9] * 155), [])
        self.assertEqual(detect([0.1] * 14), [])
        self.assertEqual(detect([0.1] * 14, [0.1]), [(0, 150)])

    def test_silence_transition_is_excluded_from_silence_count(self):
        self.assertEqual(detect([0.1] * 20, [0.9] * 44), [(0, 640)])
        self.assertEqual(detect([0.1] * 20, [0.9] * 45), [(0, 360)])

    def test_history_and_tail_do_not_depend_on_block_size(self):
        data = [0.9] * 100 + [0.1] * 20 + [0.9] * 80
        for size in (1, 7, 20, 50, 99, 120, 200):
            chunks = [data[i : i + size] for i in range(0, len(data), size)]
            self.assertEqual(detect(*chunks), [(740, 1360)])

    def test_max_duration_resets_votes_and_preserves_cursor(self):
        self.assertEqual(detect([0.1] * 2000, [0.1] * 1, [0.1] * 14), [(0, 20010)])
        self.assertEqual(detect([0.1] * 2016), [(0, 20010), (20010, 20160)])

    def test_float32_scores_straddling_threshold(self):
        self.assertEqual(detect([0.20000000298023224] * 50), [])
        self.assertEqual(detect([0.19999998807907104] * 50), [(0, 500)])
