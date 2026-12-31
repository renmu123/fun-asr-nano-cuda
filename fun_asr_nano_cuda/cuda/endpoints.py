"""Endpoint decisions for normalized PCM and fixed-silence, multi-utterance FSMN."""

from math import exp, log

from ..transcribe import END_SILENCE_MS


def supported_options(opts):
    # The CLI supplies normalized signed 16-bit samples. For a 400-sample frame,
    # 10*log10(sum(x*x) + 1e-6) is between -60 and 26.03 dB. The running noise
    # mean starts at -100 and never exceeds 26.03. SNR is therefore above -87 dB.
    # Only omit energy calculations when both energy gates are provably inactive.
    required = {
        "detect_mode": 1,
        "sample_rate": 16000,
        "frame_length_ms": 25,
        "frame_in_ms": 10,
        "sil_pdf_ids": [0],
        "silence_pdf_num": 1,
        "do_extend": True,
        "output_frame_probs": False,
    }
    if any(getattr(opts, name, None) != value for name, value in required.items()):
        return False
    if not all(
        hasattr(opts, key)
        for key in (
            "sil_to_speech_time_thres",
            "lookback_time_start_point",
            "lookahead_time_end_point",
            "max_single_segment_time",
            "speech_2_noise_ratio",
            "speech_noise_thres",
        )
    ):
        return False
    return (
        getattr(opts, "decibel_thres", 0) <= -61
        and getattr(opts, "snr_thres", 0) <= -87
        and getattr(opts, "noise_frame_num_used_for_snr", 0) >= 1
        and getattr(opts, "fe_prior_thres", 1) < 1
        and getattr(opts, "window_size_ms", 0) >= opts.frame_in_ms
        and 0 <= getattr(opts, "speech_to_sil_time_thres", END_SILENCE_MS) < END_SILENCE_MS
        and opts.lookback_time_start_point >= 0
        and opts.lookahead_time_end_point >= 0
        and opts.max_single_segment_time > opts.window_size_ms + opts.lookback_time_start_point
    )


def segment_scores(chunks, opts, threshold):
    """Convert blocks of silence probabilities to non-overlapping millisecond ranges."""
    shift = opts.frame_in_ms
    width = int(opts.window_size_ms / shift)
    rise = int(opts.sil_to_speech_time_thres / shift)
    fall = int(opts.speech_to_sil_time_thres / shift)
    history = width + int(opts.lookback_time_start_point / shift)
    limit = opts.max_single_segment_time / shift
    silence_ms = END_SILENCE_MS - opts.speech_to_sil_time_thres
    trim = max(0, int(silence_ms / shift) - int(opts.lookahead_time_end_point / shift) - 1)
    ratio = opts.speech_2_noise_ratio
    window = [0] * width
    votes = quiet = index = cursor = 0
    speech = False
    start = None
    for scores in chunks:
        for p in scores:
            # Match GetFrameState's operation order, including ties.
            noise = exp(log(p) * ratio) if p else 0.0
            voice = exp(log(1.0 - p)) if p < 1.0 else 0.0
            active = voice >= noise + threshold
            slot = index % width
            votes += active - window[slot]
            window[slot] = active
            previous = speech
            speech = votes > fall if previous else votes >= rise
            if speech or previous:
                # The speech-to-silence transition itself is not a quiet frame.
                quiet = 0
                if start is None:
                    start = max(cursor, index - history)
            elif start is not None:
                quiet += 1

            if start is not None:
                ended = quiet * shift >= silence_ms
                if ended or index - start + 1 > limit:
                    cursor = index + 1 - (trim if ended else 0)
                    yield start * shift, cursor * shift
                    start = None
                    window = [0] * width
                    votes = quiet = 0
                    speech = False
            index += 1
    if start is not None:
        yield start * shift, index * shift
