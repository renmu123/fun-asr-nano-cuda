"""Run the FSMN network on CUDA, keeping the streaming detector's state on the host."""

import torch

from .. import transcribe as cli
from .endpoints import segment_scores, supported_options


class CudaEncoder(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.network = encoder.to("cuda")

    def forward(self, feats, *args, **kwargs):
        # Keep the FSMN cache on device. Transfer the scores once per audio block
        # so the frame loop never synchronizes the GPU for individual scores.
        return self.network(feats.to("cuda"), *args, **kwargs).cpu()


def enable_cuda_vad(vad):
    from funasr.models.fsmn_vad_streaming import encoder as vad_encoder

    encoder = getattr(vad.model, "encoder", None)
    if not isinstance(encoder, getattr(vad_encoder, "FSMN", ())):
        return False
    vad.model.encoder = CudaEncoder(encoder).eval()
    return True


def can_use_fast_vad(vad):
    from funasr.frontends import wav_frontend
    from funasr.models.fsmn_vad_streaming import model as fsmn

    frontend = vad.kwargs.get("frontend")
    return (
        type(vad.model) is getattr(fsmn, "FsmnVADStreaming", None)
        and isinstance(vad.model.encoder, CudaEncoder)
        and not vad.kwargs.get("dynamic_silence")
        and supported_options(vad.model.vad_opts)
        and type(frontend) is getattr(wav_frontend, "WavFrontendOnline", None)
        and callable(getattr(frontend, "forward_fbank", None))
        and callable(getattr(frontend, "init_cache", None))
        and (frontend.fs, frontend.frame_length, frontend.frame_shift) == (16000, 25, 10)
        and (frontend.lfr_m, frontend.lfr_n, frontend.n_mels, frontend.dither) == (5, 1, 80, 0)
        and isinstance(frontend.cmvn, torch.Tensor)
        and frontend.cmvn.shape == (2, 400)
    )


def score_blocks(pcm, size, vad):
    """Keep Kaldi's original filter banks and overlap them with the previous CUDA block."""
    frontend = vad.kwargs["frontend"]
    network = vad.model.encoder.network
    cmvn = frontend.cmvn.to("cuda", dtype=torch.float32)
    feature_cache, network_cache = {}, {}
    frontend.init_cache(feature_cache)
    block = cli.VAD_BLOCK_MS * cli.BYTES_PER_MS
    tail = pending = None
    for offset in range(0, size, block):
        audio = torch.from_numpy(cli.samples(pcm, offset, block))[None, :]
        _, banks, _ = frontend.forward_fbank(audio, [audio.size(1)], cache=feature_cache)
        if pending is not None:
            yield pending.tolist()
            pending = None

        # The five-frame window needs two frames on each side. Keep the last
        # four filter banks between blocks, and pad only at file boundaries.
        if banks.numel():
            banks = banks.to("cuda", non_blocking=True)
            if tail is None:
                tail = banks[:, :1].expand(-1, 2, -1)
            banks = torch.cat((tail, banks), dim=1)
        elif tail is not None:
            banks = tail
        else:
            continue
        tail = banks[:, -4:]
        if offset + block >= size:
            banks = torch.cat((banks, banks[:, -1:].expand(-1, 2, -1)), dim=1)
        features = banks.unfold(1, 5, 1).transpose(-1, -2).flatten(2).contiguous()
        features.add_(cmvn[0]).mul_(cmvn[1])
        # Project and normalize all FSMN classes. Only class 0 is read by
        # the endpoint detector. Defer its host transfer until the next block.
        pending = network(features, cache=network_cache)[0, :, 0].contiguous()
    if pending is not None:
        yield pending.tolist()


@torch.inference_mode()
def fast_ranges(pcm, size, vad):
    opts = vad.model.vad_opts
    threshold = vad.kwargs.get("speech_noise_thres", opts.speech_noise_thres)
    return list(segment_scores(score_blocks(pcm, size, vad), opts, threshold))
