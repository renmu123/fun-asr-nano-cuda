"""Run the FSMN network on CUDA, keeping the streaming detector's state on the host."""

import torch
from funasr.models.fsmn_vad_streaming import encoder as vad_encoder


class CudaEncoder(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.network = encoder.to("cuda")

    def forward(self, feats, *args, **kwargs):
        # Keep the FSMN cache on device. Transfer the scores once per audio block
        # so the frame loop never synchronizes the GPU for individual scores.
        return self.network(feats.to("cuda"), *args, **kwargs).cpu()


def enable_cuda_vad(vad):
    encoder = getattr(vad.model, "encoder", None)
    if not isinstance(encoder, getattr(vad_encoder, "FSMN", ())):
        return False
    vad.model.encoder = CudaEncoder(encoder)
    return True
