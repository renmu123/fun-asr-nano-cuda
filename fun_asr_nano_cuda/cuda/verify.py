"""Small device-local comparisons before enabling shape-specific CUDA code.

Use a private generator so the checks cannot perturb the audio frontend RNG.
These probes detect implementation mismatches, not equality on all inputs.
"""
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .qwen import apply_rotary_pos_emb


def sample_factory(device):
    generator = torch.Generator(device=device).manual_seed(2512)

    def sample(*shape):
        return torch.randn(*shape, device=device, generator=generator, dtype=torch.bfloat16)

    return sample


def check_equal(name, expected, actual):
    if not torch.equal(expected, actual):
        raise ValueError(f"{name} 与当前 PyTorch 的 BF16 结果不一致")


def check_fused(ops, batch, llm):
    layer = llm.model.layers[0]
    attn = layer.self_attn
    device = attn.q_proj.weight.device
    sample = sample_factory(device)
    x, delta = sample(batch, 1, 1024), sample(batch, 1, 1024)
    residual, hidden = ops.add_norm(x, delta, layer.input_layernorm)
    check_equal("residual", x + delta, residual)
    check_equal("RMSNorm", layer.input_layernorm(x + delta), hidden)

    q, k, v = sample(batch, 1, 2048), sample(batch, 1, 1024), sample(batch, 1, 1024)
    pos = torch.arange(batch, device=device).view(batch, 1) + 17
    cos, sin = llm.model.rotary_emb(x, pos)
    offset = torch.ones(1, dtype=torch.long, device=device)
    slots = SimpleNamespace(keys=sample(batch, 8, 3, 128), values=sample(batch, 8, 3, 128))
    keys, values = slots.keys.clone(), slots.values.clone()
    actual_q = ops.qk_cache(q, k, v, attn, cos, sin, offset, slots)
    q = attn.q_norm(q.view(batch, 1, 16, 128)).transpose(1, 2)
    k = attn.k_norm(k.view(batch, 1, 8, 128)).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    keys.index_copy_(2, offset, k)
    values.index_copy_(2, offset, v.view(batch, 1, 8, 128).transpose(1, 2))
    check_equal("RoPE", q.reshape_as(actual_q), actual_q)
    check_equal("K cache", keys, slots.keys)
    check_equal("V cache", values, slots.values)
    gate, up = sample(batch, 1, 3072), sample(batch, 1, 3072)
    check_equal("SiLU", F.silu(gate) * up, ops.silu_mul(gate, up))


def check_attention(op, device, batch, capacity):
    sample = sample_factory(device)
    q = sample(batch, 8, 2, 128)
    k, v = (sample(batch, 8, capacity, 128) for _ in range(2))
    slots = torch.arange(capacity, device=device)
    rows = torch.arange(batch, device=device)[:, None]
    end = capacity - rows % max(1, capacity // 2)
    valid = (slots >= rows % 3) & (slots < end)
    mask = valid[:, None, None, :]
    with sdpa_kernel(SDPBackend.MATH):
        expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=128**-0.5)
    # The reduction order used by the native GEMMs can change with the
    # batch size. Allow one BF16 rounding step and FP32 noise near zero.
    actual = op.forward(q, k, v, mask)
    if not torch.allclose(expected, actual, rtol=torch.finfo(torch.bfloat16).eps, atol=1e-5):
        raise ValueError("Attention 与 Math SDPA 的差异超出 BF16 容差")
