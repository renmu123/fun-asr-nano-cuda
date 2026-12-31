"""Inference-only Qwen3 used inside Nano-2512. No general model discovery or training helpers."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

EXPECTED = dict(
    model_type="qwen3",
    hidden_size=1024,
    intermediate_size=3072,
    num_hidden_layers=28,
    num_attention_heads=16,
    num_key_value_heads=8,
    head_dim=128,
    rms_norm_eps=1e-6,
    rope_theta=1000000,
    rope_scaling=None,
    use_sliding_window=False,
    vocab_size=151936,
    hidden_act="silu",
    attention_bias=False,
    attention_dropout=0.0,
    eos_token_id=151645,
    bos_token_id=151643,
    torch_dtype="bfloat16",
)


class Settings:
    @staticmethod
    def from_pretrained(folder):
        values = json.loads((Path(folder) / "config.json").read_text(encoding="utf8"))
        if (
            any(values.get(k) != v for k, v in EXPECTED.items())
            or values.get("pad_token_id") is not None
        ):
            raise ValueError("incompatible Qwen3 configuration")
        return SimpleNamespace(**EXPECTED, pad_token_id=None, _attn_implementation="sdpa")


class RMS(nn.Module):
    variance_epsilon = 1e-6

    def __init__(self, n):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n, dtype=torch.bfloat16))

    def forward(self, x):
        xf = x.float()
        inv = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * (xf * inv).to(x.dtype)


class Rotary(nn.Module):
    def __init__(self):
        super().__init__()
        # Non-persistent RoPE frequencies have no checkpoint entry to assign.
        device = torch.get_default_device()
        steps = torch.arange(0, 128, 2, device="cpu" if device.type == "meta" else device)
        inv = 1.0 / (1000000 ** (steps.float() / 128))
        self.register_buffer("inv_freq", inv.bfloat16(), persistent=False)

    def forward(self, x, pos):
        with torch.autocast("cuda", enabled=False):
            base = self.inv_freq[None, :, None].float().expand(len(pos), -1, 1)
            freq = (base @ pos[:, None, :].float()).transpose(1, 2)
            angles = torch.cat((freq, freq), dim=-1)
            return angles.cos().to(x.dtype), angles.sin().to(x.dtype)


def apply_rotary_pos_emb(q, k, cos, sin):
    def transform(x):
        first, last = x.chunk(2, dim=-1)
        return x * cos[:, None] + torch.cat((-last, first), dim=-1) * sin[:, None]

    return transform(q), transform(k)


def linear(n, m):
    return nn.Linear(n, m, bias=False, dtype=torch.bfloat16)


class Attention(nn.Module):
    scaling = 128**-0.5

    def __init__(self):
        super().__init__()
        self.q_proj = linear(1024, 2048)
        self.k_proj = linear(1024, 1024)
        self.v_proj = linear(1024, 1024)
        self.o_proj = linear(2048, 1024)
        self.q_norm = RMS(128)
        self.k_norm = RMS(128)

    def forward(self, x, cos, sin, mask, slot):
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, 16, 128)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, t, 8, 128)).transpose(1, 2)
        v = self.v_proj(x).view(b, t, 8, 128).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if slot.keys is not None:
            k = torch.cat((slot.keys, k), dim=2)
            v = torch.cat((slot.values, v), dim=2)
        slot.keys, slot.values = k, v
        if mask is not None:
            # Padded prompts use the same expanded KV layout as the pinned SDPA adapter.
            k = k.repeat_interleave(2, dim=1)
            v = v.repeat_interleave(2, dim=1)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=t > 1 and mask is None,
            scale=self.scaling,
            enable_gqa=mask is None,
        )
        return self.o_proj(y.transpose(1, 2).contiguous().view(b, t, 2048))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = linear(1024, 3072)
        self.up_proj = linear(1024, 3072)
        self.down_proj = linear(3072, 1024)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()
        self.mlp = MLP()
        self.input_layernorm = RMS(1024)
        self.post_attention_layernorm = RMS(1024)


class Backbone(nn.Module):
    has_sliding_layers = False

    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(151936, 1024, dtype=torch.bfloat16)
        self.layers = nn.ModuleList(Layer() for _ in range(28))
        self.norm = RMS(1024)
        self.rotary_emb = Rotary()

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(self, x, mask, pos, past):
        cos, sin = self.rotary_emb(x, pos)
        for layer, slot in zip(self.layers, past.layers, strict=True):
            x = x + layer.self_attn(layer.input_layernorm(x), cos, sin, mask, slot)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.norm(x)


class NanoQwen(nn.Module):
    @classmethod
    def from_config(cls, config, **kw):
        if kw:
            raise ValueError("Unexpected model overrides")
        return cls(config)

    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.model = Backbone(cfg)
        # Load both checkpoint entries independently before checking for equality.
        self.lm_head = linear(1024, 151936)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def forward(
        self,
        *,
        attention_mask,
        position_ids,
        input_ids=None,
        inputs_embeds=None,
        past_key_values=None,
        use_cache=True,
        cache_position=None,
        logits_to_keep=1,
        return_dict=True,
    ):
        if not (use_cache and return_dict and logits_to_keep == 1):
            raise ValueError("Expected single-position logits and cache")
        x = inputs_embeds if inputs_embeds is not None else self.model.embed_tokens(input_ids)
        t = x.shape[1]
        if past_key_values is None:
            past_key_values = SimpleNamespace(
                layers=[SimpleNamespace(keys=None, values=None) for _ in self.model.layers]
            )
        elif t != 1:
            raise ValueError("Only single-token append is supported")
        mask = None
        if not bool(attention_mask.all()):
            mask = attention_mask[:, None, None, :].bool()
            if t > 1:
                mask = mask & torch.ones(t, t, device=x.device, dtype=torch.bool).tril()
        y = self.model(x, mask, position_ids, past_key_values)
        return SimpleNamespace(logits=self.lm_head(y[:, -1:]), past_key_values=past_key_values)
