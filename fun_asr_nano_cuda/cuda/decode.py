"""Greedy Qwen3 decode on a non-default stream with bounded graph storage."""

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import kernels, Unsupported
from .qwen import apply_rotary_pos_emb


def capacity_for(llm, b, length, limit):
    cfg = llm.config
    # Two BF16 states per layer and position. Bound the static part to 300 MiB.
    bytes_per_position = b * cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * cfg.head_dim * 2
    budget = (300 * 2**20) // bytes_per_position
    return min(length + limit - 1, (min(3 * length, budget) // 8) * 8)


def expand_cache(past, capacity):
    def grow(x):
        buf = x.new_zeros((*x.shape[:2], capacity, x.size(-1)))
        buf[:, :, : x.size(2)].copy_(x)
        return buf

    # Release each old allocation after copying that layer, not the entire batch at once.
    for layer in past.layers:
        layer.keys = grow(layer.keys)
        layer.values = grow(layer.values)


def next_token(ops, attention, llm, token, positions, offset, past, mask):
    decoder = llm.model
    b = token.size(0)
    x = decoder.embed_tokens(token)
    cos, sin = decoder.rotary_emb(x, positions)
    h = decoder.layers[0].input_layernorm(x)

    def residual(x, delta, norm):
        if ops is not None:
            return ops.add_norm(x, delta, norm)
        r = x + delta
        return r, norm(r)

    for i, layer in enumerate(decoder.layers):
        attn = layer.self_attn
        slots = past.layers[i]
        q, k, v = attn.q_proj(h), attn.k_proj(h), attn.v_proj(h)
        if ops is not None:
            q = ops.qk_cache(q, k, v, attn, cos, sin, offset, slots)
        else:
            q = attn.q_norm(q.view(b, 1, 16, 128)).transpose(1, 2)
            k = attn.k_norm(k.view(b, 1, 8, 128)).transpose(1, 2)
            v = v.view(b, 1, 8, 128).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            slots.keys.index_copy_(2, offset, k)
            slots.values.index_copy_(2, offset, v)
            q = q.reshape(b, 8, 2, 128)
        if attention is not None:
            out = attention.forward(q, slots.keys, slots.values, mask)
        else:
            out = F.scaled_dot_product_attention(
                q, slots.keys, slots.values, attn_mask=mask, scale=attn.scaling
            )
        x, h = residual(x, attn.o_proj(out.reshape(b, 1, -1)), layer.post_attention_layernorm)
        mlp = layer.mlp
        if ops is not None:
            gate = ops.silu_mul(mlp.gate_proj(h), mlp.up_proj(h))
            delta = mlp.down_proj(gate)
        else:
            delta = mlp(h)
        norm = decoder.layers[i + 1].input_layernorm if i + 1 < len(decoder.layers) else decoder.norm
        x, h = residual(x, delta, norm)
    return llm.lm_head(h)[:, 0].argmax(-1, keepdim=True)


def capture(llm, token, positions, offset, past, valid, padded):
    locations = torch.arange(valid.size(1), device=token.device)

    # Select and compile kernels before capture. Other shapes use PyTorch.
    b, capacity = valid.shape
    ops = kernels.fused() if b in (10, 16) else None
    attention = None
    if (
        not padded
        and b == 10
        and capacity == 192
        and int(offset.item()) == 65
        and not torch.backends.cuda.matmul.allow_tf32
        and not torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()
    ):
        attention = kernels.attention()

    def step():
        mask = (valid & (locations <= offset))[:, None, None, :]
        return next_token(ops, attention, llm, token, positions, offset, past, mask)

    # On this Windows/PyTorch build HF uses efficient SDPA for padded batches,
    # but math SDPA for unpadded GQA. Using one backend for both changes tokens.
    backend = SDPBackend.EFFICIENT_ATTENTION if padded else SDPBackend.MATH
    stream = torch.cuda.current_stream()
    g = torch.cuda.CUDAGraph()
    with sdpa_kernel(backend):
        for _ in range(2):
            step()
        stream.synchronize()
        g.capture_begin()
        try:
            output = step()
        finally:
            g.capture_end()
    # Keep all externally allocated graph input storage alive until the last replay.
    return g, output, locations


def generate(llm, *, inputs_embeds, attention_mask, pad_token_id, max_new_tokens):
    x, mask, limit = inputs_embeds, attention_mask, max_new_tokens
    b, s, _ = x.shape
    if (
        not 1 < b <= 16
        or mask.shape != (b, s)
        or not 1 < limit <= 512
        or pad_token_id != llm.config.eos_token_id
        or not torch.is_inference_mode_enabled()
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or llm.training
        or torch.cuda.current_stream() == torch.cuda.default_stream()
    ):
        raise Unsupported("Unsupported Nano generation parameters")
    capacity = capacity_for(llm, b, s, limit)
    if capacity <= s:
        raise Unsupported("Prompt exceeds the static KV budget")
    eos = llm.config.eos_token_id
    position_ids = mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(mask == 0, 1)
    pre = llm(
        inputs_embeds=x,
        attention_mask=mask,
        position_ids=position_ids,
        use_cache=True,
        logits_to_keep=1,
        return_dict=True,
    )
    token = pre.logits[:, -1].argmax(-1, keepdim=True)
    past = pre.past_key_values
    del pre
    padded = not mask.all().item()
    # Release idle encoder / prefill blocks before allocating the fixed KV buffers.
    torch.cuda.empty_cache()
    expand_cache(past, capacity)
    pos = position_ids[:, -1:].contiguous() + 1
    offset = torch.full((1,), s, dtype=torch.long, device=x.device)
    valid = torch.ones((b, capacity), dtype=torch.bool, device=x.device)
    valid[:, :s].copy_(mask)
    graph, output, locations = capture(llm, token, pos, offset, past, valid, padded)
    done = token.eq(eos)
    result = [token.clone()]
    stopped = False
    for j in range(1, limit):
        if s + j - 1 < capacity:
            graph.replay()
            proposed = output
        else:
            # All static slots now contain real positions. Reuse them as a normal
            # DynamicCache and continue to the original EOS or max_new_tokens.
            if graph is not None:
                graph = None
                del output, locations
                growing = valid.to(mask.dtype)
            growing = F.pad(growing, (0, 1), value=1)
            out = llm(
                input_ids=token,
                attention_mask=growing,
                position_ids=pos,
                cache_position=offset,
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            proposed = out.logits[:, -1].argmax(-1, keepdim=True)
            del out
        token.copy_(torch.where(done, eos, proposed))
        result.append(token.clone())
        done.logical_or_(token.eq(eos))
        offset.add_(1)
        pos.add_(1)
        if (j % 4 == 0 or s + j == capacity or j == limit - 1) and done.all().item():
            stopped = True
            break
    ids = torch.cat(result, dim=1)
    if stopped:
        last = int(ids.eq(eos).int().argmax(1).max().item())
        ids = ids[:, : last + 1].contiguous()
    return ids
