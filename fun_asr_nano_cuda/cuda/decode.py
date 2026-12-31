"""Greedy Qwen3 decode on a non-default stream with bounded graph storage."""

from contextlib import nullcontext
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .. import MAX_BATCH_SIZE
from . import kernels, Unsupported
from .qwen import apply_rotary_pos_emb
from .runtime import attention_allowed
from .verify import check_fused, check_attention


def capacity_for(llm, b, length, limit):
    cfg = llm.config
    # Two BF16 states per layer and position. Grow the budget for wide batches
    # so increasing parallelism cannot shrink the cache below the prompt.
    bytes_per_position = b * cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * cfg.head_dim * 2
    budget = max(300 * 2**20, b * 20 * 2**20) // bytes_per_position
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


def backend_context(efficient):
    cuda = torch.backends.cuda
    math_enabled = getattr(cuda, "math_sdp_enabled", None)
    if not callable(math_enabled) or not math_enabled():
        return nullcontext()
    # Keep math available when the efficient backend cannot handle the layout.
    allowed = [SDPBackend.MATH]
    if efficient:
        allowed.insert(0, SDPBackend.EFFICIENT_ATTENTION)
    return sdpa_kernel(allowed)


def execution_step(runtime, llm, token, positions, offset, past, valid, padded, layout):
    locations = torch.arange(valid.size(1), device=token.device)
    b, capacity = valid.shape
    ops = runtime.optional("fused", kernels.fused, b, lambda mod: check_fused(mod, b, llm))
    # Replace Math SDPA only. Preserve the native efficient path for padded
    # prompts when enabled. Our kernel also accepts left padding in math mode.
    enabled = getattr(torch.backends.cuda, "mem_efficient_sdp_enabled", None)
    efficient = padded and callable(enabled) and enabled()
    attention = None
    if not efficient and attention_allowed(torch.backends.cuda, b, capacity):
        attention = runtime.optional(
            "attention", kernels.attention, (b, capacity),
            lambda mod: check_attention(mod, token.device, b, capacity),
        )

    def step():
        mask = (valid & (locations <= offset))[:, None, None, :]
        return next_token(ops, attention, llm, token, positions, offset, past, mask)

    def eager():
        with backend_context(efficient):
            return step()

    if "graph" in runtime.disabled:
        return eager
    if not callable(getattr(torch.cuda, "CUDAGraph", None)):
        runtime.skip("graph", "当前 PyTorch 没有 CUDA Graph 接口")
        return eager

    with backend_context(efficient):
        # Warm-up only touches the current position, so replay and eager decode
        # can start at the same offset after a failed capture.
        for _ in range(2):
            step()
        torch.cuda.current_stream().synchronize()
        try:
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            try:
                output = step()
            finally:
                graph.capture_end()
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, NotImplementedError, AttributeError) as exc:
            if torch.cuda.is_current_stream_capturing():
                raise
            runtime.skip("graph", exc)
            return eager

    # Hold all graph inputs (including locations) until the last replay.
    def replay(keep_alive=step):
        graph.replay()
        return output

    runtime.used["graph"] += 1
    runtime.remember_graph(
        layout,
        (replay, token, positions, offset, past, valid),
        fused=ops is not None,
        attention=attention is not None,
    )
    return replay


def prepare_step(runtime, llm, token, position_ids, past, mask, capacity, padded):
    b, s = mask.shape
    # Both attention paths read a device-side offset and a fixed-size KV mask.
    layout = (b, capacity, padded)
    previous = runtime.lookup_graph(layout)
    if previous is None:
        expand_cache(past, capacity)
        pos = position_ids[:, -1:].contiguous() + 1
        offset = torch.full((1,), s, dtype=torch.long, device=token.device)
        valid = torch.ones((b, capacity), dtype=torch.bool, device=token.device)
        valid[:, :s].copy_(mask)
        step = execution_step(runtime, llm, token, pos, offset, past, valid, padded, layout)
        return step, token, pos, offset, past, valid

    # A captured graph reads the original addresses. Restore the same values as
    # a fresh capture, including zeroed KV tails and the complete padding mask.
    step, old_token, pos, offset, slots, valid = previous
    old_token.copy_(token)
    pos.copy_(position_ids[:, -1:] + 1)
    offset.fill_(s)
    valid.fill_(True)
    valid[:, :s].copy_(mask)
    for dest, src in zip(slots.layers, past.layers, strict=True):
        dest.keys.zero_()
        dest.values.zero_()
        dest.keys[:, :, :s].copy_(src.keys)
        dest.values[:, :, :s].copy_(src.values)
    return previous


def generate(llm, runtime, *, keep_graph=True, **kwargs):
    ids = _decode(llm, runtime, **kwargs)
    # _decode has returned, so the graph is the last owner of its static KV.
    # Drop it before the existing allocator flush, without another CUDA sync.
    if not keep_graph:
        runtime.drop_graph()
    torch.cuda.empty_cache()
    return ids


def _decode(llm, runtime, *, inputs_embeds, attention_mask, pad_token_id, max_new_tokens):
    x, mask, limit = inputs_embeds, attention_mask, max_new_tokens
    b, s, _ = x.shape
    if (
        not 1 <= b <= MAX_BATCH_SIZE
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
    padded = not mask.all().item()
    # Width alone was known at the previous step. Now the complete layout is
    # available, so an obsolete cache need not overlap the new prefill.
    runtime.discard_incompatible_graph((b, capacity, padded))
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
    # Release idle encoder / prefill blocks before allocating the fixed KV buffers.
    torch.cuda.empty_cache()
    step, token, pos, offset, past, valid = prepare_step(
        runtime, llm, token, position_ids, past, mask, capacity, padded
    )
    done = token.eq(eos)
    result = [token.clone()]
    stopped = False
    for j in range(1, limit):
        if s + j - 1 < capacity:
            proposed = step()
        else:
            # All static slots now contain real positions. Reuse them as a normal
            # DynamicCache and continue to the original EOS or max_new_tokens.
            if step is not None:
                runtime.drop_graph()
                step = None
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
