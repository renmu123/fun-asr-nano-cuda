"""Optional CUDA smoke test. Does not require model files or media."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref


@unittest.skipUnless(os.environ.get("FUN_ASR_TEST_CUDA") == "1", "requires FUN_ASR_TEST_CUDA=1")
class GraphReuseTests(unittest.TestCase):
    def test_last_decode_releases_live_graph_inputs_before_allocator_flush(self):
        import torch

        from fun_asr_nano_cuda.cuda import decode
        from fun_asr_nano_cuda.cuda.runtime import Runtime

        runtime = Runtime({"fused", "attention"})
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        cache_refs = []
        live_at_flush = []

        def prefill(**kwargs):
            kv = torch.ones((2, 1, 8, 2), device="cuda")
            layer = SimpleNamespace(keys=kv, values=kv.clone())
            return SimpleNamespace(
                logits=torch.zeros((2, 1, 2), device="cuda"),
                past_key_values=SimpleNamespace(layers=[layer]),
            )

        prefill.config = SimpleNamespace(
            eos_token_id=1, num_hidden_layers=1, num_key_value_heads=1, head_dim=2
        )
        prefill.training = False

        def step(ops, attention, llm, token, pos, offset, past, mask):
            keys = past.layers[0].keys
            cache_refs.append(weakref.ref(keys))
            return keys[:, 0, 0, :1].long()

        def flush():
            live_at_flush.append(any(ref() is not None for ref in cache_refs))

        with (
            torch.inference_mode(),
            torch.cuda.stream(stream),
            patch.object(decode, "next_token", step),
            patch.object(torch.cuda, "empty_cache", flush),
        ):
            for keep in (True, False):
                ids = decode.generate(
                    prefill, runtime, keep_graph=keep,
                    inputs_embeds=torch.zeros((2, 8, 2), device="cuda", dtype=torch.bfloat16),
                    attention_mask=torch.ones((2, 8), device="cuda", dtype=torch.long),
                    pad_token_id=1, max_new_tokens=8,
                )
                self.assertEqual(ids.tolist(), [[0, 1], [0, 1]])
                self.assertEqual(live_at_flush[-1], keep)
        self.assertEqual(runtime.used["graph-reuse"], 1)

    def test_custom_attention_replays_changed_prompt_and_padding(self):
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from torch.nn.functional import scaled_dot_product_attention
        from fun_asr_nano_cuda.cuda import decode, verify
        from fun_asr_nano_cuda.cuda.runtime import Runtime

        sample = verify.sample_factory("cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        def probe(ops, attention, llm, token, pos, offset, past, mask):
            layer = past.layers[0]
            # A decode step appends one token before reading the inclusive mask.
            layer.keys.index_copy_(2, offset, next_key)
            layer.values.index_copy_(2, offset, next_value)
            return attention.forward(query, layer.keys, layer.values, mask)

        with (
            torch.inference_mode(),
            torch.cuda.stream(stream),
            sdpa_kernel(SDPBackend.MATH),
            patch.object(decode, "next_token", probe),
        ):
            for batch in (3, 10, 37):
                runtime = Runtime({"fused"})
                query = sample(batch, 8, 2, 128)
                next_key, next_value = (sample(batch, 8, 1, 128) for _ in range(2))
                for length in (24, 23):
                    keys, values = (sample(batch, 8, length, 128) for _ in range(2))
                    mask = torch.ones(batch, length, device="cuda", dtype=torch.long)
                    mask[::2, :length % 5 + 1] = 0
                    expected = scaled_dot_product_attention(
                        query,
                        torch.cat([keys, next_key], dim=2),
                        torch.cat([values, next_value], dim=2),
                        attn_mask=torch.nn.functional.pad(mask, (0, 1), value=1)[:, None, None, :].bool(),
                    )
                    past = SimpleNamespace(layers=[SimpleNamespace(keys=keys, values=values)])
                    step = decode.prepare_step(
                        runtime, None, mask[:, -1:].clone(), mask.cumsum(1) - 1, past, mask, 68, True
                    )[0]
                    torch.testing.assert_close(
                        step(), expected, rtol=torch.finfo(torch.bfloat16).eps, atol=1e-5
                    )
                self.assertEqual(runtime.used["attention"], 2)
                self.assertEqual(runtime.used["graph-reuse"], 1)

    def test_replay_replaces_prompt_and_clears_every_unused_slot(self):
        import torch

        from fun_asr_nano_cuda.cuda import decode
        from fun_asr_nano_cuda.cuda.runtime import Runtime

        runtime = Runtime({"fused", "attention"})
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        def probe(ops, attention, llm, token, pos, offset, past, mask):
            layer = past.layers[0]
            summary = layer.keys.sum((1, 2, 3)) + layer.values.sum((1, 2, 3))
            return torch.cat(
                (token, pos, offset.expand_as(pos), summary[:, None], mask[:, 0, 0].long()), dim=1
            )

        def prepare(length, value):
            token = torch.full((2, 1), value, device="cuda")
            mask = torch.ones((2, length), dtype=torch.long, device="cuda")
            mask[value % 2, 0] = 0
            pos = mask.cumsum(-1) - 1
            x = torch.full((2, 1, length, 2), value, device="cuda")
            past = SimpleNamespace(layers=[SimpleNamespace(keys=x, values=x + 1)])
            return decode.prepare_step(runtime, None, token, pos, past, mask, 8, True)

        with torch.inference_mode(), torch.cuda.stream(stream), patch.object(
            decode, "next_token", probe
        ):
            replay, token, pos, offset, past, valid = prepare(6, 1)
            replay()
            past.layers[0].keys.fill_(101)
            past.layers[0].values.fill_(102)
            token.fill_(103)
            pos.fill_(104)
            offset.fill_(105)
            valid.zero_()
            step = prepare(4, 2)[0]
            self.assertIs(step, replay)
            values = step().tolist()
            self.assertEqual(values[0], [2, 3, 4, 40, 0, 1, 1, 1, 1, 0, 0, 0])
            self.assertEqual(values[1], [2, 4, 4, 40, 1, 1, 1, 1, 1, 0, 0, 0])
        self.assertEqual(runtime.used["graph-reuse"], 1)
