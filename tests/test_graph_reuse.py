"""Optional CUDA smoke test. Does not require model files or media."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("FUN_ASR_TEST_CUDA") == "1", "requires FUN_ASR_TEST_CUDA=1")
class GraphReuseTests(unittest.TestCase):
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
