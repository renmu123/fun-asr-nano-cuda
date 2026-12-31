"""Check that GPU context windows span chunk boundaries exactly, without model files."""
import io
import os
from types import SimpleNamespace
import unittest


@unittest.skipUnless(os.environ.get("FUN_ASR_TEST_CUDA") == "1", "requires FUN_ASR_TEST_CUDA=1")
class CudaVadTests(unittest.TestCase):
    def test_splice_and_normalize_with_and_without_a_partial_last_frame(self):
        import torch
        from fun_asr_nano_cuda import transcribe as cli
        from fun_asr_nano_cuda.cuda.vad import score_blocks

        def network(features, cache):
            self.assertTrue(features.is_cuda)
            seen.append(features.cpu())
            return features[:, :, :2]

        def fbank(audio, lengths, cache):
            return None, next(blocks), None

        cmvn = torch.linspace(-1, 1, 800).reshape(2, 400)
        frontend = SimpleNamespace(cmvn=cmvn, init_cache=dict.clear, forward_fbank=fbank)
        model = SimpleNamespace(encoder=SimpleNamespace(network=network))
        vad = SimpleNamespace(model=model, kwargs={"frontend": frontend})
        block = cli.VAD_BLOCK_MS * cli.BYTES_PER_MS
        for last in (0, 1, 6):
            with self.subTest(last=last):
                seen = []
                banks = torch.arange((14 + last) * 80, dtype=torch.float32).reshape(1, 14 + last, 80)
                blocks = iter(banks.split([8, 6, last], dim=1))
                size = 2 * block + 128
                scores = list(score_blocks(io.BytesIO(bytes(size)), size, vad))
                expected = torch.stack(
                    [
                        banks[0, torch.arange(i - 2, i + 3).clamp(0, 13 + last)].reshape(-1)
                        for i in range(14 + last)
                    ]
                )
                expected = (expected + cmvn[0]) * cmvn[1]
                self.assertTrue(torch.equal(torch.cat(seen, dim=1)[0], expected))
                self.assertEqual(sum(scores, []), expected[:, 0].tolist())
