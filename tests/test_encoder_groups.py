"""Exercise split batches without models or media."""
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock


@unittest.skipUnless(os.environ.get("FUN_ASR_TEST_CUDA") == "1", "requires FUN_ASR_TEST_CUDA=1")
class EncoderGroupTests(unittest.TestCase):
    def test_split_rebuilds_padding_and_preserves_alignment(self):
        import torch
        from fun_asr_nano_cuda.batch import generate_batch

        def row(index, **kwargs):
            return {
                "speech": [torch.full((index, 1), float(index))],
                "source_ids": [torch.zeros(index + 1, dtype=torch.long)],
                "fbank_beg": torch.tensor([1]),
                "fake_token_len": torch.tensor([index]),
            }

        def identity(x, lengths):
            return x, lengths

        before_encode = Mock()

        def encode(x, lengths):
            before_encode.assert_called_once_with([2, 3], 100)
            return x, lengths

        def embedding(tokens):
            return tokens.float().unsqueeze(-1)

        llm = NS(config=NS(pad_token_id=0, eos_token_id=1))
        llm.model = NS(get_input_embeddings=lambda: embedding)
        llm.to = lambda dtype: llm
        model = NS(
            parameters=lambda: iter([torch.empty(1, device="cuda")]),
            get_prompt=Mock(return_value=""),
            generate_chatml=lambda prompt, audio: audio,
            data_template=lambda x: x,
            data_load_speech=row,
            encode=Mock(side_effect=encode),
            audio_adaptor=identity,
            ctc_decoder=Mock(side_effect=identity),
            llm=llm,
        )
        groups = []

        def generate(inputs_embeds, attention_mask, **kwargs):
            self.assertEqual(kwargs["max_new_tokens"], 100)
            groups.append(attention_mask.tolist())
            return inputs_embeds[:, -1, 0].long()

        tokenizer = NS(batch_decode=lambda ids, **kwargs: ids.tolist())
        result = generate_batch(
            NS(model=model, kwargs={"tokenizer": tokenizer, "max_length": 100}),
            [1, 2, 3, 4, 5], "auto", [], "bf16",
            decode_width=2,
            before_encode=before_encode,
            generate=generate,
            align_result=lambda model, frames, text: (frames.shape[1], text),
        )
        model.encode.assert_called_once()
        model.ctc_decoder.assert_called_once()
        self.assertEqual(result, [(i, i) for i in range(1, 6)])
        self.assertEqual(groups, [
            [[0, 1, 1], [1, 1, 1]],
            [[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
            [[1, 1, 1, 1, 1, 1]],
        ])
