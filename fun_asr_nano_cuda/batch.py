"""CUDA batching with Nano's CTC alignment, for the pinned FunASR 1.4.29."""
import re

import torch
from torch.nn.utils.rnn import pad_sequence
from funasr.models.fun_asr_nano.tools.utils import anchor_punctuation_timestamps, forced_align


def align(model, logits, text):
    tokenizer = model.ctc_tokenizer
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    stamps = forced_align(logits, ids, model.blank_id)
    for stamp in stamps:
        stamp["token"] = tokenizer.decode([stamp["token"]])
        # Nano's 10 ms frontend stride and 6-frame subsampling.
        for field in ("start_time", "end_time"):
            stamp[field] = stamp[field] * 60 / 1000
    return stamps


def aligned_result(model, frames, response):
    # Project one segment at a time so the large vocabulary dimension never
    # scales with batch size. Reuse one host copy for both alignments.
    logits = model.ctc.log_softmax(frames).squeeze(0)
    ids = logits.argmax(-1).unique_consecutive()
    ctc_text = model.ctc_tokenizer.decode(ids[ids != model.blank_id].tolist())
    ctc_text = ctc_text.replace("<|nospeech|>", "")
    text = re.sub(r"\s+", " ", response.replace("/sil", " "))
    logits = logits.cpu()
    stamps = align(model, logits, text)
    anchor_punctuation_timestamps(stamps)
    return {
        "text": text,
        "timestamps": stamps,
        "ctc_text": ctc_text,
        "ctc_timestamps": align(model, logits, ctc_text),
    }


def compact_alignment(model, frames, response):
    """Compute the full softmax and CTC hypothesis before gathering alignment columns."""
    # The CTC projection is local to this segment. Reuse its full-size buffer.
    projection = model.ctc.ctc_lo(frames)
    logp = torch.log_softmax(projection, dim=2, out=projection).squeeze(0)
    blank = model.blank_id
    tokenizer = model.ctc_tokenizer
    ids = logp.argmax(-1).unique_consecutive()
    ctc = tokenizer.decode(ids[ids != blank].tolist()).replace("<|nospeech|>", "")
    text = re.sub(r"\s+", " ", response.replace("/sil", " "))
    main, aux = tokenizer.encode(text), tokenizer.encode(ctc)
    # CTC forced alignment only reads blank and the given target labels.
    # No re-normalization, re-scoring or vocabulary pruning during recognition.
    labels = list(dict.fromkeys([blank, *main, *aux]))
    remap = {v: i for i, v in enumerate(labels)}
    index = torch.tensor(labels, device=logp.device, dtype=torch.long)
    small = logp.index_select(-1, index).cpu()

    def align(target):
        if not target:
            return []
        indexes = torch.tensor([remap[i] for i in target], dtype=torch.long)
        spans = forced_align(small, indexes, 0)
        for item in spans:
            item["token"] = tokenizer.decode([labels[item["token"]]])
            for field in ("start_time", "end_time"):
                item[field] = item[field] * 60 / 1000
        return spans

    stamps = align(main)
    anchor_punctuation_timestamps(stamps)
    return dict(text=text, timestamps=stamps, ctc_text=ctc, ctc_timestamps=align(aux))


@torch.inference_mode()
def generate_batch(
    auto, audio, language, hotwords, dtype, *, align_result=aligned_result, generate=None,
    decode_width=None, before_encode=None,
):
    """Use Nano's own frontend, prompt and alignment with a padded encoder/LLM pass."""
    model = auto.model
    device = next(model.parameters()).device
    prompt = model.get_prompt(hotwords, language, itn=True)
    rows = []
    for waveform in audio:
        contents = model.data_template(model.generate_chatml(prompt, waveform))
        rows.append(model.data_load_speech(contents, meta_data={}, **auto.kwargs))

    width = decode_width or len(rows)
    limit = auto.kwargs.get("max_length", 512)
    if before_encode is not None:
        # Only the first decoder group can reuse the preceding batch's graph.
        # Source lengths already include the placeholders for audio embeddings.
        before_encode([len(row["source_ids"][0]) for row in rows[:width]], limit)

    # Right padding belongs to the acoustic encoder only. Its mask is based
    # on unpadded frame counts, including for the CTC decoder.
    features = [row["speech"][0] for row in rows]
    lengths = torch.tensor([len(x) for x in features], dtype=torch.int32, device=device)
    encoded, lengths = model.encode(pad_sequence(features, batch_first=True).to(device), lengths)
    adapted, _ = model.audio_adaptor(encoded, lengths)
    del features, contents

    # Rebuild prompts per decode group. Slicing a mask padded to the encoder
    # batch would change the decoder layout and waste KV slots on short groups.
    responses = []
    for start in range(0, len(rows), width):
        group = slice(start, start + width)
        responses.extend(_decode_group(auto, rows[group], adapted[group], dtype, generate, limit))
    del adapted, rows
    decoded, _ = model.ctc_decoder(encoded, lengths)
    return [
        align_result(model, decoded[i : i + 1, :n], text)
        for i, (text, n) in enumerate(zip(responses, lengths.tolist(), strict=True))
    ]


def _decode_group(auto, rows, adapted, dtype, generate, limit):
    model = auto.model
    device = adapted.device

    # For decoder-only generation left-pad the source prompts, without the
    # training label suffix. Transformers derives position IDs from this mask.
    sources = [row["source_ids"][0] for row in rows]
    tokens = pad_sequence(sources, batch_first=True, padding_side="left").to(device)
    mask = torch.zeros_like(tokens)
    precision = torch.bfloat16 if dtype == "bf16" else torch.float32
    llm = model.llm.to(precision)
    embeds = llm.model.get_input_embeddings()(tokens)
    for i, row in enumerate(rows):
        pad = tokens.size(1) - len(sources[i])
        start = pad + row["fbank_beg"].item()
        count = row["fake_token_len"].item()
        mask[i, pad:] = 1
        embeds[i, start : start + count] = adapted[i, :count]

    del tokens, sources
    with torch.autocast("cuda", dtype=precision, enabled=dtype == "bf16"):
        generator = llm.generate if generate is None else generate
        generated = generator(
            inputs_embeds=embeds,
            attention_mask=mask,
            pad_token_id=llm.config.pad_token_id or llm.config.eos_token_id,
            max_new_tokens=limit,
        )
    return auto.kwargs["tokenizer"].batch_decode(generated, skip_special_tokens=True)
