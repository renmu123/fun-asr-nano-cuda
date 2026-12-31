"""Construct a fixed Nano model in a dedicated inference worker."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import torch
from .qwen import NanoQwen, Settings


class Tokenizer:
    """Use the existing local Qwen tokenizer model via its native tokenizers API."""

    def __init__(self, init_param_path, **kw):
        from tokenizers import Tokenizer as BPE

        self.base = BPE.from_file(str(Path(init_param_path) / "tokenizer.json"))

    def encode(self, text):
        return self.base.encode(text, add_special_tokens=False).ids

    def batch_decode(self, ids, skip_special_tokens):
        return self.base.decode_batch(ids.tolist(), skip_special_tokens=skip_special_tokens)

    def get_vocab_size(self):
        return self.base.get_vocab_size()


@contextmanager
def no_random_init(torch):
    # Same initialization exclusions as the reference no_init_weights() context.
    def noop(*a, **kw):
        pass

    with ExitStack() as stack:
        for fn in (
            "normal",
            "uniform",
            "xavier_uniform",
            "xavier_normal",
            "kaiming_uniform",
            "kaiming_normal",
            "normal_",
            "uniform_",
            "xavier_uniform_",
            "xavier_normal_",
            "kaiming_uniform_",
            "kaiming_normal_",
            "trunc_normal_",
            "constant_",
        ):
            stack.enter_context(patch.object(torch.nn.init, fn, noop))
        yield


def identical_token_weights(embedding, projection):
    """Only share bit-identical dense BF16 tables in the inference worker."""
    return (
        embedding.shape == projection.shape
        and embedding.dtype == projection.dtype == torch.bfloat16
        and embedding.device == projection.device
        and embedding.is_contiguous()
        and projection.is_contiguous()
        # Compare bits, including the sign of zeros, without converting to FP32.
        and torch.equal(embedding.view(torch.int16), projection.view(torch.int16))
    )


def move_for_inference(model, device):
    embedding = model.llm.get_input_embeddings()
    head = model.llm.lm_head
    share = identical_token_weights(embedding.weight, head.weight)
    if share:
        # Module.to can replace Parameter objects on a device change. Omit the
        # duplicate during transfer, then bind the actual destination parameter.
        head.weight = None
    try:
        model.to(device, non_blocking=True)
    finally:
        if share:
            head.weight = embedding.weight
    if share:
        print("Qwen3 输入嵌入和输出投影权重逐位相同，已共享显存。", file=sys.stderr)


def load_model(root, start_vad):
    from funasr import AutoModel
    from funasr.models.fun_asr_nano import model as nano

    api = sys.modules[AutoModel.__module__]
    device = "cuda"

    def fill(*, model, path, **kw):
        if (
            Path(path).resolve() != (root / "model.pt").resolve()
            or kw.get("scope_map")
            or kw.get("excludes")
        ):
            raise RuntimeError("Unsupported Nano checkpoint override")
        try:
            sd = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        except RuntimeError as exc:
            if "mmap" not in str(exc).lower():
                raise
            print("权重无法映射，使用内存加载。", file=sys.stderr)
            sd = torch.load(path, map_location="cpu", weights_only=True)
        dst = model.state_dict()
        if set(sd) != set(dst) or not sd:
            raise ValueError("Unexpected checkpoint keys")
        for key, weight in sd.items():
            target = dst[key]
            if target.shape != weight.shape:
                raise ValueError(f"Shape mismatch for {key}")
            if target.dtype != weight.dtype:
                sd[key] = weight.to(dtype=target.dtype)
        model.load_state_dict(sd, strict=True, assign=True)
        model.on_pretrained_model_loaded(frozenset(sd))
        start_vad()
        move_for_inference(model, device)
        torch.cuda.synchronize()

    with no_random_init(torch), patch.object(nano, "AutoConfig", Settings), patch.object(
        nano, "AutoModelForCausalLM", NanoQwen
    ), patch.dict(api.tables.tokenizer_classes, {"HuggingfaceTokenizer": Tokenizer}), patch.object(
        api, "load_pretrained_model", fill
    ):
        obj, settings = AutoModel.build_model(
            model=str(root),
            device=device,
            disable_update=True,
            disable_pbar=True,
            trust_remote_code=False,
            disable_log=True,
            ignore_init_mismatch=False,
        )
    if obj.ctc is None or obj.ctc_tokenizer is None:
        raise ValueError("CTC modules missing")

    return SimpleNamespace(model=obj, kwargs=settings)
