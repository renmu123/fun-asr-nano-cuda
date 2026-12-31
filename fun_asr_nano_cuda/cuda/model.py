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


@contextmanager
def nano_init(model_classes, *, meta_init):
    """Apply the meta device only to the ASR constructor, never the frontend or loader."""
    if not meta_init or "FunASRNano" not in model_classes:
        yield
        return

    constructor = model_classes["FunASRNano"]

    def build(**kwargs):
        with torch.device("meta"):
            return constructor(**kwargs)

    with patch.dict(model_classes, {"FunASRNano": build}):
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


class _CompactLayer(torch.nn.Module):
    """Keep a single BF16 buffer per encoder layer in the inference worker."""

    def __init__(self, layer, packed_device):
        super().__init__()
        self.layer = layer
        params = dict(layer.named_parameters())
        self.shapes = {name: value.shape for name, value in params.items()}
        self.sizes = [value.numel() for value in params.values()]
        flat = torch.cat([value.detach().view(-1) for value in params.values()])
        # Upload each block before packing the next. The later model.to(device)
        # reuses this buffer instead of retaining all packed blocks on the host.
        self.register_buffer("packed", flat.to(device=packed_device, non_blocking=True))
        # functional_call supplies the parameters only during forward. Keeping
        # their original tensors here would upload a second copy of each block.
        for name in params:
            path, _, attr = name.rpartition(".")
            layer.get_submodule(path).register_parameter(attr, None)

    def forward(self, *args, **kwargs):
        # One cast per block. The views and their FP32 storage die after the call.
        chunks = self.packed.float().split(self.sizes)
        weights = {key: part.view(shape) for (key, shape), part in zip(self.shapes.items(), chunks)}
        return torch.func.functional_call(self.layer, weights, args, kwargs, tie_weights=False)


def _encoder_layers(encoder):
    """Yield individual blocks and output norms, never an entire encoder stack."""
    for name, child in encoder.named_children():
        if isinstance(child, torch.nn.ModuleList):
            for i, layer in enumerate(child):
                yield f"{name}.{i}", layer
        elif isinstance(child, torch.nn.LayerNorm):
            yield name, child


def _prepare_checkpoint(model, sd, compact_encoder):
    """Scope references to the initial weights so they expire before assign=True."""
    dst = model.state_dict()
    if set(sd) != set(dst) or not sd:
        raise ValueError("Unexpected checkpoint keys")
    compact = {}
    keep_bf16 = set()
    if compact_encoder:
        for path, layer in _encoder_layers(model.audio_encoder):
            params = dict(layer.named_parameters(remove_duplicate=False))
            if not params or len(set(params.values())) != len(params):
                continue
            keys = [f"audio_encoder.{path}.{name}" for name in params]
            if all(
                dst[key].dtype == torch.float32
                and sd[key].dtype == torch.bfloat16
                and sd[key].is_contiguous()
                for key in keys
            ):
                compact[path] = layer
                keep_bf16.update(keys)
    for key, weight in sd.items():
        target = dst[key]
        if target.shape != weight.shape:
            raise ValueError(f"Shape mismatch for {key}")
        if target.dtype != weight.dtype and key not in keep_bf16:
            sd[key] = weight.to(dtype=target.dtype)
    return compact, sum(sd[key].nbytes for key in keep_bf16)


def assign_checkpoint(model, sd, *, compact_encoder, packed_device=None):
    """Validate the complete checkpoint before substituting inference-only layers."""
    compact, packed_bytes = _prepare_checkpoint(model, sd, compact_encoder)
    model.load_state_dict(sd, strict=True, assign=True)
    # Strict loading does not check non-persistent buffers. Never run inference
    # with a placeholder or fabricate values for a missing runtime tensor.
    for tensors in (model.named_parameters(), model.named_buffers()):
        for name, tensor in tensors:
            if tensor.is_meta:
                raise NotImplementedError(f"Uninitialized meta tensor: {name}")
    model.on_pretrained_model_loaded(frozenset(sd))
    if compact:
        for path, layer in compact.items():
            model.audio_encoder.set_submodule(path, _CompactLayer(layer, packed_device))
        mib = packed_bytes / 2**20
        print(f"声学编码器 · BF16 存储 {mib:.2f} MiB · 按层转为 FP32 计算", file=sys.stderr)


def load_model(root, start_vad, *, meta_init=True, compact_encoder=True):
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
        assign_checkpoint(model, sd, compact_encoder=compact_encoder, packed_device=device)
        # The model owns the assigned parameters. Drop the extra references so
        # CPU storage can be released as the remaining layers move to CUDA.
        del sd
        start_vad()
        move_for_inference(model, device)
        torch.cuda.synchronize()

    with (
        nano_init(api.tables.model_classes, meta_init=meta_init),
        no_random_init(torch),
        patch.object(nano, "AutoConfig", Settings),
        patch.object(nano, "AutoModelForCausalLM", NanoQwen),
        patch.dict(api.tables.tokenizer_classes, {"HuggingfaceTokenizer": Tokenizer}),
        patch.object(api, "load_pretrained_model", fill),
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
