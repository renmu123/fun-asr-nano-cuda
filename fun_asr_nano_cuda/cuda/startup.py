"""Import customizations live only in a dedicated, single-request worker."""
import gc
from importlib import machinery, util
import importlib
import pkgutil
import platform
from contextlib import ExitStack
import sys
from unittest.mock import patch

from . import Unsupported

META = frozenset({"torch._meta_registrations"})
OPTIONAL = frozenset(
    "torch." + name
    for name in (
        "nested",
        "profiler",
        "nn.intrinsic",
        "nn.qat",
        "nn.quantizable",
        "nn.quantized",
        "quantization",
        "quasirandom",
        "masked",
        "export",
    )
)


class DeferredModules:
    """Keep the actual module and its loader. Run it if an attribute is needed."""

    def __init__(self, names):
        self.names = names

    def find_spec(self, fullname, path, target=None):
        if fullname not in self.names or target is not None:
            return None
        spec = machinery.PathFinder.find_spec(fullname, path)
        if spec is None or not isinstance(spec.loader, machinery.SourceFileLoader):
            return None
        spec.loader = util.LazyLoader(spec.loader)
        return spec


def win_version(system="", release="", version="", **kwargs):
    # platform._win32_ver normally invokes a command shell when WMI is unavailable.
    # Use precisely the platform_version tuple CPython also uses as its fallback.
    actual = sys.getwindowsversion().platform_version
    return system, release, ".".join(map(str, actual))


def can_defer():
    """Only this optional optimization relies on the torch 2.9 import layout."""
    if (
        sys.implementation.name != "cpython"
        or sys.version_info[:2] != (3, 13)
        or not hasattr(util, "LazyLoader")
    ):
        return False
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("torch").startswith("2.9.")
    except PackageNotFoundError:
        # A source checkout may be importable without distribution metadata.
        return False


def load_torch(lazy):
    with ExitStack() as stack:
        if lazy:
            if (
                sys.platform == "win32"
                and hasattr(platform, "_syscmd_ver")
                and hasattr(sys.getwindowsversion(), "platform_version")
            ):
                stack.enter_context(patch.object(platform, "_syscmd_ver", win_version))
            finder = DeferredModules(META | OPTIONAL)
            sys.meta_path.insert(0, finder)
            stack.callback(sys.meta_path.remove, finder)
        import torch
    if lazy:
        gc.collect(2)
    return torch


def check_device(torch):
    if not torch.version.cuda or not torch.cuda.is_available():
        raise Unsupported("需要可用的 NVIDIA CUDA 设备")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise Unsupported("显卡不支持原生 BF16")
    if not callable(getattr(torch.nn.functional, "scaled_dot_product_attention", None)):
        raise Unsupported("当前 PyTorch 缺少 SDPA")


def _load_registry():
    """Limit eager discovery in this standalone CLI. Restore pkgutil immediately."""
    walk = pkgutil.walk_packages

    def local_walk(path=None, prefix="", onerror=None):
        if prefix == "funasr.":
            return iter(())
        return walk(path, prefix, onerror)

    with patch.object(pkgutil, "walk_packages", local_walk):
        import funasr
    for name in (
        "frontends.wav_frontend",
        "models.fsmn_vad_streaming.encoder",
        "models.fsmn_vad_streaming.model",
        "models.sense_voice.model",
        "models.llm_asr.adaptor",
        "models.fun_asr_nano.model",
        "tokenizer.hf_tokenizer",
        "tokenizer.whisper_tokenizer",
    ):
        importlib.import_module("funasr." + name)
    return funasr


def register_models():
    # Nano supports an optional Transformers dependency. Install only the
    # factories needed for inference and skip optional speaker clustering.
    names = ("transformers", "funasr.models.campplus.cluster_backend")
    if any(k in sys.modules for k in names):
        raise Unsupported("Unexpected preloaded modules")
    for k in names:
        sys.modules[k] = None
    try:
        package = _load_registry()
        # Force lazy resolution while speaker clustering is unavailable.
        if not hasattr(package, "AutoModel"):
            raise Unsupported("AutoModel not found")
    finally:
        for k in names:
            del sys.modules[k]
