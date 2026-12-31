"""Import customizations live only in a dedicated, single-request worker."""
import gc
from importlib import machinery, util
import importlib
import pkgutil
import platform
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


def supported():
    if sys.platform != "win32" or sys.version_info[:3] != (3, 13, 5):
        return False
    from importlib.metadata import version
    from sysconfig import get_platform

    return (
        hasattr(platform, "_syscmd_ver")
        and get_platform() == "win-amd64"
        and version("torch") == "2.9.1+cu128"
        and version("torchaudio") == "2.9.1+cu128"
        and version("funasr") == "1.4.29"
        and version("transformers") == "4.57.6"
    )


def load_torch():
    if "torch" in sys.modules or not supported():
        raise Unsupported("CUDA fast mode requires the tested Windows/Python/PyTorch stack")
    finder = DeferredModules(META | OPTIONAL)
    with patch.object(platform, "_syscmd_ver", win_version):
        sys.meta_path.insert(0, finder)
        try:
            import torch
        finally:
            sys.meta_path.remove(finder)
    # Collect before model construction while the Python object graph is small.
    gc.collect(2)
    if (
        not torch.cuda.is_available()
        or not torch.cuda.is_bf16_supported(including_emulation=False)
        or torch.cuda.get_device_capability() != (12, 0)
        or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5070 Ti"
        or torch.backends.cuda.is_flash_attention_available()
    ):
        raise Unsupported("Unsupported CUDA hardware or attention backend")
    return torch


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
