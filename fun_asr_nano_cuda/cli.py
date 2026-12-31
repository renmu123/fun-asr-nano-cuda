"""Pick one backend. Keep optional imports outside the ordinary Python process."""
import os
import subprocess
import sys
from unittest.mock import patch

from . import MAX_BATCH_SIZE, transcribe
from .cuda import RETRY_IMPORT, RETRY_LOADER, UNSUPPORTED


def eligible(args):
    return args.device != "cpu" and (args.batch_size is None or 2 <= args.batch_size <= MAX_BATCH_SIZE)


def run(argv):
    args = transcribe.parse_args(argv)
    if args.offline:
        with patch.dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"):
            return dispatch(args, argv)
    return dispatch(args, argv)


def dispatch(args, argv):
    if args.engine != "standard" and eligible(args):
        worker = [sys.executable, "-B", "-X", "utf8", "-m", "fun_asr_nano_cuda.cuda.worker"]
        # Imports and model registries cannot reliably be reset in the same interpreter.
        # A worker can request each narrower retry only once, before any file is written.
        disabled = set(args.disable)
        # OpenMP can initialize during import. Set the worker's environment before
        # startup and leave the parent (including any standard retry) untouched.
        env = os.environ.copy()
        if "omp-sleep" not in disabled:
            env.setdefault("KMP_BLOCKTIME", "0")
        extra = []
        while True:
            code = subprocess.call([*worker, *extra, *argv], env=env)
            feature = {RETRY_IMPORT: "lazy-import", RETRY_LOADER: "fast-load"}.get(code)
            if feature is None:
                break
            if feature in disabled:
                code = UNSUPPORTED
                break
            disabled.add(feature)
            extra.extend(["--disable", feature])
            print(f"停用 {feature}，保留其余 CUDA 优化并重新初始化。", file=sys.stderr)
        if code != UNSUPPORTED:
            return code
        if args.engine == "fast" or args.encoder_batch_size is not None:
            return 1
        print("加速路径不适用，重新使用标准路径。", file=sys.stderr)
    elif args.engine == "fast":
        raise ValueError(f"fast 需要支持原生 BF16 的 NVIDIA CUDA 环境和 2 到 {MAX_BATCH_SIZE} 的批大小上限。")
    transcribe.standard(args)
    return 0


def main(argv=None):
    try:
        return run(sys.argv[1:] if argv is None else list(argv))
    except (OSError, RuntimeError, ImportError, ValueError) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1
