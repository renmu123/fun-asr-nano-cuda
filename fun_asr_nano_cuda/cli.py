"""Pick one backend. Keep optional imports outside the ordinary Python process."""
import os
import subprocess
import sys
from unittest.mock import patch

from . import transcribe
from .cuda import UNSUPPORTED


def eligible(args):
    return (
        sys.platform == "win32"
        and args.device != "cpu"
        and (args.batch_size is None or 2 <= args.batch_size <= 16)
    )


def run(argv):
    args = transcribe.parse_args(argv)
    if args.offline:
        with patch.dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"):
            return dispatch(args, argv)
    return dispatch(args, argv)


def dispatch(args, argv):
    if args.engine != "standard" and eligible(args):
        worker = [sys.executable, "-B", "-X", "utf8", "-m", "fun_asr_nano_cuda.cuda.worker"]
        code = subprocess.call([*worker, *argv])
        if code != UNSUPPORTED:
            return code
        if args.engine == "fast":
            return 1
        print("加速路径不适用，重新使用标准路径。", file=sys.stderr)
    elif args.engine == "fast":
        raise ValueError("fast 需要 Windows、CUDA 和 2 到 16 的批大小。")
    transcribe.standard(args)
    return 0


def main(argv=None):
    try:
        return run(sys.argv[1:] if argv is None else list(argv))
    except (OSError, RuntimeError, ImportError, ValueError) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1
