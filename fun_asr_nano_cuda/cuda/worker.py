"""Disposable worker. Only this process changes PyTorch's import behavior."""
from concurrent.futures import ThreadPoolExecutor
import sys
import tempfile

from .. import transcribe as cli
from . import Unsupported, UNSUPPORTED
from .startup import load_torch, register_models


def batch_plan(ranges, width):
    if not 2 <= width <= 16 or len(ranges) % width == 1:
        raise Unsupported("单段或末批只有一段，需要标准生成路径")
    order = sorted(range(len(ranges)), key=lambda i: ranges[i][1] - ranges[i][0])
    return [order[i : i + width] for i in range(0, len(order), width)]


def recognize(torch, args, pcm, ranges, model):
    from ..batch import generate_batch, compact_alignment

    _, width = cli.decoding_options("cuda", args.batch_size)
    batches = batch_plan(ranges, width)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    print(f"CUDA Graph · BF16 · {len(ranges)} 段，{len(batches)} 批，上限 {width}", file=sys.stderr)
    results = [None] * len(ranges)
    done = 0
    with torch.cuda.stream(stream):
        for ids in batches:
            audio = cli.read_batch(pcm, ranges, ids)
            outputs = generate_batch(
                model,
                audio,
                cli.LANGUAGES[args.language],
                args.hotword,
                "bf16",
                align_result=compact_alignment,
            )
            for i, output in zip(ids, outputs, strict=True):
                results[i] = output
            done += len(ids)
            print(f"已识别 {done}/{len(ranges)} 段", file=sys.stderr, flush=True)
        stream.synchronize()
    return cli.assemble(ranges, results, "json" in args.outputs)


def infer(args):
    # The audio worker runs FFmpeg and then VAD. CUDA stays on the main thread.
    with tempfile.TemporaryFile() as pcm, ThreadPoolExecutor(max_workers=1) as pool:
        decoded = pool.submit(cli.decode, args.input, pcm)
        torch = load_torch()
        register_models()
        from .model import load_model

        size = decoded.result()
        vad = cli.load_model(cli.VAD, "cpu", args, max_single_segment_time=20000)
        root = args.model_dir or cli.cached_model_dir(cli.ASR, args.offline, args.cache_dir)
        detection = None

        def start_vad():
            nonlocal detection
            detection = pool.submit(list, cli.speech_ranges(pcm, size, vad))

        previous = sys.getswitchinterval()
        try:
            sys.setswitchinterval(0.0005)
            model = load_model(root, start_vad)
        finally:
            sys.setswitchinterval(previous)
        if detection is None:
            raise Unsupported("模型构建流程与已验证版本不匹配")
        ranges = detection.result()
        if not ranges:
            raise RuntimeError("未检测到人声，未写入字幕。")
        return recognize(torch, args, pcm, ranges, model)


def main():
    args = cli.parse_args()
    try:
        cues, segments = infer(args)
    except (
        Unsupported,
        ImportError,
        AttributeError,
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
    ) as exc:
        print(f"CUDA 加速未完成：{exc}", file=sys.stderr)
        return UNSUPPORTED
    # Never signal a retry after starting to write output.
    cli.write_results(args, cues, segments)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
