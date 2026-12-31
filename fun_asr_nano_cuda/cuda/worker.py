"""Disposable worker. Only this process changes PyTorch's import behavior."""
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
import sys
import tempfile
from time import perf_counter

from .. import MAX_BATCH_SIZE, transcribe as cli
from . import Unsupported, UNSUPPORTED, RETRY_IMPORT, RETRY_LOADER
from .runtime import Runtime
from .startup import load_torch, register_models, can_defer, check_device


def batch_plan(ranges, width):
    if not 2 <= width <= MAX_BATCH_SIZE:
        raise Unsupported(f"加速解码需要 2 到 {MAX_BATCH_SIZE} 的批大小上限")
    order = sorted(range(len(ranges)), key=lambda i: ranges[i][1] - ranges[i][0])
    return [order[i : i + width] for i in range(0, len(order), width)]


def graph_retention_plan(batches, width):
    """A graph can only be reused by the immediately following decode group."""
    sizes = [
        min(width, len(ids) - start)
        for ids in batches
        for start in range(0, len(ids), width)
    ]
    # A zero sentinel releases the last graph before CTC, even for a full batch.
    sizes.append(0)
    return [current == following for current, following in pairwise(sizes)]


def recognize(torch, args, pcm, ranges, model):
    from ..batch import generate_batch, compact_alignment
    from .decode import capacity_for, generate

    _, width = cli.decoding_options("cuda", args.batch_size)
    if width < 2:
        raise Unsupported("设备可用显存不足以自动启用 CUDA 批处理")
    encoder_width = args.encoder_batch_size or width
    width = min(width, encoder_width)
    batches = batch_plan(ranges, encoder_width)
    retention = graph_retention_plan(batches, width)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    runtime = Runtime(set(args.disable))
    keep_graph = iter(retention)

    def before_encode(lengths, limit):
        # The decoder left-pads to the longest prompt in this group. Check the
        # exact layout on the host before encoder and adaptor workspaces grow.
        b, length = len(lengths), max(lengths)
        capacity = capacity_for(model.model.llm, b, length, limit)
        runtime.discard_incompatible_graph((b, capacity, min(lengths) != length))

    def generator(**kwargs):
        return generate(model.model.llm, runtime, keep_graph=next(keep_graph), **kwargs)

    print(
        f"CUDA · BF16 · {len(ranges)} 段，声学编码 {len(batches)} 批，上限 {encoder_width}，"
        f"解码 {len(retention)} 批，上限 {width}",
        file=sys.stderr,
    )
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
                generate=generator,
                decode_width=width,
                before_encode=before_encode,
            )
            for i, output in zip(ids, outputs, strict=True):
                results[i] = output
            done += len(ids)
            print(f"已识别 {done}/{len(ranges)} 段", file=sys.stderr, flush=True)
        stream.synchronize()
    print(runtime.summary(), file=sys.stderr)
    return cli.assemble(ranges, results, "json" in args.outputs)


class Retry(Exception):
    def __init__(self, code, reason):
        self.code = code
        super().__init__(str(reason))


def standard_load(args):
    # Keep the optimized decoder even when binding weights through FunASR.
    from .qwen import Settings

    root = args.model_dir or cli.cached_model_dir(cli.ASR, args.offline, args.cache_dir)
    Settings.from_pretrained(root / "Qwen3-0.6B")
    args.model_dir = root
    model = cli.load_asr("cuda", args)
    llm = model.model.llm
    cfg = llm.config
    allowed = {"bos_token_id", "eos_token_id", "_from_model_config", "transformers_version"}
    if (
        cfg.model_type != "qwen3"
        or cfg._attn_implementation != "sdpa"
        or llm.model.has_sliding_layers
        or (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.num_hidden_layers,
            cfg.hidden_size,
        )
        != (16, 8, 128, 28, 1024)
        or llm.generation_config.eos_token_id != cfg.eos_token_id
        or not set(llm.generation_config.to_diff_dict()).issubset(allowed)
    ):
        raise Unsupported("标准加载的 Qwen3 配置与加速解码不兼容")
    return model


def infer(args):
    # The audio worker runs FFmpeg and then VAD, completing before graph capture.
    with tempfile.TemporaryFile() as pcm, ThreadPoolExecutor(max_workers=1) as pool:
        decoded = pool.submit(cli.decode, args.input, pcm)
        fast_load = "fast-load" not in args.disable
        # The general Transformers loader needs PyTorch's registration side effects.
        lazy = fast_load and "lazy-import" not in args.disable and can_defer()
        try:
            torch = load_torch(lazy)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as error:
            if lazy:
                raise Retry(RETRY_IMPORT, error) from error
            raise
        check_device(torch)
        print(
            f"{torch.cuda.get_device_name()} · PyTorch {torch.__version__} · "
            f"{'延迟导入' if lazy else '常规导入'} · {'快速加载' if fast_load else '标准加载'}",
            file=sys.stderr,
        )
        if fast_load:
            try:
                register_models()
            except (
                Unsupported,
                ImportError,
                AttributeError,
                TypeError,
                RuntimeError,
                ValueError,
            ) as error:
                raise Retry(RETRY_LOADER, error) from error
        vad = cli.load_model(cli.VAD, "cpu", args, max_single_segment_time=20000)
        detector = None
        if "cuda-vad" not in args.disable:
            from .vad import can_use_fast_vad, enable_cuda_vad, fast_ranges

            if enable_cuda_vad(vad):
                if "fast-vad" not in args.disable and can_use_fast_vad(vad):
                    detector = fast_ranges
                mode = "CUDA 拼帧与快速分段" if detector else "FunASR 分段"
                print(f"语音检测 · FSMN 编码器使用 CUDA · {mode}", file=sys.stderr)
            else:
                print("当前 VAD 编码器不是 FSMN，保留原有设备。", file=sys.stderr)
        detection = None

        def detect():
            size = decoded.result()
            start = perf_counter()
            ranges = detector(pcm, size, vad) if detector else list(cli.speech_ranges(pcm, size, vad))
            print(f"VAD · {len(ranges)} 段 · {perf_counter() - start:.3f} 秒", file=sys.stderr)
            return ranges

        def start_vad():
            nonlocal detection
            # Queued behind FFmpeg, so model loading can start before decoding finishes.
            detection = pool.submit(detect)

        if fast_load:
            root = args.model_dir or cli.cached_model_dir(cli.ASR, args.offline, args.cache_dir)
            previous = sys.getswitchinterval()
            try:
                from .model import load_model

                sys.setswitchinterval(0.0005)
                model = load_model(
                    root,
                    start_vad,
                    meta_init="meta-init" not in args.disable,
                    compact_encoder="compact-encoder" not in args.disable,
                )
            except (AttributeError, TypeError, ImportError, NotImplementedError) as error:
                raise Retry(RETRY_LOADER, error) from error
            finally:
                sys.setswitchinterval(previous)
        else:
            model = standard_load(args)
            start_vad()
        if detection is None:
            raise Retry(RETRY_LOADER, "模型构建流程与快速加载路径不匹配")
        ranges = detection.result()
        vad = None  # The detection future is finished. Release its network before ASR.
        if not ranges:
            raise RuntimeError("未检测到人声，未写入字幕。")
        return recognize(torch, args, pcm, ranges, model)


def main():
    args = cli.parse_args()
    try:
        cues, segments = infer(args)
    except Retry as exc:
        print(f"初始化需要兼容模式：{exc}", file=sys.stderr)
        return exc.code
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
