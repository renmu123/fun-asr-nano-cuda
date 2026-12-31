"""Local speech-to-subtitles CLI for Fun-ASR-Nano."""
import argparse
import gc
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from . import MAX_BATCH_SIZE
from .subtitles import hide_trailing_punctuation, render, render_json, segment


ASR = "FunAudioLLM/Fun-ASR-Nano-2512"
VAD = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
LANGUAGES = {"auto": None, "zh": "中文", "en": "英文", "ja": "日文", "yue": "粤语"}
BYTES_PER_MS = 32  # 16 kHz mono signed PCM16
VAD_BLOCK_MS = 30000
END_SILENCE_MS = 550
FORMATS = ("srt", "vtt", "json")


def validate_model_dir(name, directory):
    folder = Path(directory).expanduser().absolute()
    if not folder.is_dir():
        raise FileNotFoundError(f"{name} 需要一个已存在的模型目录：{folder}")
    required = ["model.pt", "config.yaml", "configuration.json"]
    if name == ASR:
        required.extend(
            ["multilingual.tiktoken", "Qwen3-0.6B/config.json", "Qwen3-0.6B/tokenizer.json"]
        )
    else:
        required.append("am.mvn")
    missing = [file for file in required if not (folder / file).is_file()]
    if missing:
        raise FileNotFoundError(f"{name} 目录 {folder} 缺少文件：{', '.join(missing)}")
    return folder


def cached_model_dir(name, offline, cache_dir):
    from modelscope import snapshot_download
    from modelscope_hub.errors import CacheNotFound

    root = str(cache_dir.expanduser().absolute()) if cache_dir else None
    try:
        folder = snapshot_download(name, cache_dir=root, local_files_only=True)
        return validate_model_dir(name, folder)
    except (CacheNotFound, FileNotFoundError) as error:
        if offline:
            raise RuntimeError(f"离线模式下无法加载 {name}：{error}") from error
    return validate_model_dir(name, snapshot_download(name, cache_dir=root))


def load_model(name, device, args, **options):
    from funasr import AutoModel

    folder = args.model_dir if name == ASR else args.vad_model_dir
    if folder is None:
        folder = cached_model_dir(name, args.offline, args.cache_dir)
    print(f"{name} 模型目录：{folder}", file=sys.stderr, flush=True)
    return AutoModel(
        model=str(folder),
        device=device,
        disable_update=True,
        disable_pbar=True,
        trust_remote_code=False,
        **options,
    )


def decode(source, pcm):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("找不到 ffmpeg，请安装并加入 PATH。")
    result = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "file,pipe,crypto,data",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-af",
            "aresample=async=1:first_pts=0",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ],
        stdout=pcm,
        stderr=subprocess.PIPE,
    )
    if result.returncode:
        if b"matches no streams" in result.stderr:
            raise RuntimeError("媒体文件没有可读取的音轨。")
        raise RuntimeError("音频解码失败：" + result.stderr.decode("utf-8", "replace").strip())
    size = pcm.seek(0, 2)
    if size < 100 * BYTES_PER_MS:
        raise RuntimeError("音频为空或不足 100 毫秒。")
    return size


def samples(pcm, offset, size):
    import numpy as np

    pcm.seek(offset)
    return np.frombuffer(pcm.read(size), dtype="<i2").astype(np.float32) / 32768


def speech_ranges(pcm, size, vad):
    # Keep the VAD state across blocks, including speech spanning a block boundary.
    block = VAD_BLOCK_MS * BYTES_PER_MS
    cache = {}
    cursor = 0
    for offset in range(0, size, block):
        final = offset + block >= size
        audio = samples(pcm, offset, block)
        result = vad.generate(
            input=audio,
            cache=cache,
            chunk_size=VAD_BLOCK_MS,
            is_streaming_input=False,
            is_final=final,
            max_end_silence_time=END_SILENCE_MS,
        )
        for start, end in result[0]["value"]:
            start = max(cursor, int(start))
            end = min(size // BYTES_PER_MS, int(end))
            if end > start:
                yield start, end
                cursor = end


def batch_size_arg(value):
    if value == "auto":
        return None
    size = int(value)
    if not 1 <= size <= MAX_BATCH_SIZE:
        raise argparse.ArgumentTypeError(f"批大小应为 auto 或 1 到 {MAX_BATCH_SIZE} 之间的整数")
    return size


def auto_batch_size(free_bytes):
    # Free VRAM is measured *after* model loading. Leave room for the desktop,
    # attention workspace, and unusually long generations.
    free_mib = free_bytes // (1024 * 1024)
    return 2 ** sum(free_mib >= limit for limit in (1024, 2048, 3072, 5120))


def load_asr(device, args):
    from transformers.modeling_utils import no_init_weights

    # The full Nano checkpoint replaces the embedded Qwen model's weights.
    with no_init_weights():
        return load_model(ASR, device, args, ignore_init_mismatch=False)


def decoding_options(device, batch_size):
    import torch

    if device != "cuda":
        return "fp32", 1
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if batch_size is None:
        batch_size = auto_batch_size(torch.cuda.mem_get_info()[0]) if native_bf16 else 1
    return ("bf16" if native_bf16 else "fp32"), batch_size


def read_batch(pcm, ranges, indices):
    import torch

    audio = []
    for i in indices:
        start, end = ranges[i]
        data = samples(pcm, start * BYTES_PER_MS, (end - start) * BYTES_PER_MS)
        audio.append(torch.from_numpy(data))
    return audio


def infer_batch(model, pcm, ranges, indices, args, dtype):
    audio = read_batch(pcm, ranges, indices)
    language = LANGUAGES[args.language]
    if len(audio) == 1:
        return model.generate(
            input=audio[0], language=language, hotwords=args.hotword, itn=True, llm_dtype=dtype
        )

    from .batch import generate_batch

    return generate_batch(model, audio, language, args.hotword, dtype)


def recognize(pcm, ranges, device, args):
    """Batch similar durations, retry failed batches, and restore media order."""
    import torch

    model = None
    order = list(range(len(ranges)))
    results = [None] * len(order)
    pos = 0
    while pos < len(order):
        count = 1
        try:
            if model is None:
                model = load_asr(device, args)
                dtype, limit = decoding_options(device, args.batch_size)
                if limit > 1:
                    order.sort(key=lambda i: ranges[i][1] - ranges[i][0])
                print(f"识别设备 {device}，解码精度 {dtype}，批大小上限 {limit}", file=sys.stderr)

            indices = order[pos : pos + limit]
            count = len(indices)
            batch = infer_batch(model, pcm, ranges, indices, args, dtype)
            if len(batch) != count:
                raise RuntimeError("模型返回的结果数与输入片段数不一致")
        except torch.cuda.OutOfMemoryError:
            if device != "cuda":
                raise
            if count > 1:
                limit = count // 2
                print(f"显存不足，批大小降为 {limit}，重试未完成片段。", file=sys.stderr)
            elif args.device == "auto":
                model = None
                device = "cpu"
                print("显存不足，切换到 CPU 继续识别。", file=sys.stderr)
            else:
                raise RuntimeError("单段识别显存不足，请使用 --device cpu。") from None
        except (ImportError, AttributeError, TypeError, RuntimeError) as error:
            if count == 1:
                raise
            limit = 1
            print(f"批量识别不可用，改用 FunASR 逐段重试：{error}", file=sys.stderr)
        else:
            for i, raw in zip(indices, batch):
                results[i] = raw
            pos += count
            print(f"已识别 {pos}/{len(order)} 段", file=sys.stderr, flush=True)
            continue
        # Leave the exception handler first so the traceback no longer owns
        # intermediate CUDA tensors. The cursor only advances on success.
        gc.collect()
        torch.cuda.empty_cache()
    return results


def transcribe(pcm, size, args, *, keep_timestamps=False):
    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 无法使用 CUDA，请检查安装或指定 --device cpu。")
    print(f"正在检测语音，识别设备 {device}", file=sys.stderr, flush=True)
    vad = load_model(VAD, "cpu", args, max_single_segment_time=20000)
    ranges = list(speech_ranges(pcm, size, vad))
    if not ranges:
        raise RuntimeError("未检测到人声，未写入字幕。")
    print(f"正在加载 {ASR}，共 {len(ranges)} 段语音", file=sys.stderr, flush=True)
    results = recognize(pcm, ranges, device, args)
    return assemble(ranges, results, keep_timestamps)


def assemble(ranges, results, keep_timestamps):
    cues = []
    segments = []
    for index, ((start, end), raw) in enumerate(zip(ranges, results, strict=True), 1):
        label = f"第 {index} 段（{start/1000:.2f}–{end/1000:.2f}s）"
        lines, estimated = segment(raw, start, end)
        if keep_timestamps:
            segments.append(
                {
                    "start_ms": start,
                    "end_ms": end,
                    "text": raw["text"],
                    "timestamps": raw.get("timestamps") or [],
                    "ctc_text": raw.get("ctc_text"),
                    "ctc_timestamps": raw.get("ctc_timestamps") or [],
                    "cue_times_estimated": estimated and len(lines) > 1,
                }
            )
            if lines and not raw.get("timestamps"):
                print(f"警告：{label}没有原始词级时间戳。", file=sys.stderr)
        if estimated and len(lines) > 1:
            print(f"警告：{label}缺少可靠的对齐数据，段内时间按字数估算。", file=sys.stderr)
        if not lines:
            print(f"警告：{label}识别为空。", file=sys.stderr)
        cues.extend(lines)
    if not cues:
        raise RuntimeError("没有识别出文字，未写入字幕。")
    return cues, segments


def write_subtitles(target, content, force):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not force:
        with target.open("x", encoding="utf-8", newline="\n") as out:
            out.write(content)
        return
    # Replace an existing file only once the new output is complete.
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        path.write_text(content, encoding="utf-8", newline="\n")
        path.replace(target)
    finally:
        path.unlink(missing_ok=True)


def parse_args(argv=None):
    from .cuda import FEATURES

    parser = argparse.ArgumentParser(prog="fun-asr-nano-cuda", description="使用 Fun-ASR-Nano 为本地音视频生成字幕")
    parser.add_argument("input", type=Path, help="本地音频或视频")
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument(
        "-o",
        "--output",
        type=Path,
        action="append",
        metavar="PATH",
        help="指定输出文件，可重复使用，例如 -o a.srt -o a.json",
    )
    outputs.add_argument(
        "--formats",
        nargs="+",
        choices=FORMATS,
        type=str.lower,
        help="在媒体旁生成同名文件，例如 --formats srt json，默认仅 srt",
    )
    parser.add_argument(
        "--keep-trailing-punctuation", action="store_true", help="保留每行末尾的标点（默认隐藏，不影响 JSON 原始识别数据）"
    )
    parser.add_argument(
        "--engine",
        choices=["auto", "fast", "standard"],
        default="auto",
        help="auto 按能力选择 CUDA 加速，fast 要求加速解码，standard 使用常规识别",
    )
    parser.add_argument(
        "--disable", action="append", choices=FEATURES, default=[], help="单独停用一项可选优化，支持重复指定"
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument(
        "--batch-size",
        type=batch_size_arg,
        metavar=f"auto|1-{MAX_BATCH_SIZE}",
        help="CUDA 每批最多解码的片段数，默认按可用显存选择（最高 16），1 为原版逐段模式",
    )
    parser.add_argument(
        "--encoder-batch-size",
        type=batch_size_arg,
        metavar=f"auto|2-{MAX_BATCH_SIZE}",
        help="CUDA 加速时声学编码的批大小上限，默认跟随解码，可指定更大的值",
    )
    parser.add_argument("--language", choices=LANGUAGES, default="auto")
    parser.add_argument("--hotword", action="append", default=[], help="识别热词，可重复指定")
    parser.add_argument(
        "--model-dir",
        "--asr-model-dir",
        type=Path,
        default=os.getenv("FUNASR_MODEL_DIR") or None,
        help="已有的 Nano 模型目录（FUNASR_MODEL_DIR）",
    )
    parser.add_argument(
        "--vad-model-dir",
        type=Path,
        default=os.getenv("FUNASR_VAD_MODEL_DIR") or None,
        help="已有的 FSMN-VAD 模型目录（FUNASR_VAD_MODEL_DIR）",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=os.getenv("FUNASR_CACHE_DIR") or None,
        help="未指定模型目录时的 ModelScope 缓存和下载根目录（FUNASR_CACHE_DIR）",
    )
    parser.add_argument("--offline", action="store_true", help="仅使用本地模型或缓存，禁止下载")
    parser.add_argument("--force", action="store_true", help="允许替换已有字幕")
    args = parser.parse_args(argv)
    if args.encoder_batch_size is not None:
        if args.engine == "standard" or args.device == "cpu" or args.batch_size == 1:
            parser.error("--encoder-batch-size 仅适用于 CUDA 加速批处理")
        if args.encoder_batch_size < (args.batch_size or 2):
            parser.error("--encoder-batch-size 不能小于解码批大小，且至少为 2")
    # Validate all explicit paths before decoding or downloading either model.
    if args.model_dir is not None:
        args.model_dir = validate_model_dir(ASR, args.model_dir)
    if args.vad_model_dir is not None:
        args.vad_model_dir = validate_model_dir(VAD, args.vad_model_dir)
    source = args.input.expanduser().absolute()
    if not source.is_file():
        parser.error(f"输入文件不存在：{source}")
    targets = args.output or [source.with_suffix("." + fmt) for fmt in args.formats or ["srt"]]
    args.input = source
    args.outputs = {}
    for path in targets:
        target = path.expanduser().absolute()
        fmt = target.suffix.lower().lstrip(".")
        if fmt not in FORMATS:
            parser.error(f"输出文件扩展名必须为 .srt、.vtt 或 .json：{target}")
        if fmt in args.outputs:
            parser.error(f"输出格式重复：{fmt}")
        if target.exists():
            if not target.is_file() or source.samefile(target):
                parser.error(f"输出必须是独立于输入的文件：{target}")
            if not args.force:
                parser.error(f"文件已存在：{target}，请更改输出路径或指定 --force")
        args.outputs[fmt] = target
    for target in args.outputs.values():
        for parent in target.parents:
            if parent in args.outputs.values() or (parent.exists() and not parent.is_dir()):
                parser.error(f"输出目录与文件冲突：{parent}")
            if parent.is_dir():
                break
    return args


def standard(args):
    with tempfile.TemporaryFile() as pcm:
        size = decode(args.input, pcm)
        cues, segments = transcribe(pcm, size, args, keep_timestamps="json" in args.outputs)
    write_results(args, cues, segments)


def write_results(args, cues, segments):
    if not args.keep_trailing_punctuation:
        cues = hide_trailing_punctuation(cues)
        if not cues:
            raise RuntimeError("所有字幕都只有标点，未写入文件。可使用 --keep-trailing-punctuation 保留。")
    for fmt, target in args.outputs.items():
        content = render_json(ASR, cues, segments) if fmt == "json" else render(cues, vtt=fmt == "vtt")
        write_subtitles(target, content, args.force)
        print(f"已生成 {len(cues)} 条字幕：{target}")
