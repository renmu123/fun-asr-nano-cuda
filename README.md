# fun-asr-nano-cuda

用 Fun-ASR-Nano-2512 把本地音视频转成 SRT、WebVTT 或带词级时间戳的 JSON。支持自动语言识别、热词、按语音时长组批和离线模型。一条命令处理一个文件，转写完成后退出，不保留模型进程。

项目包含标准 FunASR 路径和一个实验性的 CUDA Graph 解码器。加速路径针对 **Windows 11、RTX 5070 Ti 和指定版本的 PyTorch** 验证。两条路径的文字和时间戳可能有差异，重要字幕请人工核对。

## 安装

准备能从命令行运行的 FFmpeg 和 uv。在项目根目录打开 PowerShell，使用以下命令复现已验证环境。

```powershell
ffmpeg -version
uv venv --python 3.13.5
$python = ".\.venv\Scripts\python.exe"
uv pip install --python $python torch==2.9.1+cu128 torchaudio==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $python .
& $python -m fun_asr_nano_cuda --help
```

只用标准 CPU 识别时可跳过 CUDA 版 PyTorch 安装。依赖版本见 [requirements.txt](requirements.txt)。使用其他系统、显卡或软件版本时，优先选择 `--engine standard`。安装包提供同名的 `fun-asr-nano-cuda` 命令，也可在源码目录直接用 `python -m fun_asr_nano_cuda`。

## 转写

```powershell
$media = ".\example.mp4"
& $python -X utf8 -m fun_asr_nano_cuda $media --formats srt vtt json
```

首次使用需要通过 ModelScope 获取 [Fun-ASR-Nano-2512](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512) 和 [FSMN-VAD](https://modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch)。已有缓存时可以加 `--offline`。仅处理第一条音轨，音频临时解码为 16 kHz 单声道 PCM，每小时约需 115 MB 临时空间。

```powershell
# 已有本地权重时，明确要求使用加速路径
& $python -m fun_asr_nano_cuda $media --offline --engine fast --batch-size 16 --model-dir ".\models\Nano" --vad-model-dir ".\models\VAD" -o ".\outputs\fast.srt" -o ".\outputs\fast.json"

# 使用标准批处理，对照同一输入
& $python -m fun_asr_nano_cuda $media --offline --engine standard --device cuda --batch-size 16 -o ".\outputs\standard.srt"

# 逐段识别，可指定语言并重复传入热词
& $python -m fun_asr_nano_cuda $media --engine standard --batch-size 1 --language zh --hotword "语音识别" -o ".\outputs\single.vtt"
```

- 默认在输入旁生成同名 SRT。`--formats` 和 `-o` 二选一。若目标已存在，默认停止，`--force` 允许覆盖。`--keep-trailing-punctuation` 保留字幕末尾标点。
- 可以分别设置 `FUNASR_MODEL_DIR`、`FUNASR_VAD_MODEL_DIR` 和 `FUNASR_CACHE_DIR`。对应命令行参数优先。Nano 目录需要完整的 Qwen3 配置与 tokenizer 文件。
- `segments` 保存各语音段原文与原始时间戳，段内时间戳以秒计。`words` 和 `cues` 使用相对媒体起点的毫秒数。空文本段与估算时间会在终端提示。
- 一次推理可输出多种格式。`--batch-size` 控制同一文件内的语音段数。标准路径可在显存不足时减小批次。

## 选择推理路径

| 参数 | 行为 |
| --- | --- |
| `--engine auto` | 默认。在候选环境中启动独立加速进程。加速路径报告不适用时，使用标准路径重新处理输入。 |
| `--engine fast` | 强制加速。环境、输入或模型不满足条件时返回非零状态。适合核对加速是否实际生效。 |
| `--engine standard` | 走标准加载和 Transformers 生成。批大小为 1 时直接调用 FunASR 的 `AutoModel.generate`。 |

快速路径要求 Windows AMD64、Python 3.13.5、PyTorch 和 torchaudio 2.9.1+cu128、FunASR 1.4.29、Transformers 4.57.6、RTX 5070 Ti、原生 BF16 及匹配的注意力后端。批大小为 2 到 16，自动模式按可用显存选择。仅一段或最后一批只有一段时需要标准路径，自动回退会增加启动成本。

加速进程将音频提取与框架导入并行，延迟部分 PyTorch 模块注册，再将 VAD 与权重传输并行。模型结构与权重形状校验通过后，解码使用 CUDA Graph 和有界 KV 缓存。匹配的张量形状使用自定义 CUDA 核函数，由 PyTorch 附带的 NVRTC 在进程内编译。普通转写无需预编译二进制文件。快速导入会推迟部分模块的注册副作用，只用于单请求推理进程。

## 验证与限制

整理前的两组同批对照均以 16 段为上限。短视频 26 段的 SRT 和完整 JSON 逐字节一致。长视频 1,655 段中有 13 段原文不同，其中 11 段在忽略标点、大小写和空格等差异后仍有变化。没有人工校正稿，这些差异不能用于判定哪版更准确。当前结果也不能推广到其他硬件和输入。

```powershell
& $python -m unittest discover -s tests -v
```

单元测试无需下载模型或使用 GPU。要验证真实 CUDA 环境，请使用 `--engine fast` 运行代表性的短片和长片，检查输出、时间轴和终端中的批次数。建议使用新进程分别测量各路径，包含启动与退出时间。

音频处理、标准批处理、字幕输出和部分测试基于 [fun-asr-agent 的对应版本](https://github.com/renmu123/fun-asr-agent/tree/5e26993c25e63a78e589a4790bfcd78f8148e22d)。本仓库可以独立安装，不包含模型权重、测试媒体或识别结果。
