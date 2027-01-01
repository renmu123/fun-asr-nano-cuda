# fun-asr-nano-cuda

用 [Fun-ASR-Nano-2512](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512) 在本地为音视频生成 **SRT、WebVTT 和带词级时间戳的 JSON**。支持自动语言识别、热词和离线转写。一次运行处理一个文件，写完字幕就退出，无需启动常驻服务。

在 RTX 5070 Ti 上，一段 **2 小时 3 分钟**的直播回放从启动到退出用时 **32.84 秒**。同机、同模型、同为 CUDA Batch 16 的原始批处理基线用时 99.85 秒。两版有少量文字差异。

[快速开始](#快速开始) · [常用命令](#常用命令) · [实测结果](#实测结果) · [调优指南](docs/tuning.md) · [许可与来源](#许可与来源)

## 快速开始

需要 Python 3.11 或以上版本、[FFmpeg](https://ffmpeg.org/download.html) 和 [uv](https://docs.astral.sh/uv/)。把 `ffmpeg` 加入 PATH。加速解码需要支持原生 BF16 的 NVIDIA 显卡、兼容的驱动和 CUDA 版 PyTorch。

以下为在 Windows 11 上使用的 PowerShell 安装方式。其他环境请按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 选择匹配的 torch 和 torchaudio。

```powershell
git clone https://github.com/renmu123/fun-asr-nano-cuda.git
cd fun-asr-nano-cuda
ffmpeg -version
uv venv --python 3.13.5
$python = ".\.venv\Scripts\python.exe"
uv pip install --python $python torch==2.9.1+cu128 torchaudio==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $python . funasr==1.4.29 transformers==4.57.6 tokenizers==0.22.2
& $python -m fun_asr_nano_cuda --help
```

把下面的路径改成自己的音视频文件。默认在同一目录生成 `example.srt`，已有同名文件时停止。`--force` 允许覆盖。

```powershell
$media = ".\example.mp4"
& $python -X utf8 -m fun_asr_nano_cuda $media
```

首次运行从 ModelScope 下载 [Nano](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512) 和 [FSMN-VAD](https://modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch)。程序读取第一条音轨，临时解码为 16 kHz 单声道 PCM，每小时约需 115 MB 临时空间。安装后也可以使用虚拟环境内的 `fun-asr-nano-cuda` 命令。

## 常用命令

```powershell
# 一次转写，同时输出三种格式。使用新文件名可避免与上一步冲突
& $python -m fun_asr_nano_cuda $media -o result.srt -o result.vtt -o result.json

# 强制使用 CUDA 加速解码，每批最多 16 个语音片段
& $python -m fun_asr_nano_cuda $media --engine fast --batch-size 16 -o fast.srt

# 用标准的 Transformers 生成路径对照，保持同样的批大小
& $python -m fun_asr_nano_cuda $media --engine standard --device cuda --batch-size 16 -o standard.srt

# 指定语言、多个热词和字幕末尾标点
& $python -m fun_asr_nano_cuda $media --language zh --hotword "荣耀" --hotword "极客中心" --keep-trailing-punctuation -o review.vtt

# 使用本地模型，分别设置声学编码和 Qwen3 解码的批大小
& $python -m fun_asr_nano_cuda $media --offline --model-dir ".\models\Nano" --vad-model-dir ".\models\VAD" --engine fast --encoder-batch-size 64 --batch-size 16 -o local.srt
```

| 选项 | 用法 |
| --- | --- |
| `--engine auto` | 默认按设备能力选择优化。加速路径不适用时可退回标准路径。 |
| `--engine fast` | 要求 CUDA 加速解码。单项算子可回退至 PyTorch，无法使用加速解码则报错。 |
| `--engine standard` | 使用标准加载与生成。指定 `--batch-size 1` 可逐段调用 FunASR。 |
| `--batch-size` | 同一文件里每批最多处理的语音段数。自动选择时上限为 16，加速解码可手动设置为 2–128。 |
| `--encoder-batch-size` | 默认跟随解码批大小。独立设置时需要加速路径，且不能小于显式指定的解码批大小。显存不足时先调小较大的值。 |
| `--formats srt vtt json` | 在输入旁按原文件名导出，和可重复的 `-o` 二选一。 |
| `--offline` | 仅从本地目录或已有缓存加载。也可设置 `FUNASR_MODEL_DIR`、`FUNASR_VAD_MODEL_DIR`、`FUNASR_CACHE_DIR`，命令行优先。 |

JSON 的 `segments` 保存分段原文和段内时间戳，段内时间以秒计。`words` 和 `cues` 使用相对媒体起点的毫秒数。空文本段和估算时间会在终端提示。

## 实测结果

Windows 11、i5-13600KF、RTX 5070 Ti 16 GiB，均使用相同的本地模型和 Batch 16。每次用新进程，从启动计到退出，各测两轮取平均。首次下载模型的时间未计入。

| 输入 | 时长 | 原始批处理 | CUDA 优化版 | 加速比 | 优化版实时倍速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 直播回放 | 2:03:12 | 99.85 秒 | **32.84 秒** | 3.04× | 225.09× |
| 平板评测 | 7:37 | 25.00 秒 | **7.80 秒** | 3.20× | 58.60× |

平板评测的 SRT 和 JSON 逐字节一致。直播的 1,655 个语音片段中，13 段原文有差异。忽略标点等格式差异后，全文字符差异率为 0.109%。这项对比衡量两版输出的一致性。判断识别准确率仍需要人工校对稿。

- [基准测试与复测方法](docs/benchmarks.md) 包含计时边界、逐轮数据、CPU、内存、显存与缓存。
- [CUDA 调优指南](docs/tuning.md) 说明语音检测、按层加载、CUDA Graph、融合算子、Attention 和各项 `--disable` 开关。
- [优化实验与测试](docs/experiments.md) 记录各阶段对照结果、兼容性限制和测试命令。

## 许可与来源

本项目自有代码采用 [Apache License 2.0](LICENSE)。音频处理、批处理、字幕导出和部分测试沿用作者早期项目 [fun-asr-agent](https://github.com/renmu123/fun-asr-agent/tree/5e26993c25e63a78e589a4790bfcd78f8148e22d) 的代码，并为独立命令行工具做了修改。来源及声明见 [NOTICE](NOTICE)。

| 上游 | 许可与范围 |
| --- | --- |
| [FunASR](https://github.com/modelscope/FunASR/blob/main/LICENSE) | 框架代码采用 MIT，仓库保留[上游声明](LICENSES/FunASR-MIT.txt)。 |
| [Fun-ASR](https://github.com/QwenAudio/Fun-ASR/blob/main/LICENSE) | 上游项目采用 Apache-2.0。[Nano-2512 模型卡](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512)也标注 Apache-2.0。 |
| [FSMN-VAD](https://modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch) | ModelScope 模型卡标注 Apache License 2.0。 |

仓库不分发模型权重、FFmpeg、测试媒体或转写内容。模型和第三方软件分别受其来源所列许可及使用条款约束。
