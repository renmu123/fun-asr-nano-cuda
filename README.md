# fun-asr-nano-cuda

用 Fun-ASR-Nano-2512 把本地音视频转成 SRT、WebVTT 或带词级时间戳的 JSON。支持自动语言识别、热词、按语音时长组批和离线模型。一条命令处理一个文件，转写完成后退出，不保留模型进程。

项目包含标准 FunASR 路径和一个实验性的 CUDA 解码器。默认按设备能力和可用接口选择优化。加速解码需要 NVIDIA CUDA、原生 BF16、PyTorch SDPA 和兼容的 Nano 模型。显卡名称、Python 补丁版本和 Flash Attention 的可用性都不会单独阻止加速。两条路径的文字和时间戳可能有差异，重要字幕请人工核对。

## 安装

准备能从命令行运行的 FFmpeg 和 uv。项目使用 Python 3.11 或以上版本。下面的 PowerShell 示例使用本机验证过的版本组合，其他环境请先安装与驱动匹配的 PyTorch 和同版本的 torchaudio。

```powershell
ffmpeg -version
uv venv --python 3.13.5
$python = ".\.venv\Scripts\python.exe"
uv pip install --python $python torch==2.9.1+cu128 torchaudio==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $python . funasr==1.4.29 transformers==4.57.6 tokenizers==0.22.2
& $python -m fun_asr_nano_cuda --help
```

只用标准 CPU 识别时可跳过 CUDA 版 PyTorch 安装。若希望使用兼容范围内的其他版本，最后的安装命令可以简化为 `uv pip install --python $python .`。依赖范围见 [requirements.txt](requirements.txt)。这些范围用于安装，实际能力由推理时检查。安装包提供 `fun-asr-nano-cuda` 命令，也可在源码目录直接用 `python -m fun_asr_nano_cuda`。

## 转写

```powershell
$media = ".\example.mp4"
& $python -X utf8 -m fun_asr_nano_cuda $media --formats srt vtt json
```

首次使用需要通过 ModelScope 获取 [Fun-ASR-Nano-2512](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512) 和 [FSMN-VAD](https://modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch)。已有缓存时可以加 `--offline`。仅处理第一条音轨，音频临时解码为 16 kHz 单声道 PCM，每小时约需 115 MB 临时空间。

```powershell
# 已有本地权重时，明确要求使用加速路径
& $python -m fun_asr_nano_cuda $media --offline --engine fast --batch-size 16 --model-dir ".\models\Nano" --vad-model-dir ".\models\VAD" -o ".\outputs\fast.srt" -o ".\outputs\fast.json"

# 手动扩大两阶段的批次，建议先在短样本上确认显存余量
& $python -m fun_asr_nano_cuda $media --offline --engine fast --batch-size 64 -o ".\outputs\wide.srt"

# 声学编码每批最多 64 段，Qwen3 每次解码最多 16 段
& $python -m fun_asr_nano_cuda $media --offline --engine fast --encoder-batch-size 64 --batch-size 16 -o ".\outputs\split.srt"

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
| `--engine auto` | 默认。先尝试局部回退。若无法完成 CUDA 解码且尚未写文件，再使用标准路径。CPU 和显式批大小 1 直接使用标准路径。显式设置独立编码批次时要求 CUDA 加速路径。 |
| `--engine fast` | 要求使用 CUDA 加速解码器，允许单项优化停用。无法运行加速解码时返回非零状态。 |
| `--engine standard` | 走标准加载和 Transformers 生成。批大小为 1 时直接调用 FunASR 的 `AutoModel.generate`。 |

### 批大小

- `--batch-size auto` 维持原有策略，模型加载后按可用显存选择，最高为 16。手动指定 2 到 128 可使用 CUDA 加速，支持任意整数以及只剩一段的尾批。
- `--encoder-batch-size` 默认跟随解码批大小。手动指定时取 2 到 128，须大于或等于显式指定的解码批大小。解码为自动时，编码批大小也是解码的上限。此选项仅适用于 CUDA 加速路径。
- 程序按语音时长稳定排序，每批做一次声学编码和音频适配。Qwen3 在该批内分组，按各组的实际长度重新左填充。CTC 按原始有效帧数对齐，最后恢复媒体顺序。两个上限不整除时，每个编码批次都可能有一个较小的解码组。
- 更大的批次会增加显存占用，也可能改变文字和时间戳。显存不足时先降低较大的上限。需要可比的结果时固定两个批大小。终端分别显示两个阶段的批次数和解码使用 CUDA Graph、融合算子、自定义 Attention 的次数。

### 排查兼容性

用 `--disable` 单独关闭某项优化。可重复指定，例如 `--engine fast --disable fused --disable attention` 可检查只使用 PyTorch 算子的 CUDA 解码。

| `--disable` 参数 | 自动处理方式 |
| --- | --- |
| `omp-sleep` | CUDA 子进程默认设置 `KMP_BLOCKTIME=0`，减少 OpenMP 工作线程的忙等。保留已有的环境变量值。关闭此项时直接沿用父进程的设置。 |
| `lazy-import` | 仅在 CPython 3.13.x、PyTorch 2.9.x 和快速加载路径尝试延迟注册。其他环境正常导入。Windows 版本查询单独检查平台接口。 |
| `fast-load` | 权重无法映射时改为内存加载。模型工厂接口不兼容时在新进程中使用标准导入与加载，重新检查 Qwen3 结构后继续加速解码。 |
| `meta-init` | 快速加载时在 PyTorch Meta 设备上构建 Nano 模型。关闭后在 CPU 上构建初始参数，仍可使用快速加载和声学编码器按层转换。 |
| `compact-encoder` | 快速加载时保留声学编码器原有的 BF16 权重，按层展开为 FP32。关闭后恢复常驻 FP32 权重。 |
| `cuda-vad` | 加速路径默认使用 CUDA 运行 FSMN 语音检测网络。按音频块一次性取回分数，在主机上按原有顺序判定语音边界。该选项可用于与原有的语音切分对照。 |
| `fast-vad` | 在兼容的 CUDA FSMN 上启用快速分段。保留原始滤波器组，使用 CUDA 拼帧和归一化。关闭此项可单独对照 FunASR 分段，保留 CUDA 网络。 |
| `graph` | CUDA Graph 接口缺失或捕获失败且流已安全退出捕获时，使用相同 KV 缓存逐步执行。 |
| `graph-reuse` | 仅保留可能供下一组解码复用的图。兼容时重置输入和 KV 缓存后重放。关闭复用后仍可为每组单独捕获图。 |
| `fused` | 按实际批大小验证并尝试融合归一化、旋转位置编码和前馈计算，包含尾批。编译、加载或数值检查失败时使用 PyTorch 运算。 |
| `attention` | 逐词解码时按批大小和 KV 容量选择自定义 Math SDPA 算子。支持左右遮罩和 1 到 512 个缓存位置，每个线程最多处理 16 个位置。带左填充的输入优先沿用已启用的 PyTorch Efficient Attention。超出范围、精度设置不兼容或检查失败时使用 PyTorch SDPA。 |

各项导入或加载重试最多一次，发生在独立进程中。写入输出后不重试。解码器在[非默认流中捕获 CUDA Graph](https://docs.pytorch.org/docs/2.9/notes/cuda.html#constraints)。自定义算子查询 [NVRTC 支持的架构](https://docs.nvidia.com/cuda/nvrtc/index.html) 并针对当前 GPU 的 SM 编译。Windows 和 Linux 分别查找对应的运行库。自定义算子在首次使用相应形状前，使用独立随机数生成器构造样本，对照当前 PyTorch 的 BF16 结果。小样本比对不能保证所有输入都相同，[SDPA 后端](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html)也可能影响浮点结果。

### CPU 与内存管理

启动 CUDA 子进程时，程序在导入 PyTorch 前设置线程等待策略。支持 `KMP_BLOCKTIME` 的 OpenMP 运行库可让空闲线程更快休眠。计算线程数保持不变，父进程和标准路径的环境不受影响。频繁唤醒线程也可能增加耗时，可用 `--engine fast --disable omp-sleep` 对照。

快速加载器默认只在构建 `FunASRNano` 时进入 `torch.device("meta")`。模型参数只记录形状、类型等信息，不为初始值申请存储。校验键名和形状后，通过 `load_state_dict(strict=True, assign=True)` 绑定检查点中的真实权重。Qwen3 的旋转位置编码频率没有保存在检查点里，构建时在 CPU 上按原公式生成。加载器会在上传前检查是否仍有未填充的参数或缓冲区。音频前端和 VAD 沿用原有初始化方式。

使用 `--engine fast --disable meta-init` 可单独对照初始化方式。Meta 初始化主要减少构建期间的内存提交量，实际物理内存峰值还取决于权重文件映射、设备传输和推理工作区。

每打包完一层声学编码器权重，加载器就将该层上传到 GPU，随后复用显卡上的缓冲区。这样无需在主机上同时保留所有层的打包副本。其余权重由模型接管，加载器在整体迁移前释放检查点字典。

快速加载时先在 CPU 上分别加载 Qwen3 的输入嵌入和输出投影。仅当两张表形状相同、均为连续 BF16 且每一位都相同时，才上传一份权重并让两层共享同一个参数。权重有差异时仍独立上传。此优化只用于推理，不改写模型文件。终端会在成功共享时提示。

声学编码器按层保存权重。仅当整层参数在模型文件中均为连续 BF16、计算要求 FP32 且层内没有共享参数时，快速加载器才将它们打包。每批执行到该层时，在当前 CUDA 流上一次转为 FP32，调用原来的层，返回后释放临时权重。其他层沿用原加载方式。原始 FP32 权重不会降精度。声学适配器、CTC 和 Qwen3 的计算路径保持不变。可用 `--engine fast --disable compact-encoder` 单独对照显存和耗时。

CUDA 路径在相邻解码组大小不同或整段媒体解码结束时立即释放计算图和静态 KV 缓存。组大小相同时，程序根据前端生成的提示长度，在声学编码前检查下一组的 KV 容量和左填充方式，释放不兼容的图。每组预填充前仍用实际输入复核。分开设置编码和解码批大小时，只用首个解码组判断能否复用上批的图。KV 容量计算、停止条件和数值精度保持不变。

### 语音检测

音频解码和模型加载并行。VAD 按 30 秒读取 16 kHz 单声道 PCM。快速路径在提取下一块的滤波器组特征时，让 CUDA 完成上一块的 FSMN 推理。只在文件首尾填充，跨块保留拼帧上下文、网络缓存和语音判定状态。终端会显示 VAD 耗时，不含等待 FFmpeg 完成的时间。

默认配置下每帧 400 个采样点，归一化样本的绝对值不超过 1。按照原算法的能量下限，帧能量在约 −60 到 26.03 dB 之间，信噪比高于 −87 dB。默认的两项 −100 dB 门限都不会排除任何帧，因此可省去能量计算。能量或信噪比门限可能影响结果、启用了动态静音策略或模型配置不兼容时，保留原有的 FunASR 分段。

可使用 `--engine fast --disable fast-vad` 对照新旧分段，保持批大小、热词等其他参数一致。一次约 123 分钟的直播回放对照中，739,230 帧的静音概率和 1,655 段起止时间完全一致。该结果仅覆盖测试过的输入和设备。

## 验证与限制

完整转写实测环境为 Windows 11、RTX 5070 Ti、Python 3.13.5 和 PyTorch 2.9.1+cu128。两套 CUDA 源码还通过了 SM 80、86、87、89、90、100、101、120 的 NVRTC 编译检查。其他显卡、Linux 和其他 PyTorch 版本尚未完成真机转写验证。

对约 123 分钟的直播回放进行实测。编码和解码均为 16 时，104 批中 73 批复用上一批的图，104 批使用融合算子，84 批使用自定义 Attention。与改动前的加速版（`d8a21e5`）对比，SRT、VTT 和完整 JSON 逐字节一致。

同一输入将两个批大小都调至 128 后，1,655 个语音区间不变，其中 55 段原文发生变化。保持解码批大小为 16、只扩大编码批次也可能改变文字。没有人工校正稿，无法据此判断哪版更准确。自定义 Attention 的设备自检使用 BF16 相对容差 `1/128` 和绝对容差 `1e-5`，其他融合算子仍检查 BF16 样本相等。可使用 `--disable attention` 单独对照原生 SDPA。

固定两个批大小为 128，以 `e46f65b` 对照提前释放 KV 缓存的效果。各测两次，PyTorch 峰值已分配显存的最大值从 5,544 MiB 降至 4,719 MiB，峰值保留显存从 6,636 MiB 降至 5,070 MiB。两版均复用 4 次计算图，三种输出逐字节一致。平均全程用时分别为 30.02 秒和 30.20 秒。实际节省量取决于批次大小、序列长度和缓存能否复用。

回到批大小 16，以 `b1d5180` 对照快速加载时的权重共享和声学编码前的 KV 检查。下表用时取平均，显存取 PyTorch 分配器记录的各轮最大值。所有测量均从新进程读取同一 MP4 到退出，输出逐字节一致。样本量有限，耗时差异不代表稳定加速。

| 方案 | 轮数 | 全程用时 | 峰值已分配 | 峰值保留 |
|---|---:|---:|---:|---:|
| `b1d5180` | 2 | 39.83 秒 | 2,866.9 MiB | 3,010 MiB |
| 仅共享相同权重 | 1 | 39.10 秒 | 2,570.2 MiB | 2,712 MiB |
| 共享权重并提前检查 KV | 2 | 39.13 秒 | 2,533.6 MiB | 2,700 MiB |

启用声学编码器按层转换后，Nano-2512 编码器的常驻权重从 843.57 MiB 减至 421.79 MiB。最大一层需要 12.33 MiB 临时 FP32 权重，不含激活和算子工作区。以 `e44ff78` 为基线，另取同一场直播、相同批大小各测两轮，显存为各轮最大值。

| 声学编码器 | 全程用时（两轮） | 峰值已分配 | 峰值保留 |
|---|---:|---:|---:|
| 常驻 FP32 | 48.10、45.36 秒 | 2,541.8 MiB | 2,742 MiB |
| 常驻 BF16、逐层转 FP32 | 45.67、42.16 秒 | 2,103.2 MiB | 2,348 MiB |

1,655 个语音段的 JSON、SRT、VTT 逐字节一致。另用相同输入交替运行两版编码器，第二轮反转先后顺序。104 批的输出特征和长度逐位一致。按 CUDA 事件计时，编码阶段两轮分别增加 0.76 和 0.90 秒。全程用时受启动和系统负载影响，以上数据无法证明整体加速。

在同一直播、批大小 16 下，以 `9e63253` 为基线测试线程休眠和逐层上传的实验版。进程树包含 FFmpeg，CPU 占用按 i5-13600KF 的 20 个逻辑处理器折算。CPU 取各轮平均，内存取各轮最大值。

| 方案 | 轮数 | 平均 CPU | 峰值工作集 | 峰值专用提交量 |
|---|---:|---:|---:|---:|
| `9e63253` | 2 | 16.81% | 3.19 GiB | 7.28 GiB |
| 线程休眠、逐层上传并提前释放初始权重引用 | 1 | 7.17% | 2.77 GiB | 7.79 GiB |

该次实验的工作集下降，Windows 记录的专用提交量上升。提交量包括尚未驻留在物理内存中的分配。三种字幕输出均与基线逐字节一致。数据来自合入前的实验版，实际效果受 OpenMP 运行库、硬件和系统负载影响。

单独验证 Meta 初始化时，两个新进程分别加载同一份 Nano-2512 检查点，保持编码器压缩和延迟导入开启。加载器读取权重文件后、绑定权重前，1,347 个参数张量均位于 Meta 设备。下表为该时点的单进程快照，不代表整场转写峰值。

| 构造方式 | 进程专用提交量 | 进程工作集 |
|---|---:|---:|
| CPU | 6,453 MiB | 598 MiB |
| Meta | 3,665 MiB | 591 MiB |

用相同的合成输入在 CUDA 上比对，编码特征、输出长度、声学适配器输出、CTC 对数概率、旋转位置编码频率、Qwen3 预填充和单步解码的 logits 均逐位一致。

```powershell
& $python -m unittest discover -s tests -v

# 可选的 CUDA 算子、独立组批、图复用和 VAD 拼帧检查，无需下载模型
$env:FUN_ASR_TEST_CUDA = "1"
& $python -m unittest discover -s tests -v
```

常规测试无需下载模型或使用 GPU。验证实际转写时可用 `--engine fast` 处理长录音，检查输出、时间轴和终端中的批次数。建议使用新进程分别测量各路径，包含启动与退出时间。

音频处理、标准批处理、字幕输出和部分测试基于 [fun-asr-agent 的对应版本](https://github.com/renmu123/fun-asr-agent/tree/5e26993c25e63a78e589a4790bfcd78f8148e22d)。本仓库可以独立安装，不包含模型权重、测试媒体或识别结果。
