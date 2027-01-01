# CUDA Batch 16 转写实测

[返回首页](../README.md) · [逐轮数据 CSV](batch16.csv) · [单项优化对照](experiments.md)

## 测试条件

- Windows 11，Intel Core i5-13600KF（20 个逻辑处理器），RTX 5070 Ti 16 GiB，驱动 610.88。
- Python 3.13.5，PyTorch 2.9.1+cu128，FunASR 1.4.29，Transformers 4.57.6。
- 直播回放 7,392.395 秒，1,655 个语音片段。平板评测 457.223 秒，26 个语音片段。两组均使用已有的 Nano-2512 和 FSMN-VAD 本地模型、默认语言、CUDA、BF16、Batch 16。
- 基线是早期批处理脚本 `nano_cuda/run.py` 的 `baseline` 模式，组批后调用 Transformers 原生生成。优化版使用本仓库 [3ad0722](https://github.com/renmu123/fun-asr-nano-cuda/tree/3ad0722) 的 `fast` 引擎。基线脚本未随本项目发布。这里没有拿逐段模式或 CPU 路径做比较。
- 各输入、各版本运行两轮，第二轮交换先后顺序。每轮启用新进程，模型不常驻，未清空操作系统文件缓存。仅第二轮采集额外的 KV 缓存信息。

## 时间

| 输入 | 引擎 | 识别前 | 正式识别 | 收尾 | 全程 | 全程实时倍速 | 纯识别倍速 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 直播 | 原始批处理 | 38.72 s | 60.02 s | 1.11 s | 99.85 s | 74.04× | 123.17× |
| 直播 | CUDA 优化版 | 7.61 s | 24.56 s | 0.67 s | **32.84 s** | **225.09×** | 301.05× |
| 评测 | 原始批处理 | 14.65 s | 9.11 s | 1.24 s | 25.00 s | 18.29× | 50.21× |
| 评测 | CUDA 优化版 | 4.60 s | 2.52 s | 0.69 s | **7.80 s** | **58.60×** | 181.43× |

识别前从进程启动计到进入批处理循环，包括导入、加载、音频提取和语音检测。正式识别计到最后一批完成。收尾计到任务进程全部退出。音频提取和模型加载可以重叠。

用时取两轮算术平均值，实时倍速用完整媒体时长除以对应阶段的平均用时。各列分别四舍五入。两轮样本较少，启动耗时尤其容易受系统负载和缓存影响。

## 资源

| 指标 | 直播基线 | 直播优化版 | 评测基线 | 评测优化版 |
| --- | ---: | ---: | ---: | ---: |
| 平均 CPU 占用 | 12.04% | 7.14% | 6.87% | 6.59% |
| 累计 CPU 时间 | 240.57 s | 46.90 s | 34.34 s | 10.29 s |
| 峰值物理工作集 | 5.27 GiB | 2.75 GiB | 5.31 GiB | 3.03 GiB |
| 峰值已分配显存 | 2.64 GiB | 2.05 GiB | 2.78 GiB | 2.11 GiB |
| 峰值预留显存 | 3.78 GiB | 2.25 GiB | 3.13 GiB | 2.42 GiB |
| 批末最大空闲预留显存 | 1.34 GiB | 0.33 GiB | 0.69 GiB | 0.52 GiB |
| 整卡平均利用率 | 29.15% | 43.48% | 20.75% | 31.58% |

CPU 和工作集涵盖任务进程树，包括 FFmpeg。CPU 100% 对应全部逻辑处理器，累计 CPU 时间按核心累加。表中平均值按轮取平均，峰值取两轮最大值。

显存来自 PyTorch 分配器。预留量包含已分配部分。空闲预留量在每批结束时用同一时刻的预留量减已分配量，不能拿两列独立峰值直接相减。整卡利用率可能包含其他进程。两段输入在加速后都出现了更高的平均整卡利用率。

## 输出差异

直播两版的语音分段和 CTC 记录一致，原始批处理生成 1,912 条字幕，优化版生成 1,910 条。13 段原文有差异，归一化后还有 11 段不同。归一化全文编辑距离为 20，以基线 18,315 个字符为分母，差异率为 0.109%。两版均有 169 个空文本段。没有人工参考稿，无法据此计算真实识别错误率。

评测两版均生成 180 条字幕，SRT 和 JSON 逐字节相同。上述结论仅适用于本次样本、硬件和软件版本。

## 在本机对照

按[快速开始](../README.md#快速开始)安装，预先缓存两个模型。在 PowerShell 中运行以下命令，用本仓库的 `standard` 和 `fast` 引擎测量一段自己的音视频。这里的 `standard` 方便本地对照，与表中历史脚本的实现和启动开销可能不同。

```powershell
$media = ".\example.mp4"
$python = ".\.venv\Scripts\python.exe"
$run = 0
foreach ($engine in @("standard", "fast", "fast", "standard")) {
    $run++
    $watch = [System.Diagnostics.Stopwatch]::StartNew()
    & $python -X utf8 -m fun_asr_nano_cuda $media --offline --device cuda --engine $engine --batch-size 16 -o "$engine-$run.srt" -o "$engine-$run.json"
    $watch.Stop()
    if ($LASTEXITCODE -ne 0) { throw "转写失败 $engine" }
    [PSCustomObject]@{ Engine = $engine; Run = $run; Seconds = $watch.Elapsed.TotalSeconds }
}
Get-FileHash -Algorithm SHA256 -Path standard-1.srt, fast-2.srt, fast-3.srt, standard-4.srt
```

示例只计全程用时。若需重新运行，请换用空目录或更改输出文件名。确认转写内容时还要检查时间轴、专有名词、空段以及估算时间提示。
