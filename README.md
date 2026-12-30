# 工业表计智能识别与状态判定系统

[项目总报告 PDF](MODEL_REPORT.pdf)　·　[在线阅读](MODEL_REPORT.md)　·　[下载项目权重](https://github.com/van123148/meter-robot/releases/download/models/meter-weights.zip)

本项目由个人独立完成。系统通过本地视觉模型和图像处理算法，读取仪表示值、单位与设备状态，覆盖 11 类任务。推理无需调用云端大模型。

## 评测概览

| 任务 | 正确 / 全部 | 数值与单位均对 |
|---|---:|---:|
| 六类仪表回归 | 1,106/1,111 | 826/843 |
| 其中 RPM-10K 测试子集 | 199/200 | 196/200 |
| 清晰单值盲测 | 13/13 | 10/13 |
| 复杂整图通用识别 | 65/99 | 46/85 |
| 单圈指针新图 | 15/17 | 12/17 |
| 机械字轮整串 | 90/141 | 不适用 |

正确率包括全部可评分项，错读与漏读均计失败。RPM-10K 的 200 张包含在六类回归内，199 张是电流表。归档结果仅代表对应测试条件。完整样本构成、评分口径、专项验证和局限见总报告。

## 安装

使用 Python 3.11，在新目录中解压仓库源码。按机器的 CPU 或 CUDA 环境安装匹配的 PyTorch 和 torchvision，再运行以下命令。

```shell
python -m pip install -r requirements.txt
python setup_models.py
python setup_models.py --check
```

安装程序下载项目权重以及 [EasyOCR](https://github.com/JaidedAI/EasyOCR) 和 [ETH 仪表识别器](https://github.com/ethz-asl/analog_gauge_reader) 的四份原始依赖，逐项校验 SHA-256。也可用 `python setup_models.py --archive meter-weights.zip` 指定已下载的项目权重包。首次准备外部依赖需联网，安装后可离线推理。

## 读取照片

```shell
python -m meter_robot --engine auto --image meter.jpg --output runs/auto
python -m meter_robot.arc_reader --image gauge.jpg
python -m meter_robot.panel_fields --image panel.jpg
python -m meter_robot --engine rolling-counter --image wheel.jpg --output runs/wheel
```

四条命令分别对应整图自动识别、单圈单针表、同屏多行读数和机械字轮。将文件名换成待识别的照片。可用 `python -m meter_robot --help` 查看设备状态、油位及双指针的调用参数。

## 适用范围

总报告统计完整本地评测环境的结果。公开权重包不含原始评测照片及从照片截取的校准模板。通用读数与单圈指针可使用视觉和刻度几何路径，部分已知表盘的配准复核不可用。专用的 `electrical-lite` 入口需要自备对应表盘模板。缺失单位、推断量程与疑似半滚的结果应对照原图复核。

模型包摘要见 [模型清单](config/model_files.json)。[训练来源](config/training_sources.json) 记录本地训练环境的原始来源与摘要。第三方组件及素材的署名和许可信息见 [licenses](licenses)、[电气仪表素材](config/electrical_credits.json) 与[图像来源](config/field_credits.json)。
