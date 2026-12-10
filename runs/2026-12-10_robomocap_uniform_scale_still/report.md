# RoboMoCap 同帧标准体型等比缩放

第 216 帧（片内 2.23 秒）的正侧面对照保存在 `outputs/robomocap_uniform_scale_still_20261210/robo0216_neutral_uniform_scale.jpg`。左列标准 neutral 100%，右列以同一骨盆中心缩到 **86.6%**。两版使用同一逐关节姿态、零 β、固定展示坐标和取景比例。骨盆位置不变，缩放侧网格的足部也朝固定骨盆移动。[姿态和图像核验](evidence/result.json)

由同帧双目 22 点三角化，拟合一个共同尺度最小化 21 根父子骨段的长度平方误差。两版骨长误差分别为 29.54 mm 和 11.96 mm。该数值衡量尺寸匹配。本次为固定姿态外观试验。[尺度拟合和骨长证据](evidence/result.json)

## 复现与发布

执行在 `4c427579a03f017324cc2ed905f6550b7b67620d` 的工作树，包含新增脚本与既有文件改动。读取已核验的 22 点原始 v10h 姿态和双目输入。使用现有身体环境从仓库根目录运行 `<BODY_PYTHON> -Bu runs/2026-12-10_robomocap_uniform_scale_still/render.py <新输出目录>`，设置 `PYTHONPATH` 为仓库路径。[执行与出处](evidence/result.json)

发布前核查工作区、独立暂存区、出站变更和远端。公开增量为源码、报告和脱敏派生数值，单文件小于 50 MB。权重、数据、视频、图像、数组、原始日志、凭据、环境文件、完整 provenance 和 patch 留在开发机。公开路径使用仓库相对路径和占位符。
