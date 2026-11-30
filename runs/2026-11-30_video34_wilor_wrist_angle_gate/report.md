# Video 003、004 · 腕向超过 90° 时只保留 WiLoR 指姿

复用双肩中点 Head + D v3 身体及腕中心、腕框归属和已经选定的 WiLoR 候选。将 D v3 和候选腕旋转放在同一个前臂坐标中，计算两个旋转的最短角距离。超过 90° 时使用 D v3 腕向，同时保留已映射的 WiLoR 指姿。90° 是本轮试验门限。缺少有效手框的手沿用 D v3 腕向及指姿。 [逐手角差与核验](evidence/results.json)

| 视频 | 全身 OBJ 数 | 腕和指均用 WiLoR | 只用 WiLoR 指姿 | 腕和指均用 D v3 | 12 点双目 RMSE |
|---|---:|---:|---:|---:|---:|
| 003 | 10 | 14 | 3 | 3 | 10.35 px |
| 004 | 10 | 14 | 4 | 2 | 10.90 px |

12 点为两侧肩、肘、腕、髋、膝、踝，相对两眼 RW20000 检测点。手部步骤保持身体前 22 个关节，两段的 12 点 RMSE 和上轮完全相同。没有独立三维真值。

## 004 第 7、9 帧

| 帧 / 手 | 腕向角差 | 腕口等效直径，原版 → 回退 | 对照 |
|---|---:|---:|---|
| v004_07 左手 | 150.8° | 19.0 → 52.9 mm | [查看](assets/v004_07_left.jpg) |
| v004_09 左手 | 129.9° | 28.4 → 53.0 mm | [查看](assets/v004_09_left.jpg) |
| v004_09 右手 | 179.1° | 9.7 → 52.8 mm | [查看](assets/v004_09_right.jpg) |

上次双目照片的「WiLoR 指姿＋D v3 腕向」列正是本轮回退手的策略。它保留握拳和张手等指姿，并恢复正常腕口。004 第 7 帧左手和第 9 帧双手的掌向投影比沿用 WiLoR 腕向时更偏离原图，第 7 帧右手基本出画。004 第 5 帧左手角差 89.0°，保留 WiLoR 后等效直径仍为 43.2 mm。 [双目原图核查](../2026-11-29_video004_wrist_photo_comparison/report.md)

## Video 003

![Video 003 全身正侧面](assets/video003_overview.jpg)

| 帧 | 左手 | 右手 | 12 点 RMSE | OBJ 正侧面 | 双手 |
|---|---|---|---:|---|---|
| v003_01 | WiLoR 腕＋指（73.2°） | WiLoR 腕＋指（25.0°） | 9.77 px | [查看](assets/v003_01_obj.jpg) | [查看](assets/v003_01_hands.jpg) |
| v003_02 | WiLoR 腕＋指（71.7°） | WiLoR 腕＋指（24.3°） | 9.77 px | [查看](assets/v003_02_obj.jpg) | [查看](assets/v003_02_hands.jpg) |
| v003_03 | WiLoR 腕＋指（51.0°） | WiLoR 腕＋指（52.7°） | 9.84 px | [查看](assets/v003_03_obj.jpg) | [查看](assets/v003_03_hands.jpg) |
| v003_04 | 仅 WiLoR 指姿（100.4°） | 仅 WiLoR 指姿（97.1°） | 9.25 px | [查看](assets/v003_04_obj.jpg) | [查看](assets/v003_04_hands.jpg) |
| v003_05 | WiLoR 腕＋指（56.7°） | WiLoR 腕＋指（37.8°） | 8.52 px | [查看](assets/v003_05_obj.jpg) | [查看](assets/v003_05_hands.jpg) |
| v003_06 | WiLoR 腕＋指（48.0°） | D v3 | 11.25 px | [查看](assets/v003_06_obj.jpg) | [查看](assets/v003_06_hands.jpg) |
| v003_07 | D v3 | D v3 | 13.91 px | [查看](assets/v003_07_obj.jpg) | [查看](assets/v003_07_hands.jpg) |
| v003_08 | WiLoR 腕＋指（55.6°） | WiLoR 腕＋指（46.3°） | 10.65 px | [查看](assets/v003_08_obj.jpg) | [查看](assets/v003_08_hands.jpg) |
| v003_09 | WiLoR 腕＋指（79.7°） | WiLoR 腕＋指（80.0°） | 9.88 px | [查看](assets/v003_09_obj.jpg) | [查看](assets/v003_09_hands.jpg) |
| v003_10 | WiLoR 腕＋指（86.6°） | 仅 WiLoR 指姿（99.4°） | 9.68 px | [查看](assets/v003_10_obj.jpg) | [查看](assets/v003_10_hands.jpg) |

## Video 004

![Video 004 全身正侧面](assets/video004_overview.jpg)

| 帧 | 左手 | 右手 | 12 点 RMSE | OBJ 正侧面 | 双手 |
|---|---|---|---:|---|---|
| v004_01 | WiLoR 腕＋指（58.0°） | WiLoR 腕＋指（50.1°） | 13.66 px | [查看](assets/v004_01_obj.jpg) | [查看](assets/v004_01_hands.jpg) |
| v004_02 | WiLoR 腕＋指（61.8°） | WiLoR 腕＋指（38.9°） | 11.00 px | [查看](assets/v004_02_obj.jpg) | [查看](assets/v004_02_hands.jpg) |
| v004_03 | WiLoR 腕＋指（61.5°） | WiLoR 腕＋指（25.2°） | 9.24 px | [查看](assets/v004_03_obj.jpg) | [查看](assets/v004_03_hands.jpg) |
| v004_04 | 仅 WiLoR 指姿（108.9°） | D v3 | 12.42 px | [查看](assets/v004_04_obj.jpg) | [查看](assets/v004_04_hands.jpg) |
| v004_05 | WiLoR 腕＋指（89.0°） | WiLoR 腕＋指（55.7°） | 9.81 px | [查看](assets/v004_05_obj.jpg) | [查看](assets/v004_05_hands.jpg) |
| v004_06 | WiLoR 腕＋指（44.5°） | WiLoR 腕＋指（45.2°） | 12.15 px | [查看](assets/v004_06_obj.jpg) | [查看](assets/v004_06_hands.jpg) |
| v004_07 | 仅 WiLoR 指姿（150.8°） | D v3 | 12.89 px | [查看](assets/v004_07_obj.jpg) | [查看](assets/v004_07_hands.jpg) |
| v004_08 | WiLoR 腕＋指（42.4°） | WiLoR 腕＋指（70.9°） | 7.45 px | [查看](assets/v004_08_obj.jpg) | [查看](assets/v004_08_hands.jpg) |
| v004_09 | 仅 WiLoR 指姿（129.9°） | 仅 WiLoR 指姿（179.1°） | 9.44 px | [查看](assets/v004_09_obj.jpg) | [查看](assets/v004_09_hands.jpg) |
| v004_10 | WiLoR 腕＋指（75.1°） | WiLoR 腕＋指（76.2°） | 9.32 px | [查看](assets/v004_10_obj.jpg) | [查看](assets/v004_10_hands.jpg) |

## OBJ 与复现

二十份 OBJ 为 cam3 坐标、米制。渲染来自逐个回读的 OBJ，已核对三角面和压缩包成员。开发机压缩包位于 `outputs/video34_wilor_wrist_angle_gate_20261130/`，文件为 `video003_wrist_angle_gate_OBJ.zip` 和 `video004_wrist_angle_gate_OBJ.zip`。 [逐帧网格与图像指纹](evidence/results.json)

执行基线 `d260c5c3751c625b49ca6435beab8db1805c37a2`，工作树含本轮文件和其他既有改动。按 [运行记录](evidence/execution.json) 执行。公开增量保留代码、派生渲染、数值和仓库相对路径。原始图像、模型和 OBJ 保留开发机。 [推送前自检](evidence/prepush.json)
