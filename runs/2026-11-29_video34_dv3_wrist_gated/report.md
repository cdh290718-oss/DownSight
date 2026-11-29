# Video 003、004 · 自动双肩 Head、D v3 与腕位置筛选 WiLoR

两段各重跑十对，复用先前图集的同步帧索引、原图、同帧 RW20000 身体点和标定。按同一方法从双目三角化左右肩，取中点并加上经肩髋初始朝向旋转的模板偏移。重新拟合 D v3 身体和腕中心。二十对肩点均在两眼画内。 [输入指纹](evidence/inputs.json)

| 视频 | OBJ | 12 点双目 RMSE | 有效观测 | WiLoR | D v3 手部回退 |
|---|---:|---:|---:|---:|---:|
| 003 | 10 | 10.35 px | 240 | 17/20 | 3 |
| 004 | 10 | 10.90 px | 240 | 18/20 | 2 |

二维 RMSE 相对于左右目原鱼眼图上的 RW20000 自动检测。关节是左右肩、肘、腕、髋、膝、踝。真实视频没有独立三维真值。手部接入前后身体前 22 个关节最大位移为 0 mm，包含腕中心。 [逐关节结果](evidence/results.json)

## 手框如何分配

每眼检测全局透视图，以及以各自 D v3 腕中心和前臂方向定位的局部透视图。把两只腕都投到该图，比较各自到矩形的最短距离。关联容差取框对角线的 15%，下限 12 px、上限 48 px，两段采用相同参数。框只匹配一只腕才进入候选。局部视图只给对应手提供候选。全局框两腕都匹配时舍弃这个框，其余视图可以独立提供候选。候选优先局部透视图，同类中选检测置信度最高的一眼。用身体决定的手别重新裁图，WiLoR 直接给出原生腕向和指姿。缺少可明确归属的框时，该手沿用 D v3 原腕向和指姿。 [逐框、逐手证据](evidence/hands.json)

003 第 2 帧的错标全局框被分配给左腕，两手最终分别从对应的局部视图重新预测。第 3 帧右手也选到局部候选。第 6 帧的右手脸部误检被拒绝，右手回退。第 7 帧的左手脸部误检被拒绝，可见手框同时邻近两腕，双手均回退。004 第 4、7 帧右手回退。004 第 6 帧右手由一眼画面边缘的局部可见手部驱动，完整指姿无法从该帧原图核对。 [旧误检回放](evidence/verification.json)

## Video 003

![Video 003 OBJ 正侧面总览](assets/video003_overview.jpg)

| 帧 | 秒 | cam3 | cam4 | 合并 RMSE | 人物左手 / 右手 | 全身 | 双手 |
|---|---:|---:|---:|---:|---|---|---|
| v003_01 | 0.68 | 9.24 px | 10.27 px | 9.77 px | cam4 / cam3 | [正侧面](assets/v003_01_obj.jpg) | [局部](assets/v003_01_hands.jpg) |
| v003_02 | 2.04 | 9.65 px | 9.88 px | 9.77 px | cam3 / cam3 | [正侧面](assets/v003_02_obj.jpg) | [局部](assets/v003_02_hands.jpg) |
| v003_03 | 3.40 | 9.85 px | 9.84 px | 9.84 px | cam3 / cam3 | [正侧面](assets/v003_03_obj.jpg) | [局部](assets/v003_03_hands.jpg) |
| v003_04 | 4.77 | 9.12 px | 9.38 px | 9.25 px | cam3 / cam4 | [正侧面](assets/v003_04_obj.jpg) | [局部](assets/v003_04_hands.jpg) |
| v003_05 | 6.14 | 8.45 px | 8.59 px | 8.52 px | cam3 / cam3 | [正侧面](assets/v003_05_obj.jpg) | [局部](assets/v003_05_hands.jpg) |
| v003_06 | 7.50 | 11.59 px | 10.90 px | 11.25 px | cam4 / D v3 | [正侧面](assets/v003_06_obj.jpg) | [局部](assets/v003_06_hands.jpg) |
| v003_07 | 8.87 | 13.35 px | 14.45 px | 13.91 px | D v3 / D v3 | [正侧面](assets/v003_07_obj.jpg) | [局部](assets/v003_07_hands.jpg) |
| v003_08 | 10.23 | 11.04 px | 10.24 px | 10.65 px | cam3 / cam4 | [正侧面](assets/v003_08_obj.jpg) | [局部](assets/v003_08_hands.jpg) |
| v003_09 | 11.60 | 10.15 px | 9.60 px | 9.88 px | cam3 / cam3 | [正侧面](assets/v003_09_obj.jpg) | [局部](assets/v003_09_hands.jpg) |
| v003_10 | 12.96 | 9.58 px | 9.77 px | 9.68 px | cam3 / cam4 | [正侧面](assets/v003_10_obj.jpg) | [局部](assets/v003_10_hands.jpg) |

## Video 004

![Video 004 OBJ 正侧面总览](assets/video004_overview.jpg)

| 帧 | 秒 | cam3 | cam4 | 合并 RMSE | 人物左手 / 右手 | 全身 | 双手 |
|---|---:|---:|---:|---:|---|---|---|
| v004_01 | 1.19 | 14.05 px | 13.26 px | 13.66 px | cam3 / cam3 | [正侧面](assets/v004_01_obj.jpg) | [局部](assets/v004_01_hands.jpg) |
| v004_02 | 3.55 | 11.20 px | 10.79 px | 11.00 px | cam3 / cam4 | [正侧面](assets/v004_02_obj.jpg) | [局部](assets/v004_02_hands.jpg) |
| v004_03 | 5.93 | 9.51 px | 8.96 px | 9.24 px | cam3 / cam3 | [正侧面](assets/v004_03_obj.jpg) | [局部](assets/v004_03_hands.jpg) |
| v004_04 | 8.29 | 11.90 px | 12.91 px | 12.42 px | cam3 / D v3 | [正侧面](assets/v004_04_obj.jpg) | [局部](assets/v004_04_hands.jpg) |
| v004_05 | 10.65 | 9.36 px | 10.23 px | 9.81 px | cam3 / cam3 | [正侧面](assets/v004_05_obj.jpg) | [局部](assets/v004_05_hands.jpg) |
| v004_06 | 13.01 | 12.15 px | 12.15 px | 12.15 px | cam3 / cam3 | [正侧面](assets/v004_06_obj.jpg) | [局部](assets/v004_06_hands.jpg) |
| v004_07 | 15.38 | 13.07 px | 12.71 px | 12.89 px | cam3 / D v3 | [正侧面](assets/v004_07_obj.jpg) | [局部](assets/v004_07_hands.jpg) |
| v004_08 | 17.76 | 7.83 px | 7.05 px | 7.45 px | cam3 / cam3 | [正侧面](assets/v004_08_obj.jpg) | [局部](assets/v004_08_hands.jpg) |
| v004_09 | 20.12 | 9.23 px | 9.65 px | 9.44 px | cam3 / cam3 | [正侧面](assets/v004_09_obj.jpg) | [局部](assets/v004_09_hands.jpg) |
| v004_10 | 22.48 | 8.94 px | 9.68 px | 9.32 px | cam3 / cam3 | [正侧面](assets/v004_10_obj.jpg) | [局部](assets/v004_10_hands.jpg) |

## OBJ 与复现

二十个 OBJ 均回读核对几何和拓扑，渲染以回读的网格为输入，坐标为 cam3，单位米。两份本地压缩包在 `outputs/video34_dv3_wrist_gated_20261129/`，分别为 `video003_dv3_wrist_gated_OBJ.zip` 和 `video004_dv3_wrist_gated_OBJ.zip`。 [成员、图像和压缩包指纹](evidence/results.json)

执行基线为 `f6b836d416fc16662b8d2147c32dc885b0a906c8`，工作树有本轮和其他既有改动。两段使用各十个可行的 D v3 选解，每个 20,000 步。严格末段收敛检查分别为 1/10 和 0/10。003 的重跑身体参数与上一轮逐项一致。 [执行、退出状态](evidence/execution.json) · [核验](evidence/verification.json)

公开增量采用仓库相对路径。原始图像、视频、权重、OBJ、参数数组和完整运行日志保留在开发机。 [推送前自检](evidence/prepush.json)
