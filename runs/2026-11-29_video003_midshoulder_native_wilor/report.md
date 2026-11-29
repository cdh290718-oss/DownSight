# Video 003 · 自动双肩 Head、D v3 与原生 WiLoR 手姿

按所给图集的时间索引重跑十对。身体 12 点双目重投影 RMSE 为 **10.35 px**，共 **240 个有效观测**。分母是左右两眼的有效关节观测数，双肩、肘、腕、髋、膝、踝各取两点。评分参考是原图 RW20000 自动检测，该录制没有独立三维真值。 [逐关节残差](evidence/results.json)

![十对 OBJ 正侧面总览](assets/overview.jpg)

| 帧 | 秒 | cam3 RMSE | cam4 RMSE | 合并 RMSE | OBJ 正侧面 | 手部放大 |
|---|---:|---:|---:|---:|---|---|
| v003_01 | 0.68 | 9.24 px | 10.27 px | 9.77 px | [查看](assets/v003_01_obj.jpg) | [查看](assets/v003_01_hands.jpg) |
| v003_02 | 2.04 | 9.65 px | 9.88 px | 9.77 px | [查看](assets/v003_02_obj.jpg) | [查看](assets/v003_02_hands.jpg) |
| v003_03 | 3.40 | 9.85 px | 9.84 px | 9.84 px | [查看](assets/v003_03_obj.jpg) | [查看](assets/v003_03_hands.jpg) |
| v003_04 | 4.77 | 9.12 px | 9.38 px | 9.25 px | [查看](assets/v003_04_obj.jpg) | [查看](assets/v003_04_hands.jpg) |
| v003_05 | 6.14 | 8.45 px | 8.59 px | 8.52 px | [查看](assets/v003_05_obj.jpg) | [查看](assets/v003_05_hands.jpg) |
| v003_06 | 7.50 | 11.59 px | 10.90 px | 11.25 px | [查看](assets/v003_06_obj.jpg) | [查看](assets/v003_06_hands.jpg) |
| v003_07 | 8.87 | 13.35 px | 14.45 px | 13.91 px | [查看](assets/v003_07_obj.jpg) | [查看](assets/v003_07_hands.jpg) |
| v003_08 | 10.23 | 11.04 px | 10.24 px | 10.65 px | [查看](assets/v003_08_obj.jpg) | [查看](assets/v003_08_hands.jpg) |
| v003_09 | 11.60 | 10.15 px | 9.60 px | 9.88 px | [查看](assets/v003_09_obj.jpg) | [查看](assets/v003_09_hands.jpg) |
| v003_10 | 12.96 | 9.58 px | 9.77 px | 9.68 px | [查看](assets/v003_10_obj.jpg) | [查看](assets/v003_10_hands.jpg) |

## 输入与拟合

所给报告用于确定十个样本 ID。逐对核对了同一提交的帧索引及左右原图哈希。身体从同帧 RW20000 检测、标定和 D v3 固定均值体型重新初始化。从两眼分别三角化左右肩，取三维中点，再加上用肩髋初始朝向旋转后的模板肩中点到 Head 偏移。十对四个肩观测都在画内，三角化为正深度。Head 作为 D v3 的位置初值和软约束，头颈随躯干。输入仅使用同帧二维身体点、双肩推算 Head、标定和原图。 [输入哈希与三角化](evidence/inputs.json) · [双肩 Head 方法](../2026-11-29_v3_midshoulder_head100/report.md)

十对均完成 20,000 步并获得可行解，执行肩肘与整身候选搜索后均选中本轮自己的基础拟合解。1/10 通过原有严格的末段收敛检测。 [执行证据](evidence/execution.json)

手部从原图新跑透视 WiLoR。双眼都有候选时，逐手选 WiLoR 手框置信度较高的一眼。将原生腕朝向换到前臂局部坐标，连同指节旋转写进 SMPL-X。腕中心来自 D v3 身体。19/20 只手接入原生 WiLoR，v003_03 人物右手两眼都缺少候选，沿用 D v3。回算确认手部迁移前后，身体前 22 个关节（含腕中心）的最大位移为 0.000 mm。 [逐眼候选](evidence/hands.json) · [选解与腕中心核验](evidence/results.json)

## OBJ 与复现

十个 OBJ 都采用 cam3 坐标和米制单位。逐个回读，对照导出前的顶点和拓扑，再用回读网格生成正侧面和手部图。手部图按蒙皮分区局部显示，腕部边缘为显示裁剪。ZIP 逐个核对成员哈希，开发机文件位于仓库相对路径 `outputs/video003_midshoulder_native_wilor_20261129/video003_midshoulder_dv3_wilor_OBJ.zip`。 [OBJ 及压缩包校验](evidence/results.json)

执行 HEAD 为 `b9d4020257537ccccb3732398ac93f4b29b6a7e6`，工作树含本轮文件及其他既有改动。按 [执行证据](evidence/execution.json) 的命令复现，身体及导出阶段使用 CPU，WiLoR 使用一张 GPU。原始视频、原图、权重、内部参数、OBJ 与本地完整日志留于开发机。发布增量的文本省略机器绝对路径，仅保留仓库相对引用及文件指纹。 [推送前自检](evidence/prepush.json)
