# Video 004 · 旧 EgoSMPLX 脊柱起点对照

**网络起点能改变真实视频的胸腹网格。充分优化后，双目点位可以和 v7 几乎贴得一样，但这 10 对里折痕总体更重，原 v7 起点在三轮比较中都得分更低。**

## 输入与比较方法

复用 Video 004 的十对同步图、现有标定、Sapiens2 自动二维点和双肩 Head。原身体是同一批双肩 Head＋原 D v3 的结果。用旧 EgoSMPLX 五数据集 `snapshot_11.pth.tar` 对 cam3 和 cam4 各做一次逐图推理。推理使用原鱼眼全图，跳过人体框检测和相机后处理。两眼的 SMPL-X 局部旋转可直接填入对应的 Spine 1–3 位置。[相机和输入来源](../2026-11-29_video34_dv3_wrist_gated/evidence/inputs.json) · [网络与原图哈希](evidence/prediction.json)

只开放三节脊柱的旋转。根朝向、平移、体型和其他局部关节角沿用原 v7。原 v7、cam3 和 cam4 各作为一个起点，使用同一套 v7 双目、Head、姿态损失与正深度条件。先跑 600 步，再独立重跑 3600 步。最后在三条 3600 步结果上统一做带原角度上限的 L-BFGS 局部优化，按每帧原目标选最低损失的可行解。全程只用了旧网络的局部旋转输出。[600 步拟合](evidence/fit.json) · [3600 步拟合](evidence/fit_extended.json) · [局部优化](evidence/fit_polish.json)

## 同一批 10 对

| 方法 | 双目 12 点 RMSE | 双目肩髋 RMSE | 前胸折角 P90 均值 | 前胸顶点相对原 v7 的平均位移 |
|---|---:|---:|---:|---:|
| 原 v7 | 10.903 px | 15.852 px | 16.009° | 0.00 mm |
| 原 v7 起点，同预算局部优化 | 10.904 px | 15.855 px | 16.004° | 0.27 mm |
| 最佳网络起点，600 步 | 42.045 px | 41.487 px | 16.890° | 59.64 mm |
| 最佳网络起点，3600 步 | 13.333 px | 17.690 px | 16.101° | 30.07 mm |
| 最佳网络起点，局部优化后 | 10.896 px | 15.836 px | 16.525° | 16.89 mm |

每一对的最佳网络起点按 v7 目标在 cam3、cam4 候选之间选。原 v7 起点的同预算对照在 **10/10** 对的总损失都低于两个网络候选。最终最佳网络候选的前胸折角仅 **1/10** 对下降。折角是同一区域相邻三角面法线夹角在每帧的 P90，衡量模型表面锐度。Video 004 没有 3D 标注，无法计算 PA 和非 PA，也无法用这个指标验证真人表面。[600 步结果](evidence/results.json) · [3600 步结果](evidence/results_extended.json) · [最终逐帧结果](evidence/results_polish.json)

第 7 对能看清这个变化。原 v7 与最佳网络候选的双目 12 点 RMSE 分别为 **12.89 px** 和 **12.83 px**，但三节脊柱的局部旋转分别差 **42.85°、36.82°、24.41°**，上胸相对骨盆的整体旋转只差 **0.09°**。网络候选把胸部折角从 **16.28° 增到 17.66°**。也就是说，这帧的双目点基本能确定上胸落在哪里，却还允许不同的局部脊柱分配和胸腹表面。[第 7 对正侧面及胸部放大](assets/polish/v004_07.jpg)

## 十对渲染

每张图从左到右为原 v7、原 v7 起点重拟合、cam3 网络起点、cam4 网络起点。每列同视角展示正面、侧面及胸腹近景，星号标记目标最低的候选。

| 帧 | 最终对照 | 帧 | 最终对照 |
|---|---|---|---|
| 01 | [查看](assets/polish/v004_01.jpg) | 06 | [查看](assets/polish/v004_06.jpg) |
| 02 | [查看](assets/polish/v004_02.jpg) | 07 | [查看](assets/polish/v004_07.jpg) |
| 03 | [查看](assets/polish/v004_03.jpg) | 08 | [查看](assets/polish/v004_08.jpg) |
| 04 | [查看](assets/polish/v004_04.jpg) | 09 | [查看](assets/polish/v004_09.jpg) |
| 05 | [查看](assets/polish/v004_05.jpg) | 10 | [查看](assets/polish/v004_10.jpg) |

## 复现与自检

计划基线为 `552981ffedb10daa61574c37d79ca99b6bccc426`。启动预测时为该基线，预测期间 HEAD 更新到 `17b52de51b0f8dae709587211e9e0a204928ce11`，新增内容仅为独立的 Video 004 肩区诊断，使用同样的输入和代码完成后续拟合与评分。工作树有本轮新增及既有无关改动。预测使用一块 GPU，拟合评分使用 CPU。首次 L-BFGS 调用因梯度张量布局不兼容退出，将变量复制为连续内存后，从同一批 3600 步结果重跑成功。实际命令、退出状态与简化报错见证据。[执行记录](evidence/execution.json)

```bash
run=runs/2026-11-30_video004_v7_network_spine
bash "$run/run.sh" predict
for stage in short extended polish; do
  bash "$run/run.sh" fit_spine --stage "$stage"
  bash "$run/run.sh" score_spine_video --stage "$stage"
done
```

发布前核对工作区、暂存区、待推提交和远端状态。增量只含代码、文档、脱敏执行与评分证据、网格渲染 JPEG。单个文件小于 50 MB。原图、视频、数组、原始预测、模型权重、完整原始输出及完整 provenance 和 patch 留在开发机。未发现机器绝对路径、凭据、令牌或环境文件。检查范围为本轮增量。[发布自检](evidence/prepush.json)
