# RoboMoCap 胸廓稳定与站姿正侧面

将开发机 `outputs/video004_v9h_smoother/video004_v9h_standing_smoother.mp4` 的展示流程用于 RoboMoCap 的 [固定 90 帧](../2026-12-08_robomocap_10h_3s/report.md)。输入使用[上轮校验的原始 v10h 姿态](../2026-12-09_robomocap_10h_smooth/report.md)，逐帧姿态哈希和时间戳一致。

依次沿用 45 ms 时序滤波、胸廓和腹部稳定、腕部补偿、站姿参考与脚底放置、60 ms 时序滤波。胸廓稳定阶段的脊柱旋转增益为 0.15，躯干倾斜增益为 0.35。按归档规则从这段姿态中选出第 177 帧为站姿参考。站姿约束继续压低骨盆、下肢和脊柱姿态变化，同时对手臂朝向做补偿。 [展示实现](../2026-12-03_video003_v9h_standing_rerender/rerender.py) · [参数与逐帧时间](evidence/chest_evidence.json)

在展示坐标系中，胸廓轴取从 SMPL-X `spine1` 指向 `neck` 的方向。相对各阶段平均方向的角度 RMS 依次为 **5.26° → 1.84° → 0.31°**，分别对应首段平滑后、胸廓稳定后、最终站姿成片。该指标衡量展示动作的方向变化。站姿约束会压低原动作的躯干倾斜和屈膝幅度。 [计算证据](evidence/chest_evidence.json)

开发机成片位于 `outputs/robomocap_10h_3s_20261208/standing_smoother_20261209/robomocap_v10h_standing_smoother.mp4`。本地成片位于 `outputs/robomocap_v10h_standing_smoother/`。分辨率 860×582，90 帧，3.0 秒，逐帧时间戳核验和本地完整解码通过。 [编码与本地校验](evidence/local_validation.json)

## 推送前自检

- 通过。公开归档仅包含复用脚本、报告和精简证据，每个文件小于 50 MB。没有权重、数据集、视频、数组或完整原始输出。
- 通过。没有凭据、令牌或环境文件。
- 通过。公开材料使用仓库相对路径，未携带开发机路径或原始日志。
- 通过。无可识别的受试者图像，视频和截图留在输出目录。
- 通过。没有完整本地 provenance 或 patch。
