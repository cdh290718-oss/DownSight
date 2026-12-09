# 来源证据

- RoboMoCap arXiv v1 表 3，数值顺序为 MPJPE、PA-MPJPE、W-MPJPE，单位 mm。AGRoL 为 82.3、51.2、95.4。EgoPoser 为 88.8、56.1、105.8。EgoEgo 为 130.9、97.2、224.6。EgoAllo 为 80.8、69.2、103.9。§5.1 将 MPJPE 描述为局部误差，另列世界坐标与序列对齐指标。四个方法都沿用公开预训练权重。 [表 3](https://bitrobot-foundation.github.io/robomocap/RoboMoCap.pdf#page=10) · [§5.1](https://arxiv.org/html/2611.10994#S5.SS1)
- 作者 GitHub 的 `splits/splits.json`，Git blob `f5b4cd11e674dcef2a50fe11616bcc18842a1c3e`。完整键 `dynamic_recovery__DR03__session_007` 在 train、val、test 的出现次数分别为 1、0、0。这三组共有 3563、445、543 个会话键。记录的是作者当前公开的划分文件。 [会话划分](https://github.com/MAGICLAB-NUS/RoboMoCap/blob/main/splits/splits.json)
- 本项目的帧数、关节和精确值见[平滑对照证据](../../2026-12-09_robomocap_10h_smooth/evidence/smoothing_results.json)。
- 作者仓库的 FMF 章节说明公开脚步重建模型和测试入口，预测每次脚步的时间、位置及朝向。RoboCap-10k §5.3–5.4 使用 RoboMoCap 检查头部 SLAM 和 21 点手部重建，表 8 报告头轨迹中位 ATE 3.0 mm，表 9 报告手部 PA-MPJPE 4.5 mm。 [FMF](https://github.com/MAGICLAB-NUS/RoboMoCap#reconstruction) · [RoboCap-10k](https://arxiv.org/html/2611.26916#S5.SS4)
- 2026-12-09 检索覆盖 arXiv、学术检索、作者项目和数据页，查询包括 `"RoboMoCap" "MPJPE"`、`"RoboMoCap" "reconstruction" "benchmark"` 和 `"RoboMoCap" site:arxiv.org -2611.10994`。在这些结果中，未核实独立团队采用同一全身重建协议提交的新分数。 [项目主页](https://bitrobot-foundation.github.io/robomocap/) · [数据发布页](https://huggingface.co/datasets/BitRobot/robomocap)
