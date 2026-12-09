# RoboMoCap 全身重建公开基线

## 官方论文的数字

RoboMoCap 论文表 3 比较了四种公开预训练方法。MPJPE 与 PA-MPJPE 以 mm 计，数值分别为 EgoAllo 80.8 和 69.2、AGRoL 82.3 和 51.2、EgoPoser 88.8 和 56.1、EgoEgo 130.9 和 97.2。AGRoL 的 W-MPJPE 为 95.4 mm，也是表 3 的最低值。论文使用不同的既有输入设定，包括第一视角视觉与头部运动，以及稀疏头手追踪。 [表 3 与评测方法](evidence/sources.md)

## DownSight 的可比范围

[DownSight 的 90 帧小测](../2026-12-09_robomocap_10h_smooth/report.md)在左相机坐标对 12 个身体关节评分。原始 v10h 的 MPJPE 和 PA-MPJPE 为 68.60 和 50.27 mm，平滑后为 68.28 和 49.07 mm。作者公开的会话划分明确将此次的 `DR03/session_007` 列入训练集。官方表 3 使用局部 MPJPE，另列世界坐标误差。两组成绩分别说明本片段的效果与官方基线规模，正式排名需要在同一留出集、同一关节列表和同一对齐规则下评估，并披露输入传感器和追踪来源。 [划分和指标证据](evidence/sources.md)

## 其他公开使用

在截至 2026-12-09 检索到的论文和公开项目中，全身重建数值主要来自官方基线，未找到可核验的独立第三方同协议全身重建榜单。作者代码公开了 FMF 双目脚步重建。RoboCap-10k 评估 GroundedSLAM 的头轨迹和 Grounded API 的 21 点手部重建，手部 PA-MPJPE 是 4.5 mm。这些是 RoboMoCap 的其他公开任务。 [相关工作与检索记录](evidence/sources.md)

## 推送前自检

- 通过。只发布 Markdown 和精简指标证据，每个文件小于 50 MB。无权重、数据集、视频、数组或完整原始输出。
- 通过。无凭据、令牌或环境文件。
- 通过。无开发机路径或原始日志。
- 通过。无可识别受试者图像或个人信息。
- 通过。无完整 provenance 或 patch。
