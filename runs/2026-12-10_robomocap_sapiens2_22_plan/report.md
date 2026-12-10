# 用 RoboMoCap 的 22 个身体关节训练 Sapiens2

在 RW20000 的 308 通道模型上扩展为 **318 通道**。RoboMoCap 的 22 个身体关节里，12 个沿用现有身体通道，10 个分配专用通道。训练标签直接取官方 SMPL-X 关节在各眼原图里的投影，通道记录零起始索引。 [完整机器可读映射](evidence/joint_mapping.json)

## 22 个关节与输出通道

- 肩左、右为 `5 / 6`，肘左、右为 `7 / 8`，腕左、右为 `62 / 41`。
- 髋左、右为 `9 / 10`，膝左、右为 `11 / 12`，踝左、右为 `13 / 14`。
- 骨盆中心为 `308`，三段脊柱 `spine1–3` 为 `309–311`。
- 左、右 SMPL-X 足关节为 `312 / 313`，SMPL-X 颈为 `314`。
- 左、右锁骨为 `315 / 316`，SMPL-X 头为 `317`。

原 Sapiens2 的 `neck` 通道 69 保留原定义。新通道 314 专用于 SMPL-X 颈关节。SMPL-X 足关节使用自身的通道，原有大脚趾、小脚趾和脚跟通道沿用各自的表面点定义。复用的 12 个通道沿用关节名称和左右索引，微调的目标坐标来自 RoboMoCap 的骨架定义。 [SMPL-X 关节](https://github.com/vchoutas/smplx/blob/main/smplx/joint_names.py#L19-L41) · [Sapiens2 通道](https://github.com/facebookresearch/sapiens2/blob/7e5bae88456ac418ff0e58e74106c9fe192055d4/sapiens/pose/configs/_base_/keypoints308.py) · [原 RW 训练映射](https://github.com/cdh290718-oss/DownSight/blob/main/runs/2026-11-16_sapiens-unrealego-audit/evidence/audit.json)

## 生成二维标签

1. 用发布时钟匹配图像与有效动捕帧。按受试者的 SMPL-X 模板、体型参数、姿态和平移重建官方三维关节，再通过每眼的逐帧相机位姿、内参与畸变投到原图。
2. 每眼保留源图坐标和逐点权重。只有身体和相机标注有效、点落在鱼眼模型的有效投影范围且位于图内时才赋予训练权重。画内自遮挡另外记录，只有可靠的可见性来源才赋可见状态。原图到热图的坐标变换沿用图像预处理。
3. 用已有三秒 90 对做接入检查，逐眼叠加 22 个点并统计它们的有效入画率。重点检查颈、`spine3`、骨盆和头。历史 official22 拟合曾为画外头点构造坐标。训练数据从官方三维关节按物理相机模型重投影，画外头点权重为零。 [标注方法](https://arxiv.org/html/2611.10994#S4.SS4) · [三秒取帧记录](../2026-12-08_robomocap_10h_3s/report.md) · [历史头点处理](../2026-12-10_robomocap_official22_torso_explanation/report.md)

## 接入训练并验证

1. 先按原 308 通道结构加载 RW20000，再扩展热图输出层，复制原 308 个输出通道的权重和偏置，只初始化末尾 10 个通道。标签、热图权重、解码和翻转元数据共同使用通道映射。水平翻转时交换新增的左右足和锁骨，头、颈、脊柱和骨盆保持自己的通道。
2. 先检查同一输入下扩展前后的前 308 通道输出、单批训练的有限损失，以及没有标签的通道权重是否为零。按有效点归一化热图损失。正式训练按受试者划分独立验证和测试，从留出的数据上报告逐点二维误差、有效样本数和 12 个原关节点的变化。
3. 在相同数据划分和拟合设置下比较 RoboMoCap 微调 12 点和 22 点。用模型检测到的二维点驱动 v10h，报告原 12 点与全 22 点的三维误差，并单看颈、`spine3`、骨盆与胸廓朝向。画内的上胸关节能约束位置，胸廓朝向的效果通过三维拟合比较。 [Sapiens2 训练入口](https://github.com/facebookresearch/sapiens2/blob/7e5bae88456ac418ff0e58e74106c9fe192055d4/docs/train/POSE.md) · [RW20000 损失与旧通道数](https://github.com/cdh290718-oss/DownSight/blob/main/runs/2026-11-17_rw-a20000-training/code/train.py#L132-L139)

已有 official22 实验提供了使用官方投影拟合胸腹姿态的对照。它的身体输入直接来自评分参考，正式的 22 点检测精度和下游收益要由独立留出的预测评估确认。新方案仍待实际核对 22 点入画率和运行训练。 [official22 胸腹对照](../2026-12-10_robomocap_official22_torso_explanation/report.md)
