# RoboMoCap 左右腕与官方发布版本核对

上一版肘部修复使用早期官方快照的 DR03/session_007。它改善了肘部形状、保留了该快照的掌向，而当时该片段的两手手指姿态都是零。当前发布的同序列带有新的腕部校准和已注册手指姿态。在相同的 90 帧里，新旧腕部世界旋转的夹角中位数为左 127.27°、右 180.00°。当前版左右手各 90 帧都有非零手指姿态，其中左手 26 帧、右手 72 帧记为接受的观测样本，其余为官方插值。[逐帧与汇总核验](evidence/verification.json) · [当前官方元数据](https://huggingface.co/datasets/BitRobot/robomocap/resolve/9f8bd3fef17c236fd6521e47dd7ba909d76bbe9d/actions/dynamic_recovery/DR03/session_007/meta.json) · [上一版肘部修复](../2026-12-09_robomocap_official_elbow_video/report.md)

按 SMPL-X 前向运动学重建官方体型的左右腕，再逐帧对照两个版本输出的腕标架。每个版本、每只手的全部 90 帧均匹配同侧。同侧距离最大低于 0.001 mm，交叉距离中位数约 691 mm。显示变换的行列式为 +1。单独的图像手追踪包也作了交叉核对。最邻近时刻有有效检测的左 85 帧、右 83 帧全部更接近同侧腕。这项检查用来验证左右身份，手追踪的距离和手指插值仍可能带有误差。[逐帧距离与旋转](evidence/wrist_frames.json)

当前版本的官方说明是左手用原生左 MANO，手指参数为绝对轴角，使用 `flat_hand_mean=True`。SMPL-X 腕向取当前身体文件已校准的值。官网互动入口加载的是 HH03 行走中交接，本轮是 DR03/session_007。官网视频所用版本需要针对具体展示逐条核对。[官网互动示例](https://bitrobot-foundation.github.io/robomocap/#interactive) · [官网加载脚本](https://bitrobot-foundation.github.io/robomocap/viewer.js) · [官方配准说明](https://github.com/MAGICLAB-NUS/RoboMoCap/tree/main/robomocap/hands)

输出标准体型、官网发布的参与者拟合体型，以及与上一版肘部修复的同步正侧面对照。当前两版直接用发布的身体与手指姿态，显示以固定正侧机位及固定地面为准。拟合体型使用一个全片统一的地面高度调整。标准体型下当前左右肘截面等效直径中位数为 80.2、81.9 mm；早期快照同体型未经修复时为 28.8、26.6 mm。当前文件已经大幅改善该片段的肘截面，无需沿用旧快照的手工旋转重分配。[当前核验](evidence/verification.json) · [早期同体型截面](../2026-12-09_robomocap_official_elbow_video/evidence/verification.json)

三段视频均为 3 秒、90 帧，验证了全部帧时间戳并完整解码。成片保存在开发机的 `outputs/robomocap_wrist_convention_check_20261209/`。以 [run.sh](run.sh) 运行，使用上轮冻结输入、上轮对照帧、现有 SMPL-X 权重和当前官网下载的同序列元数据与运动包。当前输入的下载地址与版本固定在脚本里，校验哈希、成片哈希和逐帧测量见 [evidence](evidence/)。

GitHub 基线为 `ff22a2967bbf483bbda9a330e696de1264cb85dc`，开发机实际 HEAD 为 `4c427579a03f017324cc2ed905f6550b7b67620d`。本轮使用工作树的新脚本，执行所引用的公共脚本已和远端基线核对。工作树另有既有改动，发布用独立 Git 索引。

## 推送前自检

检查工作区、独立暂存区、出站差异及远端基线。增量限本轮代码、文档和派生证据，各文件小于 50 MB。公开记录使用仓库相对路径。模型、数据、原始数组、图片、成片、完整日志与 patch 留在开发机，增量未发现凭据或环境文件。
