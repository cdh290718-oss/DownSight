# RoboMoCap 官方人体标注和样本结构

固定核对 `BitRobot/robomocap` 发布版本 `0d61e3cec1b349f41471ed7be95207f986b261f6` 的 `actions/dynamic_recovery/DR03/session_007`。补取骨架、反光标记、头戴刚体与手部四份 NPZ。逐文件校验发布方的 LFS SHA-256，再与已下载的 SMPL-X、相机位姿和帧时间戳一同核对。 [样本文件](https://huggingface.co/datasets/BitRobot/robomocap/tree/0d61e3cec1b349f41471ed7be95207f986b261f6/actions/dynamic_recovery/DR03/session_007) · [实际 NPZ 字段、名称和形状](evidence/sample_schema.json)

## 人体标注

- `motions/markers.npz` 是 120 Hz 光学三维表面标记轨迹，`markers_m` 形状 `[15484, 53, 3]`，有 `visible` 和 `relabelled`。躯干的实测点包括 `C7`、`T10`、`CLAV`、`STRN`，另外有头部、双肩臂腕手、腰部、双膝、踝、足跟、跖骨和脚趾等身体表面标记。
- `motions/skeleton.npz` 是由光学动捕求解的 **23 节点 NOKOV 骨架**。位置为 `positions_m[15484,23,3]`，旋转存为 `quaternions_xyzw[15484,23,4]`。另有 `joint_names`、`parents`、`offsets_m`、`valid`。中轴是 `Hips, Spine, Spine1, Spine2, Spine3, Neck, Head`。左右上肢各有 `Shoulder, Arm, ForeArm, Hand`，左右下肢各有 `UpLeg, Leg, Foot, ToeBase`，带 `Left` 或 `Right` 前缀。
- `motions/smplx.npz` 是基于光学身体标记拟合的参数人体参考。该样本有 `body_pose[15484,21,3]`、根旋转 `global_orient`、模型平移 `transl`、骨盆位置 `pelvis`、16 个形状系数 `betas` 及有效掩码。身体模型生成 **22 个身体关节**，中轴为骨盆、三段脊柱、颈、头，左右各有髋、膝、踝、足、锁骨、肩、肘、腕。此前项目评分从中选了 12 个。 [论文标注方法](https://arxiv.org/html/2611.10994#S4.SS4) · [SMPL-X 关节顺序](https://github.com/vchoutas/smplx/blob/main/smplx/joint_names.py)
- `motions/hands_mano.npz` 含左右各 **21 个手关键点**。每只手包括腕与五指各四点，世界坐标数组形状为 `[3868,2,21,3]`。它来自多视角视觉估计，有 `detected`、`interpolated`、`usable` 等掩码。样本的 `smplx.npz` 中 `hands_observed` 为 false，仍可单独读取 MANO 发布结果。 [论文的手部标注说明](https://arxiv.org/html/2611.10994#S4.SS4)

## 目录和坐标

根目录包含 `actions/`、`calibration/`、`metadata/` 和 `objects/`。动作数据按 `动作族/动作代码/session_xxx` 分层。所查会话内包含 `videos/`、`motions/`、`cameras/`、`sensors/`、`raw/`、`scene/`、`meta.json` 和 `annotations.json`。视频含六路头戴、两路手腕及一路第三视角，帧时间戳单独存储。相机目录有光学配准位姿、SLAM 和标定相关文件。传感器目录是 IMU 与磁力计。原始文件有动捕 `Body0.bvh/CSV/TRC` 和 `Tracker0.csv/TRC`、设备传感记录及音频。动作 JSON 记录动作说明和分段时间。物体轨迹等可随会话任务变化。 [官方根目录](https://huggingface.co/datasets/BitRobot/robomocap/tree/main) · [样本目录](https://huggingface.co/datasets/BitRobot/robomocap/tree/0d61e3cec1b349f41471ed7be95207f986b261f6/actions/dynamic_recovery/DR03/session_007)

处理后的标记、骨架、SMPL-X 和配准相机共享以米计的右手 Z-up 世界坐标，视频与动捕使用各自帧时钟并发布同步时间戳。NOKOV 与 SMPL-X 的关节定义和树不同。 [同步及坐标](https://arxiv.org/html/2611.10994#S4.SS3)

## 推送前自检

- 通过。归档仅含报告和去识别的字段摘要，单文件小于 50 MB，无权重、数据、视频、数组文件或完整输出。
- 通过。无凭据、令牌或环境文件。
- 通过。无开发机路径或原始日志。
- 通过。无可识别受试者图像或个人信息。
- 通过。无完整 provenance 或 patch。
