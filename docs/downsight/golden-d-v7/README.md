# 黄金 D v7 · 自动双肩 Head 与原 v3 身体拟合

**黄金 D v7（`golden-d-2d-v7`）是 DownSight 当前的单帧双目身体研究基线。** 每对同步双目图像共享一具 SMPL-X 人体。双肩中点和肩髋朝向给出估计 Head，原 v3 用它初始化平移并约束位置，再按原目标选择身体姿态。[固定清单](../../../configs/golden_d.2d-v7.json) · [冻结 100 对验证](../../../runs/2026-11-29_v3_midshoulder_head100/report.md)

## 架构

```mermaid
flowchart TD
    I["左右鱼眼图像和标定"]
    K["RW20000 双目身体检测"]
    S["左右肩分别三角化，取三维中点"]
    R["双肩双髋估计初始根朝向"]
    T["标准 SMPL-X 模板的肩中点到 Head 偏移"]
    H["估计 Head 等于肩中点加旋转后的模板偏移"]
    A["v3 双目身体重投影、Head 软约束与 Adam"]
    C["v3 腕深度、四肢及躯干候选"]
    O["最优可行的共享 SMPL-X 身体参数"]
    I --> K
    I --> S
    K --> S
    K --> R
    S --> H
    R --> H
    T --> H
    I --> A
    K --> A
    R --> A
    H --> A
    A --> C --> O
```

| 阶段 | 输入与计算 |
|---|---|
| 双目身体观测 | 左右肩、肘、腕、髋、膝和踝。内参使用现有鱼眼相机格式，外参将左相机米制坐标转换到右相机。 |
| 肩中点与根朝向 | 每个肩点由左右检测各自反投影为射线，在左相机系取两射线最近点的中点，再平均左右肩的三维位置。两肩都需要双目有效、正射线深度和稳定交会。根朝向沿用 v3 的肩髋初始化，射线不稳定时用肩髋重投影求朝向。 |
| Head 估计 | 在固定均值体型的模板上求肩中点到原生 Head 关节的向量，用初始根朝向旋转该向量，然后加到观测的三维肩中点。 |
| 身体拟合 | 标准体型，模板姿态起步，颈、头局部旋转固定。用三维 Head 对齐初始平移，之后以 15 mm 为距离尺度、0.01 为权重计算 Head 位置平方损失。身体仍用双目二维 Huber 重投影、原姿态先验和正深度条件，Adam 预算 20,000 步。 |
| 候选与输出 | 按原 v3 比较腕深度、四肢弯曲和根或上段脊柱的候选，按原目标选择可行解。输出左相机坐标系中的身体参数，手指沿用 v3 固定姿态。 |

[Head 和拟合入口](../../../runs/2026-11-29_golden_d_v7/method.py) · [原 v3 损失与候选](../golden-d-v3/README.md) · [v5 手部归档](../golden-d-v5/README.md)

v7 的方法范围是上述身体阶段。轮廓细化、WiLoR 手姿、持续肩髋方向损失和脊柱平滑属于各自的实验或版本。[肩髋方向实验](../../../runs/2026-11-29_rw100_v3_torso_direction/report.md) · [脊柱平滑实验](../../../runs/2026-11-29_rw100_v3_spine_smoothing/report.md)

## 参考评测

| 冻结 UnrealEgo-RW 100 对 | 身体 12 点 PA MPJPE | 身体 12 点非 PA MPJPE | 身体 12 点三维 RMSE |
|---|---:|---:|---:|
| 原 v3，官方 Head | 41.22 mm | 58.73 mm | 71.41 mm |
| **黄金 D v7，自动双肩 Head** | **40.21 mm** | **59.42 mm** | **73.58 mm** |

估计的输入 Head 到官方 Head 的平均距离为 61.92 mm，P90 为 99.38 mm。PA 在 12 点相似对齐后计算，非 PA 和三维 RMSE 在原左相机系计算。冻结集的会话外参和画内掩码沿用原评测中标注辅助的输入。运行入口接受调用方提供的检测、标定和有效标志，Head 由这些观测计算。[逐帧结果](../../../runs/2026-11-29_v3_midshoulder_head100/evidence/results.json) · [v7 定版核验](../../../runs/2026-11-29_golden_d_v7/report.md)

## 运行与回放

输入以检测完成为起点。使用现有开发环境及本地模型路径文件 `outputs/initialization_ablation_20261109/model_paths.json`，其中记录身体 Python、外部 EgoSMPLX 目录和配置。固定的 RW20000 检测器与相机来源见[检测器资源](../../../runs/2026-11-18_rw20000_frozen200/evidence/checkpoints.json)及[冻结输入哈希](../../../runs/2026-11-29_v3_midshoulder_head100/evidence/inputs.json)。

输入 JSON 含 `cameras` 和 `items`。相机路径及每帧的图像路径可以是绝对路径，也可以相对输入 JSON。两眼顺序为左、右。

| 字段 | 内容 |
|---|---|
| `cameras` | 两份标定 JSON。各自的 `input_adapter` 给出原图像素转换到拟合像素的缩放和偏移。 |
| `items[].pair` | 唯一帧对 ID。 |
| `items[].left_to_right` | 以米为平移单位的 4×4 刚体变换。 |
| `items[].images` | 左右原鱼眼 RGB 文件，用于沿用 v3 腕候选的输入接口。 |
| `items[].points` | 左右侧各六个关节，名称为 `L_` 或 `R_` 后接 `Shoulder`、`Elbow`、`Wrist`、`Hip`、`Knee`、`Ankle`。每点含 `name`、`xy` 和 `valid`。位置是拟合像素中的两组 `[x,y]`，掩码含两个布尔值。无效视图仍提供有限数值占位。 |

双肩观测缺失或三角化退化时，入口报出对应帧。输出目录必须是新目录。运行写入 Head 和根朝向准备结果、Adam 检查点、最终 `selected.npz` 及标明每帧选解状态和参数索引的 `selection.json`。存在无法取得可行检查点的帧时退出码为 2，已经取得的可行选解仍会写出。

每个成功选解同时生成脚底对齐的正、侧面对照图，见输出目录中的 `floor_views/` 和帧对索引 `floor_views.json`。[展示说明](../GOLDEN_D_2D_zh.md#默认正侧面展示)

```bash
run=runs/2026-11-29_golden_d_v7
bash "$run/run.sh" replay check
bash "$run/run.sh" method path/to/input.json outputs/v7_new_pair
```

在开发机已有归档数据的情况下可独立复跑冻结评测。读取的是冻结自动二维观测、会话标定和双目原图，官方三维坐标在最后一项评分才使用。回放使用新输出目录，归档姿态用于核验。

```bash
run=runs/2026-11-29_golden_d_v7
out=outputs/golden_d_v7_rw100_replay
bash "$run/run.sh" replay prepare --out "$out"
for i in {0..7}; do
  bash "$run/run.sh" method "$out/input_$i.json" "$out/$i"
done
bash "$run/run.sh" replay verify --out "$out"
```
