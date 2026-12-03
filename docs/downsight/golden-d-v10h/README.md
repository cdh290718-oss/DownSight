# 黄金 D v10h · 手臂选解、WiLoR 接手与肩部修复

黄金 D v10h（`golden-d-2d-v10h`，`h` 表示 hand）定版自 `6e9a865` 采用的正式 v9h CPU 实现。版本清单固定同一个选择器和上游版本。上一轮肩部拉伸提前筛查与跨候选相交面片复查保存在独立实验目录。[版本清单](../../../configs/golden_d.2d-v10h.json) · [CPU 选择器](../../../runss/2026-12-02_golden_d_v9h/fast_cpu.py) · [加速试验记录](../../../runss/2026-12-03_v9h_validation_speed/report.md)

## 架构

```mermaid
flowchart TD
    A["单帧双目身体关节"] --> B["v7 由双肩估计 Head，运行 v3 身体拟合"]
    B --> C["v8h 搜索手臂候选，按腕点匹配接入 WiLoR"]
    W["WiLoR 掌向与手指旋转"] --> C
    C -->|选中可行手臂候选| O["输出姿态与状态"]
    C -->|原身体接手作为回退| D["逐侧检查肩区穿插与折边"]
    D -->|双肩均未触发| O
    D -->|至少一侧触发| E["搜索骨轴旋转，检查肩、肘与全身碰撞"]
    E -->|无合格修复| O
    E -->|有合格修复| F["在合格解附近细化，优先较小局部腕角"]
    F --> O
```

1. **身体拟合。** 双目自动肩点三角化后取中点，结合肩髋初始化朝向推算 Head。原 v3 拟合使用估计 Head 与身体重投影，SMPL-X 使用标准体型（`betas=0`）。[v7 身体流程](../golden-d-v7/README.md)
2. **手臂选解与接手。** v8h 用双目肘轴、肩部表面和重投影筛选候选，匹配到 WiLoR 的手接入掌向与手指旋转。合格候选优先匹配手的平均局部腕角较小者，并检查整个人体、手内及手外的相交数。未匹配手沿用身体输出的局部腕指姿态。[v8h 候选与 WiLoR 匹配](../golden-d-v8h/README.md)
3. **回退姿态修复。** 一侧同时出现上臂与躯干相交、肩区深相交及超过 60° 的折边时触发。选择器搜索锁骨、上臂和前臂的骨轴旋转，用子关节补偿保留关节中心，接手前后检查肩区形变，并在左右组合上复核肘轴和全身自交。若有合格修复，在剩余相交最多的触发侧附近细化，并按局部腕角及几何评分选解。[肩部触发、搜索范围和选解细节](../golden-d-v9h/README.md)

| 状态 | 交付姿态 |
| --- | --- |
| `v8h_selected` | v8h 选中并已接手的候选 |
| `screen_pass` | 双肩均未触发修复的回退姿态 |
| `unresolved` | 搜索无合格修复时交付回退姿态 |
| `repaired` | 第一阶段合格修复 |
| `refined` | 通过细化检查的修复 |

## 接入与回放

部署在 v8h 完成选姿和接手之后。加载清单中的 `implementation`，调用 `fast_cpu.select(choice, v8h_pose, ...)`，传入同帧原身体、配置、相机、模型、匹配手侧以及 `mesh` 和 `attach` 回调。`choice=None` 表示回退，整数 `0` 是有效候选。返回最终姿态与逐帧记录。[参数绑定示例](../../../runss/2026-12-02_golden_d_v9h/replay.py)

在仓库根目录执行。清单检查仅依赖 Python 标准库，回放使用开发机上已有的 SMPL-X、冻结检测、标定、v8h 候选和 WiLoR 归档。

```bash
set -o pipefail
run=runss/2026-12-03_golden_d_v10h/run.sh
bash "$run" check
receipt=$(bash "$run" replay 277 | tail -n 1)
bash "$run" check "$receipt"
bash "$run" rw100 outputs/rw100_v10h --workers 16
```

Video 003 回放接受从 0 起数的帧号 0–289。底层回放在 `outputs/golden_d_v9h/` 新建逐帧目录，`v9h.npy` 即 v10h 本次交付的姿态。新增 `receipt_v10h.json` 记录版本、最终姿态与父回执的 SHA-256。当前公开参考帧为 274、276、277、278，可将这些帧的 v10h 回执交给 `check` 复核。正侧面图 `floor_views.jpg` 上排是 v8h，下排是最终姿态。RW100 入口按原评估口径生成逐帧候选、姿态摘要与误差对照，输出目录须为新目录。[实际回放与校验](../../../runss/2026-12-03_golden_d_v10h/report.md)

## 评估记录

| 冻结样本 | 12 关节 PA-MPJPE | 12 关节非 PA MPJPE | 来源 |
| --- | ---: | ---: | --- |
| UnrealEgo-RW 100 对 | 39.94 mm | 58.44 mm | [正式 CPU 回放](../../../runss/2026-12-03_v9h_cpu/report.md) |
| UnrealEgo-RW 验证 200 对 | 40.33 mm | 59.99 mm | [正式 CPU 选择器的验证批次](../../../runss/2026-12-03_v9h_cpu_validation200/report.md) |

PA 在每对做相似变换对齐后计算，非 PA 直接使用左相机坐标。两项指标评价身体关节中心。上述批次是同一实现的历史测量。v10h 本轮从已归档输入重新运行了四个 Video 003 参考帧。[定版报告与证据](../../../runss/2026-12-03_golden_d_v10h/report.md)
