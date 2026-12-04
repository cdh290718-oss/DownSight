# 黄金 D v3 接入 EgoSMPLX 初值

EgoSMPLX 完成左眼推理后，将该帧的 SMPL-X `body_pose` 和 `betas` 交给 DV3。身体局部旋转作为 Adam 起点，体型固定为同一帧的预测值。根朝向沿用双目肩髋初始化，并据此重新平移个体模板，让 Head 对准原 DV3 锚点。初值遵循 DV3 的角度上限、脚部和颈头锁定。随后执行原双目损失的 20,000 步 Adam 拟合、腕部搜索及四肢和躯干候选选解。候选搜索在同一预测体型上运行，最终分数包含原目标中的体型先验。 [初值、模型和归档核验](evidence/verification.json)

## 运行入口

使用已配置的 EgoSMPLX Python 环境，在仓库根目录运行以下命令。清单内的相对路径以清单所在目录为基准。输出目录需要尚未存在。

```bash
PYTHONPATH="$PWD" "$BODY_PYTHON" -Bu \
  runs/2026-12-04_dv3_egosmplx_init/fit.py "$INPUT_MANIFEST" "$OUTPUT_DIR"
```

- `cameras` 放入左、右相机 JSON 路径。`items` 的每一项提供 `dv3`、`images` 与 `prediction`。
- `dv3` 是普通 DV3 `prepared.json` 内的一条记录，包含 `pair`、`condition: "baseline"`、`points`、`inputs`、`head_position` 和 `initial_body_rotation`。`images` 按左、右顺序提供原图。
- `prediction` 提供左图对应的 EgoSMPLX `_smplx.npz` 路径 `file`、该文件的 `sha256` 及左原图的 `image_sha256`。入口会校验预测和左图摘要。
- `selected.npz` 沿用 DV3 的 `body_pose`、`delta`、`translation`、`global0` 和 `betas`，通过 `selection.json` 的 `index` 查找对应样本与选解状态。`initialization.json` 记录身体旋转截断与头部对齐。
- 遇到 `no feasible checkpoint` 时，可把受影响的帧送入新输出目录，附加 `--positive-depth-start` 重试。该选项在 Head 对齐后沿左相机 Z 轴移动初值，让两眼观测关节的初始深度至少达到 10 mm，并记录实际偏移。 [正深度重试的既有实现](../2026-11-29_v3_midshoulder_head100/depth_retry.py)

在本机复用原 RWfull 验证产物时，可用 `predict_validation.py <OUTPUT>/network` 生成左眼预测，用 `validate.py fit <OUTPUT>` 批量拟合。若有样本缺少可行检查点，用 `validate.py retry <OUTPUT>` 重试，然后执行 `validate.py score <OUTPUT>`。本轮输入、原始预测和可重载参数保存在 `<REPO>/outputs/dv3_egosmplx_init_20261204/`，外部权重与数据沿用开发机现有访问条件。 [预测命令、模型和逐图摘要](evidence/prediction.json) · [验证输入摘要](evidence/inputs.json)

## 验证范围

复用截图中的 RWfull 验证集、双目二维检测、原相机、官方 Head 和画内掩码。原 DV3 对照与此前发布的同一批结果逐对配对。指标是左相机坐标的 12 关节 MPJPE 和逐对相似对齐后的 PA-MPJPE，单位为 mm。真值只用于选解完成后的评分。本轮基线为 `294b05886ce0ecacd934d7bc1cf6574e9cb6b5a3`，各阶段使用本轮新增源码和已有归档方法，工作树已有一项无关的跟踪改动和其他未跟踪文件。 [原 RWfull 验证](../2026-12-04_rwfull_validation/report.md) · [代码和输入校验](evidence/verification.json)

## 配对结果

| 方法 | 覆盖 | MPJPE ↓ | PA-MPJPE ↓ |
| --- | ---: | ---: | ---: |
| RWfull + 原 DV3 | 200 / 200 | 59.72 | 42.52 |
| RWfull + EgoSMPLX 初值 + DV3 | 200 / 200 | 59.66 | 41.38 |

换初值后，MPJPE 平均下降 0.06 mm，99 对误差下降。PA-MPJPE 平均下降 1.15 mm，133 对误差下降。收益主要体现在对齐后的关节误差。本轮同时替换身体姿态和体型，无法从这次配对单独估计两者的贡献。 [逐对关节误差、分人物汇总及执行状态](evidence/results.json)

`val005` 和 `val146` 首轮没有满足双目正深度约束的检查点。重试将初始身体分别沿左相机 Z 轴推远 77.66 和 107.46 mm。两对采用第 0 步可行姿态作为候选搜索起点，均进入配对分数。`val005` 的 MPJPE 从 112.88 降到 77.48 mm，`val146` 从 118.27 降到 108.38 mm。  [首轮失败、重试和最终选解](evidence/results.json)

独立核对所有网络 `betas` 与局部姿态初值，验证 DV3 肩髋根朝向，复算各人体型下的 Adam 检查点目标。评分入口首次运行因归档模块同名导入退出，隔离导入后沿同一批拟合产物评分成功。仓库已有的 26 个单元测试通过，左图哈希不匹配的用例在创建拟合目录前被拦截。 [校验](evidence/verification.json) · [命令、退出状态和错误摘要](evidence/execution.json)

## 推送前自检

检查工作区、暂存文件、待推提交及远端基线。发布内容为本轮源码、报告及精简证据，每个文件小于 50 MB。原图、截图、权重、数据、数组、原始输出、凭据、完整运行记录与补丁留在本地；证据中的开发机路径用占位符替换。检查范围为本轮发布增量。 [自检记录](evidence/prepush.json)
