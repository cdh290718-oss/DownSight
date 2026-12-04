# 黄金 D v10h 接入 EgoSMPLX 初值

同帧左眼 EgoSMPLX 预测的局部身体姿态启动 DV10h 的 v7 双目拟合，预测体型贯穿后续阶段。v7 按双肩估计 Head，并用肩髋初始化根朝向。随后以网络姿态为手臂重启的基准，叠加原有骨轴扰动。WiLoR 按本轮拟合得到的新腕点重新匹配。前臂候选及肩部筛查在个体体型的 SMPL-X 上运行，肩部终选调用正式 v10h CPU 实现。导出时保存预测的 `betas`，并用标准 SMPL-X 加该组 `betas` 回读核对网格。[正式 v10h](../../docs/downsight/golden-d-v10h/README.md) · [实现](post.py)

## 运行

在仓库根目录用已配置的 EgoSMPLX 环境执行。`<PREDICTIONS>` 是前一轮已配对的 EgoSMPLX 输出目录，`<OUTPUT>` 是本次输出目录。`body.py` 使用原 RWfull 验证结果中的 v7 双目拟合输入，逐对核对图像、预测文件及相机标定。后处理另用开发机已配置的 WiLoR 环境。

```bash
mkdir -p "$OUTPUT/cache" "$OUTPUT/tmp"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$OUTPUT/tmp" XDG_CACHE_HOME="$OUTPUT/cache"
export MPLCONFIGDIR="$OUTPUT/cache" NUMBA_CACHE_DIR="$OUTPUT/cache/numba"
export YOLO_CONFIG_DIR="$OUTPUT/cache" TORCH_HOME="$OUTPUT/cache"
"$BODY_PYTHON" -Bu runs/2026-12-04_dv10h_egosmplx_init/body.py "$PREDICTIONS" "$OUTPUT"
"$BODY_PYTHON" -Bu runs/2026-12-04_dv10h_egosmplx_init/validate.py postprocess "$OUTPUT"
"$BODY_PYTHON" -Bu runs/2026-12-04_dv10h_egosmplx_init/validate.py select "$OUTPUT"
"$BODY_PYTHON" -Bu runs/2026-12-04_dv10h_egosmplx_init/validate.py score "$OUTPUT"
```

`selected/<pair>.npz` 以 v10h 的姿态布局输出 `pose`、`global0` 和 `betas`，同时带左相机坐标的 `joints`。`pose` 依次存储身体局部旋转、根旋转增量、平移和左右手旋转。对应 JSON 记录 WiLoR 匹配、肩臂选解和重载核对。

## 输入与口径

基线为 `75d556b82d33117ba408813512b0202e9cd713d1`。运行使用本轮新增源文件及已提交的 DV3 网络初始化和 DV10h 归档代码，工作树另有既有无关改动。验证沿用原 RWfull 的图像、2D 检测、相机、画内掩码和评分真值。EgoSMPLX 推理复用上一轮已核配的 `snapshot_11.pth.tar` 输出。身体姿态和体型同时替换，分数反映组合改动。真值在最后评分阶段读取。 [RWfull DV10h 原报告](../2026-12-04_rwfull_validation/report.md) · [EgoSMPLX 预测证据](../2026-12-04_dv3_egosmplx_init/evidence/prediction.json)

## 配对结果

同一批 200 对全部完成，指标单位为 mm，按左相机坐标下的 12 个身体关节计算。PA 对每对做相似变换对齐。

| 方法 | MPJPE ↓ | PA-MPJPE ↓ |
| --- | ---: | ---: |
| RWfull + 原 DV10h | 56.98 | 37.42 |
| RWfull + EgoSMPLX 初值 + DV10h | 57.66 | 36.00 |

PA-MPJPE 下降 1.42 mm，142 对误差下降。相机坐标下的 MPJPE 上升 0.68 mm，100 对误差下降。200 对的最终 `betas` 均逐项等于网络预测。用标准 SMPL-X 和导出 `betas` 重建，网格和关节与选解期间的计算一致。 [逐对结果与重载检查](evidence/results.json) · [同姿态下的体型核对](evidence/shape_check.json)

两对身体首轮没有可行检查点，正深度重试后均进入 DV10h 选解与最终统计。WiLoR 匹配到双手的有 146 对、单手 39 对、无匹配 15 对。最终有 137 对交付 `unresolved` 回退姿态，原 DV10h 有 98 对，均保留在误差汇总中。现有单元测试和正式版本的文件校验通过。 [执行、重试和测试](evidence/execution.json) · [模型和输入摘要](evidence/inputs.json)

## 推送前自检

检查工作区、本轮暂存文件、待推提交与远端基线。发布文件限于本轮源码、报告及脱敏证据，每个文件小于 50 MB。权重、图像、数据、数组、完整预测、日志和补丁保存在开发机。发布证据用占位符表示机器路径。本次检查覆盖发布增量。 [自检记录](evidence/prepush.json)
