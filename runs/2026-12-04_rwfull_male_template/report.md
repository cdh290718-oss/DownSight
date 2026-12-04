# RWfull 验证的 SMPL-X 男性均值模板对照

这批 200 对双目图来自 UnrealEgo-RW 验证集的 S3、S5、S13、S15，各 50 对。冻结验证清单、原始分割文件和本地官方姿态格式中未找到对应被试的性别标签。官方公开元数据列出图像、相机和姿态字段。因此，这组实验只能比较模板在这批样本上的表现。 [官方 UnrealEgo-RW 元数据](https://unrealego.mpi-inf.mpg.de/) · [样本和输入校验](evidence/inputs.json)

男性均值组使用 `SMPLX_MALE.npz`，`betas` 固定全零。中性均值组沿用之前的 RWfull 基准。两组复用相同的左右图像、RWfull 二维检测、画内掩码和双目标定。DV3 使用原官方 Head 锚点，DV10h 使用原双肩估计的 Head 锚点。男性组用男性模型计算关节与网格，DV10h 按新身体的腕点重新匹配 WiLoR，再运行前臂候选和正式肩臂选解。 [中性组配对基准](../2026-12-04_rwfull_validation/report.md) · [模型和相机摘要](evidence/inputs.json)

基线提交 `b98f591367be5deecd509323bc1be5e454ed72bc`。本轮使用新增源码和既有归档求解器，工作树另有既有无关改动。用于评估的身体关节真值在最后评分时读取，计算左相机坐标下 12 个身体关节的 MPJPE 和逐对相似对齐后的 PA-MPJPE。

## 复跑

在仓库根目录使用开发机已有的 EgoSMPLX 和 WiLoR 环境。`$OUTPUT` 指向新的仓库内输出目录。若身体首轮出现缺少可行检查点的样本，对该样本执行 `retry` 再继续后处理。

```bash
mkdir -p "$OUTPUT/cache" "$OUTPUT/tmp"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$OUTPUT/tmp" XDG_CACHE_HOME="$OUTPUT/cache"
export MPLCONFIGDIR="$OUTPUT/cache" NUMBA_CACHE_DIR="$OUTPUT/cache/numba"
export YOLO_CONFIG_DIR="$OUTPUT/cache" TORCH_HOME="$OUTPUT/cache"
run=runs/2026-12-04_rwfull_male_template/run.py
"$BODY_PYTHON" -Bu "$run" body "$OUTPUT"
"$BODY_PYTHON" -Bu "$run" retry "$OUTPUT"
"$BODY_PYTHON" -Bu "$run" postprocess "$OUTPUT"
"$BODY_PYTHON" -Bu "$run" select "$OUTPUT"
"$BODY_PYTHON" -Bu "$run" score "$OUTPUT"
```

DV3 参数在 `dv3/<shard>/selected.npz`，重试产物在 `retry/dv3/`。DV10h 参数在 `selected/<pair>.npz`，`model.json` 记录重建用的男性模型和零 `betas`。权重和结果数据留在开发机的各原始位置，复跑所需的模型和样本摘要见证据。[资源身份](evidence/inputs.json)

## 配对结果

四组均覆盖同一批 200 对。误差单位为 mm，越低越好。

| 方法 | 中性 MPJPE | 男性 MPJPE | 中性 PA-MPJPE | 男性 PA-MPJPE |
| --- | ---: | ---: | ---: | ---: |
| DV3 | 59.72 | 59.63 | 42.52 | 46.00 |
| DV10h | 56.98 | 62.75 | 37.42 | 47.13 |

对 DV3，男性均值使 MPJPE 下降 0.09 mm、PA-MPJPE 上升 3.47 mm。对 DV10h，MPJPE 上升 5.77 mm、PA-MPJPE 上升 9.72 mm。结果来自四位性别未知的被试，比较的是这批样本上的模板选择。 [逐对、分被试指标及网格重载核对](evidence/results.json)

全部身体拟合首轮均得到可行结果。DV10h 各分片正常退出，回退姿态也参与评分。男性层回读与导出的关节坐标逐项一致。评分预检曾因后端把模型标识写为 `MALE` 而触发大小写断言，修正检查后从同一批拟合结果完成评分。正式 DV10h 版本指纹与仓库单元测试通过。 [命令、预检和退出状态](evidence/execution.json)

## 推送前自检

检查工作区、暂存内容、待推提交及远端基线。发布范围为本轮源码、报告及文本证据，每个文件小于 50 MB。开发机路径使用占位符。图像、模型、数组、完整原始结果、凭据、完整运行日志与补丁保存在开发机。检查范围为本轮增量。 [自检记录](evidence/prepush.json)
