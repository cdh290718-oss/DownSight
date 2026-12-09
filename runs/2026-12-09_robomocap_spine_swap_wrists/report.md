# 脊柱替换后的手腕位置与完整官方姿态

第 216 帧约 2.23 秒，官方二维点 v10h 单换脊柱后，左、右腕中心沿固定侧视前向分别后移 235.7 mm、230.2 mm。以各自骨盆为原点，与完整官方相比，替换后的两腕额外靠后 300.0 mm、274.8 mm。完整官方动作的左右腕位于骨盆后方 52.3 mm、20.0 mm。三列侧视图保存在 `outputs/robomocap_spine_swap_wrists_20261209/robo0216_wrist_reference.jpg`，青点为左腕，橙点为右腕。[逐项证据](evidence/results.json)

| 对完整官方姿态的三维误差，mm | 左腕 | 右腕 | 12 点 MPJPE |
| --- | ---: | ---: | ---: |
| Sapiens2 点 v10h | 89.5 | 100.6 | 104.3 |
| Sapiens2 点 v10h 换官方脊柱 | 471.2 | 222.7 | 188.7 |
| 官方二维点 v10h | 58.3 | 64.0 | 39.0 |
| 官方二维点 v10h 换官方脊柱 | 351.7 | 361.2 | 128.4 |

只换脊柱时，肩肘腕的局部旋转仍来自原拟合，骨架的父子变换让肩和整条手臂一起转动。两组的躯干轮廓有改善，同时腕点偏离，说明此次局部替换适合定位姿态影响。指标来自单帧，同一 neutral 零 β 身体和统一世界坐标中的关节中心。二维点复跑原报告使用官方个体体型重建关节，因此该报告的分数与这里的标准体型参考口径有差异。[脊柱替换实验](../2026-12-09_robomocap_spine_swap/report.md) · [完整官方标准体型对照](../2026-12-09_robomocap_official_pose_standard_shape/report.md)

## 复现与推送前自检

实际工作树为 `4c427579a03f017324cc2ed905f6550b7b67620d`，含本轮新增文件和既有无关改动。依照公开 `9172c7b` 的原姿态和脊柱替换摘要恢复该帧。执行中先修正归档模块同名导入冲突，随后以双方共有的身体关节索引处理不同末端关节数。最终渲染、摘要和误差核对通过。[执行证据](evidence/execution.json)

在具备开发机的 RoboMoCap、SMPL-X 和 v10h 归档的现有环境中，从仓库根目录执行。输出目录使用新路径。

```bash
out="$PWD/outputs/robomocap_spine_swap_wrists_replay"
mkdir -p "$out/tmp" "$out/cache"
py=$(python -Bc "import json;print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$out/tmp" MPLCONFIGDIR="$out/cache" XDG_CACHE_HOME="$out/cache" NUMBA_CACHE_DIR="$out/cache"
"$py" -Bu runs/2026-12-09_robomocap_spine_swap_wrists/measure.py "$out"
```

核对工作区、独立暂存区、出站提交和远端基线。发布增量限于本轮源码、报告、脱敏数值和执行证据，各文件小于 50 MB。权重、数据、视频、图像、数组、完整输出、凭据、环境文件、完整 provenance 和 patch 保存在其原有位置。报告及证据采用仓库相对路径和占位符。
