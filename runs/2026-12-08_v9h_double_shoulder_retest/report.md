# v9h 双肩组合复测

**完整复测 `val142` 的双肩组合阶段后，试验版进程 CPU 时间减少 8.5%，墙钟时间增加 41.7%。** 两版选中同一个修复姿态，姿态 SHA-256 与归档一致。[原始计时与校验](evidence/results.json)

| 双肩组合阶段 | 正式 CPU 选择器 | 归档试验选择器 |
| --- | ---: | ---: |
| 墙钟时间 | 543.97 秒 | 770.60 秒 |
| 进程 CPU 时间 | 825.64 秒 | 755.49 秒 |
| 检查组合数 | 5,761 | 5,761 |
| 按面片复查提前淘汰 | — | 968 |
| 最终状态 | `repaired` | `repaired` |

两版的左右候选分别为 235 和 131 个。两版粗修骨轴角、最终姿态 SHA-256、最终网格相交计数及逐关节误差一致。该样本 12 关节 PA-MPJPE 为 36.24 mm，非 PA MPJPE 为 87.01 mm，与冻结记录一致。[结果与输入摘要](evidence/results.json)

在已检查 4,095 至 5,631 个组合的区间，试验版耗用 223.17 秒进程 CPU 时间，接近原版的 216.72 秒，实际等待 402.05 秒，原版为 142.89 秒。试验版后段的一次采样记录到 35 个近期启动且仍在消耗 CPU 的其他 Python 进程。两版顺序执行，本次记录支持该帧试验版减少 CPU 时间。墙钟差异含共享主机条件的变化。结论范围限于这一帧的一次配对。[分段计时](evidence/results.json) · [匿名进程采样](evidence/host_snapshot.json)

## 计时范围与输入

选用冻结 UnrealEgo-RW 验证样本 `val142`。复用归档的 v7 身体、双目观测、标定和左右 WiLoR 结果。先用正式选择器生成左右单肩候选，再让两份选择器对同一批候选执行原有组合搜索。两版在同一 CPU 进程顺序运行，各计一次，顺序为原版、试验版。计时从组合搜索前开始，止于准备进入细化时。身体拟合、前臂候选生成、单肩搜索和细化均在计时区间外。后端初始化后 PyTorch 设为两线程，CUDA 关闭。[驱动源码](retest.py) · [上轮批量计时](../../runss/2026-12-03_v9h_validation_speed/report.md)

执行基线为 `f7a51ede24105127060ef9b68866bca4507eb8b0`。执行时工作树含本轮新增驱动和已有无关改动，正式选择器与归档试验选择器按各自公开文件运行。使用既有 EgoSMPLX 后端和授权开发机上的 SMPL-X neutral 模型文件，体型取冻结归档的均值体型。WiLoR 使用已归档推理产物。冻结资源访问方式见上轮记录。[冻结输入记录](../../runss/2026-12-03_v9h_cpu_validation200/evidence/inputs.json)

## 复测命令

在仓库根目录执行。归档 `outputs/v9h_cpu_validation200_20261203` 和 `outputs/v9h_validation_speed/batch` 供输入和结果比对使用。输出文件须为新路径。

```bash
set -o pipefail
out=outputs/v9h_double_shoulder_retest_20261208
mkdir -p "$out/cache" "$out/tmp"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$PWD/$out/tmp" NUMBA_CACHE_DIR="$PWD/$out/cache"
export XDG_CACHE_HOME="$PWD/$out/cache" MPLCONFIGDIR="$PWD/$out/cache"
retest_python=$(python -c "import json; print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
"$retest_python" -Bu runs/2026-12-08_v9h_double_shoulder_retest/retest.py "$out/results.json" 2>&1 | tee "$out/console.txt"
```

运行退出码为 0，程序保留了模型和库的警告摘要。路径脱敏使用 `<WORKSPACE>`、`<BODY_ENV>` 和 `<PYTORCH_BUILD>`。EgoSMPLX 后端无 Git 元数据，保留相关源码、配置和 SMPL-X neutral 权重的 SHA-256。正式发布清单校验通过。[运行命令、日志和资源摘要](evidence/execution.json)

## 推送前自检

检查开发机工作区、暂存变更、出站提交及远端基线。执行期间远端推进至 `a22f5ba3aa0f86704425312a7ac2693ec802e7e0`，新增文件与本轮复测无交集，正式和试验选择器的文件内容与执行基线一致。发布增量限于本轮报告、驱动和脱敏数值证据，每个文件小于 50 MB。权重、数据集、视频、数组、完整原始输出、凭据、环境文件、完整 provenance 和 patch 均在发布增量之外。
