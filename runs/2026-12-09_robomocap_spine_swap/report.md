# RoboMoCap 第 216 帧的脊柱旋转对照

**单换三节脊柱旋转，仰头挺胸的轮廓就明显改变。** 在同一固定侧视里，胸部前缘相对骨盆沿前向分别后移 83.2 mm 和 52.8 mm，腹部前缘分别前移 7.4 mm 和 8.0 mm。前胸视觉突出和腹部前缘在这个样本中的反应不同。对照图保存在 `outputs/robomocap_spine_swap_20261209/robo0216_spine_swap.jpg`。[结果和图像摘要](evidence/results.json)

| 固定侧视中的前缘距骨盆 | 原姿态 | 换官方脊柱 | 差值 |
| --- | ---: | ---: | ---: |
| Sapiens2 点 v10h，胸部 | 212.2 mm | 129.0 mm | -83.2 mm |
| 官方二维点 v10h，胸部 | 174.4 mm | 121.5 mm | -52.8 mm |
| Sapiens2 点 v10h，腹部 | 120.8 mm | 128.2 mm | +7.4 mm |
| 官方二维点 v10h，腹部 | 116.9 mm | 124.9 mm | +8.0 mm |

两组的头部都从后仰变为前倾。肩和手臂随脊柱改变了全局朝向与位置，颈头、锁骨和手臂的局部参数继续使用原 v10h 结果。骨盆与下肢关节中心的最大变化为 0.0 mm。这次测出三节旋转的组合效应，结论限于第 216 帧约 2.23 秒。[参数和关节中心核验](evidence/results.json)

## 测量方法

固定各自的根朝向、平移、SMPL-X neutral 和零体型系数。只替换 `spine1`、`spine2`、`spine3` 的局部旋转，继承同帧其余参数。左右列使用同一官方动作的已发布展示坐标、地面、尺度和取景。胸腹顶点集合沿用先前诊断，在中性模板上固定。表中的前缘是对应区域相对于骨盆沿共同前向的第 95 百分位。沿各身体节段自身前向、以该节段的关节为原点计算时，胸部前缘得分分别增加 7.6 mm 和 9.2 mm。测量支持侧影变化，同时保留了局部曲面随姿态变化的信息。[对照代码](compare.py) · [上一轮胸腹测量](../2026-12-09_robomocap_silhouette_diagnosis/report.md)

## 复现与证据

执行工作树 HEAD 为 `4c427579a03f017324cc2ed905f6550b7b67620d`，含本轮新增文件及既有无关改动。归档对应发布基线 `bd47b02`，使用现有模型、原 v10h 姿态、官方二维点复跑姿态、官方动作文件与标定。二次执行修正了胸段轴线的命名并记录了肩腕移动，图像 SHA-256 一致。退出状态、输入摘要及资源 SHA-256 记录在证据目录。[执行与复跑核验](evidence/execution.json)

在仓库根目录执行。需要已有的 RoboMoCap 开发机归档、EgoSMPLX 环境及授权加载的 SMPL-X 模型。

```bash
out="$PWD/outputs/robomocap_spine_swap_replay"
mkdir -p "$out/tmp" "$out/cache"
py=$(python -Bc "import json;print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$out/tmp" MPLCONFIGDIR="$out/cache" XDG_CACHE_HOME="$out/cache" NUMBA_CACHE_DIR="$out/cache"
"$py" -Bu runs/2026-12-09_robomocap_spine_swap/compare.py "$out"
```

## 推送前自检

在独立暂存区核对开发机工作区、暂存项、出站提交和远端基线。公开增量为本轮代码、报告及脱敏数值，文件均小于 50 MB。模型、数据、视频、数组、渲染图、完整运行输出、凭据、环境文件、完整 provenance 和 patch 均在发布增量之外。路径以仓库相对路径或占位符表示。
