# RW20000 在 RoboMoCap 微调前的 2D RMSE

从 RW20000 加载模型，复用首轮训练的 318 通道初始化和评估函数。原有 12 点保留 RW20000 的权重，新增 10 个通道使用训练配置中的随机初值。整个评估没有更新权重。验证集和测试集各有 1,500 张单目图，沿用恢复后的受试者划分和有效点掩码。RMSE 使用原图像素中的二维欧氏距离。[运行记录及逐点结果](evidence/baseline_rmse.json)

| 微调前的评估范围 | 验证 RMSE（px） | 测试 RMSE（px） | 验证有效点数 | 测试有效点数 |
| --- | ---: | ---: | ---: | ---: |
| 原有 12 点 | 54.55 | 61.28 | 17,499 | 17,321 |
| 随机初始化的新增通道 | 1,347.73 | 1,349.79 | 12,653 | 12,205 |
| 原有点与随机初始化新增点合计 | 874.04 | 869.10 | 30,152 | 29,526 |

Head 在两组的有效标签数都为零，逐点 RMSE 记为缺失。扩展输出的合计受随机通道误差影响。衡量已有关键点的变化应使用相同的原有 12 点。其验证 RMSE 从微调前的 54.55 px 降到第 3 轮的 34.36 px，下降 37.0%。[微调前结果](evidence/baseline_rmse.json) [第 3 轮验证结果](evidence/validation_reference.json)

## 复跑与发布

运行时工作树位于 `4c427579a03f017324cc2ed905f6550b7b67620d` 并包含本轮及已有改动，评估协议与初始化脚本的哈希与公开基线 `e27719ad07a953305bc83286e026cc165bce1f93` 一致。数据清单、映射、权重和源码哈希见运行记录。[运行记录](evidence/baseline_rmse.json)

从仓库根目录使用 `stereo-hand-fusion` 环境和既有模型资产运行。

```bash
PYTHONPATH="$PWD" EPOCH0_GPU_MEMORY_FRACTION=0.31 python -Bu \
  runs/2026-12-11_robomocap_sapiens2_22_epoch0/evaluate.py \
  outputs/robomocap_sapiens2_22_training_recovery_20261211 \
  outputs/robomocap_sapiens2_22_epoch0_replay
```

发布检查覆盖工作区、本轮独立暂存区、出站提交和远端。每个发布文件均小于 50 MB。提交仅含评估源码、报告和摘要指标。文件通过数据集、权重、视频、数组、凭据、环境文件、本机绝对路径及完整 provenance 和 patch 检查。
