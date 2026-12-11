# RoboMoCap Sapiens2 22 点首轮训练恢复

上一轮的 220 个文件全部通过下载校验。后台在抽帧阶段退出，正式训练和测试尚未开始。测试会话 `LM24/session_016` 在原 10 ms 双目同步门槛内有 121 个有效双目对，原脚本要求每会话精确抽 125 对，因此触发断言。该会话通过同步的帧仍具备两眼标定、动捕和有效投影。[失败与恢复证据](evidence/verification.json)

保留该会话全部 121 对。少的 4 对按原标签筛选条件从同一位测试受试者已下载的另外两个会话各补 2 对。已准备的 35 个会话的 4,375 对继续复用。训练、验证、测试仍为 3,000、750、750 对，受试者级隔离与同步门槛沿用原方案。测试集中该受试者的总对数与原计划一致，三个动作会话的配额有所变化。[配额与清单摘要](evidence/verification.json)

正式训练从 RW20000 开始，执行既定两阶段策略。验证与最终测试由同一后台任务计算原图像素 2D RMSE，最终测试写出 `test_rmse.json`。恢复输出位置为 `outputs/robomocap_sapiens2_22_training_recovery_20261211/`。后台在独立 tmux 会话中运行，发布时已确认第 1 轮完成 50/1500 步。训练、验证和测试样本均无有效 Head 标签，该点的 RMSE 记为缺失。[运行状态与证据](evidence/verification.json)

## 复跑与发布

开发机工作树在 `4c427579a03f017324cc2ed905f6550b7b67620d`，包含本轮文件和已有改动。公开基线为 `2926fbd51e49929d2c6d06584f427d50c79b4c34`。恢复依赖原运行目录中的已校验下载、抽帧缓存及既有模型环境。[执行记录](evidence/verification.json)

```bash
bash runs/2026-12-11_robomocap_sapiens2_22_recovery/job.sh outputs/robomocap_sapiens2_22_recovery_replay
```

推送前核对工作区、独立暂存区、出站提交与远端。增量包括恢复源码、文档和派生核验，文件均小于 50 MB。发布内容通过开发机绝对路径、禁传数据、权重、视频、数组、环境文件、凭据、完整 provenance 和 patch 检查。
