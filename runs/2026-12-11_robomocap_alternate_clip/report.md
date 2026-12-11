# RoboMoCap 可用的三秒片段

已核验三段新的连续双目窗口，每段 90 对。下表时间基于 RoboMoCap 动捕时钟。窗口内逐眼原片均可解码，相机位姿和官方动捕标注有效，标定文件均已在本机。[逐帧索引、时间和资源摘要](evidence/verification.json)

| 会话 | 动作 | 时间窗 | 左眼帧号 |
| --- | --- | --- | --- |
| DR03/session_003 | 侧向失衡后跨步恢复 | 9.373–12.373 秒 | 280–369 |
| D03/session_013 | 下蹲起身 | 20.307–23.307 秒 | 605–694 |
| P35/session_022 | 原地踏步 | 39.540–42.540 秒 | 1185–1274 |

DR03/session_003 与此前 session_007 是同类动作的另一条录制。使用官方局部旋转、根朝向和骨盆轨迹在标准 neutral 零 β 模型上完成正侧面预览。固定视角并沿用原帧时间，成片 90 帧，完整解码通过。文件为 `outputs/robomocap_alternate_clip_20261211/robomocap_dr03_session003_official_preview.mp4`。[预览文件摘要和渲染核验](evidence/verification.json)

工作树 HEAD 为 `4c427579a03f017324cc2ed905f6550b7b67620d`，包含本轮新增源码及既有改动。使用现有身体环境和本地缓存，从仓库根目录设置 `PYTHONPATH` 后执行证据中的命令。[执行参数](evidence/verification.json)

推送前核对工作区、独立暂存区、出站提交和远端。提交仅含源码、文档和派生核验，文件均小于 50 MB。视频、图片、数据、权重、数组、凭据、环境文件、机器绝对路径、完整 provenance 和 patch 留在开发机。
