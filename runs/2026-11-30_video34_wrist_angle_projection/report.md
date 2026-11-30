# Video 003、004 · 分色网格与 12 点双目投影

使用 90° 腕向门限实验的二十对同步帧。每张对照图左列是 cam3，右列是 cam4。上排是应用腕向门限前，下排是应用门限后。每眼保留 1280 × 720 原图区域。

- **Mesh 图**。蓝色是其余身体，紫色是头，橙色是人物左手，绿色是人物右手。回读两轮 OBJ，按每眼标定做鱼眼射线遮挡排序。投影处理模型自身遮挡，图中实体桌面保留为照片背景。视野里没有可见网格的部位不显示对应色块。
- **12 点图**。青色叉号是同一套 RW20000 自动检测。上排橙圈和下排绿圈是相应阶段的模型投影。每眼标出左右肩、肘、腕、髋、膝、踝。线段连接检测点和模型点。一共核对 480 个投影观测，前后最大像素位移为 0 px。腕向门限影响手部表面朝向，12 点里的腕中心仍在相同位置。 [逐点坐标](evidence/results.json)

## Video 003

[查看回退后 Mesh 总览](assets/video003_mesh_gallery.jpg)

| 帧 | 分色 Mesh 前后 | 12 点前后 |
|---|---|---|
| 001 | [查看](assets/v003_01_mesh.jpg) | [查看](assets/v003_01_points_before_after.jpg) |
| 002 | [查看](assets/v003_02_mesh.jpg) | [查看](assets/v003_02_points_before_after.jpg) |
| 003 | [查看](assets/v003_03_mesh.jpg) | [查看](assets/v003_03_points_before_after.jpg) |
| 004 | [查看](assets/v003_04_mesh.jpg) | [查看](assets/v003_04_points_before_after.jpg) |
| 005 | [查看](assets/v003_05_mesh.jpg) | [查看](assets/v003_05_points_before_after.jpg) |
| 006 | [查看](assets/v003_06_mesh.jpg) | [查看](assets/v003_06_points_before_after.jpg) |
| 007 | [查看](assets/v003_07_mesh.jpg) | [查看](assets/v003_07_points_before_after.jpg) |
| 008 | [查看](assets/v003_08_mesh.jpg) | [查看](assets/v003_08_points_before_after.jpg) |
| 009 | [查看](assets/v003_09_mesh.jpg) | [查看](assets/v003_09_points_before_after.jpg) |
| 010 | [查看](assets/v003_10_mesh.jpg) | [查看](assets/v003_10_points_before_after.jpg) |

## Video 004

[查看回退后 Mesh 总览](assets/video004_mesh_gallery.jpg)

| 帧 | 分色 Mesh 前后 | 12 点前后 |
|---|---|---|
| 001 | [查看](assets/v004_01_mesh.jpg) | [查看](assets/v004_01_points_before_after.jpg) |
| 002 | [查看](assets/v004_02_mesh.jpg) | [查看](assets/v004_02_points_before_after.jpg) |
| 003 | [查看](assets/v004_03_mesh.jpg) | [查看](assets/v004_03_points_before_after.jpg) |
| 004 | [查看](assets/v004_04_mesh.jpg) | [查看](assets/v004_04_points_before_after.jpg) |
| 005 | [查看](assets/v004_05_mesh.jpg) | [查看](assets/v004_05_points_before_after.jpg) |
| 006 | [查看](assets/v004_06_mesh.jpg) | [查看](assets/v004_06_points_before_after.jpg) |
| 007 | [查看](assets/v004_07_mesh.jpg) | [查看](assets/v004_07_points_before_after.jpg) |
| 008 | [查看](assets/v004_08_mesh.jpg) | [查看](assets/v004_08_points_before_after.jpg) |
| 009 | [查看](assets/v004_09_mesh.jpg) | [查看](assets/v004_09_points_before_after.jpg) |
| 010 | [查看](assets/v004_10_mesh.jpg) | [查看](assets/v004_10_points_before_after.jpg) |

## 复现与核验

五对的两份 OBJ 顶点有变化，其余帧使用同一投影结果。逐帧记录了原图和两个 OBJ 的哈希、可见部位像素数、12 点二维坐标及图像哈希。开发机归档为 `outputs/video34_wrist_angle_projection_20261130/video34_projection_gallery.zip`，含四十张逐帧图。 [投影证据](evidence/results.json)

执行基线 `aee18fc3380ca335e45d280c918abf3646b30192`，工作树含本轮文件及其他既有改动。使用 CPU 运行 `bash runs/2026-11-30_video34_wrist_angle_projection/run.sh`。公开图是请求的着色叠加及标记图。源图片、原视频、OBJ、模型和本地日志保留在开发机。证据使用仓库相对路径。 [执行记录](evidence/execution.json) · [推送检查](evidence/prepush.json)
