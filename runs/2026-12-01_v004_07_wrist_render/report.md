# Video 004 第 07 对修正细腕后的渲染

[全身 OBJ 正面和侧面对照](assets/v004_07_obj.jpg) · [双目原图网格投影](assets/v004_07_mesh.jpg) · [腕部放大图](../2026-12-01_v004_07_wrist_width/assets/wrist_comparison.jpg)

全身图上排为原 D v3 接入 WiLoR，下排为上一轮通过相交检查的腕部修正候选。左腕的局部扭转通过前臂 −90° 的补偿调整，腕中心和掌向保持一致。已导出并回读修正 OBJ。此处的视角按已有相机坐标下的根朝向展示，脚底未做地面约束。[几何验证](evidence/results.json) · [腕部修正方法](../2026-12-01_v004_07_wrist_width/report.md)

执行基线 `ec3849c46008b88f588f00a13ac95bd5a6ed24d3`，工作树包含本轮新增及既有无关改动。用既有 CPU 环境重建并验证网格，原始图片、模型权重和 OBJ 保留在本地输出目录。发布前已检查工作区、暂存内容、待推增量及远端，发布文件均小于 50 MB，未检出机器路径、令牌和权重等原始资产。[执行记录](evidence/execution.json) · [发布自检](evidence/prepush.json)
