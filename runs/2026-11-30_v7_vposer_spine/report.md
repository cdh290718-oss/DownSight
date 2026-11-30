# 黄金 D v7 的 VPoser 脊柱方向实验

从冻结 v7 身体结果起步，优化胸廓相对骨盆的局部转动。开放 Spine 1、2、3 的局部旋转，并联合求 VPoser 的 32 维潜变量。冻结根朝向、平移、均值体型及其它关节。轴角拟合保留原 v7 重投影、Head 位置与正深度，也保留先前局部实验的上胸总旋转弱约束。

将 v7 身体姿态编码，用编码分布的均值作为潜变量初值。解码后的旋转矩阵用于三节脊柱的软约束。用固定四肢、锁骨等身体关节给潜变量提供姿态上下文，并约束潜变量的平方范数。同预算局部拟合使用相同的 v7 损失和上胸弱约束。这项实验把 VPoser 用作软先验，最终身体仍保留独立的脊柱局部角。根朝向需由相机观测或其它约束确定。

开发机的研究后端有 VPoser v2 代码及配置。搜查工作区和相邻研究目录后尚未找到对应预训练权重。官方权重入口需要登录。已运行单帧合成权重测试，核验潜变量梯度、可行检查点、冻结参数、权重读写及胸部几何指标计算，并核验缺失权重时入口在拟合前退出。合成权重的输出只证明接线可运行。预训练权重的 RW 身体误差、朝向和网格效果仍待实测。[执行证据](evidence/execution.json) · [VPoser 官方下载](https://smpl-x.is.tue.mpg.de/download.php)

有本地授权的 VPoser v2.0 checkpoint 后，用对应配置运行全部 8 个分片，每帧各拟合 600 步。比较 v7、同预算局部重拟合和 VPoser 三组。结果输出到开发机的 `comparison.json`，包括身体 PA、非 PA、三维 RMSE、双目误差、肩髋方向、胸廓变化和前胸网格折角。

```bash
run=runs/2026-11-30_v7_vposer_spine
out=outputs/v7_vposer_spine_20261130/pretrained
for i in {0..7}; do
  bash "$run/run.sh" fit_vposer --config "$VPOSER_CONFIG" --checkpoint "$VPOSER_CHECKPOINT" --shard "$i" --out "$out/$i"
done
bash "$run/run.sh" score_vposer "$out"
```

执行基线 baabdf5bb74d5b0d61c6978e2236f9ce035de930，工作树含本轮文件和既有无关改动。拟合在 CPU 上执行，使用现有开发环境。推送前检查工作区、暂存、待推提交和远端。发布增量只含脚本、说明和脱敏状态，数据、模型权重、完整本地输出、绝对路径及凭据留在开发机。
