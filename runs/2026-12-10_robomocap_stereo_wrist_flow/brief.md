# RoboMoCap 双目约束的腕部 Flow Matching

基线为 `1d4dd7f9bd998dffbbcf5cf91fee1cba8794294f`。以指定 90 帧官方 22 点输入视频为样本，复用已有腕部 Flow Matching，从同手双眼观测估计几何锚点。固定人体和肘腕中心，比较双目几何、旋转插值和 Flow Matching 的贡献，官方腕旋转只用于盲评。本轮输出派生测量和可看成片。
