# 实验协议

## 数据划分

训练、验证、测试使用 POGEMA benchmark 中互不相交的固定 scenario；专家轨迹由 benchmark 的 RHCR 实现滚动执行并记录环境实际接受的位置、动作和目标流。Token Policy 的动态通道来自其他专家的当前占用和衰减未来占用，Tokenizer 始终把局部静态地图与动作段共同编码和解码。

POGEMA 协议额外使用 benchmark scenario 0–29 / 30–35 / 36–41 作为 train / val / test。离线数据跨多个地图联合建码本，并从静态地图与动作段派生 `wall_follow_straight / corridor_straight / straight_open / turn / wait / mixed_motion` 语义，用辅助分类损失约束 code 携带几何与动作的联合含义。

## 对照与消融

- `atomic_greedy`：每物理步决策一次，并使用相同预约与安全协议。
- `token_event`：方向、等待、目标或局部几何变化触发边界。
- `token_fixed`：固定 8 步边界；用于检验收益是否仅来自人为固定降频。

两种 Token 方法分别训练自己的 Tokenizer 与 Policy。评测使用相同测试 episode、目标流、top-k 安全筛选与单步回退。

## 指标

- 表示：逐位置动作准确率、完整段重建率、合法解码率、已观测静态障碍规避率、码本使用率、困惑度、几何纯度、语义纯度和语义分类准确率。
- 策略：Token top-1 / top-5 分类准确率。
- 在线：任务吞吐、实际碰撞、每 agent-step 高层决策数、决策减少比例、平均提交长度、回退率、中断数和最终安全屏障介入数。

在线零碰撞必须同时报告安全屏障介入数；介入不等于碰撞，但说明预约计划曾在执行边界失效。

## 复现层级

- `configs/quick.yaml`：约半分钟的端到端烟雾实验。
- `configs/validation.yaml`：中等规模验证，适合开发迭代和消融。
- `configs/full.yaml`：论文规模配置；训练时间取决于 GPU。

所有结果目录包含 `config.yaml` 与 `manifest.json`，后者记录 Git revision、dirty 状态、Python/PyTorch/CUDA 环境。生成数据、模型和结果不进入 Git。

POGEMA runner 的 manifest 进一步记录实验 YAML、地图与模型 checkpoint 的 SHA-256。已有 `raw_data_LMAPF` 基线只按地图和智能体数量匹配；由于 Toolbox 版本和后续目标流未逐步锁定，应作为参考对照。正式论文比较需要在同一依赖锁和目标流下重新运行所有基线。
