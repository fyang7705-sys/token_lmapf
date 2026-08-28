# Token+LMAPF 专家轨迹与片段数据准备

本模块为 ConditionalAutoencoder 风格的动作分词器（action tokenizer）准备第一份离线数据集：

```text
(局部静态地图补丁 local_static_patch, 变长动作片段 variable_length_action_segment) -> z
```

包含两个阶段：

1. `collect_expert_trajectories.py` 运行 POGEMA benchmark 专家（如 RHCR），记录每个智能体的位置/动作/目标。
2. `segment.py` 依据事件边界，把每个智能体的原子动作序列切分成适合后续 ConditionalAutoencoder 训练的变长动作片段。

分词器的条件输入**有意只使用静态局部地图补丁**。动态智能体、预留（reservation）和目标都不作为分词器输入，这些属于后续的 Token Policy / Safe Executor 部分。

## 文件说明

- `action_utils.py`：POGEMA 动作约定以及位置/动作之间的转换。
- `geometry.py`：静态补丁提取，以及用于片段切分与分析的基于规则的几何标签。
- `segment.py`：事件驱动的变长片段切分器。
- `collect_expert_trajectories.py`：用于 benchmark 轨迹采集与片段导出的命令行工具。

## 输出格式

CLI 会写出以下文件：

```text
<out-dir>/expert_trajectories.json   # 原始的逐智能体专家 rollout
<out-dir>/expert_segments.json       # 同一批 episode，但带 agent["segments"]
<out-dir>/metadata.json
```

每个片段包含：

```python
{
  "t_start": int,
  "t_end": int,
  "length": int,
  "actions": [0..4],
  "start_pos": [x, y],
  "end_pos": [x, y],
  "future_positions": [[x, y], ...],
  "local_static_patch": [[0/1, ...], ...],
  "boundary_reason": str,
  "start_geometry": {...},
  "static_valid": bool
}
```

这些数据可以直接转换成适合 ConditionalAutoencoder 的填充张量（padded tensors）：

- 条件（condition）：`local_static_patch`
- 目标序列（target sequence）：`actions` 加上 EOS
- 掩码（mask）：前 `length` 个位置有效

## 使用示例

在装有 `pogema-benchmark/algorithms` 依赖的环境下运行：

```bash
python token_LMAPF/expert_trajectory/collect_expert_trajectories.py \
  --experiment experiments/05-puzzles/05-puzzles-lmapf.yaml \
  --expert RHCR \
  --map-name puzzle-00 \
  --limit 16 \
  --max-len 8 \
  --patch-radius 5 \
  --out-dir token_LMAPF/expert_trajectory/outputs/puzzles_rhcr_segments
```

从仓库根目录运行：

```bash
python token_LMAPF/expert_trajectory/collect_expert_trajectories.py \
  --experiment pogema-benchmark/algorithms/experiments/05-puzzles/05-puzzles-lmapf.yaml \
  --expert RHCR \
  --map-name puzzle-00 \
  --limit 16 \
  --max-len 8 \
  --patch-radius 5 \
  --out-dir token_LMAPF/expert_trajectory/outputs/puzzles_rhcr_segments
```

注意：脚本会直接调用 POGEMA 环境与专家求解器。请确保已安装 `pogema` / `pogema_toolbox` 等依赖，否则会抛出 `ModuleNotFoundError`。


