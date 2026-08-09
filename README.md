# Token-LMAPF

这是 `Token+LMAPF.md` 的可复现实验实现：从专家轨迹切分**可变长动作段**，训练**静态几何条件化 VQ-VAE** 将动作段压缩为离散 Path Token，再以 Token 为动作训练模仿策略，并通过**时空预约表 + 异步安全执行器**在 LMAPF 中执行。Event 切分默认要求普通几何/反向变化前已累积 3 步（`event_min_len`）；目标变化和等待转换始终立即切分。VQ-VAE 同时学习每个完整 Event 段的 1…L 前缀，而 PolicyNet 只学习专家轨迹自然产生的完整 Event 段（见 `policy_supervision_method` 的前缀→事件监督映射）。

研究动机与理论说明见顶层文档：

| 文档 | 内容 |
| --- | --- |
| [`../Token+LMAPF.md`](../Token+LMAPF.md) | 研究动机：从原子动作到具有几何语义、可复用、可组合的 Path Token 动作空间 |
| [`../GRPO+MAPF.md`](../GRPO+MAPF.md) | 面向 MAPF 的 Token-level RL（GRPO）后续方向 |
| [`VQ_PREFIX_REVIEW.md`](VQ_PREFIX_REVIEW.md) | VQ-Prefix 可行性与风险评审（前缀监督、码本容量、采样审计） |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | 实验协议：数据划分、对照消融、指标与复现层级 |
| [`docs/EFFECT_DIAGNOSIS.md`](docs/EFFECT_DIAGNOSIS.md) | Token 收益诊断与错误分解 |
| [`benchmark/README.md`](benchmark/README.md) | POGEMA 官方基准集成与基线比较 |

## 流水线

```mermaid
flowchart LR
    A[专家轨迹<br/>PIBT 风格 LMAPF] --> B[事件切分<br/>event / fixed / atomic / event_prefix]
    B --> C[VQ-VAE 分词器<br/>静态地图条件 + 语义辅助]
    C --> D[(Path Token 码本)]
    D --> E[Token Policy<br/>局部地图 + 相对目标 + 动态占用 + 预约]
    E --> F[Top-k 候选解码<br/>+ 时空预约检查]
    F --> G[异步安全执行器<br/>+ 物理步屏障]
    G --> H[在线评测<br/>吞吐 / 碰撞 / 决策频率 / 回退率]
```

## 结构设计

```
token_LMAPF/
├── README.md                       # 本文档
├── VQ_PREFIX_REVIEW.md             # VQ-Prefix 可行性评审
├── pyproject.toml                  # 包元数据 + console_scripts + pytest 配置
├── environment-pogema.yml          # POGEMA 1.3.1 独立环境（NumPy 1.23 锁）
├── configs/
│   ├── quick.yaml                  # ~半分钟端到端烟雾实验
│   ├── validation.yaml             # 中等规模验证/消融
│   ├── full.yaml                   # 论文规模配置
│   └── pogema_*.yaml               # POGEMA scenario 采集 + 训练（train/val/test 0-29/30-35/36-41）
├── token_lmapf/                    # 主包
│   ├── cli.py                      # ★ 训练/评测 CLI 入口（单文件命令）
│   ├── training.py                 # ★ train_tokenizer / train_policy / 评测与指标
│   ├── data.py                     # 地图生成、PIBT 专家、事件切分、语义标注、JSONL 读写
│   ├── datasets.py                 # SegmentDataset / TokenPolicyDataset（PyTorch Dataset）
│   ├── models.py                   # ConditionalVQVAE（MapEncoder+GRU+VQ+AR 解码+语义头）
│   │                               # TokenPolicy（3/4/5 通道 map encoder + MLP head）
│   ├── simulation.py               # AtomicGreedy / LearnedToken 控制器、异步执行、物理步屏障
│   ├── reservation.py              # 时空预约表（顶点/边交换冲突检测）
│   ├── evaluation.py               # 在线评测汇总 + 图表
│   ├── reporting.py                # 逐项指标 markdown 报告
│   ├── diagnostics.py              # 分词器/策略/安全过滤错误分解
│   ├── geometry.py                 # 距离场、局部 patch / route / distance 提取、几何标签
│   ├── constants.py                # 动作 / EOS / BOS 常量
│   ├── pogema_data.py              # POGEMA scenario 内采集训练数据
│   ├── pogema_integration.py       # Toolbox 兼容的 TokenLMAPFInference
│   ├── pogema_benchmark.py         # POGEMA 官方 runner + RHCR/LaCAM/Follower 比较
│   ├── pogema_visualize.py         # AnimationMonitor 动态/静态/第一人称 SVG
│   └── policy_scale.py             # 只放大 PolicyNet 的扩展实验
├── benchmark/                      # POGEMA benchmark 集成说明
├── pogema-benchmark/               # 官方 benchmark 仓库（experiment YAML/maps/scenarios/raw_data）
├── expert_trajectory/              # 第一版：POGEMA 专家轨迹采集 + 切分（VQ-VAE 数据准备）
├── tests/                          # pytest 测试（CLI/数据/模型/仿真/预约/诊断/POGEMA）
└── runs/<run_name>/                # 实验输出（不进 Git，见“输出目录”）
```

数据流：`generate` 产出 `episodes_*.jsonl` 与 `segments_{method}_*.jsonl`；`train-tokenizer` 消费 segments 训练码本；`train-policy` 用分词器编码出 Token 标签训练策略；`evaluate` 做在线闭环仿真。

## 安装

```powershell
python -m pip install -e .
```

POGEMA 官方基准需要独立 Python 3.10 环境（POGEMA 1.3.1 锁定 NumPy 1.23，不能在 Python 3.13 安装）：

```powershell
conda env create -f environment-pogema.yml
conda run -n token-lmapf-pogema python -m pip install -e . --no-deps
```

## 训练入口

### 方式一：CLI（推荐）

主入口是 `token_lmapf.cli:main`（等价于 `python -m token_lmapf.cli` 或 `token-lmapf`），所有子命令共用同一份 YAML 配置：

```powershell
python -m token_lmapf.cli <command> --config configs/quick.yaml [--method event|event_prefix|fixed|all]
```

| 子命令 | 作用 | 产出 |
| --- | --- | --- |
| `generate` | 生成专家 episode 并按方法切分 | `runs/<run>/data/*.jsonl` |
| `train-tokenizer` | 训练 VQ-VAE 分词器 | `models/tokenizer_{method}.pt` + `metrics/tokenizer_{method}.json` |
| `train-policy` | 训练 Token Policy（以分词器编码为标签） | `models/policy_{method}.pt` + `metrics/policy_{method}.json` |
| `evaluate-offline` | 重新评测分词器 checkpoint（可复现测试集指标） | `metrics/tokenizer_{method}_recheck.json` |
| `evaluate` | 在线闭环仿真（原子贪心 vs event vs fixed）+ 报告 | `metrics/online_*.csv/json/png` + `report.md` |
| `all` | generate + train-tokenizer + train-policy + evaluate | 以上全部 |
| `doctor` | 打印设备 / CUDA / run 目录 | 终端 JSON |

**`--method` 与监督映射**：`event_prefix` 是分词器专用增强——对每个完整 Event 段生成 1…L 前缀，因前缀共享同一起点，**不得**作为策略标签；策略统一用 `event` 监督（`policy_supervision_method` 保证）。`all` 默认训练 `event` + `fixed` 两种方法；`event_prefix` 需显式指定。

分阶段执行（与 `all` 等价）：

```powershell
python -m token_lmapf.cli generate --config configs/quick.yaml
python -m token_lmapf.cli train-tokenizer --config configs/quick.yaml
python -m token_lmapf.cli train-policy --config configs/quick.yaml
python -m token_lmapf.cli evaluate --config configs/quick.yaml
```

### 方式二：编程入口

核心训练逻辑位于 `token_lmapf/training.py`：

```python
from pathlib import Path
import torch
from token_lmapf.training import resolve_device, train_tokenizer, train_policy, evaluate_tokenizer_checkpoint
from token_lmapf.models import load_tokenizer

device = resolve_device("auto")          # cuda 可用则用 GPU
run_dir = Path("runs/my_run")

# 1) 分词器：消费 data/segments_{method}_{split}.jsonl
ckpt_path, tok_result = train_tokenizer(
    run_dir / "data", run_dir, "event",
    data_cfg, tokenizer_cfg, device, seed=7,
)

# 2) 策略：用分词器为事件段编码 Token 标签，训练 TokenPolicy
tokenizer = load_tokenizer(str(run_dir / "models" / "tokenizer_event.pt"), device)
ckpt_path, pol_result = train_policy(
    tokenizer, run_dir / "data", run_dir, "event",
    data_cfg, policy_cfg, device, seed=7,
    source_method="event",          # event_prefix -> 显式传 "event"
)

# 3) 离线复检
eval_result = evaluate_tokenizer_checkpoint(
    run_dir / "models" / "tokenizer_event.pt", run_dir / "data",
    run_dir, "event", max_len=8, batch_size=64, device, seed=7,
)
```

`cli.py` 中的 `train_tokenizers` / `train_policies` 封装了上面的逐方法循环并负责 checkpoint 命名与 JSON 落盘。

### 配置说明

| 字段 | 含义 |
| --- | --- |
| `run_name` / `seed` / `device` | 输出目录名、全局随机源、`auto/cpu/cuda` |
| `data.*` | episode 数量、地图规模/类型、智能体数、步数、`max_segment_len`、`event_min_len`、`patch_radius` |
| `tokenizer.*` | 码本大小、嵌入/隐藏维、batch、epochs、warmup、学习率、`commitment_beta`、`diversity_weight`、`semantic_weight`、`decoder_type`、`continuation_weight` |
| `policy.*` | 隐藏维、`map_channels`（3=静态+动态占用，4=+route，5=+distance）、batch、epochs、学习率 |
| `evaluation.*` | 在线评测 episode 数、步数、Top-k 候选数 |
| `pogema.scenario_offset` | 从官方 scenario 列表的起始偏移（POGEMA 数据采集用） |

### 复现层级

- `configs/quick.yaml`：约半分钟端到端烟雾实验。
- `configs/validation.yaml`：中等规模验证，适合开发迭代与消融。
- `configs/full.yaml`：论文规模配置；训练时间取决于 GPU。
- `configs/pogema_*.yaml`：POGEMA scenario 内采集 + 训练。

## 输出目录

```text
runs/<run_name>/
├── config.yaml          # 配置快照
├── manifest.json        # Git revision/dirty、Python/PyTorch/CUDA 环境
├── data/                # episodes_*.jsonl + segments_{method}_*.jsonl + metadata.json
├── models/              # tokenizer_{method}.pt / policy_{method}.pt
├── metrics/             # tokenizer/policy json、codebook 画像、online_summary.csv/json/png、recheck
└── report.md            # 逐项指标汇总报告
```

`runs/`、checkpoint 与生成数据默认不进入 Git；每次运行的配置和 Git revision 写入结果，确保实验与代码版本对应。

## POGEMA 官方基准

正式比较复用 `pogema-benchmark` 的 experiment YAML、`maps.yaml`、固定 scenario 与指标 wrappers，输出与 `raw_data_LMAPF/<category>/<algorithm>.json` 同构，并自动抽取 RHCR / LaCAM / Follower 记录生成 `comparison.csv` 与 `experiment_report.md`：

```powershell
conda run -n token-lmapf-pogema python -m token_lmapf.pogema_benchmark `
  --experiment pogema-benchmark/algorithms/experiments/01-random/01-random-lmapf.yaml `
  --models-run runs/validation_seed7 `
  --output runs/pogema_random `
  --limit-maps 16 --agents '8,16,24,32' --steps 256 --methods 'event,fixed'
```

在官方 scenario 内采集数据并重训：

```powershell
conda run -n token-lmapf-pogema python -m token_lmapf.pogema_data --config configs/pogema_validation.yaml
python -m token_lmapf.cli train-tokenizer --config configs/pogema_validation.yaml
python -m token_lmapf.cli train-policy --config configs/pogema_validation.yaml
```

配套工具（均注册为 console script）：

| 命令 | 作用 |
| --- | --- |
| `token-lmapf-diagnose` | 分解分词器/策略/安全过滤错误 → `metrics/diagnostics.json` |
| `token-lmapf-policy-scale` | 只放大 PolicyNet 的扩展实验 |
| `token-lmapf-visualize` | POGEMA AnimationMonitor 生成 Event/Fixed 动态/静态/第一人称 SVG |
| `token-lmapf-pogema-data` | POGEMA scenario 数据采集 |

## 测试

```powershell
pytest
```

覆盖 CLI 调度、数据生成与切分、模型前向/解码、预约冲突检测、在线仿真、诊断与 POGEMA 集成。

## 安全设计

两层保证：提交前的时空预约检查处理静态、顶点与边交换冲突；物理步执行前的最终屏障处理目标切换导致的旧 Token 失效，原子中断相关 Token 并执行安全等待。结果同时报告 `collisions` 与 `safety_interventions`，避免把安全回退隐藏在零碰撞指标之后。
