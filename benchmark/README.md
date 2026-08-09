# POGEMA benchmark integration

正式比较使用 `pogema-benchmark` 的 experiment YAML、`maps.yaml`、固定 scenario、`create_env_base` 和指标 wrappers。输出 JSON 与 `raw_data_LMAPF/<category>/<algorithm>.json` 同构，并自动从该目录抽取相同 `(map_name, num_agents)` 的 RHCR、LaCAM、Follower 记录，生成 `comparison.csv`、逐地图统计、95% 近似置信区间和 `experiment_report.md`。

POGEMA 1.3.1 固定 NumPy 1.23，不能安装在 Python 3.13。请使用独立环境：

```powershell
conda env create -f environment-pogema.yml
conda run -n token-lmapf-pogema python -m pip install -e . --no-deps
```

中等规模示例：

```powershell
conda run -n token-lmapf-pogema python -m token_lmapf.pogema_benchmark `
  --experiment pogema-benchmark/algorithms/experiments/01-random/01-random-lmapf.yaml `
  --models-run runs/validation_seed7 `
  --output runs/pogema_random `
  --limit-maps 16 `
  --agents '8,16,24,32' `
  --steps 256 `
  --methods 'event,fixed'
```

`token_lmapf.pogema_integration.register_with_toolbox()` 可把算法注册进 `ToolboxRegistry`；算法配置模板见 `token_lmapf_algorithm.yaml`。仓库所固定的 Toolbox 版本与 PyPI 0.1.1 对 scenario 的处理不同，因此本项目 runner 会显式展开 YAML 的 `scenarios`，固定初始位置、首个目标与候选目标池。后续目标序列并未与已有 raw baseline 做逐步同一性证明，所以报告将这些结果标为“参考对照”，不宣称严格同环境复现。

在官方 scenario 内采集训练数据并重训：

```powershell
conda run -n token-lmapf-pogema python -m token_lmapf.pogema_data --config configs/pogema_validation.yaml
python -m token_lmapf.cli train-tokenizer --config configs/pogema_validation.yaml
python -m token_lmapf.cli train-policy --config configs/pogema_validation.yaml
```

`pogema_validation.yaml` 使用 scenario 0–29 / 30–35 / 36–41 作为 train / val / test。正式测试时添加 `--map-offset 36`，确保不与训练地图重叠。

每次 benchmark 运行还会写入 `manifest.json`，记录 Git revision/dirty 状态、依赖版本、完整命令参数，以及实验 YAML、地图和模型 checkpoint 的 SHA-256。`runs/` 默认不进入 Git，模型和结果通过 manifest 与代码提交绑定。

使用 POGEMA `AnimationMonitor` 在同一保留地图上生成 Event/Fixed 动态 SVG、静态轨迹和单智能体局部视角：

```powershell
python -m token_lmapf.pogema_visualize `
  --models-run runs/pogema_trained_seed7 `
  --output runs/pogema_visualization_seed36 `
  --map-offset 36 --agents 8 --steps 128 `
  --methods event,fixed
```

浏览器打开输出目录中的 `index.html` 即可并排播放动画。

Token Policy 的新5通道输入为：静态障碍、邻居占用、预约占用、Follower 风格全局最短路径投影，以及 MAPF-GPT 风格相对 cost-to-go 距离场。benchmark runner 会注入 Follower 同样使用的全局地图与坐标字段；旧3通道 checkpoint 仍可加载，但不会消费新增引导。
