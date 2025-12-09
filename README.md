# ML2 Trading Research Workspace

一个面向黄金期货的模块化多智能体交易研究项目。

## 目录结构
- `src/` — 源码
	- `ml_trading/` — 包模块（data、features、risk、execution、backtest、rl_agent 等）
	- `run_*.py` — 兼容保留的旧运行脚本
	- `generate_report.py` — 报告生成实现
- `scripts/` — 推荐的稳定 CLI 入口（包装器）
	- `generate_report.py`、`rl_stress.py`、`rl_short.py`
- `configs/` — 配置（如 `report_example.json`）
- `data/` — 输入数据（如 `data/futures/*.csv`）
- `results/` — 输出（模型、日志、`summary_report.html`）
- `docs/` — 文档（`research_report.md`）
- `literal/` — 原始资料

## 快速开始
- 生成汇总报告：
```powershell
C:\ProgramData\anaconda3\python.exe scripts/generate_report.py --results results --out results/summary_report.html --config configs/report_example.json
```
- RL 压力跑（GPU + 1D-CNN 预设）：
```powershell
C:\ProgramData\anaconda3\python.exe scripts/rl_stress.py --csv data/futures/AU2201.csv --timesteps 200000 --n_steps 16384 --batch_size 4096 --preset gpu-1dcnn --n_envs 1
```
- 短跑自检：
```powershell
C:\ProgramData\anaconda3\python.exe scripts/rl_short.py
```

说明：`scripts/` 下脚本通过添加 `src` 到 `sys.path` 转发到实现，旧命令（`src/...`）仍可使用；推荐统一使用 `scripts/` 入口以获得更清晰的结构。

## RL PPO 配置与使用

系统会在每次训练后自动将实际使用的 PPO 配置快照写入：
- 全局：`configs/ppo_params.json`
- 单次运行目录：`results/rl_stress/<symbol>/ppo_params.json`

手动指定配置：创建或编辑类似示例 `configs/ppo_params.example.json`：
```json
{
	"timesteps": 500000,
	"n_steps": 8192,
	"batch_size": 2048,
	"preset": "gpu-1dcnn",
	"device": "cuda",
	"n_envs": 1,
	"policy_kwargs": {
		"features_extractor_class": "TimeCNNExtractor",
		"features_extractor_kwargs": {
			"window": 64,
			"conv_channels": [64, 128],
			"kernel_sizes": [7, 5],
			"strides": [1, 1],
			"fc_dim": 512
		},
		"net_arch": {"pi": [512, 256], "vf": [512, 256]}
	},
	"extra": {
		"transaction_cost_bps": 0.00005,
		"reward_scale": 3.0,
		"seed": 123
	}
}
```

使用该配置启动训练：
```powershell
C:\ProgramData\anaconda3\python.exe scripts/rl_stress.py --config configs/ppo_params.example.json
```

字段说明：
- `timesteps`：总训练步数（传递给 `model.learn`）。
- `n_steps` / `batch_size`：PPO rollout 长度与批量大小。
- `preset`：预设控制网络结构与特征提取方式（可覆盖）。
- `policy_kwargs`：直接传入 SB3 的策略参数；当包含 `features_extractor_class` 字符串为 `TimeCNNExtractor` 时脚本会自动替换为类对象。
- `extra.transaction_cost_bps` / `extra.reward_scale`：环境奖励与交易成本调节。
- `extra.seed`：随机种子（复现）。

如果希望只快速调整单个参数，可直接 `--timesteps` 等命令行覆盖；命令行优先级低于 `--config` 中包含的键时使用配置值。

### CSV 选择与校验

可在配置中指定可用 CSV 范围，脚本会在训练前进行简单有效性检查：

- `csv_glob`: 通过通配匹配一批文件（例如 `data/futures/AU22*.csv`）。
- `csv_files`: 明确列出文件路径数组。
- `csv_min_rows`: 每个文件最少需要的行数（默认 50）。

行为说明：
- 当提供 `--config` 时，`rl_stress.py` 会合并 `csv_files` 与 `csv_glob` 匹配结果并去重，对每个文件进行存在性与最小行数校验，并在控制台输出 OK/BAD 列表。
- 若未显式传入 `--csv`，则自动选择第一个校验通过的文件开始训练。
- 仍可使用 `--csv` 强制指定单个文件，跳过自动选择。

示例：
```powershell
# 使用配置中的范围校验并自动选择第一个可用 CSV
C:\ProgramData\anaconda3\python.exe scripts/rl_stress.py --config configs/ppo_params.example.json

# 覆盖配置，指定单个 CSV
C:\ProgramData\anaconda3\python.exe scripts/rl_stress.py --config configs/ppo_params.example.json --csv data/futures/AU2205.csv
```
