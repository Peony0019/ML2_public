# 配置说明（PPO / LightGBM / CSV 校验）

本文档说明 `configs/` 下配置文件的字段、含义与用法，便于复现实验与批量运行。

## PPO 配置（ppo_params*.json）
- timesteps: 训练总步数（如 500000）。
- n_steps: 每个 rollout 的步数（影响更新频率与显存）。
- batch_size: 训练 batch 大小。
- device: 计算设备（cuda/cpu）。
- n_envs: 向量化环境数量（>1 可提升吞吐）。
- preset: 预设（如 gpu-1dcnn，内部会设置 policy 与特征抽取器）。
- policy_kwargs: 传递给 SB3 Policy 的 kwargs（如 TimeCNNExtractor 与通道数等）。
- extra: 传递给环境/训练的附加参数：
  - transaction_cost_bps: 手续费基点。
  - reward_scale: 奖励缩放。
  - seed: 随机种子。

### CSV 选择与校验字段
- csv_glob: 匹配 CSV 路径的模式（如 data/*.csv）。
- csv_files: 明确列出待选文件列表（数组）。
- csv_min_rows: 最小行数校验（小于该阈值则判为 BAD）。

CLI 在未显式提供 `--csv` 时，会：
1) 合并 `csv_files` 与 `csv_glob` 匹配结果；
2) 去重并检查存在性与行数 ≥ `csv_min_rows`；
3) 打印 OK/BAD 列表；
4) 自动选择第一个 OK 的 CSV 进行训练。

如需强制指定 CSV，可在命令行传入 `--csv path/to/file.csv`，将跳过自动选择。

### 运行示例
- 使用示例配置自动选择 CSV：
  `python scripts/rl_stress.py --config configs/ppo_params.example.json`
- 指定 CSV 覆盖自动选择：
  `python scripts/rl_stress.py --config configs/ppo_params.example.json --csv data/AU2201.csv`

## LightGBM 配置（lgbm_params.json）
- base_params: 基础参数（训练前默认）。
- tuned_params: 调参与早停得到的最优参数（含 best_iteration）。
- combined: 将最优参数合并后的最终训练参数。

当执行 LightGBM 训练/调参后，会自动生成/更新 `configs/lgbm_params.json`，用于记录与复现。

## 元数据与快照
- PPO 训练开始前会在 `configs/ppo_params.json` 与每次运行目录中写入快照（含本次实际训练的参数）。
- 建议在 CI/脚本中为输出目录/快照添加时间戳或 Git 提交哈希，便于追溯。
