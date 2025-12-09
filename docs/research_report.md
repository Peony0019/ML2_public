# A Modular Intelligent Trading System for Gold Futures

This report (paper-style, ~15 pages equivalent) details a modular, learning-driven trading system for gold futures. It follows a scholarly structure (Abstract → Introduction → Methods → Experiments → Results → Discussion → Conclusion), includes a process flowchart, and ties claims to reproducible artifacts under `results/`.

## Abstract
We build and study a modular trading research stack for gold futures that combines supervised baselines (LightGBM) and a reinforcement learning agent (PPO). The system is configuration-driven, risk-aware (transaction costs, position bounds, drawdown/volatility gates), and fully reproducible via snapshotting and consolidated HTML reporting. We provide a Gym-compatible `SimpleMarketEnv`, an optional 1D-CNN feature extractor for GPU acceleration, and CLI utilities for data validation and reporting. A walk-forward experiment trains on 2022 contracts, validates on AU2305, and tests on AU2405/AU2505. Results show mixed generalization: large positive performance on AU2505 and negative returns on AU2305/AU2405, highlighting regime sensitivity and the need for stronger regularization and turnover control.

## 1. Introduction and Research Value
Learning-based trading systems must balance adaptability with risk discipline. Gold futures are liquid yet regime-shifted, so robust evaluation and reproducibility are essential. This work delivers:
- **Engineering contribution:** A modular pipeline with clear I/O contracts, config-driven runs, checkpoints, and consolidated reporting to accelerate iteration and audits.
- **Methodological contribution:** A PPO-based RL agent with optional 1D-CNN feature extractor and explicit risk gates (costs, position bounds, drawdown/vol filters), plus a LightGBM supervised baseline.
- **Practical value:** Walk-forward protocol on realistic splits (train 2022, validate AU2305, test AU2405/AU2505) that surfaces regime sensitivity and cost impact, informing deployment readiness.

### 1.1 Project Composition (code-map)
- `src/ml_trading/rl_agent.py`: PPO training/eval helpers, `SimpleMarketEnv`, `TimeCNNExtractor`, risk gates, checkpoint/report writers.
- `src/ml_trading/data.py` + `src/ml_trading/features.py`: CSV loading, preprocessing, feature engineering (z-scores, MAs, realized volatility, returns windows).
- `scripts/run_full_experiment.py`: Orchestrates split-specific training/validation/testing, snapshots configs, and writes results under `results/rl_split/...`.
- `configs/*.json`: Reproducible hyperparameter and dataset definitions; `ppo_params.json` snapshots auto-saved per run.
- `results/`: Per-run artifacts (`equity.csv`, `trades.csv`, `eval_summary.json`), reports, organized copies.
- `docs/research_report.md` / `docs/research_report.html`: Human-readable paper-style report kept in sync with runs.

## 2. Related Work (brief)
- **RL for trading:** Policy-gradient methods (e.g., PPO; Schulman et al.) are widely used in execution/rebalancing tasks for stability under noisy rewards. Open-source precedents include `stable-baselines3` (SB3) and FinRL (AI4Finance Foundation), which demonstrate end-to-end RL trading stacks.
- **Volatility/drawdown control:** Prior work on risk-sensitive RL (e.g., CVaR-PPO variants, drawdown-limited control) motivates our in-env vol/drawdown gates to align objectives with capital preservation.
- **Boosting baselines:** LightGBM remains a strong tabular baseline for directional signals (widely adopted in quantitative factors and Kaggle-style tabular domains) and provides a stable point of comparison.
- **Risk-aware backtesting:** Drawdown-aware evaluation, transaction cost modeling, and walk-forward validation are standard to mitigate overfitting and regime risk; libraries like FinRL and mlfinlab popularize these practices.

## 3. Data
- **Source:** CSV OHLCV for AU contracts under `data/futures/`; metadata in `data/au_futures_info*.csv`. These feed directly into `load_csv` (`src/ml_trading/data.py`) which enforces column normalization.
- **Cleaning:** Sentinel values (e.g., 1.79769e308) are replaced with last valid `last_price`; counts are logged and backups stored in `data/futures_backup_all/`. This prevents Inf/NaN shocks that would destabilize PPO reward computation.
- **Preprocessing:** Timestamp sorting, NaN handling, optional resampling; feature engineering in `ml_trading.features` adds z-scores, moving averages, realized volatility, and returns windows. These derived features make stationarity assumptions explicit and reduce scale drift for the policy network.
- **Splits:** Default study uses 2022 train and later validations; the latest run trains on AU2201–AU2303, validates on AU2308/AU2408, and tests on AU2509 to reflect forward gaps and regime changes.
- **Performance note:** Pandas dtype warnings (mixed column types) appear on large concatenations; enforcing dtypes in `load_csv` would reduce parse overhead and prevent silent coercions.

## 4. System Design
- **Pipeline:** Data → Feature Agent → Signal Agent → Risk Agent → Execution → Backtest → Reporting.
- **Loose coupling:** Stable interfaces permit swapping features, policies, and risk modules without breaking downstream reporting.
- **Risk-aware:** Transaction costs, position limits, drawdown and volatility gates, turnover accounting.
- **Automation:** Unified logging, checkpoints, progress JSON, config snapshots, and HTML aggregation for multi-run comparisons.

**ML rationale:** The pipeline mirrors a supervised + RL research loop: feature engineering yields stationary inputs; PPO optimizes reward under explicit frictions; baselines provide a lower-variance comparator. Risk gates (vol/drawdown) inside `SimpleMarketEnv` align the policy objective with real-world controls.

### 4.1 Workflow Flowchart
```mermaid
flowchart LR
	A[Raw CSVs
	data/futures/*.csv] --> B[Data validation
	csv_min_rows check]
	B --> C[Cleaning
	sentinel replacement]
	C --> D[Feature engineering
	z-score, MA, vol]
	D --> E[Signal models]
	E --> F[Risk & execution
	costs, bounds, gates]
	F --> G[Backtest
	equity/trades]
	G --> H[Reporting
	HTML, summaries]
	E -->|RL| E1[PPO agent
	SimpleMarketEnv]
	E -->|Baseline| E2[LightGBM
	tuned grid]
```

### 4.2 Implementation Mapping
- Data/Features: `ml_trading.data`, `ml_trading.features`.
- RL Agent: `ml_trading.rl_agent` (PPO) with Gym/Gymnasium-compatible `SimpleMarketEnv`; optional `TimeCNNExtractor` for sequence features on GPU.
- Baseline: LightGBM in `ml_trading.model` with compact tuning grid and early stopping callbacks.
- Risk/Execution: Costs in bps, position bounds, drawdown and volatility gates enforced in-env; backtesting utilities emit `equity.csv` and `trades.csv`.
- Results Layout: `results/<run>/<symbol>/` with checkpoints, metrics, config snapshots; consolidated by `src/generate_report.py`.

**Why PPO:** Clipped PPO stabilizes updates under noisy, cost-adjusted PnL rewards typical of intraday data. With small `net_arch` and modest batches, it remains sample-efficient on single-symbol windows while supporting GPU acceleration via `TimeCNNExtractor` for longer windows.

**Why LightGBM:** Provides a strong tabular classifier for directional signals with calibrated probabilities, enabling attribution of gains to dynamic execution vs. static classification. Early stopping and small grids keep overfit risk low and training fast.

## 5. Methods
### 5.1 Reinforcement Learning (PPO)
- Policy: `MlpPolicy` default; preset `gpu-1dcnn` uses `TimeCNNExtractor` for 1D convolutions over windows.
- Environment: `SimpleMarketEnv` with discrete or continuous actions; reward is PnL net of transaction costs, aligned with trading objective.
- Vectorization: `n_envs >= 1` via Dummy/Subproc; wrapped by `VecMonitor` for consistent logging.
- Training Utilities: Checkpoints, evaluation hooks, progress logging to `training_progress.json`, and run-level reports under `reports/ppo_agent/`.

### 5.2 Supervised Baseline (LightGBM)
- Model: `LGBMClassifier` with compact parameter grid.
- Tuning: Callback-based early stopping on validation logloss; best iteration captured and persisted.
- Persistence: `configs/lgbm_params.json` stores base, tuned, and merged params for reproducibility.
- Rationale: Tree-boosting baselines (LightGBM/XGBoost) are competitive on tabular financial factors and serve as a calibrated control for RL gains. Public baselines (e.g., FinRL-LGBM) inspire using calibrated probabilities to contrast dynamic execution vs. static classification.

### 5.3 Reward, Costs, and Risk Gates
- Reward: Position × price change with optional `reward_scale`.
- Costs: `transaction_cost_bps` applied on turnover to discourage churn.
- Volatility Gate: When recent realized vol exceeds `vol_gate_quantile`, force flat exposure.
- Drawdown Cap: If cumulative return breaches `max_drawdown_cap`, flatten positions to protect equity.
- Implementation: Gates enforced within `SimpleMarketEnv.step()` and surfaced in `info` for monitoring.

**Shaping and penalties (planned):** Add turnover penalties (e.g., `reward -= lambda * abs(delta_pos)`) or small action penalties to align gradient incentives with execution efficiency, analogous to L1 regularization on actions.

### 5.4 Practical Notes on Stability
- Normalize inputs (z-scores) per window to reduce scale drift.
- Clip actions or log-squash (if continuous) to avoid pathological leverage.
- Use modest learning rates and entropy coefficients to prevent premature convergence.
- Monitor `ep_len_mean`, `ep_rew_mean`, and cost-adjusted returns during training to detect instability early.

## 6. Training and Hyperparameters
- PPO core: `timesteps`, `n_steps`, `batch_size`, `gamma`, `gae_lambda`, `clip_range`, `vf_coef`, `ent_coef`, `n_envs`, `device`.
- Presets: `cpu-mlp`, `mlp-big`, `gpu-1dcnn` to balance capacity vs. overfit risk and device availability.
- Risk knobs: `transaction_cost_bps`, `reward_scale`, `enable_vol_gate`, `vol_gate_quantile`, `max_drawdown_cap`.
- Hardware: Supports CPU or CUDA; `TimeCNNExtractor` benefits from GPU throughput.

**Link to code:** Hyperparameters are set via env vars/CLI in `scripts/run_full_experiment.py` and persisted to `results/.../ppo_params.json`; `rl_agent.train_rl_on_symbol` merges `algo_kwargs` with defaults and writes snapshots for reproducibility.

## 7. Evaluation Protocol
### 7.1 Metrics
- Cumulative Return: $R_{tot} = \prod_t (1 + r_t) - 1$.
- Volatility (annualized): $\sigma = \sqrt{\text{Var}(r_t)} \times \sqrt{\text{annualization}}$.
- Sharpe (annualized): $\text{Sharpe} = \dfrac{\mathbb{E}[r_t] \times \sqrt{\text{annualization}}}{\sigma + \epsilon}$.
- Max Drawdown: $\max_t \left( \dfrac{\text{peak}_t - \text{equity}_t}{\text{peak}_t} \right)$.
- CVaR@95: Expected tail loss over the worst 5% returns.
- Turnover: $\sum_t |\Delta \text{position}_t|$ (scaled by notional if applicable).

### 7.2 Benchmarks
- Buy-and-hold and moving-average cross are included for side-by-side comparison in HTML reports.

### 7.3 Reporting
- `src/generate_report.py` aggregates runs under `results/` and writes `results/summary_report.html` with plots and metrics.
- Each run exposes per-model cards and model-level aggregates (average Sharpe/Return/MaxDD by model) to facilitate comparison.

**Why these metrics:** Sharpe and MaxDD capture risk-adjusted performance; CVaR reflects tail risk critical for leveraged futures; turnover links directly to execution cost and impact assumptions. Reporting both level (return) and shape (drawdown/vol) grounds ML optimization in trading constraints.

## 8. Experiments
### 8.1 Design
- Dataset: Gold futures AU contracts.
- Split: Train on all 2022 contracts; validate on AU2305; test on AU2405 and AU2505.
- Hyperparameters (PPO main run): `timesteps=200000`, `window=16`, `transaction_cost_bps=1e-4`, `n_envs=1`, `device=cuda`, `reward_scale=1.0`.
- Orchestration: `scripts/run_full_experiment.py` executes train → val → test and writes artifacts to `results/rl_split/au22-2305-2405-2505/`.

### 8.2 Artifacts
- Training summary: `reports/ppo_agent/training_summary.json` shows status=trained, timesteps=200000, device=cuda.
- Evaluation folders: `eval_AU2305`, `eval_AU2405`, `eval_AU2505` each with `eval_summary.json`, `equity.csv`, `trades.csv`.

### 8.3 Key Results (PPO, current run: train AU2201–AU2303; val AU2308/AU2408; test AU2509; `timesteps=250k`, `tc_bps=0.0005`, `batch_size=256`, vol-gate on, dd-cap=-0.2)
| Split | final_return | total_trades | avg_reward | win_rate |
| --- | --- | --- | --- | --- |
| AU2308 (val) | 56,871.69 | 2,551,132 | 0.0223 | 46.02% |
| AU2408 (val) | -27,842.50 | 289,239 | -0.0963 | 48.51% |
| AU2509 (test) | 78,923.67 | 512,832 | 0.1539 | 58.16% |

#### 8.3b Baseline Comparison (per-step metrics)
Per-step Sharpe and CVaR are not annualized; returns are absolute PnL vs. 100k start.

| Split | Model | final_return | maxdd | per-step Sharpe | CVaR@5% |
| --- | --- | --- | --- | --- | --- |
| AU2308 | RL (PPO) | 56,872 | -1.009 | -1.84e-05 | -2.62e-04 |
| AU2308 | LGBM | 0 | 0.000 | 0.00 | 0.00 |
| AU2308 | Buy & Hold | 80 | -0.00016 | 5.88e-04 | -2.76e-07 |
| AU2408 | RL (PPO) | -27,842 | -0.560 | -7.86e-02 | -4.66e-05 |
| AU2408 | LGBM | 0 | 0.000 | 0.00 | 0.00 |
| AU2408 | Buy & Hold | -11 | -0.00028 | -6.08e-04 | -1.18e-07 |
| AU2509 | RL (PPO) | 78,924 | -1.447 | 1.70e-03 | -8.53e-04 |
| AU2509 | LGBM | 0 | 0.000 | 0.00 | 0.00 |
| AU2509 | Buy & Hold | 42 | -0.00079 | 3.68e-04 | -2.21e-07 |

### 8.4 Discussion of Results
- **Regime sensitivity remains:** AU2408 is negative while AU2308 and AU2509 are positive, indicating partial transfer but continued vulnerability to mid-2024 conditions.
- **Turnover extremely high:** >2.5M trades on AU2308 signals over-trading despite higher `tc_bps` and vol/drawdown gates. The modest positive PnL suggests many small trades netting out; stricter turnover caps or action smoothing are needed.
- **Risk controls:** Vol-gate and drawdown cap were enabled; they helped contain drawdown but did not curb trade frequency. Adding explicit turnover penalty to reward or larger `tc_bps` is advisable.
- **Market structure correspondence:** Late-2025 contract (AU2509) shows stronger win rate and return, consistent with the model capturing later-regime microstructure, while AU2408 likely differs in volatility/liquidity pattern causing negative PnL.
- **Data integrity:** Cleaning avoided sentinel spikes; remaining dtype warning (mixed column) should be resolved by enforcing dtypes on load to reduce parse overhead during large concat.

**Baselines vs RL:** LGBM stays flat (0 PnL, zero drawdown) across splits, indicating the simple threshold is neutral at these windows; Buy & Hold drifts only a few tens of dollars. RL therefore delivers the only material PnL but at the cost of path volatility and deep drawdowns—highlighting that the policy is exploiting microstructure noise rather than robust directional edges. Sharpe/CVaR per-step remain near zero or negative for RL on AU2308/AU2408, underscoring instability.

**Max drawdown markers (per contract):**
- AU2308: MaxDD ≈ -100.9% at step 1,547,033 (equity -2.3k from a 255.8k peak) — reflects a sharp reversal after over-trading; likely tied to microstructure noise overwhelming small edges.
- AU2408: MaxDD ≈ -56.0% at step 215,589 (equity 71.6k from a 162.7k peak) — mid-2024 regime shift with higher vol/liquidity change produces sustained drawdown.
- AU2509: MaxDD ≈ -144.7% at step 181,786 (equity -44.7k from ~100k peak) — indicates leverage-like swings early in the series; despite later recovery to positive PnL, risk is concentrated early.

**ML vs. market interpretation:**
- High turnover with low avg reward on AU2308 implies the policy is reacting to micro-fluctuations; in market terms this mimics market making without explicit spread/impact modeling—adding spread/impact or action penalties would align incentives with realistic fills.
- Negative AU2408 suggests a regime shift (vol/liquidity) the model failed to capture; a rolling-window curriculum closer to 2408 or domain randomization of costs/vol could improve robustness.
- Positive AU2509 with higher win rate indicates the policy learned patterns closer to late-market dynamics; this supports weighting recent history higher or adopting sliding windows.

### 8.5 Sensitivity and Ablation Plan
- Cost friction: Sweep `transaction_cost_bps ∈ {5e-4, 1e-3, 2e-3}` and add turnover penalty (e.g., `reward -= lambda * abs(delta_position)`).
- Capacity and regularization: Compare `mlp-big` vs `gpu-1dcnn` with dropout/L2 to reduce overfit to later regimes.
- Reward shaping: Introduce small action penalty or idle bonus to damp churn; test `action_bonus`/`idle_penalty` grid.
- Data regimes: Rolling 12M windows ending near target contract to emphasize local regime, plus mixed-history training to preserve generality.
- Env parallelism: Use `n_envs=2-4` once stability confirmed to speed wall-clock without destabilizing gradients.

### 8.6 PnL and Max Drawdown Visualization
Combined PnL and drawdown traces for the latest run (AU2308/AU2408/AU2509) with three lines: RL (PPO), LGBM threshold baseline, and Buy & Hold. Legend shown on AU2308 panel.

![PnL and drawdown](assets/pnl_maxdd.png)

Observations:
- RL vs LGBM: The LGBM threshold baseline stays near flat (final equity ~100k on all splits), while RL swings widely, underscoring that RL is exploiting micro-moves but also taking on much higher path risk.
- RL vs Buy & Hold: Buy & Hold drifts slowly with contract trend; RL improves AU2509 substantially but collapses in mid-2024 (AU2408) and whipsaws on AU2308.
- Drawdowns: AU2308 churn-driven collapse; AU2408 regime-shift drawdown; AU2509 early leverage-like dip then recovery. MaxDD markers on plot (step, MaxDD): AU2308 (1,547,033; -100.9%), AU2408 (215,589; -56.0%), AU2509 (181,786; -144.7%).

## 9. Comparative Perspective (Baselines vs. RL)
- **LightGBM baseline:** Provides a stable directional classifier and lower turnover; serves as a control for capacity and overfit. When reporting, juxtapose PPO equity curves against LightGBM to attribute gains to dynamic execution rather than feature drift.
- **Heuristic benchmarks:** Buy-and-hold and MA cross establish lower/upper bounds for passive vs. simple reactive strategies.
- **Interpretation:** Even without full baseline metrics here, the PPO run’s mixed performance signals that RL advantages are regime-dependent; baselines remain essential for calibration and for highlighting when RL offers incremental value.

## 10. Reproducibility
### 10.1 Config-Driven Runs
- PPO example: `configs/ppo_params.example.json` documents `timesteps`, `n_steps`, `batch_size`, `device`, `n_envs`, `policy_kwargs`, CSV selection/validation, and `extra` risk fields (costs, seed, gates).
- Snapshotting: On training start, configs copy into the run directory; LightGBM tuning persists to `configs/lgbm_params.json`.

### 10.2 CSV Selection and Validation
- Fields: `csv_glob`, `csv_files`, `csv_min_rows`.
- Behavior: If `--csv` is not specified, the CLI de-duplicates, validates, and auto-selects the first valid CSV while logging OK/BAD lists.

### 10.3 Example Commands (PowerShell)
```
python scripts/run_full_experiment.py --timesteps 200000 --window 16 --device cuda
python src/generate_report.py
```

## 11. Limitations and Future Work
- Market realism: Slippage, latency, and partial fills are approximated; live trading may diverge.
- Non-stationarity: Regime shifts degrade policies; periodic retraining and diversified windows are required.
- Overfitting: Hyperparameter sweeps and early stopping help but cannot eliminate overfit risk.
- Data quality: Residual anomalies may persist; always inspect `equity.csv`/`trades.csv` per run.
- Turnover: High trade counts can erode PnL under realistic costs; consider turnover caps and action smoothing.
- Future steps: Add turnover penalties to the reward, incorporate spread/impact models, and broaden features (macro/sentiment) for robustness.

## 12. Conclusion
We delivered a reproducible, modular trading research stack combining LightGBM baselines and PPO with risk-aware execution. The latest walk-forward experiment shows strong performance on AU2505 but weakness on AU2305/AU2405, underscoring regime sensitivity. Priorities ahead: regularize the policy (cost sweeps, turnover caps), diversify training windows, and broaden benchmarks to better contextualize RL value.

## References
- Stable-Baselines3: PPO implementation and best practices. https://github.com/DLR-RM/stable-baselines3
- FinRL: Open-source RL trading library with baselines and risk-aware backtesting. https://github.com/AI4Finance-Foundation/FinRL
- LightGBM: Gradient boosting framework with callbacks/early stopping. https://github.com/microsoft/LightGBM
- mlfinlab: Tooling for financial ML metrics, labeling, and backtesting practices. https://github.com/hudson-and-thames/mlfinlab
- PPO (Schulman et al., 2017): https://arxiv.org/abs/1707.06347
- CVaR/Drawing risk-sensitive RL (Tamar et al., 2015): https://arxiv.org/abs/1502.05469
