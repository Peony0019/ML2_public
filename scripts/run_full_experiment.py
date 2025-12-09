#!/usr/bin/env python3
"""Full RL run: train on AU2201-AU2303, validate on AU2308 & AU2408, test on AU2509."""
import os
import sys
from pathlib import Path

sys.path.insert(0, 'src')
from ml_trading.rl_agent import train_rl_on_symbol, evaluate_saved_model  # noqa: E402


def make_csv(symbol: str) -> str:
    return os.path.join('data', 'futures', f"{symbol}.csv")


def main():
    # dataset splits
    train_symbols = [f"AU22{str(i).zfill(2)}" for i in range(1, 13)] + [f"AU230{j}" for j in range(1, 4)]
    valid_symbols = ['AU2308', 'AU2408']
    test_symbols = ['AU2509']

    train_csvs = [make_csv(s) for s in train_symbols]
    valid_csvs = [make_csv(s) for s in valid_symbols]
    test_csvs = [make_csv(s) for s in test_symbols]

    missing = [p for p in train_csvs + valid_csvs + test_csvs if not Path(p).exists()]
    if missing:
        print('Missing CSV files:', missing)
        return 1

    out_base = os.path.join('results', 'rl_split', 'au22-2303-2308-2408-2509')
    os.makedirs(out_base, exist_ok=True)

    timesteps = int(os.environ.get('RL_TIMESTEPS', 250000))
    window = int(os.environ.get('RL_WINDOW', 16))
    seed = int(os.environ.get('RL_SEED', 42))
    transaction_cost_bps = float(os.environ.get('RL_TC_BPS', 0.0005))
    reward_scale = float(os.environ.get('RL_REWARD_SCALE', 1.0))

    # conservative hyperparameters to curb turnover and improve stability
    algo_kwargs = {
        'n_steps': int(os.environ.get('RL_N_STEPS', 1024)),
        'batch_size': int(os.environ.get('RL_BATCH_SIZE', 256)),
        'n_epochs': int(os.environ.get('RL_N_EPOCHS', 8)),
        'learning_rate': float(os.environ.get('RL_LR', 2.5e-4)),
        'extra': {
            'enable_vol_gate': True,
            'vol_gate_quantile': float(os.environ.get('RL_VOL_Q', 0.9)),
            'max_drawdown_cap': float(os.environ.get('RL_DD_CAP', -0.2)),
        }
    }

    print(f"Training on AU2201-AU2303 ({len(train_csvs)} files) -> {out_base}")
    train_res = train_rl_on_symbol(
        csv_path='',
        out_dir=out_base,
        timesteps=timesteps,
        window=window,
        transaction_cost_bps=transaction_cost_bps,
        reward_scale=reward_scale,
        policy_kwargs=None,
        algo_kwargs=algo_kwargs,
        seed=seed,
        do_eval=False,
        n_envs=1,
        csv_list=train_csvs,
        config_name='au22-2303-2308-2408-2509'
    )
    print('Train result:', train_res)
    if train_res.get('status') != 'ok':
        print('Training failed/aborted; stop.')
        return 1

    model_path = train_res.get('model_path')
    if not model_path or not Path(model_path).exists():
        print('Model file missing:', model_path)
        return 1

    # Validation
    for sym, csv_path in zip(valid_symbols, valid_csvs):
        eval_out_valid = os.path.join(out_base, f'eval_{sym}')
        os.makedirs(eval_out_valid, exist_ok=True)
        print('Evaluating on validation:', csv_path)
        vres = evaluate_saved_model(csv_path, model_path, eval_out_valid, window=window)
        print(f'Validation result {sym}:', vres)

    # Tests
    for sym, csv_path in zip(test_symbols, test_csvs):
        eval_out = os.path.join(out_base, f'eval_{sym}')
        os.makedirs(eval_out, exist_ok=True)
        print(f'Evaluating on test {sym}:', csv_path)
        tres = evaluate_saved_model(csv_path, model_path, eval_out, window=window)
        print(f'Test result {sym}:', tres)

    print('Done.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
