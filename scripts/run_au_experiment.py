#!/usr/bin/env python3
"""Run a short RL experiment: train on AU2201..AU2206, validate AU2208, test AU2301."""
import os
import sys
from pathlib import Path

# ensure local src is importable
sys.path.insert(0, 'src')

from ml_trading.rl_agent import train_rl_on_symbol, evaluate_saved_model


def make_csv(name):
    return os.path.join('data', 'futures', f"{name}.csv")


def main():
    train_symbols = ['AU2201', 'AU2202', 'AU2203', 'AU2204', 'AU2205', 'AU2206']
    valid_symbol = 'AU2208'
    test_symbol = 'AU2301'

    train_csvs = [make_csv(s) for s in train_symbols]
    valid_csv = make_csv(valid_symbol)
    test_csv = make_csv(test_symbol)

    # basic existence check
    missing = [p for p in train_csvs + [valid_csv, test_csv] if not Path(p).exists()]
    if missing:
        print('Missing CSV files:', missing)
        return

    out_base = os.path.join('results', 'rl_split', 'au2206-2208-2301')
    os.makedirs(out_base, exist_ok=True)

    # training params (short smoke test)
    timesteps = int(os.environ.get('RL_TIMESTEPS', 2000))
    window = int(os.environ.get('RL_WINDOW', 16))
    seed = int(os.environ.get('RL_SEED', 42))

    print(f"Training on: {train_symbols} (timesteps={timesteps}) -> out={out_base}")
    res = train_rl_on_symbol(csv_path='', out_dir=out_base, timesteps=timesteps, window=window,
                             transaction_cost_bps=0.0001, reward_scale=1.0,
                             policy_kwargs=None, algo_kwargs=None, seed=seed,
                             do_eval=False, n_envs=1, csv_list=train_csvs,
                             config_name='au2206-2208-2301')
    print('Train result:', res)
    if res.get('status') != 'ok':
        print('Training did not complete successfully; aborting evaluation.')
        return
    model_path = res.get('model_path')
    if not model_path or not Path(model_path).exists():
        print('Model file not found:', model_path)
        return

    # Evaluate on validation (AU2208)
    eval_out_valid = os.path.join(out_base, 'eval_AU2208')
    os.makedirs(eval_out_valid, exist_ok=True)
    print('Evaluating on validation:', valid_csv)
    vres = evaluate_saved_model(valid_csv, model_path, eval_out_valid, window=window)
    print('Validation eval result:', vres)

    # Evaluate on test (AU2301)
    eval_out_test = os.path.join(out_base, 'eval_AU2301')
    os.makedirs(eval_out_test, exist_ok=True)
    print('Evaluating on test:', test_csv)
    tres = evaluate_saved_model(test_csv, model_path, eval_out_test, window=window)
    print('Test eval result:', tres)


if __name__ == '__main__':
    main()
