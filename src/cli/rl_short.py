r"""CLI: Quick single-symbol short RL training.

Moved from `src/run_one_rl_short.py` to `src/cli/rl_short.py`.
"""
import os
import sys
sys.path.insert(0, 'src')
from pathlib import Path
import glob
from ml_trading.rl_agent import train_rl_on_symbol


def pick_first_csv():
    files = sorted(glob.glob(os.path.join('data', 'futures', '*.csv')))
    return files[0] if files else None


def main():
    csv_path = pick_first_csv()
    if not csv_path:
        print('No CSV files under data/futures')
        return
    out_dir = os.path.join('results', 'rl_short', Path(csv_path).stem)
    print('Running short RL test on', csv_path, '->', out_dir)

    policy_kwargs = {'net_arch': [dict(pi=[128, 128], vf=[128, 128])]} 
    algo_kwargs = {'n_steps': 512, 'batch_size': 64, 'n_epochs': 3, 'learning_rate': 3e-4}

    res = train_rl_on_symbol(csv_path, out_dir, timesteps=2000, window=16, device=None,
                             transaction_cost_bps=0.0001, reward_scale=1.0,
                             policy_kwargs=policy_kwargs, algo_kwargs=algo_kwargs, seed=42)
    print('Training result:', res)


if __name__ == '__main__':
    main()
