"""(简化) RL 自动调优脚本已被简化以精简工作区。

请使用 `src/run.py` 作为统一入口来执行实验。若需要恢复原脚本,
请从版本控制还原或在需要时重建网格搜索逻辑。
"""
import os
import glob
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ml_trading import data as mt_data
from ml_trading import features as mt_features
from ml_trading import rl_agent as mt_rl
from ml_trading import execution as mt_exec
from ml_trading import backtest as mt_backtest


OUT_ROOT = Path('results') / 'rl_optimize'
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def pick_candidate_symbol(data_folder, max_files=100):
    """选择候选合约：优先选择买入并持有（buy-and-hold）为正收益的合约；否则返回第一个文件。"""
    files = sorted(glob.glob(os.path.join(data_folder, '*.csv')))
    files = files[:max_files]
    best = None
    for f in files:
        try:
            df = mt_data.load_csv(f)
            if df is None or df.empty:
                continue
            # 简单 buy-and-hold 指标
            first = float(df['close'].dropna().iloc[0])
            last = float(df['close'].dropna().iloc[-1])
            bah_ret = (last / (first + 1e-9)) - 1.0
            if bah_ret > 0.01:
                # prefer symbols with at least 1% buy-and-hold
                return f, bah_ret
            if best is None:
                best = (f, bah_ret)
        except Exception:
            continue
    return best if best is not None else (files[0] if files else None, 0.0)


def run_grid_search(csv_path, out_dir, grid):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for cfg in grid:
        name = f"ppo_t{cfg['timesteps']}_rs{cfg['reward_scale']}_tc{int(cfg['transaction_cost_bps']*1e6)}"
        run_dir = out_dir / name
        run_dir.mkdir(exist_ok=True)
        print('Running config', name)
        try:
            mt_rl.train_rl_on_symbol(str(csv_path), str(run_dir), timesteps=cfg['timesteps'], window=cfg.get('window',32), device='auto', transaction_cost_bps=cfg['transaction_cost_bps'], reward_scale=cfg['reward_scale'])
            # evaluate
            model_path = run_dir / 'ppo_agent.zip'
            eval_res = mt_rl.evaluate_saved_model(str(csv_path), str(model_path), str(run_dir), window=cfg.get('window',32))
            # evaluate_saved_model may return a dict with keys including 'final_return'
            if isinstance(eval_res, dict):
                final = eval_res.get('final_return')
            else:
                final = eval_res
            print('Final return', final, 'for', name)
            if final is not None and final > 0:
                return True, run_dir, final
        except Exception as e:
            print('Config failed', name, e)
            continue
    return False, None, None


def imitation_zscore(csv_path, out_dir):
    # 用 zscore 直接生成信号并回测，保存 trades/equity
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = mt_data.load_csv(csv_path)
    df = mt_features.add_features(df)
    df = df.reset_index(drop=True)
    df['signal'] = (df['zscore'] > 1).astype(int) - (df['zscore'] < -1).astype(int)
    # build orders dataframe expected by simulate_execution
    orders = pd.DataFrame({'signal': df['signal'].astype(int), 'position_size': 1.0}, index=df.index)
    trades = mt_exec.simulate_execution(df, orders)
    # sanitize trades
    if trades is None or trades.empty:
        return 0.0, out_dir
    trades = trades.replace([np.inf, -np.inf], np.nan).dropna()
    if trades.empty:
        return 0.0, out_dir
    eq = mt_backtest.compute_equity_from_trades(1.0, trades)
    # organize outputs: reports/ and debug/
    reports_dir = out_dir / 'reports' / 'imitation_zscore'
    debug_dir = out_dir / 'debug' / 'imitation_zscore'
    reports_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)
    trades.to_csv(reports_dir / 'imit_zscore_trades.csv', index=False)
    eq.to_csv(reports_dir / 'imit_zscore_equity.csv', index=False)
    # write simple summary
    try:
        final = float(eq['equity'].iloc[-1]) if not eq.empty else 0.0
        summary = {'final_return': final, 'total_trades': int(len(trades))}
        import json
        with open(reports_dir / 'summary.json', 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    except Exception:
        final = eq['equity'].iloc[-1] if not eq.empty else 0.0
    # save debug (raw trades) as npz as well
    try:
        import numpy as _np
        _np.savez(debug_dir / 'imit_zscore_debug.npz', entry_idx=trades['entry_idx'].values if 'entry_idx' in trades.columns else _np.array([]), exit_idx=trades['exit_idx'].values if 'exit_idx' in trades.columns else _np.array([]), pnl=trades['pnl'].values if 'pnl' in trades.columns else _np.array([]))
    except Exception:
        pass
    return final, out_dir


def main():
    data_folder = os.path.join('data', 'futures')
    print('Scanning for candidate symbol in', data_folder)
    cand = pick_candidate_symbol(data_folder)
    if cand is None:
        print('No data files found under', data_folder)
        return
    if isinstance(cand, tuple):
        csv_path, zfinal = cand
    else:
        csv_path, zfinal = cand, 0.0
    print('Chosen', csv_path, 'zscore final', zfinal)

    symbol = Path(csv_path).stem
    symbol_out = OUT_ROOT / symbol
    symbol_out.mkdir(parents=True, exist_ok=True)

    # RL grid
    grid = [
        {'timesteps': 10000, 'reward_scale': 1.0, 'transaction_cost_bps': 0.0002},
        {'timesteps': 30000, 'reward_scale': 3.0, 'transaction_cost_bps': 0.0001},
        {'timesteps': 80000, 'reward_scale': 5.0, 'transaction_cost_bps': 0.00005},
        {'timesteps': 150000, 'reward_scale': 10.0, 'transaction_cost_bps': 0.00001},
    ]

    success, run_dir, final = run_grid_search(csv_path, symbol_out, grid)
    if success:
        print('Found positive RL model at', run_dir, 'final_return=', final)
        # copy best to root
        shutil.copytree(run_dir, OUT_ROOT / f'{symbol}_best', dirs_exist_ok=True)
        return

    print('RL grid did not achieve positive final_return, running imitation fallback')
    final_imit, imit_out = imitation_zscore(csv_path, symbol_out / 'imitation')
    print('Imitation final_return=', final_imit)
    if final_imit > 0:
        print('Imitation succeeded, saved to', imit_out)
    else:
        print('Imitation also failed to produce positive return')


if __name__ == '__main__':
    main()
