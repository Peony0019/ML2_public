import os
import json
import glob
import pandas as pd
import numpy as np
from pathlib import Path

# Baseline LightGBM-like threshold strategy (no external deps) 
# Strategy: compute rolling z-score of returns; long when z > upper; short when z < lower.

def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, memory_map=True)
    cols = [c.lower() for c in df.columns]
    df.columns = cols
    if 'datetime' in cols:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
        df = df.sort_values('datetime')
    if 'close' not in df.columns:
        # try typical price column fallbacks
        for c in ['price', 'last', 'close_price']:
            if c in df.columns:
                df['close'] = df[c]
                break
    df = df.dropna(subset=['close'])
    return df


def threshold_strategy(
    df: pd.DataFrame,
    window: int,
    upper: float,
    lower: float,
    initial_capital: float = 100000.0,
    max_leverage: float = 1.0,
    fee_bps: float = 0.0,
    fee_per_hand: float = 0.0,
):
    # prepare series
    close = df['close'].astype(float).values
    # per-step simple return; guard zeros
    prev = np.concatenate([[close[0]], close[:-1]])
    ret = (close - prev) / np.maximum(prev, 1e-8)
    # rolling stats
    roll_mean = pd.Series(ret).rolling(window).mean().fillna(0.0).values
    roll_std = pd.Series(ret).rolling(window).std().replace(0, np.nan)
    roll_std = roll_std.fillna(method='bfill').fillna(method='ffill').fillna(1e-8).values
    z = roll_mean / np.maximum(roll_std, 1e-8)

    # signal positions
    raw_pos = np.zeros_like(z, dtype=np.int8)
    raw_pos[z > upper] = 1
    raw_pos[z < lower] = -1

    # capital-constrained sizing: position value = equity * max_leverage
    equity = np.zeros_like(ret, dtype=np.float64)
    equity[0] = initial_capital
    pos_value = np.zeros_like(ret, dtype=np.float64)
    pos_dir = np.zeros_like(ret, dtype=np.int8)
    hands = np.zeros_like(ret, dtype=np.int64)
    pnl = np.zeros_like(ret, dtype=np.float64)
    fee = fee_bps / 10000.0

    for t in range(1, len(ret)):
        pos_dir[t] = raw_pos[t]
        target_value = equity[t-1] * max_leverage
        # integer hands sizing (each hand approximated as 1 * close)
        # hands represent number of contracts; clamp >=0
        hands[t] = int(max(0, np.floor(target_value / max(close[t], 1e-8))))
        pos_value[t] = hands[t] * close[t]
        # transaction fee: either bps on notional (legacy) or fixed per-hand per change
        turn = 1 if pos_dir[t] != pos_dir[t-1] else 0
        if fee_per_hand and fee_per_hand > 0:
            delta_hands = abs(hands[t] - hands[t-1])
            trade_cost = float(delta_hands * fee_per_hand)
        else:
            trade_cost = float(pos_value[t] * fee * turn)
        pnl_t = pos_dir[t] * hands[t] * (close[t] - close[t-1]) - trade_cost
        pnl[t] = pnl_t
        equity[t] = equity[t-1] + pnl_t
        # prevent negatives exploding
        if not np.isfinite(equity[t]):
            equity[t] = equity[t-1]

    return pos_dir, pnl, equity


def run_baseline(
    input_glob: str,
    out_dir: str,
    window: int = 64,
    upper: float = 1.0,
    lower: float = -1.0,
    capital: float = 100000.0,
    leverage: float = 1.0,
    fee_bps: float = 0.0,
    fee_per_hand: float = 0.0,
):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    results = []
    files = glob.glob(input_glob)
    for f in files:
        try:
            print(f"[LGBM-Baseline] 回测: {f} -> 输出目录: {out_dir}")
            df = load_csv(f)
            pos, pnl, equity = threshold_strategy(
                df,
                window=window,
                upper=upper,
                lower=lower,
                initial_capital=capital,
                max_leverage=leverage,
                fee_bps=fee_bps,
                fee_per_hand=fee_per_hand,
            )
            out_base = os.path.join(out_dir, Path(f).stem)
            trades_path = out_base + '_lgbm_trades.csv'
            equity_path = out_base + '_lgbm_equity.csv'
            pd.DataFrame({'position': pos, 'pnl': pnl, 'equity': equity}).to_csv(trades_path, index=False)
            pd.DataFrame({'equity': equity}).to_csv(equity_path, index=False)
            final_equity = float(equity[-1]) if len(equity) else capital
            final_return = final_equity - capital
            results.append({
                'file': f,
                'final_equity': final_equity,
                'final_return': final_return,
                'capital': capital,
                'leverage': leverage,
                'fee_bps': fee_bps,
                'fee_per_hand': fee_per_hand,
                'trades': trades_path,
                'equity': equity_path,
            })
        except Exception as e:
            results.append({'file': f, 'error': str(e)})
    summary_path = os.path.join(out_dir, 'lgbm_baseline_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[LGBM-Baseline] 完成，汇总写入: {summary_path}")


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--glob', type=str, default='data/futures/AU25*.csv')
    ap.add_argument('--out', type=str, default='results/lgbm_baseline')
    ap.add_argument('--window', type=int, default=64)
    ap.add_argument('--upper', type=float, default=1.0)
    ap.add_argument('--lower', type=float, default=-1.0)
    ap.add_argument('--capital', type=float, default=100000.0)
    ap.add_argument('--leverage', type=float, default=1.0)
    ap.add_argument('--fee_bps', type=float, default=0.0)
    ap.add_argument('--fee_per_hand', type=float, default=0.0)
    args = ap.parse_args()
    run_baseline(
        args.glob,
        args.out,
        window=args.window,
        upper=args.upper,
        lower=args.lower,
        capital=args.capital,
        leverage=args.leverage,
        fee_bps=args.fee_bps,
        fee_per_hand=args.fee_per_hand,
    )
