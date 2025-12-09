"""Backtest module: compute equity curve and basic metrics with plotting support."""
import pandas as pd
import numpy as np


def compute_equity_from_trades(initial_equity: float, trades: pd.DataFrame) -> pd.DataFrame:
    eq = initial_equity
    rows = []
    for _, t in trades.iterrows():
        eq += float(t['pnl'])
        rows.append({'exit_idx': t.get('exit_idx'), 'equity': eq})
    if not rows:
        return pd.DataFrame(columns=['exit_idx', 'equity'])
    return pd.DataFrame(rows)


def sharpe(returns, freq=252*24):
    r = np.array(returns)
    if len(r) < 2:
        return 0.0
    mean = np.mean(r) * freq
    std = np.std(r) * np.sqrt(freq)
    return mean / (std + 1e-9)


def metrics(equity_series: pd.Series) -> dict:
    if equity_series is None or equity_series.empty:
        return {'sharpe': 0.0, 'max_drawdown': 0.0}
    eq = np.array(equity_series)
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / (peak + 1e-9)
    max_dd = float(np.min(dd))
    rets = np.diff(eq) / (eq[:-1] + 1e-9)
    s = sharpe(rets)
    return {'sharpe': s, 'max_drawdown': max_dd}
