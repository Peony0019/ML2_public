"""Risk Agent: filters unsafe signals and computes position sizes."""
import pandas as pd


def volatility_filter(df: pd.DataFrame, vol_threshold: float) -> pd.Series:
    return df['vol'] <= vol_threshold


def position_size_from_risk(equity: float, vol: float, risk_per_trade: float = 0.01, price: float = 1.0) -> float:
    denom = max(vol * price, 1e-6)
    size = (equity * risk_per_trade) / denom
    return max(size, 0.0)


def apply_risk(df: pd.DataFrame, signals: pd.DataFrame, equity: float,
               vol_limit: float = 0.05, risk_per_trade: float = 0.01) -> pd.DataFrame:
    out = signals.copy()
    allowed = volatility_filter(df, vol_limit)
    out['allowed'] = allowed.reindex(out.index).fillna(False)
    out['position_size'] = 0.0
    for idx in out.index:
        if not out.at[idx, 'allowed']:
            out.at[idx, 'position_size'] = 0.0
            continue
        vol = float(df.at[idx, 'vol']) if idx in df.index else 1e-6
        price = float(df.at[idx, 'close']) if idx in df.index else 1.0
        size = position_size_from_risk(equity, vol, risk_per_trade, price)
        out.at[idx, 'position_size'] = size * abs(out.at[idx, 'score'])
    return out
