"""Feature Agent: construct compact, informative states."""
import pandas as pd


def add_features(df: pd.DataFrame, short=8, long=24) -> pd.DataFrame:
    df = df.copy()
    df['ret'] = df['close'].pct_change().fillna(0)
    df['logret'] = (df['close'].pct_change()).fillna(0)
    # avoid deprecated fillna(method=...) usage
    df['vol'] = df['ret'].rolling(window=long).std()
    df['vol'] = df['vol'].bfill()
    df['ma_short'] = df['close'].rolling(window=short).mean()
    df['ma_long'] = df['close'].rolling(window=long).mean()
    df['zscore'] = (df['close'] - df['ma_long']) / (df['vol'] + 1e-9)
    df = df.dropna()
    return df
