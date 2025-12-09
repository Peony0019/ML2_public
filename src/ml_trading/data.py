"""Data module: load and preprocess OHLCV data deterministically.

This module now includes helpers to load all CSVs under a `futures/` folder
and attempts to infer the datetime column for robustness.
"""
from typing import Tuple, Dict
import pandas as pd
import os


def _infer_datetime_col(df: pd.DataFrame) -> str:
    for c in ['datetime', 'date', 'time', 'timestamp']:
        if c in df.columns:
            return c
    # fallback: first column
    return df.columns[0]


def load_csv(path: str, index_col: str = None) -> pd.DataFrame:
    # enable OS-level memory mapping to speed up large CSV reads when supported
    df = pd.read_csv(path, memory_map=True)
    # attempt to find datetime column
    dt_col = index_col or _infer_datetime_col(df)
    try:
        df[dt_col] = pd.to_datetime(df[dt_col])
        df = df.set_index(dt_col)
    except Exception:
        # if parse fails, leave as-is and rely on numeric index
        pass
    return preprocess(df)


def load_futures_folder(folder: str) -> Dict[str, pd.DataFrame]:
    """Load all CSV files under `folder` and return dict name->DataFrame."""
    files = [f for f in os.listdir(folder) if f.lower().endswith('.csv')]
    out = {}
    for f in files:
        path = os.path.join(folder, f)
        try:
            df = load_csv(path)
            out[f] = df
        except Exception:
            # skip files that fail to load
            continue
    return out


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if df.index.is_monotonic_increasing is False:
        try:
            df = df.sort_index()
        except Exception:
            pass
    # Forward/backward fill
    df = df.ffill().bfill()
    # map common column name variants to expected names
    col_map = {}
    if 'last_price' in df.columns and 'close' not in df.columns:
        col_map['last_price'] = 'close'
    if 'highest' in df.columns and 'high' not in df.columns:
        col_map['highest'] = 'high'
    if 'lowest' in df.columns and 'low' not in df.columns:
        col_map['lowest'] = 'low'
    if 'amount' in df.columns and 'volume' not in df.columns:
        col_map['amount'] = 'volume'
    if 'oi' in df.columns and 'open_interest' not in df.columns:
        col_map['oi'] = 'open_interest'
    if col_map:
        df = df.rename(columns=col_map)
    # Ensure numeric columns exist
    for col in ['open', 'high', 'low', 'close', 'volume', 'open_interest']:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna()
    return df


def train_test_split(df: pd.DataFrame, train_frac: float = 0.7) -> Tuple[pd.DataFrame, pd.DataFrame]:
    n = len(df)
    split = int(n * train_frac)
    return df.iloc[:split].copy(), df.iloc[split:].copy()
