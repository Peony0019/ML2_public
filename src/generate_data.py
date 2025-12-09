"""Generate synthetic gold futures OHLCV data for demo (moved to src)."""
import os
import pandas as pd
import numpy as np


def generate_ohlcv(start='2020-01-01', days=1500, freq='H'):
    rng = pd.date_range(start, periods=days, freq=freq)
    n = len(rng)
    np.random.seed(42)
    price = 1700 + np.cumsum(np.random.normal(0, 1.0, size=n)) + np.linspace(0, 50, n)
    high = price + np.abs(np.random.normal(0, 1.2, size=n))
    low = price - np.abs(np.random.normal(0, 1.2, size=n))
    open_ = price + np.random.normal(0, 0.5, size=n)
    close = price + np.random.normal(0, 0.5, size=n)
    volume = np.abs(np.random.normal(1000, 300, size=n)).astype(int)
    oi = (np.abs(np.random.normal(10000, 2000, size=n))).astype(int)

    df = pd.DataFrame({
        'datetime': rng,
        'open': open_,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume,
        'open_interest': oi,
    })
    df.set_index('datetime', inplace=True)
    return df


def main(out_dir=None):
    base = os.path.dirname(__file__)
    out_dir = out_dir or os.path.join(base, '..', 'data')
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    df = generate_ohlcv()
    path = os.path.join(out_dir, 'gold_futures.csv')
    df.to_csv(path)
    print(f'Wrote demo data to {path} (rows={len(df)})')


if __name__ == '__main__':
    main()
