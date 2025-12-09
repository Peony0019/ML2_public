"""Execution Agent: simulate slippage, fees and partial fills."""
import pandas as pd


def simulate_execution(df: pd.DataFrame, orders: pd.DataFrame, slippage_bps: float = 0.0005, fee_bps: float = 0.0001, min_volume_per_lot: float = 1.0):
    trades = []
    n = len(orders)
    for i in range(n):
        idx = orders.index[i]
        sig = int(orders.iloc[i]['signal'])
        size = float(orders.iloc[i]['position_size'])
        # use next tick's open as fill price (orders submitted at time idx, filled at next tick open)
        price = None
        try:
            if idx in df.index:
                pos = df.index.get_loc(idx)
                next_pos = pos + 1
                if next_pos < len(df):
                    row = df.iloc[next_pos]
                    vol = float(row['volume']) if 'volume' in row.index else None
                    vol_ok = (vol is None) or (vol >= float(min_volume_per_lot))
                    if vol_ok and 'open' in row.index:
                        price = float(row['open'])
                    else:
                        # fallback to accepting fill if high/low crosses previous price and volume ok
                        if vol_ok and 'high' in row.index and 'low' in row.index:
                            prev_price = float(df.iloc[pos]['close']) if 'close' in df.columns else None
                            if prev_price is not None:
                                if float(row['low']) <= prev_price <= float(row['high']):
                                    price = prev_price
        except Exception:
            price = None
        if price is None or size <= 0 or sig == 0:
            continue
        entry_price = price * (1 + slippage_bps * sig)
        cost = abs(size) * price * fee_bps
        # find exit when signal flips
        j = i + 1
        exit_price = None
        exit_idx = None
        while j < n:
            idx2 = orders.index[j]
            sig2 = int(orders.iloc[j]['signal'])
            if sig2 != sig:
                # exit is executed at next tick's open following the exit signal idx2
                try:
                    if idx2 in df.index:
                        pos2 = df.index.get_loc(idx2)
                        next_pos2 = pos2 + 1
                        if next_pos2 < len(df):
                            row2 = df.iloc[next_pos2]
                            vol2 = float(row2['volume']) if 'volume' in row2.index else None
                            vol2_ok = (vol2 is None) or (vol2 >= float(min_volume_per_lot))
                            if vol2_ok and 'open' in row2.index:
                                exit_price = float(row2['open'])
                            else:
                                if vol2_ok and 'high' in row2.index and 'low' in row2.index:
                                    prev2 = float(df.iloc[pos2]['close']) if 'close' in df.columns else None
                                    if prev2 is not None and float(row2['low']) <= prev2 <= float(row2['high']):
                                        exit_price = prev2
                except Exception:
                    exit_price = None
                exit_idx = idx2
                break
            j += 1
        if exit_price is None:
            exit_price = float(df.iloc[-1]['close'])
            exit_idx = orders.index[-1]
        exit_price = exit_price * (1 - slippage_bps * sig)
        pnl = (exit_price - entry_price) * size * sig - cost
        trades.append({'entry_idx': idx, 'exit_idx': exit_idx,
                       'entry_price': entry_price, 'exit_price': exit_price,
                       'qty': size, 'pnl': pnl, 'cost': cost})
    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        trades_df = pd.DataFrame(columns=['entry_idx', 'exit_idx', 'entry_price', 'exit_price', 'qty', 'pnl', 'cost'])
    return trades_df
