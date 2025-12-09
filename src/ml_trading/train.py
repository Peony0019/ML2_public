"""Training / orchestration: run a simple walk-forward demo and backtest using the modular agents.

This version trains a small sklearn classifier as the Signal Agent (A) and
adds logging and plots for the equity curve / drawdown (C).
"""
import os
import logging
import pandas as pd
import matplotlib.pyplot as plt

from .data import load_csv
from .features import add_features
from .model import train_model, predict_scores
from .signal import from_scores
from .risk import apply_risk
from .execution import simulate_execution
from .backtest import compute_equity_from_trades, metrics
from .replay import ReplayBuffer


def plot_equity(eq_df: pd.DataFrame, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    if eq_df.empty:
        return None
    plt.figure(figsize=(8, 4))
    plt.plot(eq_df['equity'].values)
    plt.title('Equity Curve')
    plt.xlabel('Trade #')
    plt.ylabel('Equity')
    path = os.path.join(out_dir, 'equity_curve.png')
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    # drawdown
    eq = eq_df['equity'].values
    peak = pd.Series(eq).cummax()
    dd = (pd.Series(eq) - peak) / (peak + 1e-9)
    plt.figure(figsize=(8, 3))
    plt.plot(dd.values)
    plt.title('Drawdown')
    plt.xlabel('Trade #')
    plt.ylabel('Drawdown')
    path2 = os.path.join(out_dir, 'drawdown.png')
    plt.tight_layout()
    plt.savefig(path2)
    plt.close()
    return path, path2


def run_demo(data_path: str, initial_equity: float = 100000.0):
    logger = logging.getLogger(__name__)
    df = load_csv(data_path)
    df = add_features(df)

    # train/test split (walk-forward simple)
    n = len(df)
    split = int(n * 0.7)
    train_df = df.iloc[:split].copy()
    test_df = df.iloc[split:].copy()

    # Train sklearn model on train_df
    model = train_model(train_df)
    # Predict probabilities on test set
    probs = predict_scores(model, test_df)
    signals_df = from_scores(probs, test_df.index, pos_thresh=0.55, neg_thresh=0.45)

    # Attach scores back to test_df for risk sizing
    signals_df = signals_df.reindex(test_df.index)
    risked = apply_risk(test_df, signals_df, equity=initial_equity, vol_limit=0.05, risk_per_trade=0.005)

    # Execution
    trades = simulate_execution(test_df, risked)

    # Backtest
    eq_df = compute_equity_from_trades(initial_equity, trades)
    met = metrics(eq_df['equity'] if not eq_df.empty else pd.Series(dtype=float))

    # Logging and plots
    # write outputs to project-root `results/` directory for easy access
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'results'))
    os.makedirs(out_dir, exist_ok=True)
    logger.info('Metrics: %s', met)
    plot_paths = plot_equity(eq_df, out_dir)
    if plot_paths:
        logger.info('Saved plots: %s, %s', plot_paths[0], plot_paths[1])

    # Replay logging (sample)
    rb_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'replay.csv'))
    rb = ReplayBuffer(rb_path)
    for i in range(min(50, len(risked))):
        idx = risked.index[i]
        state = test_df.loc[idx].to_dict()
        action = risked.loc[idx].to_dict()
        rb.add(state, action, 0.0, {})
    rb.save()

    return {'trades': trades, 'equity': eq_df, 'metrics': met, 'plots': plot_paths}
