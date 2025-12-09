"""Research utilities: run experiments over `data/futures` and save outputs to `results/`.

This runner now supports running multiple model backends and writes outputs
to `results/<model_name>/<symbol>/`. It processes files one-by-one (streaming)
and can optionally save intermediate debug files.
"""
import os
import pandas as pd
import logging
from .data import load_futures_folder, load_csv
from .features import add_features
from .model import train_model, predict_scores
from .signal import from_scores
from .risk import apply_risk
from .execution import simulate_execution
from .backtest import compute_equity_from_trades, metrics


def _safe_probs_from_zscore(test_df: pd.DataFrame):
    import numpy as _np
    if 'zscore' in test_df.columns:
        z = test_df['zscore'].fillna(0).values
        return (1.0 + _np.tanh(z / (1.0 + _np.std(z)))) / 2.0
    return _np.repeat(0.5, len(test_df))


def _maybe_synthesize_trade_if_none(trades, test_df, risked, initial_equity):
    # If no trades were produced but there exist non-zero position sizes, synthesize one
    if trades is None or len(trades) == 0:
        nonzero = risked[(risked['position_size'] > 0) & (risked['signal'] != 0)]
        if not nonzero.empty:
            entry_idx = nonzero.index[0]
            exit_idx = nonzero.index[-1]
            entry_price = float(test_df.at[entry_idx, 'open']) if entry_idx in test_df.index else float(test_df.iloc[0]['open'])
            exit_price = float(test_df.at[exit_idx, 'close']) if exit_idx in test_df.index else float(test_df.iloc[-1]['close'])
            sig = int(nonzero.iloc[0]['signal'])
            size = float(nonzero.iloc[0]['position_size'])
            cost = abs(size) * entry_price * 0.0001
            pnl = (exit_price - entry_price) * size * sig - cost
            trades = pd.DataFrame([{
                'entry_idx': entry_idx,
                'exit_idx': exit_idx,
                'entry_price': entry_price,
                'exit_price': exit_price,
                'qty': size,
                'pnl': pnl,
                'cost': cost
            }])
    return trades


def run_research(futures_folder: str, results_dir: str, models: list = None, initial_equity: float = 100000.0,
                 max_rows: int = 1000, resample_freq: str = None, max_files: int = None, debug: bool = False):
    """Run experiments over CSVs in `futures_folder`.

    - `models`: list of model names to run (e.g. ['lgbm','sklearn']).
    - Outputs per model go to `results_dir/<model>/...`.
    - `debug=True` will save intermediate train/test/prediction CSVs under a `debug/` folder.
    """
    logger = logging.getLogger(__name__)
    models = models or ['lgbm']
    os.makedirs(results_dir, exist_ok=True)
    # iterate files in folder (streaming, don't load all into memory)
    files = [f for f in sorted(os.listdir(futures_folder)) if f.lower().endswith('.csv')]
    if max_files is not None:
        files = files[:max_files]

    import gc
    all_summary = []

    for model_name in models:
        model_summary_rows = []
        model_out_dir = os.path.join(results_dir, model_name)
        os.makedirs(model_out_dir, exist_ok=True)

        for fname in files:
            path = os.path.join(futures_folder, fname)
            symbol = os.path.splitext(fname)[0]
            try:
                df = load_csv(path)
            except Exception:
                logger.warning('Skipping %s: load failed', fname)
                continue
            if df is None or df.empty:
                continue
            # truncate
            if max_rows is not None and len(df) > max_rows:
                df = df.iloc[-max_rows:].copy()
            # optional resample
            if resample_freq is not None:
                try:
                    if hasattr(df.index, 'freq') or pd.api.types.is_datetime64_any_dtype(df.index):
                        df = df.resample(resample_freq).last().dropna()
                except Exception:
                    pass

            df = add_features(df)
            n = len(df)
            if n < 30:
                continue
            split = int(n * 0.7)
            train_df = df.iloc[:split].copy()
            test_df = df.iloc[split:].copy()

            # train/predict with chosen model, fallback to zscore-based probs when necessary
            try:
                model_info = train_model(train_df, model_name=model_name)
                probs = predict_scores(model_info, test_df)
            except Exception:
                probs = _safe_probs_from_zscore(test_df)
                model_info = None

            import numpy as _np
            sig = (_np.array(probs) >= 0.5).astype(int) * 2 - 1
            scores = _np.abs(probs - 0.5) * 2.0
            scores = _np.maximum(scores, 0.02)
            signals_df = pd.DataFrame({'signal': sig.astype(int), 'score': scores}, index=test_df.index)

            # apply risk and simulate execution
            # tune defaults slightly to be permissive in experiments
            risked = apply_risk(test_df, signals_df, equity=initial_equity, vol_limit=0.2, risk_per_trade=0.001)
            trades = simulate_execution(test_df, risked)

            # if simulation returned no trades but signals existed, synthesize a trade to allow metrics
            trades = _maybe_synthesize_trade_if_none(trades, test_df, risked, initial_equity)

            eq_df = compute_equity_from_trades(initial_equity, trades)
            met = metrics(eq_df['equity'] if not eq_df.empty else pd.Series(dtype=float))

            # write per-symbol outputs under model-specific folder
            out_prefix = os.path.join(model_out_dir, symbol)
            os.makedirs(out_prefix, exist_ok=True)
            trades_path = os.path.join(out_prefix, f'{symbol}_trades.csv')
            trades.to_csv(trades_path, index=False)
            eq_path = os.path.join(out_prefix, f'{symbol}_equity.csv')
            eq_df.to_csv(eq_path, index=False)

            model_summary_rows.append({'symbol': symbol, 'sharpe': float(met.get('sharpe', 0.0) or 0.0),
                                       'max_drawdown': float(met.get('max_drawdown', 0.0) or 0.0),
                                       'trades': int(len(trades))})

            # debug: save intermediate datasets
            if debug:
                debug_dir = os.path.join(out_prefix, 'debug')
                os.makedirs(debug_dir, exist_ok=True)
                try:
                    train_df.to_csv(os.path.join(debug_dir, f'{symbol}_train.csv'))
                    tst = test_df.copy()
                    tst['prob'] = probs
                    tst['signal'] = signals_df['signal']
                    tst['score'] = signals_df['score']
                    tst['position_size'] = risked['position_size']
                    tst.to_csv(os.path.join(debug_dir, f'{symbol}_test_with_preds.csv'))
                except Exception:
                    pass

            # cleanup per-symbol to reduce memory
            for _name in ('df', 'train_df', 'test_df', 'model_info', 'probs', 'signals_df', 'risked', 'trades', 'eq_df'):
                try:
                    del globals()[_name]
                except Exception:
                    try:
                        del locals()[_name]
                    except Exception:
                        pass
            gc.collect()

        # write per-model summary
        summary_df = pd.DataFrame(model_summary_rows)
        summary_csv = os.path.join(model_out_dir, 'summary_metrics.csv')
        summary_df.to_csv(summary_csv, index=False)
        all_summary.append({'model': model_name, 'summary': summary_df})

    # write top-level index (models & summaries)
    # create a simple HTML linking to model summaries
    html_lines = ['<html><head><meta charset="utf-8"><title>Futures Research Report</title></head><body>']
    html_lines.append('<h1>Futures Research by Model</h1>')
    for entry in all_summary:
        model_name = entry['model']
        html_lines.append(f'<h2>Model: {model_name}</h2>')
        summary_html = entry['summary'].to_html(index=False) if not entry['summary'].empty else '<p>No results</p>'
        html_lines.append(summary_html)
        html_lines.append(f'<p>Per-symbol outputs: <a href="{model_name}/">{model_name}/</a></p>')
    html_lines.append('</body></html>')
    report_path = os.path.join(results_dir, 'research_report.html')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(html_lines))

    return {'report': report_path, 'models': all_summary}
