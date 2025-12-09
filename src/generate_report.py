r"""Generate a consolidated HTML report from results/ runs.

Scans results/ for run folders, loads per-run equity/trades CSVs, computes key metrics
(Sharpe, max drawdown, hit-rate), and renders a standalone HTML summary with plots.

Usage (from project root):

    C:/ProgramData/anaconda3/python.exe src/generate_report.py --results results --out results/summary_report.html

"""
import os
import io
import base64
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# project modules for data/features/risk
from ml_trading.data import load_csv
from ml_trading.features import add_features
from ml_trading import risk as risk_mod

plt.switch_backend('Agg')


def compute_metrics(equity: pd.Series, trades: Optional[pd.DataFrame] = None) -> Dict[str, float]:
    # Robust handling for empty/non-finite series
    if equity is None or len(equity) < 2:
        return {
            "final_equity": np.nan,
            "return": np.nan,
            "sharpe": np.nan,
            "max_dd": np.nan,
            "hit_rate": np.nan,
            "volatility": np.nan,
            "cvar_95": np.nan,
            "turnover": np.nan,
        }
    equity = pd.Series(equity).astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if equity.empty or len(equity) < 2:
        return {
            "final_equity": np.nan,
            "return": np.nan,
            "sharpe": np.nan,
            "max_dd": np.nan,
            "hit_rate": np.nan,
            "volatility": np.nan,
            "cvar_95": np.nan,
            "turnover": np.nan,
        }
    ret = equity.diff().fillna(0.0)
    mu = float(ret.mean())
    sd = float(ret.std(ddof=0))
    sharpe = float(mu / sd) if (sd is not None and sd > 1e-12 and np.isfinite(sd)) else np.nan
    vol = float(sd) if np.isfinite(sd) else np.nan
    # 95% CVaR (expected shortfall)
    try:
        q = np.nanpercentile(ret.values, 5)
        cvar_95 = float(ret[ret <= q].mean()) if np.isfinite(q) else np.nan
    except Exception:
        cvar_95 = np.nan
    # max drawdown
    try:
        roll_max = equity.cummax()
        drawdown = equity / roll_max - 1.0
        max_dd = float(drawdown.min()) if not drawdown.empty else np.nan
    except Exception:
        max_dd = np.nan
    # hit-rate and turnover from trades if available
    hit_rate = np.nan
    turnover = np.nan
    try:
        if trades is not None and not trades.empty:
            if 'reward' in trades.columns:
                wins = (trades['reward'] > 0).sum()
                total = len(trades)
                hit_rate = float(wins / total) if total > 0 else np.nan
            if 'position' in trades.columns:
                pos = trades['position'].astype(float).values
                turnover = float(np.nansum(np.abs(np.diff(pos))))
    except Exception:
        pass
    return {
        "final_equity": float(equity.iloc[-1]),
        "return": float(equity.iloc[-1] - equity.iloc[0]),
        "sharpe": sharpe,
        "volatility": vol,
        "max_dd": max_dd,
        "hit_rate": hit_rate,
        "cvar_95": cvar_95,
        "turnover": turnover,
    }


def plot_equity(equity: pd.Series, title: str) -> str:
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(range(len(equity)), equity.values, lw=1.5)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format='png', dpi=150)
    plt.close(fig)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode('ascii')
    return f"data:image/png;base64,{b64}"


def plot_equity_multi(equities: Dict[str, pd.Series], title: str) -> str:
    fig, ax = plt.subplots(figsize=(9, 3))
    for name, series in equities.items():
        if series is None or len(series) == 0:
            continue
        ax.plot(range(len(series)), series.values, lw=1.4, label=name)
    ax.set_title(title)
    ax.set_xlabel('step')
    ax.set_ylabel('equity')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=8)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format='png', dpi=150)
    plt.close(fig)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode('ascii')
    return f"data:image/png;base64,{b64}"


def scan_results(root: Path) -> List[Tuple[str, str, Path]]:
    runs = []
    if not root.exists():
        return runs
    for run_dir in root.iterdir():
        if not run_dir.is_dir():
            continue
        # handle case where organizer created an extra nested folder with same name
        try:
            nested = [p for p in run_dir.iterdir()]
        except Exception:
            nested = []
        if len(nested) == 1 and nested[0].is_dir() and nested[0].name == run_dir.name:
            actual_run_dir = nested[0]
        else:
            actual_run_dir = run_dir

        # First, look for conventional symbol directories containing equity/trades files
        found = False
        try:
            for symbol_dir in actual_run_dir.iterdir():
                if not symbol_dir.is_dir():
                    continue
                # check for expected files
                try:
                    has_equity = any(symbol_dir.glob('*_equity.csv')) or any(symbol_dir.glob('rl_equity.csv'))
                    has_trades = any(symbol_dir.glob('*_trades.csv')) or any(symbol_dir.glob('rl_trades.csv'))
                except Exception:
                    has_equity = False
                    has_trades = False
                if has_equity or has_trades:
                    runs.append((run_dir.name, symbol_dir.name, symbol_dir))
                    found = True
        except Exception:
            pass

        # If nothing found, check for a reports/ folder with model subfolders
        if not found:
            rpt = actual_run_dir / 'reports'
            if rpt.exists() and rpt.is_dir():
                try:
                    for model_dir in rpt.iterdir():
                        if not model_dir.is_dir():
                            continue
                        try:
                            has_equity = any(model_dir.glob('*_equity.csv')) or any(model_dir.glob('rl_equity.csv'))
                            has_trades = any(model_dir.glob('*_trades.csv')) or any(model_dir.glob('rl_trades.csv'))
                        except Exception:
                            has_equity = False
                            has_trades = False
                        if has_equity or has_trades:
                            runs.append((run_dir.name, model_dir.name, model_dir))
                except Exception:
                    pass
        # Also check evaluations/<eval_name>/reports/<model>/ for equity/trades
        evals_dir = actual_run_dir / 'evaluations'
        if evals_dir.exists() and evals_dir.is_dir():
            try:
                for eval_dir in evals_dir.iterdir():
                    if not eval_dir.is_dir():
                        continue
                    rpt2 = eval_dir / 'reports'
                    if not rpt2.exists() or not rpt2.is_dir():
                        continue
                    for model_dir in rpt2.iterdir():
                        if not model_dir.is_dir():
                            continue
                        try:
                            has_equity = any(model_dir.glob('*_equity.csv')) or any(model_dir.glob('rl_equity.csv'))
                            has_trades = any(model_dir.glob('*_trades.csv')) or any(model_dir.glob('rl_trades.csv'))
                        except Exception:
                            has_equity = False
                            has_trades = False
                        if has_equity or has_trades:
                            # use eval_dir.name as the symbol/segment identifier
                            runs.append((run_dir.name, eval_dir.name, model_dir))
            except Exception:
                pass
    return runs


def load_run(symbol_path: Path) -> Tuple[Optional[pd.Series], Optional[pd.DataFrame]]:
    """Load equity/trades for a run directory.

    Compatible with RL outputs (rl_equity.csv/rl_trades.csv) and generic
    model outputs like LGBM (e.g., <symbol>_equity.csv / <symbol>_trades.csv).
    """
    # Preferred RL naming
    eq_file = symbol_path / 'rl_equity.csv'
    tr_file = symbol_path / 'rl_trades.csv'
    # Fallback: any *_equity.csv / *_trades.csv
    if not eq_file.exists():
        try:
            alt = sorted(symbol_path.glob('*_equity.csv'))
            if alt:
                eq_file = alt[0]
        except Exception:
            pass
    if not tr_file.exists():
        try:
            alt = sorted(symbol_path.glob('*_trades.csv'))
            if alt:
                tr_file = alt[0]
        except Exception:
            pass

    equity = None
    trades = None
    try:
        if eq_file.exists():
            df = pd.read_csv(eq_file)
            # try (step,equity) columns first; else use index range
            if 'step' in df.columns and 'equity' in df.columns:
                s = pd.Series(df['equity'].values, index=df['step'].values)
            elif 'equity' in df.columns:
                s = pd.Series(df['equity'].values, index=range(len(df)))
            else:
                s = pd.Series(df.iloc[:, -1].values, index=range(len(df)))
            equity = s
    except Exception:
        equity = None
    try:
        if tr_file.exists():
            trades = pd.read_csv(tr_file)
    except Exception:
        trades = None
    return equity, trades


def compute_buy_hold_equity(df: pd.DataFrame, length: Optional[int] = None, initial_equity: float = 100000.0) -> pd.Series:
    if length is not None and length > 0:
        df = df.iloc[-length:]
    close = df['close'].astype(float).values
    if len(close) < 2:
        return pd.Series(dtype=float)
    pnl = np.diff(close)  # 1 unit long
    equity = initial_equity + np.concatenate([[0.0], np.cumsum(pnl)])
    return pd.Series(equity, index=range(len(equity)))


def compute_ma_crossover_equity(df: pd.DataFrame, length: Optional[int] = None, short: int = 8, long: int = 24,
                                 long_short: bool = False, apply_risk: bool = True,
                                 vol_gate_quantile: float = 0.9, cost_bps: float = 0.0,
                                 initial_equity: float = 100000.0) -> Tuple[pd.Series, Dict[str, float]]:
    df_feat = add_features(df, short=short, long=long)
    if length is not None and length > 0:
        df_feat = df_feat.iloc[-length:]
    # signals
    sig_long = (df_feat['ma_short'] > df_feat['ma_long']).astype(int)
    if long_short:
        signals = sig_long.replace({0: -1, 1: 1})
    else:
        signals = sig_long  # long/flat
    # risk gating
    gate_stats = {"allowed_rate": np.nan, "veto_count": 0}
    if apply_risk and 'vol' in df_feat.columns:
        vol_limit = float(df_feat['vol'].quantile(vol_gate_quantile)) if df_feat['vol'].notna().any() else np.inf
        allowed = risk_mod.volatility_filter(df_feat, vol_limit)
        veto = (signals != 0) & (~allowed)
        signals = signals.where(allowed, 0)
        gate_stats["allowed_rate"] = float(allowed.mean())
        gate_stats["veto_count"] = int(veto.sum())
    # equity with optional transaction cost when signal changes
    close = df_feat['close'].astype(float).values
    if len(close) < 2:
        return pd.Series(dtype=float), gate_stats
    pos = signals.values
    price_diff = np.diff(close)
    pnl = pos[:-1] * price_diff
    if cost_bps and cost_bps > 0:
        delta_pos = np.abs(np.diff(pos))
        # approximate cost on entry at next step price
        cost = delta_pos * close[1:] * (cost_bps / 10000.0)
        pnl = pnl - cost
    equity = initial_equity + np.concatenate([[0.0], np.cumsum(pnl)])
    return pd.Series(equity, index=range(len(equity))), gate_stats


def render_html(sections: List[str]) -> str:
    css = """
    body { font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif; margin: 24px; }
    h1 { margin-bottom: 0.25rem; }
    h2 { margin-top: 2rem; }
    .card { border: 1px solid #e5e7eb; border-radius: 8px; padding: 16px; margin: 12px 0; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border-bottom: 1px solid #e5e7eb; padding: 8px; text-align: left; }
    .metric { font-weight: 600; }
    .muted { color: #6b7280; }
    """
    head = f"<head><meta charset='utf-8'><title>Trading Research Summary</title><style>{css}</style></head>"
    body = "\n".join(sections)
    return f"<html>{head}<body>{body}</body></html>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--out', default='results/summary_report.html')
    ap.add_argument('--config', default=None, help='Path to JSON config to override parameters')
    # Baseline and risk gating parameters
    ap.add_argument('--ma-short', type=int, default=8, dest='ma_short')
    ap.add_argument('--ma-long', type=int, default=24, dest='ma_long')
    ap.add_argument('--ma-long-short', action='store_true', default=False, dest='ma_long_short',
                    help='Use long/short MA crossover instead of long/flat')
    ap.add_argument('--cost-bps', type=float, default=0.01, dest='cost_bps',
                    help='Transaction cost in basis points applied on position changes')
    ap.add_argument('--vol-quantile', type=float, default=0.9, dest='vol_quantile',
                    help='Volatility quantile for risk gating (0-1)')
    ap.add_argument('--sensitivity', action='store_true', default=False,
                    help='Also compute a few baseline sensitivity variants and add to report')
    args = ap.parse_args()

    # Load JSON config if provided and override args
    config_variants = []
    if args.config:
        try:
            cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
            for k in ['ma_short', 'ma_long', 'ma_long_short', 'cost_bps', 'vol_quantile', 'sensitivity']:
                if k in cfg:
                    setattr(args, k, cfg[k])
            if 'variants' in cfg and isinstance(cfg['variants'], list):
                config_variants = cfg['variants']
        except Exception as e:
            print('Failed to read config:', e)
            config_variants = []

    root = Path(args.results)
    runs = scan_results(root)
    sections = []

    sections.append("<h1>Trading Research Summary</h1>")
    sections.append("<p class='muted'>Aggregated from results/ runs. Metrics are per-step unless otherwise noted.</p>")

    cards = []
    # collect per-model stats for aggregation
    model_agg = {}
    for run_name, symbol, path in runs:
        equity, trades = load_run(path)
        if equity is None:
            continue
        # Try to load raw data for baselines and risk gating stats aligned by length
        # 1) Prefer per-run snapshot csv_path (e.g., RL ppo_params.json)
        data_csv = None
        try:
            snap = path / 'ppo_params.json'
            if snap.exists():
                with open(snap, 'r', encoding='utf-8') as f:
                    snap_cfg = json.load(f)
                    csv_path = snap_cfg.get('csv_path') or snap_cfg.get('csv')
                    if csv_path and Path(csv_path).exists():
                        data_csv = Path(csv_path)
        except Exception:
            data_csv = None
        # 2) Fallback to conventional location data/futures/<symbol>.csv
        if data_csv is None:
            data_csv = Path('data') / 'futures' / f"{symbol}.csv"
        bh_equity = None
        ma_equity = None
        gate_stats = None
        sens_curves = {}
        if data_csv and Path(data_csv).exists():
            try:
                df = load_csv(str(data_csv))
                # align length with RL equity length to approximate test segment
                length = int(len(equity))
                bh_equity = compute_buy_hold_equity(df, length=length)
                ma_equity, gate_stats = compute_ma_crossover_equity(
                    df,
                    length=length,
                    short=int(args.ma_short),
                    long=int(args.ma_long),
                    long_short=bool(args.ma_long_short),
                    apply_risk=True,
                    vol_gate_quantile=float(args.vol_quantile),
                    cost_bps=float(args.cost_bps),
                )
                # sensitivity variants (limited set) for quick side-by-side
                if args.sensitivity:
                    # Variant 1: Higher vol threshold (more permissive)
                    ma_q95, _ = compute_ma_crossover_equity(
                        df, length=length, short=int(args.ma_short), long=int(args.ma_long),
                        long_short=bool(args.ma_long_short), apply_risk=True, vol_gate_quantile=0.95,
                        cost_bps=float(args.cost_bps)
                    )
                    sens_curves['MA q=0.95'] = ma_q95
                    # Variant 2: Higher cost
                    ma_cost, _ = compute_ma_crossover_equity(
                        df, length=length, short=int(args.ma_short), long=int(args.ma_long),
                        long_short=bool(args.ma_long_short), apply_risk=True, vol_gate_quantile=float(args.vol_quantile),
                        cost_bps=0.5
                    )
                    sens_curves['MA cost=0.5bps'] = ma_cost
                    # Variant 3: Long/Short toggle (if baseline is long/flat)
                    if not bool(args.ma_long_short):
                        ma_ls, _ = compute_ma_crossover_equity(
                            df, length=length, short=int(args.ma_short), long=int(args.ma_long),
                            long_short=True, apply_risk=True, vol_gate_quantile=float(args.vol_quantile),
                            cost_bps=float(args.cost_bps)
                        )
                        sens_curves['MA long/short'] = ma_ls
                # config-provided variants
                for i, v in enumerate(config_variants):
                    try:
                        name = v.get('name', f'Variant {i+1}')
                        s = int(v.get('ma_short', args.ma_short))
                        l = int(v.get('ma_long', args.ma_long))
                        ls = bool(v.get('ma_long_short', args.ma_long_short))
                        q = float(v.get('vol_quantile', args.vol_quantile))
                        c = float(v.get('cost_bps', args.cost_bps))
                        curve, _ = compute_ma_crossover_equity(
                            df, length=length, short=s, long=l, long_short=ls, apply_risk=True,
                            vol_gate_quantile=q, cost_bps=c
                        )
                        sens_curves[name] = curve
                    except Exception:
                        continue
            except Exception:
                bh_equity = None
                ma_equity = None
                gate_stats = None
                sens_curves = {}
        metrics = compute_metrics(equity, trades)
        # plot combined curves if baselines exist
        if bh_equity is not None or ma_equity is not None:
            eqs = {"RL": equity}
            if bh_equity is not None:
                eqs["Buy&Hold"] = bh_equity
            if ma_equity is not None:
                eqs["MA(8,24)+Risk"] = ma_equity
            img_b64 = plot_equity_multi(eqs, f"{run_name}/{symbol}")
        else:
            img_b64 = plot_equity(equity, f"{run_name}/{symbol}")
        # baseline metrics formatting helpers
        def fmt_num(x, digits=2):
            try:
                return f"{float(x):.{digits}f}"
            except Exception:
                return "n/a"
        bh_metrics = compute_metrics(bh_equity) if bh_equity is not None and len(bh_equity) > 0 else None
        ma_metrics = compute_metrics(ma_equity) if ma_equity is not None and len(ma_equity) > 0 else None
        # console summary for quick feedback
        try:
            rl_ret = metrics.get('return')
            rl_sharpe = metrics.get('sharpe')
            bh_ret = (bh_metrics.get('return') if bh_metrics else None)
            ma_ret = (ma_metrics.get('return') if ma_metrics else None)
            print(f"[Summary] {run_name}/{symbol} RL return={rl_ret:.2f}, sharpe={rl_sharpe if rl_sharpe==rl_sharpe else 'nan'}, BH={bh_ret if bh_ret is not None else 'n/a'}, MA+Risk={ma_ret if ma_ret is not None else 'n/a'}")
        except Exception:
            pass
        bh_return_str = fmt_num(bh_metrics['return']) if bh_metrics else 'n/a'
        ma_return_str = fmt_num(ma_metrics['return']) if ma_metrics else 'n/a'
        ma_sharpe_str = (str(ma_metrics['sharpe']) if ma_metrics and ma_metrics['sharpe'] == ma_metrics['sharpe'] else 'n/a')
        gate_allowed_str = (f"{gate_stats['allowed_rate']:.3f}" if gate_stats and gate_stats.get('allowed_rate') == gate_stats.get('allowed_rate') else 'n/a')
        gate_veto_str = (str(gate_stats['veto_count']) if gate_stats else 'n/a')
        # optional sensitivity image and table
        sens_img_b64 = ""
        sens_table_html = ""
        if 'sens_curves' in locals() and sens_curves:
            sens_img_b64 = plot_equity_multi(sens_curves, f"{run_name}/{symbol} MA Sensitivity")
            # compile a small metrics table
            rows = []
            for k, v in sens_curves.items():
                m = compute_metrics(v)
                rows.append((k, m))
            sens_rows_html = "\n".join([
                f"<tr><td>{name}</td><td>{fmt_num(m['return'])}</td><td>{m['sharpe'] if m['sharpe']==m['sharpe'] else 'n/a'}</td></tr>"
                for name, m in rows
            ])
            sens_table_html = f"""
            <h4>Baseline Sensitivity</h4>
            <table>
                <tr><th>Variant</th><th>Return</th><th>Sharpe</th></tr>
                {sens_rows_html}
            </table>
            """

        card = f"""
        <div class='card'>
            <h3>{run_name} / {symbol}</h3>
            <div class='grid'>
                <div>
                    <table>
                        <tr><td class='metric'>Final Equity</td><td>{metrics['final_equity']:.2f}</td></tr>
                        <tr><td class='metric'>Return</td><td>{metrics['return']:.2f}</td></tr>
                        <tr><td class='metric'>Sharpe</td><td>{metrics['sharpe'] if not np.isnan(metrics['sharpe']) else 'nan'}</td></tr>
                        <tr><td class='metric'>Max Drawdown</td><td>{metrics['max_dd']:.4f}</td></tr>
                        <tr><td class='metric'>Volatility</td><td>{metrics['volatility']:.6f}</td></tr>
                        <tr><td class='metric'>Hit-Rate</td><td>{metrics['hit_rate'] if not np.isnan(metrics['hit_rate']) else 'nan'}</td></tr>
                        <tr><td class='metric'>CVaR@95%</td><td>{metrics['cvar_95'] if not np.isnan(metrics['cvar_95']) else 'nan'}</td></tr>
                        <tr><td class='metric'>Turnover</td><td>{metrics['turnover'] if metrics['turnover'] is not None else 'nan'}</td></tr>
                    </table>
                    <h4>Baselines</h4>
                    <table>
                        <tr><td class='metric'>Buy&Hold Return</td><td>{bh_return_str}</td></tr>
                        <tr><td class='metric'>MA(8,24)+Risk Return</td><td>{ma_return_str}</td></tr>
                        <tr><td class='metric'>MA Sharpe</td><td>{ma_sharpe_str}</td></tr>
                        <tr><td class='metric'>Risk Allowed Rate</td><td>{gate_allowed_str}</td></tr>
                        <tr><td class='metric'>Risk Veto Count</td><td>{gate_veto_str}</td></tr>
                    </table>
                    {sens_table_html}
                </div>
                <div>
                    <img src='{img_b64}' alt='equity' style='max-width:100%; border:1px solid #e5e7eb; border-radius:6px;' />
                    {f"<img src='{sens_img_b64}' alt='sensitivity' style='max-width:100%; margin-top:8px; border:1px solid #e5e7eb; border-radius:6px;' />" if sens_img_b64 else ''}
                </div>
            </div>
        </div>
        """
        cards.append(card)
        # aggregate metrics for model-level table
        try:
            m = metrics
            if run_name not in model_agg:
                model_agg[run_name] = []
            model_agg[run_name].append({'sharpe': m.get('sharpe'), 'return': m.get('return'), 'max_dd': m.get('max_dd')})
        except Exception:
            pass

    if not cards:
        sections.append("<p>No runs found under results/. Add results and re-run.</p>")
    else:
        sections.append("<h2>Runs</h2>")
        # model-level aggregation table (Sharpe, Return, Max Drawdown)
        if model_agg:
            rows_html = []
            for model, entries in sorted(model_agg.items()):
                import math
                def _avg(key):
                    vals = [e[key] for e in entries if e.get(key) is not None and not math.isnan(e.get(key))]
                    return (sum(vals) / len(vals)) if vals else float('nan')
                avg_sharpe = _avg('sharpe')
                avg_return = _avg('return')
                avg_max_dd = _avg('max_dd')
                def _fmt(val, fmt):
                    return (fmt.format(val) if val==val else 'n/a')
                rows_html.append(
                    f"<tr><td>{model}</td><td>{len(entries)}</td><td>{_fmt(avg_sharpe,'{:.4f}')}</td>"
                    f"<td>{_fmt(avg_return,'{:.2f}')}</td><td>{_fmt(avg_max_dd,'{:.4f}')}</td></tr>"
                )
            agg_table = """
            <h2>Model Aggregates</h2>
            <div class='card'>
                <h3>Per-Model Average Metrics</h3>
                <table>
                    <tr><th>Model</th><th>Symbols</th><th>Avg Sharpe</th><th>Avg Return</th><th>Avg MaxDD</th></tr>
                    {rows}
                </table>
            </div>
            """.replace('{rows}', "\n".join(rows_html))
            sections.append(agg_table)
        sections.extend(cards)

    # Save HTML
    html = render_html(sections)
    out_path = Path(args.out)
    # If a config file is provided, place report under a subfolder named after the config
    if args.config:
        try:
            cfg_name = Path(args.config).stem
            out_path = out_path.parent / cfg_name / out_path.name
        except Exception:
            pass
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding='utf-8')
    print(f"Wrote report: {out_path}")


if __name__ == '__main__':
    main()
