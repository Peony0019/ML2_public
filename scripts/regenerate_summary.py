"""Regenerate a summary HTML for an organized results folder using the project's
helpers but with robust handling for organized layouts.

Usage: run from project root with PYTHONPATH=src
"""
import sys
from pathlib import Path
sys.path.insert(0, 'src')
from generate_report import scan_results, load_run, compute_metrics, plot_equity, plot_equity_multi, render_html
import json


def build_sections(results_root: str):
    root = Path(results_root)
    runs = scan_results(root)
    sections = []
    sections.append("<h1>Trading Research Summary</h1>")
    sections.append("<p class='muted'>Aggregated from results/organized run.</p>")
    if not runs:
        sections.append("<p>No runs found under results/.</p>")
        return sections

    cards = []
    for run_name, symbol, path in runs:
        equity, trades = load_run(path)
        if equity is None:
            continue
        metrics = compute_metrics(equity, trades)
        img = plot_equity(equity, f"{run_name}/{symbol}")
        card = f"""
        <div class='card'>
            <h3>{run_name} / {symbol}</h3>
            <div class='grid'>
                <div>
                    <table>
                        <tr><td class='metric'>Final Equity</td><td>{metrics['final_equity']:.2f}</td></tr>
                        <tr><td class='metric'>Return</td><td>{metrics['return']:.2f}</td></tr>
                        <tr><td class='metric'>Sharpe</td><td>{metrics['sharpe'] if not (metrics['sharpe']!=metrics['sharpe']) else 'nan'}</td></tr>
                    </table>
                </div>
                <div>
                    <img src='{img}' alt='equity' style='max-width:100%; border:1px solid #e5e7eb; border-radius:6px;' />
                </div>
            </div>
        </div>
        """
        cards.append(card)
    if not cards:
        sections.append("<p>No runs found under results/.</p>")
    else:
        sections.append("<h2>Runs</h2>")
        sections.extend(cards)
    return sections


def main():
    root = 'results/organized/au2206-2208-2301'
    out = Path(root) / 'summary_report.html'
    sections = build_sections(root)
    html = render_html(sections)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding='utf-8')
    print('Wrote report:', out)


if __name__ == '__main__':
    main()
