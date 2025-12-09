import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def find_lgbm_equity(symbol: str, results_dir: str = 'results'):
    path = os.path.join(results_dir, 'lgbm', symbol, f'{symbol}_equity.csv')
    if os.path.exists(path):
        return path
    return None

def find_rl_equities(symbol: str, results_dir: str = 'results'):
    out = []
    base = os.path.join(results_dir)
    for root, dirs, files in os.walk(base):
        for f in files:
            if f == 'rl_equity.csv' and symbol in root:
                out.append(os.path.join(root, f))
    return sorted(out)

def plot_equities(equity_paths, out_png):
    plt.figure(figsize=(8,4))
    for p in equity_paths:
        try:
            df = pd.read_csv(p)
            if 'equity' in df.columns:
                name = os.path.basename(os.path.dirname(p))
                eq = df['equity'].values
                norm = (eq - eq[0]) / (eq[0] + 1e-9)
                plt.plot(norm, label=name)
        except Exception:
            continue
    plt.legend()
    plt.title('Normalized Equity Comparison')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()

def generate_report_for_symbol(symbol: str, out_dir: str = 'results/compare'):
    os.makedirs(out_dir, exist_ok=True)
    lgbm_eq = find_lgbm_equity(symbol)
    rl_eqs = find_rl_equities(symbol)
    plot_paths = []
    if lgbm_eq:
        plot_paths.append(lgbm_eq)
    plot_paths.extend(rl_eqs)
    png = os.path.join(out_dir, f'{symbol}_compare.png')
    if plot_paths:
        plot_equities(plot_paths, png)

    # summary table
    rows = []
    if lgbm_eq:
        try:
            df = pd.read_csv(lgbm_eq)
            final = float(df['equity'].iloc[-1] - df['equity'].iloc[0])
        except Exception:
            final = None
        rows.append({'model':'lgbm', 'path': lgbm_eq, 'final_return': final})
    for p in rl_eqs:
        try:
            df = pd.read_csv(p)
            final = float(df['equity'].iloc[-1] - df['equity'].iloc[0])
        except Exception:
            final = None
        rows.append({'model': os.path.basename(os.path.dirname(p)), 'path': p, 'final_return': final})

    # write HTML
    html = ['<html><head><meta charset="utf-8"><title>Comparison Report</title></head><body>']
    html.append(f'<h1>Comparison for {symbol}</h1>')
    if plot_paths:
        html.append(f'<img src="{os.path.basename(png)}" style="max-width:100%;">')
    html.append('<h2>Summary</h2>')
    if rows:
        import pandas as _pd
        html.append(_pd.DataFrame(rows).to_html(index=False))
    else:
        html.append('<p>No results found for symbol.</p>')
    html.append('</body></html>')
    rpt = os.path.join(out_dir, f'{symbol}_comparison.html')
    with open(rpt, 'w', encoding='utf-8') as f:
        f.write('\n'.join(html))
    # copy png to same dir
    try:
        import shutil
        if os.path.exists(png):
            shutil.copy2(png, os.path.join(out_dir, os.path.basename(png)))
    except Exception:
        pass
    return rpt

if __name__ == '__main__':
    # detect symbols existing under results/lgbm or results/rl_repeat
    symbols = set()
    if os.path.exists('results/lgbm'):
        for name in os.listdir('results/lgbm'):
            if os.path.isdir(os.path.join('results/lgbm', name)):
                symbols.add(name)
    # also include rl dirs
    for root, dirs, files in os.walk('results'):
        for d in dirs:
            if d.startswith('AU'):
                symbols.add(d)

    if not symbols:
        print('No symbols found under results')
    for s in sorted(symbols):
        print('Generating compare report for', s)
        print(generate_report_for_symbol(s))
