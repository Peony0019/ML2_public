import sys
sys.path.insert(0, 'src')
from ml_trading.research import run_research

if __name__ == '__main__':
    print('Running LGBM batch research (12 files max)')
    res = run_research('data/futures', 'results', models=['lgbm'], initial_equity=100000, max_rows=1000, resample_freq=None, max_files=12, debug=True)
    print('Done. Report:', res.get('report'))
