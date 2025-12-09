import sys
import traceback
sys.path.insert(0, 'src')
from ml_trading.research import run_research

if __name__ == '__main__':
    try:
        print('Starting small research test...')
        res = run_research('data/futures', 'results', models=['lgbm', 'sklearn'], initial_equity=100000, max_rows=500, max_files=1, debug=True)
        print('Completed. Report path:', res.get('report'))
    except Exception as e:
        print('Error during run:')
        traceback.print_exc()
