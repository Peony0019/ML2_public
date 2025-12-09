"""Run the demo from `src` package.

Usage: `python -m src.run_demo`
"""
import os
import logging
from src.generate_data import main as gen_main
from src.ml_trading.train import run_demo
from src.ml_trading.report import generate_html_report


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    # generate data into project data directory
    gen_main()
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'gold_futures.csv'))
    logging.info('Running demo on %s', data_path)
    results = run_demo(data_path, initial_equity=100000.0)
    logging.info('Metrics: %s', results['metrics'])
    print('\n--- Trades (sample) ---')
    print(results['trades'].head())
    # generate HTML report in results/
    # results should be in project root `ML2/results`
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results'))
    report_path = generate_html_report(results['metrics'], results['trades'], results.get('plots'), results_dir)
    logging.info('Report saved to %s', report_path)


if __name__ == '__main__':
    main()
