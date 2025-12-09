"""Unified runner CLI for common workflows (research, lgbm, rl_parallel, rl_optimize, demo).
This script wraps the existing run_* helpers to provide a single entrypoint.
"""
import argparse
import subprocess
import os
import sys


def _call(script, args=None):
    cmd = [sys.executable, script]
    if args:
        cmd += args
    print('CALL:', ' '.join(cmd))
    return subprocess.call(cmd, cwd=os.getcwd())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['research', 'lgbm', 'rl_parallel', 'rl_optimize', 'demo'])
    p.add_argument('--extra', nargs='*')
    args = p.parse_args()

    extra = args.extra or []
    if args.mode == 'research':
        return _call('src/run_research_test.py', extra)
    if args.mode == 'lgbm':
        return _call('src/run_lgbm_batch.py', extra)
    if args.mode == 'rl_parallel':
        return _call('src/run_rl_parallel.py', extra)
    if args.mode == 'rl_optimize':
        return _call('src/run_rl_optimize.py', extra)
    if args.mode == 'demo':
        return _call('src/run_demo.py', extra)


if __name__ == '__main__':
    main()
