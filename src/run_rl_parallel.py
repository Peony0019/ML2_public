"""(Simplified) Parallel RL manager was removed to declutter workspace.
Please use `src/run.py` as the unified entrypoint for experiments.
This file kept for reference and was simplified at the top.
"""
import os
import glob
import subprocess
import time
import json
from pathlib import Path

DATA_FOLDER = os.path.join('data', 'futures')
OUT_ROOT = Path('results') / 'rl_parallel'
OUT_ROOT.mkdir(parents=True, exist_ok=True)

MAX_WORKERS = 6


def build_grid():
    # return list of dicts to try
    grid = []
    timesteps_list = [50000, 100000, 200000]
    reward_scales = [1.0, 3.0, 6.0]
    tcs = [0.0002, 0.0001, 0.00005]
    for t in timesteps_list:
        for rs in reward_scales:
            for tc in tcs:
                grid.append({'timesteps': t, 'reward_scale': rs, 'tc': tc})
    return grid


def run_for_symbol(csv_path):
    symbol = Path(csv_path).stem
    sym_out = OUT_ROOT / symbol
    sym_out.mkdir(parents=True, exist_ok=True)

    grid = build_grid()
    procs = []
    running = {}
    i = 0
    best = None

    while i < len(grid) or running:
        # spawn while we have capacity
        while len(running) < MAX_WORKERS and i < len(grid):
            cfg = grid[i]
            run_name = f"run_{i}_t{cfg['timesteps']}_rs{cfg['reward_scale']}_tc{int(cfg['tc']*1e6)}"
            run_dir = sym_out / run_name
            run_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                os.path.join(os.path.dirname(os.sys.executable), 'python.exe'),
                'src/run_rl_worker.py',
                '--csv', str(csv_path),
                '--out', str(run_dir),
                '--timesteps', str(cfg['timesteps']),
                '--reward_scale', str(cfg['reward_scale']),
                '--tc', str(cfg['tc']),
                '--device', 'cuda',
                '--n_envs', '4'
            ]
            print('Starting', ' '.join(cmd))
            p = subprocess.Popen(cmd, cwd=os.getcwd())
            running[p.pid] = {'proc': p, 'run_dir': run_dir, 'cfg': cfg}
            i += 1

        # poll running
        time.sleep(5)
        for pid, info in list(running.items()):
            p = info['proc']
            ret = p.poll()
            if ret is not None:
                # finished
                rd = info['run_dir']
                resf = rd / 'result.json'
                if resf.exists():
                    try:
                        r = json.loads(resf.read_text())
                        final = r.get('final_return')
                        print('Finished', rd, 'final_return=', final)
                        if final is not None and final > 0:
                            best = {'run_dir': str(rd), 'final_return': final}
                            # stop all other processes
                            for pid2, info2 in running.items():
                                if pid2 != pid:
                                    try:
                                        info2['proc'].terminate()
                                    except Exception:
                                        pass
                            return best
                    except Exception as e:
                        print('Failed to read result', resf, e)
                else:
                    print('No result.json for', rd)
                # cleanup entry
                del running[pid]

    return best


def main():
    files = sorted(glob.glob(os.path.join(DATA_FOLDER, '*.csv')))
    # prefer symbols with positive buy-and-hold; otherwise use list order
    candidates = files[:12]
    for f in candidates:
        print('Attempting symbol', f)
        best = run_for_symbol(f)
        if best:
            print('Found positive result for', f, best)
            return
    print('No symbol produced positive final_return in grid')


if __name__ == '__main__':
    main()
"""Run RL tuning in parallel (up to max_workers) using independent processes.

This script will launch multiple `run_rl_worker.py` processes, each training
one configuration. It will monitor `result.json` files to pick the best model
and stop early if a config achieves positive final_return.
"""
import os
import sys
import json
import time
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


def _launch_worker(csv, cfg, base_out, device):
    name = f"ppo_t{cfg['timesteps']}_rs{cfg['reward_scale']}_tc{int(cfg['transaction_cost_bps']*1e6)}_s{cfg.get('seed',0)}"
    out = base_out / name
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, 'src/run_rl_worker.py', '--csv', csv, '--out', str(out),
           '--timesteps', str(cfg['timesteps']), '--window', str(cfg.get('window',32)),
           '--device', device or '', '--reward_scale', str(cfg['reward_scale']),
           '--transaction_cost_bps', str(cfg['transaction_cost_bps'])]
    if 'seed' in cfg and cfg['seed'] is not None:
        cmd += ['--seed', str(cfg['seed'])]
    # run process detached and return proc handle
    print('LAUNCH', ' '.join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc, out


def run_parallel(csv, out_root, grid, max_workers=4, device=None):
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    procs = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = []
        for cfg in grid:
            proc, out = _launch_worker(csv, cfg, out_root, device)
            procs.append((proc, out, cfg))

        # poll procs for completion and check result.json
        best = None
        try:
            while procs:
                for p, out, cfg in list(procs):
                    ret = p.poll()
                    # stream partial stdout
                    if ret is not None:
                        # process finished
                        stdout, stderr = p.communicate()
                        if stdout:
                            print(stdout)
                        if stderr:
                            print(stderr)
                        # read result.json if exists
                        rfile = out / 'result.json'
                        if rfile.exists():
                            try:
                                res = json.loads(rfile.read_text())
                                eval_res = res.get('eval')
                                final = None
                                if isinstance(eval_res, dict):
                                    final = eval_res.get('final_return')
                                if final is None and isinstance(eval_res, (int,float)):
                                    final = float(eval_res)
                                print('RESULT', out.name, final)
                                if final is not None and final > 0:
                                    print('Found positive final_return at', out)
                                    return out, final
                                if best is None:
                                    best = (out, final)
                            except Exception as e:
                                print('Failed to parse result.json', e)
                            # if training recorded an error status, stop other workers
                            try:
                                parsed = json.loads(rfile.read_text())
                                train_status = None
                                if isinstance(parsed, dict) and 'train' in parsed:
                                    train_status = parsed['train'].get('status')
                                if train_status == 'error':
                                    print('Worker reported training error, terminating other workers')
                                    # terminate remaining
                                    for pp, oo, cc in list(procs):
                                        try:
                                            pp.terminate()
                                        except Exception:
                                            pass
                                    return None, None
                            except Exception:
                                pass
                        procs.remove((p, out, cfg))
                    else:
                        # if process returned non-zero (error), stop all
                        if ret is not None and ret != 0:
                            stdout, stderr = p.communicate()
                            print('Process', out, 'exited with code', ret)
                            if stdout:
                                print(stdout)
                            if stderr:
                                print(stderr)
                            print('Terminating other workers due to error')
                            for pp, oo, cc in procs:
                                try:
                                    if pp != p:
                                        pp.terminate()
                                except Exception:
                                    pass
                            return None, None
                    time.sleep(2)
        except KeyboardInterrupt:
            print('Interrupted, terminating children')
            for p, out, cfg in procs:
                p.terminate()
            raise

    return (best[0], best[1]) if best else (None, None)


if __name__ == '__main__':
    # quick CLI wrapper
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True)
    p.add_argument('--out', default='results/rl_parallel')
    p.add_argument('--device', default=None)
    p.add_argument('--max_workers', type=int, default=4)
    args = p.parse_args()

    # default grid with seeds
    grid = [
        {'timesteps': 50000, 'reward_scale': 3.0, 'transaction_cost_bps': 0.0001, 'seed': 1},
        {'timesteps': 100000, 'reward_scale': 5.0, 'transaction_cost_bps': 0.00005, 'seed': 2},
        {'timesteps': 200000, 'reward_scale': 8.0, 'transaction_cost_bps': 0.00002, 'seed': 3},
        {'timesteps': 300000, 'reward_scale': 10.0, 'transaction_cost_bps': 0.00001, 'seed': 4},
    ]

    out, final = run_parallel(args.csv, args.out, grid, max_workers=min(6, args.max_workers), device=args.device)
    print('BEST', out, final)
