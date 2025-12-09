r"""CLI: RL stress-run with presets.

Moved from `src/run_rl_stress.py` to `src/cli/rl_stress.py`.
"""
import os
import sys
sys.path.insert(0, 'src')
import argparse
import json
from pathlib import Path
from ml_trading.rl_agent import train_rl_on_symbol, TimeCNNExtractor


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=False, default=None)
    p.add_argument('--timesteps', type=int, default=200000)
    p.add_argument('--n_steps', type=int, default=16384)
    p.add_argument('--batch_size', type=int, default=4096)
    p.add_argument('--device', default='cuda')
    p.add_argument('--n_envs', type=int, default=1)
    p.add_argument('--out', default='results/rl_stress')
    # presets and custom policy kwargs
    p.add_argument('--preset', choices=['mlp-big', 'cpu-mlp', 'gpu-1dcnn'], default='mlp-big',
                   help='Select preconfigured policy/device: mlp-big (default), cpu-mlp, or gpu-1dcnn')
    p.add_argument('--policy-kwargs', type=str, default=None,
                   help='JSON string to override policy_kwargs entirely')
    p.add_argument('--config', type=str, default=None, help='Optional JSON config file to override arguments (timesteps, n_steps, batch_size, preset, device, n_envs, policy_kwargs, transaction_cost_bps, reward_scale, seed)')
    args = p.parse_args()

    # Load config overrides if provided
    csv_candidates = []
    if args.config:
        try:
            cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
            for k in ['timesteps', 'n_steps', 'batch_size', 'device', 'preset', 'n_envs']:
                if k in cfg and getattr(args, k, None) is not None:
                    setattr(args, k, cfg[k])
            # optional extra parameters for underlying training
            extra = cfg.get('extra', {}) if isinstance(cfg.get('extra'), dict) else {}
            transaction_cost_bps = extra.get('transaction_cost_bps', 0.00005)
            reward_scale = extra.get('reward_scale', 3.0)
            seed = extra.get('seed', 123)
            # CSV range spec: explicit list and/or glob
            min_rows = int(cfg.get('csv_min_rows', 50))
            if 'csv_files' in cfg and isinstance(cfg['csv_files'], list):
                csv_candidates.extend([str(p) for p in cfg['csv_files']])
            if 'csv_glob' in cfg and isinstance(cfg['csv_glob'], str):
                import glob
                csv_candidates.extend(sorted(glob.glob(cfg['csv_glob'])))
            # de-duplicate
            csv_candidates = list(dict.fromkeys(csv_candidates))
            # validate
            valid_files = []
            invalid_files = []
            for f in csv_candidates:
                if not Path(f).exists():
                    invalid_files.append((f, 'missing'))
                    continue
                try:
                    import pandas as _pd
                    df_head = _pd.read_csv(f, nrows=min_rows+1)
                    if len(df_head) < min_rows:
                        invalid_files.append((f, f'<{min_rows} rows'))
                    else:
                        valid_files.append(f)
                except Exception as e:
                    invalid_files.append((f, f'load-error:{e}'))
            print('[rl_stress] CSV validation summary:')
            print('  Min rows requirement:', min_rows)
            for vf in valid_files:
                print('  OK  ', vf)
            for iv, reason in invalid_files:
                print('  BAD ', iv, '|', reason)
            # if user did not pass --csv pick first valid
            if not args.csv and valid_files:
                args.csv = valid_files[0]
        except Exception as e:
            print('Failed to load/validate config file:', e)
            transaction_cost_bps = 0.00005
            reward_scale = 3.0
            seed = 123
    else:
        transaction_cost_bps = 0.00005
        reward_scale = 3.0
        seed = 123

    # pick first CSV if none supplied
    if args.csv is None:
        import glob
        files = sorted(glob.glob(os.path.join('data', 'futures', '*.csv')))
        if not files:
            print('No CSV files under data/futures')
            return
        csv = files[0]
    else:
        csv = args.csv

    # if a config JSON was provided, include its basename in the output path
    if args.config:
        cfg_name = Path(args.config).stem
        out_dir = Path(args.out) / cfg_name / Path(csv).stem
    else:
        out_dir = Path(args.out) / Path(csv).stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # Determine policy/device per preset unless custom JSON provided
    policy_kwargs = None
    device_arg = args.device
    if args.policy_kwargs:
        try:
            policy_kwargs = json.loads(args.policy_kwargs)
        except Exception as e:
            print('Failed to parse --policy-kwargs JSON:', e)
            return
    else:
        if args.preset == 'mlp-big':
            policy_kwargs = {
                'net_arch': dict(pi=[4096, 2048, 1024, 512], vf=[4096, 2048, 1024, 512])
            }
        elif args.preset == 'cpu-mlp':
            device_arg = 'cpu'
            policy_kwargs = {
                'net_arch': dict(pi=[512, 256, 256], vf=[512, 256, 256])
            }
        elif args.preset == 'gpu-1dcnn':
            device_arg = 'cuda'
            policy_kwargs = {
                'features_extractor_class': TimeCNNExtractor,
                'features_extractor_kwargs': {
                    'window': 64,
                    'conv_channels': (64, 128),
                    'kernel_sizes': (7, 5),
                    'strides': (1, 1),
                    'fc_dim': 512,
                },
                'net_arch': dict(pi=[512, 256], vf=[512, 256])
            }
        else:
            policy_kwargs = {
                'net_arch': dict(pi=[1024, 512], vf=[1024, 512])
            }
    algo_kwargs = {'n_steps': args.n_steps, 'batch_size': args.batch_size, 'n_epochs': 10, 'learning_rate': 3e-4}

    print('Starting stress run:', csv, 'out_dir=', out_dir)
    # pass config_name to the training helper so per-config subfolders are created
    config_name = Path(args.config).stem if args.config else None
    res = train_rl_on_symbol(csv, str(out_dir), timesteps=args.timesteps, window=64,
                             device=(None if device_arg == 'auto' else device_arg),
                             transaction_cost_bps=transaction_cost_bps, reward_scale=reward_scale,
                             policy_kwargs=policy_kwargs, algo_kwargs=algo_kwargs, seed=seed,
                             do_eval=False, n_envs=args.n_envs, config_name=config_name)
    print('Stress run result:', res)


if __name__ == '__main__':
    main()
