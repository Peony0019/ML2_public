"""Reinforcement Learning agent utilities.

Provides a lightweight Gym environment wrapper around a single-symbol
time series (features + price) and a helper to train a PPO agent using
stable-baselines3 if available. The code is defensive: if SB3/torch/gym
are not installed the helper will log and return without raising.
"""
from typing import Optional, Tuple, Dict, Any, List
import numpy as np
import pandas as pd
from .data import load_csv
from .features import add_features
from loguru import logger
from tqdm import tqdm
from pathlib import Path
import json, os

# Optional torch/SB3 imports for custom feature extractor
try:
    import torch as _torch
    import torch.nn as nn
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
except Exception:
    _torch = None
    nn = None
    class BaseFeaturesExtractor(object):  # fallback placeholder
        pass


class TimeCNNExtractor(BaseFeaturesExtractor):
    """A lightweight 1D-CNN feature extractor for flattened (window * features) inputs.

    Expects observation shape (obs_dim,), where obs_dim = window * n_features.
    Reshapes to (n_features, window) and applies Conv1d layers, then a FC head.
    """
    def __init__(self, observation_space, window: int = 64, n_channels: Optional[int] = None,
                 conv_channels: Tuple[int, int] = (32, 64), kernel_sizes: Tuple[int, int] = (5, 3),
                 strides: Tuple[int, int] = (1, 1), fc_dim: int = 256):
        if nn is None:
            raise ImportError('torch/nn not available for TimeCNNExtractor')
        obs_dim = int(observation_space.shape[0])
        # best-effort infer channels
        if n_channels is None:
            if obs_dim % int(window) != 0:
                # fallback to single channel if not divisible; this degrades to conv over a single series
                n_channels = 1
                window = obs_dim
            else:
                n_channels = obs_dim // int(window)
        super().__init__(observation_space, features_dim=fc_dim)
        self.window = int(window)
        self.n_channels = int(n_channels)
        c1, c2 = int(conv_channels[0]), int(conv_channels[1])
        k1, k2 = int(kernel_sizes[0]), int(kernel_sizes[1])
        s1, s2 = int(strides[0]), int(strides[1])
        self.conv = nn.Sequential(
            nn.Conv1d(self.n_channels, c1, k1, stride=s1, padding=k1 // 2),
            nn.ReLU(),
            nn.Conv1d(c1, c2, k2, stride=s2, padding=k2 // 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2, int(fc_dim)),
            nn.ReLU(),
        )
        self._features_dim = int(fc_dim)

    def forward(self, observations):
        if _torch is None:
            raise ImportError('torch not available for TimeCNNExtractor')
        x = observations
        b = x.shape[0]
        x = x.view(b, self.n_channels, self.window)
        x = self.conv(x)
        x = self.head(x)
        return x


class SimpleMarketEnv:
    """A minimal Gym-like environment (not depending on gym) to enable
    vectorized training helpers. If `gym` is available, we will create
    a proper gym.Env wrapper at runtime; otherwise this class provides
    the minimal interface for lightweight testing.

    Observation: recent window of numeric features (numpy array)
    Action: discrete {-1,0,1} representing short/flat/long
    Reward: pnl (signed) realized between steps (approximate)
    """

    def __init__(self, df: pd.DataFrame, feature_cols: list = None, window: int = 16,
                 features_arr: Optional[np.ndarray] = None,
                 close_arr: Optional[np.ndarray] = None):
        self.df = df.reset_index(drop=True)
        self.feature_cols = feature_cols or ['zscore', 'vol', 'ma_short', 'ma_long']
        self.window = int(window)
        self.pos = 0  # current position (-1,0,1)
        self.t = self.window
        self.done = False
        # Optional RAM-cached arrays to avoid Pandas overhead
        try:
            self.features_arr = features_arr if features_arr is not None else self.df[self.feature_cols].astype(np.float32).values
            self.close_arr = close_arr if close_arr is not None else self.df['close'].astype(np.float32).values
        except Exception:
            self.features_arr = None
            self.close_arr = None

        # reward tuning params
        self.transaction_cost_bps = 0.0001
        self.reward_scale = 1.0
        # minimum tick volume required to fill one lot (used to enforce stricter fills)
        self.min_volume_per_lot = 1.0
        # risk controls
        # default: disable volatility gate to avoid over-flattening positions
        self.enable_vol_gate = False
        self.vol_gate_quantile = 0.9
        self.max_drawdown_cap = None  # e.g., -0.2 caps cumulative drawdown
        self._cum_reward = 0.0
        self._peak_equity = 0.0
        # reward shaping (optional): encourage timely alignment with price change
        # final reward = holding_pnl + shaping_coef * (price_change * new_pos)
        self.shaping_coef = 0.0
        # action incentive: encourage taking non-flat positions or penalize idling
        self.action_bonus = 0.0
        self.idle_penalty = 0.0

    def reset(self) -> np.ndarray:
        self.t = self.window
        self.pos = 0
        self.done = False
        self._cum_reward = 0.0
        self._peak_equity = 0.0
        return self._obs()

    def _obs(self) -> np.ndarray:
        start = max(0, self.t - self.window)
        if self.features_arr is not None:
            rows = self.features_arr[start:self.t]
            if rows.shape[0] < self.window:
                pad = np.zeros((self.window - rows.shape[0], rows.shape[1]), dtype=np.float32)
                rows = np.vstack([pad, rows])
            return rows.ravel()
        else:
            rows = self.df.loc[start:self.t - 1, self.feature_cols].fillna(0.0).values
            if rows.shape[0] < self.window:
                pad = np.zeros((self.window - rows.shape[0], rows.shape[1]))
                rows = np.vstack([pad, rows])
            return rows.ravel().astype(np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        # action: -1, 0, 1  (short, flat, long)
        # semantics: action places an order that will be executed at the next tick's open price.
        # positions are capped to -1/0/1 and each action changes position by at most one lot
        if self.done:
            return self._obs(), 0.0, True, {}
        prev_price = float(self.close_arr[self.t - 1]) if self.close_arr is not None else float(self.df.at[self.t - 1, 'close'])
        # desired action target (-1,0,1)
        target = int(np.sign(action)) if action != 0 else 0
        # compute new_pos as a one-step move toward target, capped to [-1,1]
        if target == 0:
            new_pos = 0
        else:
            # move position by at most one lot in direction of target
            if target > self.pos:
                new_pos = min(1, self.pos + 1)
            elif target < self.pos:
                new_pos = max(-1, self.pos - 1)
            else:
                new_pos = self.pos
        # volatility gate: if recent realized vol exceeds threshold, force flat
        if self.enable_vol_gate and 'vol' in self.df.columns:
            try:
                # recent vol window average as proxy
                vol_series = self.df['vol'].astype(float) if self.features_arr is None else pd.Series(self.features_arr[:, self.feature_cols.index('vol')])
                recent_vol = float(vol_series.iloc[max(0, self.t - self.window):self.t].mean())
                try:
                    vol_threshold = float(vol_series.quantile(self.vol_gate_quantile)) if vol_series.notna().any() else np.inf
                except Exception:
                    vol_threshold = float(pd.Series(vol_series).quantile(self.vol_gate_quantile))
                if np.isfinite(vol_threshold) and recent_vol > vol_threshold:
                    new_pos = 0
                risk_info = {'recent_vol': recent_vol, 'vol_threshold': vol_threshold}
            except Exception:
                risk_info = {}
        else:
            risk_info = {}
        # advance to next tick: orders are filled at next tick's open if available
        self.t += 1
        if self.t >= len(self.df):
            # no next tick available -> mark done, no further price movement or fills
            self.done = True
            cur_price = prev_price
            filled = False
            fill_price = None
        else:
            # prefer 'open' as fill price, fallback to 'close'
            try:
                row = self.df.iloc[self.t]
            except Exception:
                row = None
            filled = False
            fill_price = None
            if row is not None:
                # check volume constraint first (if available)
                try:
                    vol = float(row['volume']) if 'volume' in row.index else None
                except Exception:
                    vol = None
                vol_ok = (vol is None) or (vol >= float(self.min_volume_per_lot))
                # prefer open if present and volume ok
                try:
                    if 'open' in row.index and vol_ok:
                        fill_price = float(row['open'])
                        filled = True
                    else:
                        # if open not present, allow fill if high/low interval crosses prev_price
                        if 'high' in row.index and 'low' in row.index and vol_ok:
                            high = float(row['high'])
                            low = float(row['low'])
                            # if price range crosses prev_price, assume at least partial execution at prev_price
                            if low <= prev_price <= high:
                                fill_price = prev_price
                                filled = True
                except Exception:
                    filled = False
            if not filled:
                cur_price = prev_price
            else:
                cur_price = fill_price

        # reward is pnl from prev_price to cur_price using previous held position (self.pos)
        price_change = cur_price - prev_price
        reward = price_change * self.pos

        # transaction cost when changing position and if fill occurred
        if new_pos != self.pos and filled:
            turnover = abs(new_pos - self.pos)
            cost = turnover * abs(fill_price) * self.transaction_cost_bps
            reward -= cost

        # optional shaping to encourage acting on current price change direction
        if self.shaping_coef:
            try:
                reward += float(self.shaping_coef) * (price_change * new_pos)
            except Exception:
                pass
        # optional incentive for acting vs staying flat
        try:
            if new_pos != 0 and float(self.action_bonus) != 0.0:
                reward += float(self.action_bonus)
            elif new_pos == 0 and float(self.idle_penalty) != 0.0:
                reward -= float(self.idle_penalty)
        except Exception:
            pass
        # optional scaling
        reward = reward * self.reward_scale
        # track equity and apply drawdown cap (reduce/zero position when breach)
        self._cum_reward += reward
        self._peak_equity = max(self._peak_equity, self._cum_reward)
        dd = (self._cum_reward - self._peak_equity)  # negative when drawdown
        if self.max_drawdown_cap is not None and dd < float(self.max_drawdown_cap):
            new_pos = 0
            risk_info['dd_breach'] = True

        # update position only if the order was filled (i.e., there was a next tick)
        if filled:
            self.pos = new_pos
        return self._obs(), float(reward), self.done, risk_info


def train_rl_on_symbol(csv_path: str, out_dir: str, timesteps: int = 2000, window: int = 16, device: Optional[str] = None,
                       transaction_cost_bps: float = 0.0001, reward_scale: float = 1.0,
                       policy_kwargs: dict = None, algo_kwargs: dict = None, seed: Optional[int] = None,
                       do_eval: bool = True, n_envs: int = 1,
                       dataset_json: Optional[str] = None,
                       csv_list: Optional[List[str]] = None,
                       train_end: Optional[str] = None,
                       valid_start: Optional[str] = None,
                       valid_end: Optional[str] = None,
                       test_start: Optional[str] = None,
                       test_end: Optional[str] = None,
                       config_name: Optional[str] = None):
    """Train a small PPO agent on a single symbol CSV and save a checkpoint (if possible).

    This function will try to import `gym`, `stable_baselines3`, and `torch`.
    If any are missing it will log and return a dictionary describing the failure.
    """
    import os
    os.makedirs(out_dir, exist_ok=True)
    try:
        # prefer gymnasium if available (newer API) to avoid SB3 patch_gym warning
        try:
            import gymnasium as gym
            GYMNASIUM = True
        except Exception:
            import gym
            GYMNASIUM = False
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
        from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
        from stable_baselines3.common.monitor import Monitor
        import torch
    except Exception as e:
        logger.warning('RL dependencies missing or failed to import: {}', e)
        return {'status': 'skipped', 'reason': f'missing-deps: {e}'}

    # Build dataset from single csv or multiple sources with date-aware splits
    def _concat_csvs(paths: List[str]) -> pd.DataFrame:
        frames = []
        for p in paths:
            part = load_csv(p)
            if part is None or part.empty:
                continue
            frames.append(part)
        if not frames:
            return pd.DataFrame()
        dfc = pd.concat(frames, axis=0, ignore_index=True)
        # ensure datetime ascending and drop duplicates by timestamp
        if 'datetime' in dfc.columns:
            dfc = dfc.sort_values('datetime').drop_duplicates(subset=['datetime'], keep='last').reset_index(drop=True)
        else:
            dfc = dfc.reset_index(drop=True)
        return dfc

    # dataset_json optionally describes symbols and date ranges
    if dataset_json and os.path.exists(dataset_json):
        with open(dataset_json, 'r', encoding='utf-8') as f:
            ds = json.load(f)
        symbols = ds.get('symbols') or []
        paths = ds.get('csv_paths') or ([csv_path] if csv_path else [])
        # allow building paths from a base_dir + symbols pattern
        base_dir = ds.get('base_dir')
        pattern = ds.get('filename_pattern', '{symbol}.csv')
        if not paths and base_dir and symbols:
            paths = [os.path.join(base_dir, pattern.format(symbol=s)) for s in symbols]
        df = _concat_csvs(paths)
        # override split boundaries from json if present
        train_end = ds.get('train_end') or train_end
        valid_start = ds.get('valid_start') or valid_start
        valid_end = ds.get('valid_end') or valid_end
        test_start = ds.get('test_start') or test_start
        test_end = ds.get('test_end') or test_end
    elif csv_list:
        df = _concat_csvs(csv_list)
    else:
        # fallback to single CSV
        df = load_csv(csv_path)
    if df is None or df.empty:
        return {'status': 'error', 'reason': 'empty-data'}
    # ensure features exist for the env (zscore, ma_short, ma_long, vol)
    try:
        if 'zscore' not in df.columns or 'ma_short' not in df.columns or 'ma_long' not in df.columns:
            df = add_features(df).reset_index(drop=True)
    except Exception:
        # best effort: if add_features fails, continue with df (env will handle missing cols defensively)
        pass

    # ensure features exist
    # a defensive add: if features missing, create simple ones
    if 'zscore' not in df.columns:
        df = df.copy()
        df['close'] = df['close'].astype(float)
        df['zscore'] = (df['close'] - df['close'].rolling(20, min_periods=1).mean()) / (df['close'].rolling(20, min_periods=1).std().fillna(1.0))

    # Date-aware splits: train up to train_end, valid between valid_start/valid_end, test between test_start/test_end
    # Default: if no dates provided, fallback to 70/30 split as before
    if 'datetime' in df.columns and (train_end or valid_start or test_start):
        df['datetime'] = pd.to_datetime(df['datetime'])
        def _range(start: Optional[str], end: Optional[str]) -> pd.DataFrame:
            x = df
            if start:
                x = x[x['datetime'] >= pd.to_datetime(start)]
            if end:
                x = x[x['datetime'] <= pd.to_datetime(end)]
            return x.copy().reset_index(drop=True)
        # Train uses all data up to train_end (inclusive)
        train_df = _range(None, train_end)
        # Validation uses valid_start..valid_end
        valid_df = _range(valid_start, valid_end)
        # Test uses test_start..test_end
        eval_df = _range(test_start, test_end)
        # Fallbacks if any segment empty
        if train_df.empty:
            train_df = df.copy().reset_index(drop=True)
        if eval_df.empty:
            # if test range empty, use tail as test
            n = len(df)
            split_idx = int(n * 0.7)
            eval_df = df.iloc[split_idx:].reset_index(drop=True).copy()
    else:
        n = len(df)
        split_idx = int(n * 0.7)
        train_df = df.iloc[:split_idx].reset_index(drop=True).copy()
        valid_df = df.iloc[split_idx:split_idx].copy()  # empty placeholder
        eval_df = df.iloc[split_idx:].reset_index(drop=True).copy()

    train_env_obj = SimpleMarketEnv(train_df, window=window)
    train_env_obj.transaction_cost_bps = float(transaction_cost_bps)
    train_env_obj.reward_scale = float(reward_scale)
    # optional risk params via algo_kwargs.extra if provided
    try:
        extra = (algo_kwargs or {}).get('extra', {})
        if 'enable_vol_gate' in extra:
            train_env_obj.enable_vol_gate = bool(extra['enable_vol_gate'])
        if 'vol_gate_quantile' in extra:
            train_env_obj.vol_gate_quantile = float(extra['vol_gate_quantile'])
        if 'max_drawdown_cap' in extra:
            train_env_obj.max_drawdown_cap = float(extra['max_drawdown_cap'])
        if 'shaping_coef' in extra:
            train_env_obj.shaping_coef = float(extra['shaping_coef'])
            if 'action_bonus' in extra:
                train_env_obj.action_bonus = float(extra['action_bonus'])
            if 'idle_penalty' in extra:
                train_env_obj.idle_penalty = float(extra['idle_penalty'])
    except Exception:
        pass

    eval_env_obj = SimpleMarketEnv(eval_df, window=window)
    eval_env_obj.transaction_cost_bps = float(transaction_cost_bps)
    eval_env_obj.reward_scale = float(reward_scale)
    try:
        extra = (algo_kwargs or {}).get('extra', {})
        if 'enable_vol_gate' in extra:
            eval_env_obj.enable_vol_gate = bool(extra['enable_vol_gate'])
        if 'vol_gate_quantile' in extra:
            eval_env_obj.vol_gate_quantile = float(extra['vol_gate_quantile'])
        if 'max_drawdown_cap' in extra:
            eval_env_obj.max_drawdown_cap = float(extra['max_drawdown_cap'])
        if 'shaping_coef' in extra:
            eval_env_obj.shaping_coef = float(extra['shaping_coef'])
            if 'action_bonus' in extra:
                eval_env_obj.action_bonus = float(extra['action_bonus'])
            if 'idle_penalty' in extra:
                eval_env_obj.idle_penalty = float(extra['idle_penalty'])
    except Exception:
        pass

    # gym adapter
    # Build a gym / gymnasium-compatible wrapper around SimpleMarketEnv
    class _GymEnv(gym.Env):
        def __init__(self, env_obj):
            super().__init__()
            self.env_obj = env_obj
            obs_dim = len(env_obj.feature_cols) * env_obj.window
            self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
            self.action_space = gym.spaces.Discrete(3)

        def reset(self, seed=None, options=None):
            # Accept optional seed/options and return (obs, info) for SB3 DummyVecEnv compatibility
            try:
                obs = self.env_obj.reset()
            except TypeError:
                obs = self.env_obj.reset()
            return obs, {}

        def step(self, action):
            # Return Gymnasium-style 5-tuple: (obs, reward, terminated, truncated, info)
            mapped = {0: -1, 1: 0, 2: 1}[int(action)]
            obs, reward, done, info = self.env_obj.step(mapped)
            terminated = bool(done)
            truncated = False
            return obs, float(reward), terminated, truncated, (info or {})

    # vectorized envs for faster sampling -- use SubprocVecEnv if n_envs>1
    def make_env_from_df(df_copy):
        def _init():
            try:
                fcols = ['zscore', 'vol', 'ma_short', 'ma_long']
                feats = df_copy[fcols].astype(np.float32).values
                closes = df_copy['close'].astype(np.float32).values
                env = _GymEnv(SimpleMarketEnv(df_copy.copy(), window=window, features_arr=feats, close_arr=closes))
            except Exception:
                env = _GymEnv(SimpleMarketEnv(df_copy.copy(), window=window))
            try:
                # wrap with Monitor to ensure stable-baselines3 evaluation/monitoring works
                env = Monitor(env)
            except Exception:
                pass
            return env
        return _init

    # choose number of vectorized envs (default to 1 to avoid Windows spawn issues)
    n_envs = max(1, min(8, int(n_envs)))
    if n_envs > 1:
        # create env factories with separate data copies for each process
        factories = []
        for _ in range(n_envs):
            factories.append(make_env_from_df(train_df.copy()))
        vec_env = SubprocVecEnv(factories)
    else:
        vec_env = DummyVecEnv([make_env_from_df(train_df.copy())])

    # wrap vectorized envs with VecMonitor so SB3 evaluation sees Monitor info
    try:
        vec_env = VecMonitor(vec_env)
    except Exception:
        pass

    # device: let SB3 pick or force cuda if available
    # default policy kwargs if not provided
    if not policy_kwargs:
        policy_kwargs = {
            # smaller network to speed up training while keeping representational capacity
            'net_arch': dict(pi=[64, 32], vf=[64, 32])
        }

    try:
        # prefer CUDA if available and requested
        device_choice = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        # limit torch threads to avoid CPU oversubscription when using SubprocVecEnv
        try:
            torch.set_num_threads(max(1, min(4, (os.cpu_count() or 1) // 2)))
        except Exception:
            pass
        # apply seed if provided
        if seed is not None:
            try:
                np.random.seed(int(seed))
                import torch as _torch
                _torch.manual_seed(int(seed))
            except Exception:
                pass
        # set torch threading to avoid CPU oversubscription but allow up to 8 threads
        try:
            torch.set_num_threads(max(1, min(8, (os.cpu_count() or 1))))
            torch.set_num_interop_threads(max(1, min(8, (os.cpu_count() or 1))))
        except Exception:
            pass

        logger.info('Starting RL training: csv={} out_dir={} timesteps={} device={}', csv_path, out_dir, timesteps, device_choice)
        # checkpoint callback
        checkpoint_dir = os.path.join(out_dir, 'checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_cb = CheckpointCallback(save_freq=max(1, int(timesteps // 10)), save_path=checkpoint_dir,
                                           name_prefix='rl_ckpt')

        # evaluation callback to save best model on eval env (optional)
        eval_cb = None
        if bool(do_eval):
            eval_env = DummyVecEnv([make_env_from_df(eval_df.copy())])
            try:
                eval_env = VecMonitor(eval_env)
            except Exception:
                pass
            eval_cb = EvalCallback(
                eval_env,
                best_model_save_path=os.path.join(out_dir, 'best_model'),
                log_path=os.path.join(out_dir, 'eval_logs'),
                eval_freq=max(100, int(timesteps // 20)),
                deterministic=True,
                render=False,
            )

        # merge algo kwargs (PPO init params) with sensible defaults
        algo_kwargs = algo_kwargs or {}
        # smaller defaults for faster iteration (can be overridden by user)
        default_algo = {'n_steps': algo_kwargs.get('n_steps', 1024), 'batch_size': algo_kwargs.get('batch_size', 32),
            'n_epochs': algo_kwargs.get('n_epochs', 5), 'learning_rate': algo_kwargs.get('learning_rate', 3e-4)}
        merged_algo = {**default_algo, **algo_kwargs}
        # remove non-PPO args
        if 'extra' in merged_algo:
            try:
                del merged_algo['extra']
            except Exception:
                pass

        # Progress callback: record periodic progress and write to file
        progress_cb = None
        try:
            from stable_baselines3.common.callbacks import BaseCallback

            class ProgressCallback(BaseCallback):
                def __init__(self, check_freq: int, out_dir: str, total_timesteps: int = 0, verbose=0):
                    super().__init__(verbose)
                    self.check_freq = max(1, int(check_freq))
                    self.out_dir = out_dir
                    try:
                        self.total = int(total_timesteps) if total_timesteps else None
                    except Exception:
                        self.total = None
                    try:
                        self.pbar = tqdm(total=self.total, desc='RL train', unit='step')
                    except Exception:
                        self.pbar = None

                def _on_step(self) -> bool:
                    # write progress every check_freq steps
                    if self.n_calls % self.check_freq == 0:
                        try:
                            import json
                            st = {'num_timesteps': int(self.num_timesteps), 'n_calls': int(self.n_calls)}
                            with open(os.path.join(self.out_dir, 'training_progress.json'), 'w') as f:
                                json.dump(st, f)
                            # also log a concise progress message
                            logger.info('Training progress: {} timesteps (calls={})', int(self.num_timesteps), int(self.n_calls))
                            if self.pbar is not None:
                                try:
                                    self.pbar.update(self.check_freq)
                                except Exception:
                                    pass
                        except Exception:
                            pass
                    return True

                def _on_training_end(self) -> None:
                    if self.pbar is not None:
                        try:
                            self.pbar.close()
                        except Exception:
                            pass

            progress_cb = ProgressCallback(check_freq=max(1, int(min(1000, timesteps // 20))), out_dir=out_dir, total_timesteps=int(timesteps))
        except Exception:
            progress_cb = None

        cb_list = [checkpoint_cb]
        if eval_cb is not None:
            cb_list.append(eval_cb)
        if progress_cb is not None:
            cb_list.append(progress_cb)

        # Persist configuration snapshot (base + provided) to configs/ppo_params.json and run-specific out_dir
        try:
            cfg_payload: Dict[str, Any] = {
                'csv_path': csv_path,
                'out_dir': out_dir,
                'timesteps': int(timesteps),
                'window': int(window),
                'device': device_choice,
                'transaction_cost_bps': float(transaction_cost_bps),
                'reward_scale': float(reward_scale),
                'seed': int(seed) if seed is not None else None,
                'do_eval': bool(do_eval),
                'n_envs': n_envs,
                'policy_kwargs': policy_kwargs,
                'algo_kwargs': merged_algo,
                'dataset_json': dataset_json,
                'csv_list': csv_list,
                'train_end': train_end,
                'valid_start': valid_start,
                'valid_end': valid_end,
                'test_start': test_start,
                'test_end': test_end,
            }
            # global configs folder
            try:
                Path('configs').mkdir(exist_ok=True, parents=True)
                with open(Path('configs') / 'ppo_params.json', 'w', encoding='utf-8') as f:
                    json.dump(cfg_payload, f, ensure_ascii=False, indent=2)
            except Exception:
                pass
            # per-run snapshot
            try:
                with open(os.path.join(out_dir, 'ppo_params.json'), 'w', encoding='utf-8') as f:
                    json.dump(cfg_payload, f, ensure_ascii=False, indent=2)
            except Exception:
                pass
        except Exception:
            pass

        model = PPO('MlpPolicy', vec_env, verbose=1, device=device_choice, policy_kwargs=policy_kwargs, **merged_algo)
        model.learn(total_timesteps=int(timesteps), callback=cb_list)
        model_path = os.path.join(out_dir, 'ppo_agent.zip')
        model.save(model_path)
        # organize outputs into structured folders: models/, reports/, debug/
        try:
            import shutil
            model_name = os.path.splitext(os.path.basename(model_path))[0]
            models_dir = os.path.join(out_dir, 'models', model_name)
            reports_dir = os.path.join(out_dir, 'reports', model_name)
            debug_dir = os.path.join(out_dir, 'debug', model_name)
            os.makedirs(models_dir, exist_ok=True)
            os.makedirs(reports_dir, exist_ok=True)
            os.makedirs(debug_dir, exist_ok=True)
            # copy model file
            try:
                shutil.copy2(model_path, os.path.join(models_dir, os.path.basename(model_path)))
            except Exception:
                pass
            # move per-run ppo_params.json into reports if exists
            try:
                src_cfg = os.path.join(out_dir, 'ppo_params.json')
                if os.path.exists(src_cfg):
                    shutil.copy2(src_cfg, os.path.join(reports_dir, 'ppo_params.json'))
            except Exception:
                pass
            # write a short training summary
            try:
                summary = {'status': 'trained', 'model_file': os.path.join('models', model_name, os.path.basename(model_path)),
                           'timesteps': int(timesteps), 'device': device_choice, 'n_envs': n_envs}
                with open(os.path.join(reports_dir, 'training_summary.json'), 'w', encoding='utf-8') as f:
                    json.dump(summary, f, ensure_ascii=False, indent=2)
            except Exception:
                pass
        except Exception:
            pass
        # if caller passed a config_name, also copy per-run artifacts into a config-specific subfolder
        try:
            if config_name:
                cfg_dir = os.path.join(out_dir, str(config_name))
                os.makedirs(cfg_dir, exist_ok=True)
                try:
                    shutil.copy2(model_path, os.path.join(cfg_dir, os.path.basename(model_path)))
                except Exception:
                    pass
                try:
                    src_cfg = os.path.join(out_dir, 'ppo_params.json')
                    if os.path.exists(src_cfg):
                        shutil.copy2(src_cfg, os.path.join(cfg_dir, 'ppo_params.json'))
                except Exception:
                    pass
                try:
                    # also copy training summary if present
                    src_sum = os.path.join(reports_dir, 'training_summary.json')
                    if os.path.exists(src_sum):
                        shutil.copy2(src_sum, os.path.join(cfg_dir, 'training_summary.json'))
                except Exception:
                    pass
        except Exception:
            pass

        # Organize run outputs into centralized `results/organized/<config>/<run>/` for easier tracking
        try:
            from .organize import organize_run
            try:
                org_res = organize_run(out_dir, config_name=config_name)
                try:
                    if org_res and org_res.get('status') == 'ok':
                        logger.info('Organized run outputs to: {}', org_res.get('dest'))
                        try:
                            print(f"[ORGANIZE] outputs copied to: {org_res.get('dest')}")
                        except Exception:
                            pass
                except Exception:
                    pass
            except Exception:
                pass
        except Exception:
            pass
        return {'status': 'ok', 'model_path': model_path}
    except Exception as e:
        logger.exception('RL training failed: %s', e)
        return {'status': 'error', 'reason': str(e)}


def evaluate_saved_model(csv_path: str, model_path: str, out_dir: str, window: int = 16):
    """Evaluate a saved SB3 model on the test portion of `csv_path`.

    Produces a simple backtest: actions -> positions (-1,0,1) held until next step,
    PnL = position * price_change, cumulative equity saved to CSV under `out_dir`.
    """
    import os
    try:
        try:
            import gymnasium as gym
        except Exception:
            import gym
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
        import torch
    except Exception as e:
        logger.warning('RL eval dependencies missing: %s', e)
        return {'status': 'skipped', 'reason': f'missing-deps: {e}'}

    # helper: stable run id via hashes for resume
    import hashlib
    def _file_hash(path: str) -> str:
        try:
            h = hashlib.sha256()
            with open(path, 'rb') as f:
                for chunk in iter(lambda: f.read(8192), b''):
                    h.update(chunk)
            return h.hexdigest()
        except Exception:
            return 'unknown'

    # simple console hints
    try:
        print(f"[RL] 开始回测: file={csv_path} | model={model_path} | 输出目录={out_dir} | window={window}")
    except Exception:
        pass

    run_id = {
        'csv': str(csv_path),
        'csv_hash': _file_hash(csv_path) if os.path.exists(csv_path) else 'missing',
        'model': str(model_path),
        'model_hash': _file_hash(model_path) if os.path.exists(model_path) else 'missing',
        'window': int(window),
    }

    # use loader to normalize columns
    df = load_csv(csv_path)
    if df is None or df.empty:
        return {'status': 'error', 'reason': 'empty-data'}
    n = len(df)
    if n < 50:
        return {'status': 'error', 'reason': 'not-enough-rows'}

    split = int(n * 0.7)
    test_df = df.iloc[split:].reset_index(drop=True).copy()

    # ensure features exist for the env
    try:
        if 'zscore' not in test_df.columns or 'ma_short' not in test_df.columns or 'ma_long' not in test_df.columns:
            test_df = add_features(test_df).reset_index(drop=True)
    except Exception:
        # fallback: create simple zscore if add_features fails
        if 'zscore' not in test_df.columns:
            test_df['zscore'] = (test_df['close'] - test_df['close'].rolling(20, min_periods=1).mean()) / test_df['close'].rolling(20, min_periods=1).std().fillna(1.0)

    env_obj = SimpleMarketEnv(test_df, window=window)
    # try to read run snapshot to apply consistent eval params
    try:
        snap_path = os.path.join(out_dir, 'ppo_params.json')
        if os.path.exists(snap_path):
            with open(snap_path, 'r', encoding='utf-8') as f:
                snap = json.load(f)
            env_obj.transaction_cost_bps = float(snap.get('transaction_cost_bps', env_obj.transaction_cost_bps))
            env_obj.reward_scale = float(snap.get('reward_scale', env_obj.reward_scale))
            # restore min_volume_per_lot if saved
            if 'min_volume_per_lot' in snap:
                try:
                    env_obj.min_volume_per_lot = float(snap.get('min_volume_per_lot', env_obj.min_volume_per_lot))
                except Exception:
                    pass
            extra = (snap.get('algo_kwargs') or {}).get('extra', {})
            if 'enable_vol_gate' in extra:
                env_obj.enable_vol_gate = bool(extra['enable_vol_gate'])
            if 'vol_gate_quantile' in extra:
                env_obj.vol_gate_quantile = float(extra['vol_gate_quantile'])
            if 'max_drawdown_cap' in extra:
                env_obj.max_drawdown_cap = float(extra['max_drawdown_cap'])
            if 'shaping_coef' in extra:
                env_obj.shaping_coef = float(extra['shaping_coef'])
            if 'action_bonus' in extra:
                env_obj.action_bonus = float(extra['action_bonus'])
            if 'idle_penalty' in extra:
                env_obj.idle_penalty = float(extra['idle_penalty'])
    except Exception:
        pass

    class _GymEnv(gym.Env):
        def __init__(self, env_obj):
            super().__init__()
            self.env_obj = env_obj
            obs_dim = len(env_obj.feature_cols) * env_obj.window
            self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
            self.action_space = gym.spaces.Discrete(3)

        def reset(self, seed=None, options=None):
            obs = self.env_obj.reset()
            return obs, {}

        def step(self, action):
            mapped = {0: -1, 1: 0, 2: 1}[int(action)]
            obs, reward, done, info = self.env_obj.step(mapped)
            terminated = bool(done)
            truncated = False
            return obs, float(reward), terminated, truncated, (info or {})

    gym_env = _GymEnv(env_obj)
    vec_env = DummyVecEnv([lambda: gym_env])

    try:
        model = PPO.load(model_path, device=('cuda' if torch.cuda.is_available() else 'cpu'))
    except Exception as e:
        logger.exception('Failed to load model: %s', e)
        return {'status': 'error', 'reason': f'load-failed: {e}'}

    # resume support: if trades exist and match run_id, continue from last step
    trades_csv = os.path.join(out_dir, 'rl_trades.csv')
    meta_json = os.path.join(out_dir, 'rl_eval_meta.json')
    resume_npz = os.path.join(out_dir, 'rl_eval_resume.npz')
    positions = []
    prices = []
    rewards = []
    resume_idx = 0
    try:
        if os.path.exists(trades_csv) and os.path.exists(meta_json):
            with open(meta_json, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            # match by hashes and window
            if meta.get('csv_hash') == run_id['csv_hash'] and meta.get('model_hash') == run_id['model_hash'] and int(meta.get('window', window)) == int(window):
                # load existing progress
                # prefer fast npz resume if exists
                if os.path.exists(resume_npz):
                    data = np.load(resume_npz)
                    positions = data['positions'].tolist()
                    prices = data['prices'].tolist()
                    rewards = data['rewards'].tolist()
                    resume_idx = int(data['resume_idx'])
                else:
                    prev = pd.read_csv(trades_csv)
                    positions = prev['position'].tolist()
                    prices = prev['price'].tolist() if 'price' in prev.columns else []
                    rewards = prev['reward'].tolist()
                    resume_idx = len(positions)
    except Exception:
        pass

    # run agent through the test env and record positions and PnL, with a progress bar
    obs = vec_env.reset()
    # fast-forward env to resume index
    if resume_idx > 0:
        try:
            for _ in range(resume_idx):
                action = np.array([1], dtype=np.int64)  # dummy to advance; actual stored positions already reflect earlier decisions
                obs, _, done_ff, _ = vec_env.step(action)
                if bool(done_ff[0]):
                    break
        except Exception:
            resume_idx = 0
            positions = []
            prices = []
            rewards = []

    done = False
    step = resume_idx
    # estimated max steps: remaining rows from initial env time
    try:
        est_total = max(1, int(len(test_df) - env_obj.window))
    except Exception:
        est_total = None
    pbar = None
    try:
        pbar = tqdm(total=est_total, desc='RL eval', unit='step')
    except Exception:
        pbar = None
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = vec_env.step(action)
        mapped = {0: -1, 1: 0, 2: 1}[int(action[0])]
        positions.append(mapped)
        # record fill price: prefer 'open' of the tick where env advanced to (env_obj.t-1)
        try:
            idx = min(env_obj.t - 1, len(test_df) - 1)
            if 'open' in test_df.columns:
                p = float(test_df.iloc[idx]['open'])
            else:
                p = float(test_df.iloc[idx]['close'])
        except Exception:
            p = float(test_df.iloc[min(env_obj.t - 1, len(test_df) - 1)]['close'])
        prices.append(p)
        rewards.append(float(reward[0]))
        step += 1
        if pbar is not None:
            try:
                pbar.update(1)
            except Exception:
                pass
        # periodic checkpoint every 20000 steps (reduce IO overhead)
        if step % 20000 == 0:
            try:
                # write fast resume file
                np.savez(resume_npz,
                         positions=np.array(positions, dtype=np.int16),
                         prices=np.array(prices, dtype=np.float32),
                         rewards=np.array(rewards, dtype=np.float32),
                         resume_idx=np.array(step, dtype=np.int32))
                # write meta
                run_id['progress_steps'] = int(step)
                with open(meta_json, 'w', encoding='utf-8') as f:
                    json.dump(run_id, f, ensure_ascii=False, indent=2)
                try:
                    print(f"[RL] 断点快照: steps={step} -> {resume_npz}")
                except Exception:
                    pass
            except Exception:
                pass
        if bool(done[0]):
            break
    if pbar is not None:
        try:
            pbar.close()
        except Exception:
            pass

    # compute cumulative PnL from rewards (already position * price change)
    cum_pnl = np.cumsum(rewards)
    equity = 100000.0 + cum_pnl

    # organize outputs under structured folders per model
    try:
        model_base = os.path.splitext(os.path.basename(model_path))[0]
    except Exception:
        model_base = 'model'
    reports_dir = os.path.join(out_dir, 'reports', model_base)
    debug_dir = os.path.join(out_dir, 'debug', model_base)
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(debug_dir, exist_ok=True)

    trades_df = pd.DataFrame({'step': list(range(len(positions))), 'position': positions, 'price': prices, 'reward': rewards})
    trades_csv = os.path.join(reports_dir, 'rl_trades.csv')
    trades_df.to_csv(trades_csv, index=False)
    try:
        print(f"[RL] 回测完成，交易明细写入: {trades_csv}")
    except Exception:
        pass

    # save debug arrays for deeper inspection
    try:
        np.savez(os.path.join(debug_dir, 'rl_eval_debug.npz'), positions=np.array(positions, dtype=np.int16), prices=np.array(prices, dtype=np.float32), rewards=np.array(rewards, dtype=np.float32))
    except Exception:
        pass

    # cleanup resume file
    try:
        if os.path.exists(resume_npz):
            os.remove(resume_npz)
    except Exception:
        pass
    # write final meta (also copy into reports)
    try:
        run_id['progress_steps'] = int(step)
        with open(meta_json, 'w', encoding='utf-8') as f:
            json.dump(run_id, f, ensure_ascii=False, indent=2)
        try:
            import shutil
            shutil.copy2(meta_json, os.path.join(reports_dir, os.path.basename(meta_json)))
        except Exception:
            pass
    except Exception:
        pass

    eq_df = pd.DataFrame({'step': list(range(len(equity))), 'equity': equity})
    eq_csv = os.path.join(reports_dir, 'rl_equity.csv')
    eq_df.to_csv(eq_csv, index=False)

    # compute and write a summary report
    try:
        total_trades = int(len(trades_df)) if trades_df is not None else 0
        avg_reward = float(np.mean(rewards)) if len(rewards) else 0.0
        wins = sum(1 for x in trades_df['reward'] if x > 0) if not trades_df.empty else 0
        win_rate = float(wins) / total_trades if total_trades else 0.0
        summary = {'final_return': float(equity[-1] - 100000.0), 'total_trades': total_trades, 'avg_reward': avg_reward, 'win_rate': win_rate}
        with open(os.path.join(reports_dir, 'eval_summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

    return {'status': 'ok', 'trades_csv': trades_csv, 'eq_csv': eq_csv, 'final_return': float(equity[-1] - 100000.0)}
