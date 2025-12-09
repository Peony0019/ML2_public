"""Model utilities.

This module exposes a small API that supports two model backends:
- `lgbm` : LightGBM classifier (preferred if installed)
- `sklearn`: a sklearn `LogisticRegression` pipeline (fallback)

APIs:
- prepare_Xy(df, feature_cols)
- train_model(df, feature_cols, model_name)
- predict_scores(model, df, feature_cols, model_name)
"""
from typing import Tuple, Optional, Dict
import pandas as pd
import numpy as np
import json, os
from pathlib import Path

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except Exception:
    lgb = None
    LGB_AVAILABLE = False

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def prepare_Xy(df: pd.DataFrame, feature_cols=None) -> Tuple[np.ndarray, np.ndarray]:
    feature_cols = feature_cols or ['zscore', 'vol', 'ma_short', 'ma_long']
    X = df[feature_cols].copy()
    # label: 1 if next-period return positive else 0
    y = (df['close'].shift(-1) > df['close']).astype(int)[:-1]
    X = X[:-1]
    return X.values, y.values


def build_sklearn_model() -> Pipeline:
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(solver='liblinear', max_iter=200))
    ])
    return pipe


def build_lgbm_model(params: Optional[Dict] = None) -> lgb.LGBMClassifier:
    if not LGB_AVAILABLE:
        raise RuntimeError('lightgbm is not available in the environment')
    base = {
        'n_estimators': 400,
        'learning_rate': 0.05,
        'n_jobs': 1,
        'objective': 'binary',
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'min_data_in_leaf': 5,
    }
    if params:
        base.update(params)
    return lgb.LGBMClassifier(**base)


def _persist_lgb_params(base: Dict, tuned: Dict, save_dir: str = 'configs', filename: str = 'lgbm_params.json'):
    """Persist LightGBM params (base + tuned) into a JSON config file.

    Structure:
    {
        "base_params": {...},
        "tuned_params": {...},
        "combined": {...}  # base overridden by tuned
    }
    """
    try:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        combined = base.copy()
        combined.update(tuned or {})
        payload = {
            'base_params': base,
            'tuned_params': tuned or {},
            'combined': combined,
        }
        out_path = Path(save_dir) / filename
        with out_path.open('w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def _tune_lgbm(X_train: np.ndarray, y_train: np.ndarray, X_valid: np.ndarray, y_valid: np.ndarray) -> Dict:
    """Very small param search to reduce futile splitting and enable early stopping.

    Returns best param dict (excluding n_estimators which is fixed) selected by lowest valid logloss.
    """
    if not LGB_AVAILABLE:
        return {}
    import math
    grid = [
        {'learning_rate': lr, 'num_leaves': nl, 'min_data_in_leaf': mleaf}
        for lr in (0.03, 0.05, 0.08)
        for nl in (15, 31)
        for mleaf in (3, 5)
    ]
    best = None
    best_loss = math.inf
    for params in grid:
        model = build_lgbm_model(params)
        callbacks = []
        try:
            callbacks.append(lgb.early_stopping(30))
        except Exception:
            pass
        model.fit(
            X_train, y_train,
            eval_set=[(X_valid, y_valid)],
            eval_metric='binary_logloss',
            callbacks=callbacks,
        )
        # LightGBM stores eval results internally; we recompute logloss quickly
        pred = model.predict_proba(X_valid)[:, 1]
        # prevent log(0)
        eps = 1e-12
        loss = -np.mean(y_valid * np.log(pred + eps) + (1 - y_valid) * np.log(1 - pred + eps))
        if loss < best_loss:
            best_loss = loss
            best = params.copy()
            # include best_iteration for final training
            best['best_iteration'] = getattr(model, 'best_iteration_', None)
    return best or {}


def train_model(df: pd.DataFrame, feature_cols=None, model_name: str = 'lgbm'):
    """Train and return a fitted model. model_name in {'lgbm','sklearn'}."""
    model_name = (model_name or 'lgbm').lower()
    X, y = prepare_Xy(df, feature_cols=feature_cols)
    if model_name == 'lgbm':
        if not LGB_AVAILABLE:
            model = build_sklearn_model()
            model.fit(X, y)
            return {'backend': 'sklearn', 'model': model}
        # split for validation
        split = int(len(X) * 0.8)
        X_tr, y_tr = X[:split], y[:split]
        X_val, y_val = X[split:], y[split:]
        if len(X_val) < 20:  # insufficient for tuning
            tuned = {}
        else:
            tuned = _tune_lgbm(X_tr, y_tr, X_val, y_val)
        # best_iteration if provided
        best_iter = tuned.pop('best_iteration', None)
        # persist params (base + tuned) before final fit
        base_params_snapshot = {
            'n_estimators': 400,
            'learning_rate': 0.05,
            'n_jobs': 1,
            'objective': 'binary',
            'verbosity': -1,
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'min_data_in_leaf': 5,
        }
        _persist_lgb_params(base_params_snapshot, tuned)
        m = build_lgbm_model(tuned)
        fit_callbacks = []
        if len(X_val) >= 20:
            try:
                fit_callbacks.append(lgb.early_stopping(30))
            except Exception:
                pass
        fit_kwargs = {
            'eval_set': [(X_val, y_val)] if len(X_val) >= 20 else None,
            'eval_metric': 'binary_logloss',
            'callbacks': fit_callbacks if fit_callbacks else None,
        }
        # remove None values from kwargs
        fit_kwargs = {k: v for k, v in fit_kwargs.items() if v is not None}
        m.fit(X_tr, y_tr, **fit_kwargs)
        if best_iter and best_iter > 0:
            try:
                m.n_estimators = best_iter
            except Exception:
                pass
        return {'backend': 'lgbm', 'model': m, 'tuned_params': tuned}
    else:
        m = build_sklearn_model()
        m.fit(X, y)
        return {'backend': 'sklearn', 'model': m}


def predict_scores(model_info: dict, df: pd.DataFrame, feature_cols=None) -> np.ndarray:
    """Return 1D array of probability-like scores in [0,1].

    `model_info` is the dict returned by `train_model` with keys `backend` and `model`.
    """
    feature_cols = feature_cols or ['zscore', 'vol', 'ma_short', 'ma_long']
    X = df[feature_cols].copy()
    backend = model_info.get('backend') if isinstance(model_info, dict) else 'sklearn'
    mdl = model_info.get('model') if isinstance(model_info, dict) else model_info
    # sklearn pipeline
    if backend == 'sklearn':
        proba = mdl.predict_proba(X)[:, 1]
        return np.asarray(proba)
    elif backend == 'lgbm':
        # LightGBM's predict_proba exists
        proba = mdl.predict_proba(X)[:, 1]
        return np.asarray(proba)
    else:
        # defensive fallback: return neutral 0.5
        return np.repeat(0.5, len(X))

