"""Utilities to organize run outputs into `results/organized/<config_name>/<run>/`.

This module copies model/report/debug artifacts and any `eval_*` subfolders
from a run `out_dir` into a centralized organized results tree keyed by
configuration name.
"""
from pathlib import Path
import shutil
import json
import os
from typing import Optional, Dict, Any


def _safe_copy(src: Path, dst: Path):
    try:
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        elif src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    except Exception:
        # best-effort copy; swallow errors to avoid breaking training flow
        pass


def organize_run(out_dir: str, config_name: Optional[str] = None, results_root: str = 'results/organized') -> Dict[str, Any]:
    out = Path(out_dir)
    if not out.exists():
        return {'status': 'error', 'reason': 'out_dir-missing', 'out_dir': str(out)}

    run_name = out.name
    cfg = str(config_name) if config_name else 'default'
    dest_root = Path(results_root) / cfg / run_name
    dest_root.mkdir(parents=True, exist_ok=True)

    copied = {'models': [], 'reports': [], 'debug': [], 'evals': [], 'files': []}

    # copy top-level artifacts
    for fname in ['ppo_agent.zip', 'ppo_params.json', 'training_progress.json']:
        s = out / fname
        if s.exists():
            d = dest_root / fname
            _safe_copy(s, d)
            copied['files'].append(str(d))

    # copy standard subfolders if present
    for sub in ['models', 'reports', 'debug', 'checkpoints', 'best_model']:
        s = out / sub
        if s.exists():
            d = dest_root / sub
            _safe_copy(s, d)
            copied[sub if sub in copied else 'files'].append(str(d))

    # copy any eval_* directories (common in our runs)
    for child in out.iterdir():
        if child.is_dir() and child.name.startswith('eval_'):
            d = dest_root / 'evaluations' / child.name
            _safe_copy(child, d)
            copied['evals'].append(str(d))

    # write an index for quick reference
    try:
        idx = {'run': run_name, 'config': cfg, 'source': str(out), 'dest': str(dest_root), 'copied': copied}
        with open(dest_root / 'index.json', 'w', encoding='utf-8') as f:
            json.dump(idx, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

    return {'status': 'ok', 'dest': str(dest_root), 'copied': copied}
