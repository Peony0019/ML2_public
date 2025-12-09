"""Signal Agent: wrapper to produce signals from model scores (kept for compatibility)."""
import pandas as pd
import numpy as np


def from_scores(probs: np.ndarray, idx: pd.Index, pos_thresh: float = 0.55, neg_thresh: float = 0.45) -> pd.DataFrame:
    s = pd.DataFrame(index=idx)
    s['score'] = probs
    s['signal'] = 0
    s.loc[s['score'] >= pos_thresh, 'signal'] = 1
    s.loc[s['score'] <= neg_thresh, 'signal'] = -1
    return s
