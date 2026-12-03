"""AUROC and TPR@fixed-FPR, overall and per length bucket."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """Max TPR achievable at FPR <= target. Conservative on small n."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    mask = fpr <= target_fpr
    return float(tpr[mask].max()) if mask.any() else 0.0


def auroc_ci(y_true: np.ndarray, scores: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Bootstrap 95% CI for AUROC (percentile)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, sc = y_true[idx], scores[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, sc))
    if not aucs:
        return (float("nan"), float("nan"))
    return (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)))


def evaluate(
    df: pd.DataFrame,
    score_col: str,
    label_col: str = "is_ai",
    bucket_col: str = "length_bucket",
) -> pd.DataFrame:
    """Metrics overall + per bucket. Rows with NaN scores are dropped (and counted)."""
    out = []
    valid = df[df[score_col].notna()]
    n_dropped = len(df) - len(valid)
    groups = [("overall", valid)] + [
        (b, g) for b, g in valid.groupby(bucket_col, observed=True)
    ]
    for name, g in groups:
        y = g[label_col].to_numpy(dtype=int)
        s = g[score_col].to_numpy(dtype=float)
        row = {
            "bucket": str(name),
            "n": len(g),
            "n_ai": int(y.sum()),
            "n_human": int((1 - y).sum()),
            "n_score_missing": n_dropped if name == "overall" else None,
        }
        if len(np.unique(y)) < 2 or len(g) < 10:
            row.update({"auroc": np.nan, "auroc_ci_lo": np.nan, "auroc_ci_hi": np.nan,
                        "tpr_at_1fpr": np.nan, "tpr_at_5fpr": np.nan})
        else:
            lo, hi = auroc_ci(y, s)
            row.update({
                "auroc": roc_auc_score(y, s),
                "auroc_ci_lo": lo,
                "auroc_ci_hi": hi,
                "tpr_at_1fpr": tpr_at_fpr(y, s, 0.01),
                "tpr_at_5fpr": tpr_at_fpr(y, s, 0.05),
            })
        out.append(row)
    return pd.DataFrame(out)
