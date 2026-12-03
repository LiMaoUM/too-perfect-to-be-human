"""Evaluation: leave-one-generator-out transfer, length-stratified metrics, and
the pre-registered null condition.

Headline metric = WORST-CASE held-out-generator TPR@1%FPR (DESIGN_RL.md). Carry
the caveat: this is in-distribution to our own generator pool, not a
wild-OOD guarantee.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import evaluate as _bucket_eval


def length_buckets(df: pd.DataFrame, edges=(50, 150)) -> pd.DataFrame:
    a, b = edges
    df = df.copy()
    df["length_bucket"] = pd.cut(df["n_words"], [0, a, b, np.inf],
                                 labels=["short", "medium", "long"], include_lowest=True)
    return df


def logo_split(df: pd.DataFrame):
    """Yield (held_out_generator, train_df, test_df). Humans are split 50/50 by
    hash so both train and test see human negatives; each held-out generator's
    machine rows go to test, the rest to train."""
    gens = sorted(df.loc[df.label != "human", "source"].unique())
    human = df[df.label == "human"].copy()
    h_test = human.sample(frac=0.5, random_state=0)
    h_train = human.drop(h_test.index)
    for g in gens:
        mach = df[(df.label != "human")]
        train = pd.concat([h_train, mach[mach.source != g]])
        test = pd.concat([h_test, mach[mach.source == g]])
        yield g, train.reset_index(drop=True), test.reset_index(drop=True)


def score_table(df: pd.DataFrame, score_col: str, edges=(50, 150)) -> pd.DataFrame:
    """AUROC / TPR@1% / TPR@5%, overall + per length bucket. df needs an `is_ai`
    column; we derive it from label."""
    d = length_buckets(df, edges)
    d["is_ai"] = (d["label"] != "human").astype(int)
    return _bucket_eval(d, score_col)


def evaluate_defender_logo(df: pd.DataFrame, make_defender, edges=(50, 150)) -> dict:
    """Train a fresh defender per LOGO fold; report per-generator and worst-case
    short-bucket TPR@1%FPR. `make_defender` is a zero-arg factory."""
    per_gen = {}
    for g, train, test in logo_split(df):
        det = make_defender().fit(train["text"], train["label"])
        test = test.copy()
        test["score"] = det.predict_proba(test["text"])
        tbl = score_table(test, "score", edges)
        short = tbl[tbl.bucket == "short"]
        per_gen[g] = {
            "short_auroc": float(short.auroc.iloc[0]) if len(short) else float("nan"),
            "short_tpr1": float(short.tpr_at_1fpr.iloc[0]) if len(short) else float("nan"),
            "overall_auroc": float(tbl[tbl.bucket == "overall"].auroc.iloc[0]),
        }
    aurocs = [v["short_auroc"] for v in per_gen.values() if not np.isnan(v["short_auroc"])]
    tpr1s = [v["short_tpr1"] for v in per_gen.values() if not np.isnan(v["short_tpr1"])]
    return {
        "per_generator": per_gen,
        "worst_case_short_auroc": min(aurocs) if aurocs else float("nan"),
        "mean_short_auroc": float(np.mean(aurocs)) if aurocs else float("nan"),
        "worst_case_short_tpr_at_1fpr": min(tpr1s) if tpr1s else float("nan"),
    }


def null_condition(offender_evasion_auroc: float, dipper_evasion_auroc: float,
                   margin: float = 0.02) -> dict:
    """Central bet: the RL offender must evade held-out detectors meaningfully
    better (lower detector AUROC) than the non-RL paraphrase/DIPPER baseline.
    'Better evasion' = LOWER detector AUROC against the offender's text."""
    delta = dipper_evasion_auroc - offender_evasion_auroc  # >0 means RL evades more
    supported = delta > margin
    return {"offender_auroc": offender_evasion_auroc, "dipper_auroc": dipper_evasion_auroc,
            "delta": delta, "central_bet_supported": bool(supported),
            "verdict": ("RL offender evades held-out detectors better than DIPPER baseline"
                        if supported else
                        "NOT SUPPORTED: RL offender no better than DIPPER null — central bet fails")}
