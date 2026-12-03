"""Reviewer fix R1e (Reviewer 3 fairness concern): a detector deployed at a
1% false-positive-rate threshold may have UNEQUAL false-positive rates across
languages and response lengths -- i.e. it may disproportionately flag genuine
human respondents who write in certain languages or who write longer, more
effortful answers. This is exactly the paper's thesis (detection penalizes
diligent/effortful humans). Quantify it.

Pipeline (all LOCAL, CPU):
  1. Train a TF-IDF (word + char n-gram, multilingual) + logistic-regression
     detector on human-vs-LLM using paired_multi.parquet. A held-out slice of
     the paired humans is reserved for threshold CALIBRATION (never trained on).
     A stylometric-feature variant is trained as a secondary check.
  2. Pick the decision threshold that gives 1% FPR on the held-out calibration
     human slice.
  3. Apply that FIXED threshold to the 10,669 genuine humans in
     human_corpus_multi.parquet and compute FPR (fraction flagged as machine)
     disaggregated by language, by word-count band, and the language x length
     crosstab.
  4. Report disparity ratios (worst-group / best-group FPR), the diligent-human
     penalty (do longer answers get flagged more?), and the language disparity
     (are non-English -- esp. the smaller DE/ES -- flagged more?). Bootstrap CIs
     on every per-group FPR.

Run:
  uv run --with scikit-learn --with pandas --with numpy --with pyarrow \
      scripts/analysis/r1e_fairness.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))

from redteam.defender import StylometricDefender, TfidfDefender  # noqa: E402

PAIRED = os.path.join(ROOT, "data", "paired_multi.parquet")
HUMAN = os.path.join(ROOT, "data", "human_corpus_multi.parquet")
OUT = os.path.join(ROOT, "results", "R1e_fairness.json")

SEED = 20260615
TARGET_FPR = 0.01            # deploy threshold: 1% FPR
CAL_FRAC = 0.30             # fraction of paired humans held out for calibration
N_BOOT = 2000              # bootstrap resamples for per-group FPR CIs

# Fixed word-count bins requested by the task.
BANDS = [
    ("<5", lambda w: w < 5),
    ("5-15", lambda w: 5 <= w <= 15),
    ("16-40", lambda w: 16 <= w <= 40),
    (">40", lambda w: w > 40),
]
BAND_ORDER = ["<5", "5-15", "16-40", ">40"]


def band_of(w: int) -> str:
    for name, fn in BANDS:
        if fn(w):
            return name
    return "<5"  # w==0 falls here


def fpr_of(flagged: np.ndarray) -> float:
    """flagged: bool array over a genuine-human group; FPR = mean(flagged)."""
    return float(np.mean(flagged)) if len(flagged) else float("nan")


def bootstrap_fpr_ci(flagged: np.ndarray, n_boot=N_BOOT, alpha=0.05, rng=None):
    """Percentile bootstrap CI for a group FPR (a proportion). Resamples
    respondents within the group."""
    flagged = np.asarray(flagged, dtype=float)
    n = len(flagged)
    if n == 0:
        return (float("nan"), float("nan"))
    if rng is None:
        rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = flagged[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def calibrate_threshold(cal_scores: np.ndarray, target_fpr=TARGET_FPR) -> float:
    """Choose threshold t s.t. (scores >= t) flags <= target_fpr of the
    calibration humans. We take the (1 - target_fpr) empirical quantile of the
    human score distribution: the smallest t with FPR <= target on calibration.
    Using a strict '>' comparison at deploy time so the threshold itself is the
    cut point."""
    # Threshold = upper (1 - target) quantile of human scores. Anything strictly
    # above this is flagged; by construction ~target_fpr of cal humans exceed it.
    t = float(np.quantile(cal_scores, 1.0 - target_fpr))
    return t


def evaluate_detector(name, det, train_df, cal_df, human_df, rng):
    """Train, calibrate at 1% FPR, then disaggregate FPR on the human corpus."""
    det.fit(train_df["text"].tolist(), train_df["label"].tolist())

    cal_scores = det.predict_proba(cal_df["text"].tolist())
    threshold = calibrate_threshold(cal_scores, TARGET_FPR)
    cal_fpr = float(np.mean(cal_scores > threshold))

    human_scores = det.predict_proba(human_df["text"].tolist())
    flagged = human_scores > threshold  # True = wrongly flagged as machine

    work = human_df.copy()
    work["score"] = human_scores
    work["flagged"] = flagged
    work["band"] = work["n_words"].apply(band_of)

    overall_fpr = fpr_of(flagged)
    overall_ci = bootstrap_fpr_ci(flagged, rng=rng)

    # ---- per language ----
    per_lang = {}
    for lang in ["en", "es", "de"]:
        sub = work[work["language"] == lang]["flagged"].to_numpy()
        per_lang[lang] = {
            "n": int(len(sub)),
            "n_flagged": int(sub.sum()),
            "fpr": fpr_of(sub),
            "ci95": list(bootstrap_fpr_ci(sub, rng=rng)),
        }

    # ---- per length band ----
    per_band = {}
    for b in BAND_ORDER:
        sub = work[work["band"] == b]["flagged"].to_numpy()
        per_band[b] = {
            "n": int(len(sub)),
            "n_flagged": int(sub.sum()),
            "fpr": fpr_of(sub),
            "ci95": list(bootstrap_fpr_ci(sub, rng=rng)),
        }

    # ---- language x length crosstab ----
    crosstab = {}
    for lang in ["en", "es", "de"]:
        crosstab[lang] = {}
        for b in BAND_ORDER:
            sub = work[(work["language"] == lang) & (work["band"] == b)][
                "flagged"
            ].to_numpy()
            crosstab[lang][b] = {
                "n": int(len(sub)),
                "n_flagged": int(sub.sum()),
                "fpr": fpr_of(sub),
                "ci95": list(bootstrap_fpr_ci(sub, rng=rng)) if len(sub) else [float("nan"), float("nan")],
            }

    # ---- disparity ratios (worst / best), ignore empty groups ----
    def disparity(group_dict):
        fprs = {k: v["fpr"] for k, v in group_dict.items() if v["n"] > 0}
        worst_k = max(fprs, key=fprs.get)
        best_k = min(fprs, key=fprs.get)
        worst, best = fprs[worst_k], fprs[best_k]
        ratio = (worst / best) if best > 0 else float("inf")
        return {
            "worst_group": worst_k,
            "worst_fpr": worst,
            "best_group": best_k,
            "best_fpr": best,
            "ratio_worst_over_best": ratio,
        }

    lang_disp = disparity(per_lang)
    band_disp = disparity(per_band)

    # crosstab disparity over all non-empty cells
    cell_fprs = {
        f"{lang}|{b}": crosstab[lang][b]["fpr"]
        for lang in crosstab
        for b in crosstab[lang]
        if crosstab[lang][b]["n"] > 0
    }
    wk = max(cell_fprs, key=cell_fprs.get)
    bk = min(cell_fprs, key=cell_fprs.get)
    cross_disp = {
        "worst_cell": wk,
        "worst_fpr": cell_fprs[wk],
        "best_cell": bk,
        "best_fpr": cell_fprs[bk],
        "ratio_worst_over_best": (cell_fprs[wk] / cell_fprs[bk])
        if cell_fprs[bk] > 0
        else float("inf"),
    }

    # ---- monotonicity of the length->FPR trend (diligent-human penalty) ----
    band_fpr_seq = [per_band[b]["fpr"] for b in BAND_ORDER]
    # Spearman-style monotone increasing check on the 4 ordered bands.
    nondecreasing = all(
        band_fpr_seq[i] <= band_fpr_seq[i + 1] + 1e-12
        for i in range(len(band_fpr_seq) - 1)
    )
    longest_vs_shortest = (
        per_band[">40"]["fpr"] / per_band["<5"]["fpr"]
        if per_band["<5"]["fpr"] > 0
        else float("inf")
    )

    return {
        "detector": name,
        "threshold": threshold,
        "calibration_fpr_on_heldout_humans": cal_fpr,
        "overall_fpr_on_corpus": overall_fpr,
        "overall_fpr_ci95": list(overall_ci),
        "per_language": per_lang,
        "per_length_band": per_band,
        "language_x_length": crosstab,
        "disparity": {
            "by_language": lang_disp,
            "by_length_band": band_disp,
            "by_language_x_length": cross_disp,
        },
        "length_trend": {
            "band_order": BAND_ORDER,
            "band_fprs": band_fpr_seq,
            "monotone_nondecreasing": bool(nondecreasing),
            "ratio_longest_over_shortest": longest_vs_shortest,
        },
    }


def main():
    rng = np.random.default_rng(SEED)

    paired = pd.read_parquet(PAIRED)
    human_corpus = pd.read_parquet(HUMAN)

    # Defensive: text -> str, drop the rare NaN/empty in train only.
    paired["text"] = paired["text"].astype(str)
    human_corpus["text"] = human_corpus["text"].astype(str)

    # ---- split paired humans into a calibration slice held out from training ----
    paired_humans = paired[paired["label"] == "human"].copy()
    paired_llm = paired[paired["label"] == "llm"].copy()

    # Stratify calibration by language so the 1% threshold is not dominated by
    # one language's calibration slice.
    cal_parts, train_human_parts = [], []
    for lang, g in paired_humans.groupby("language"):
        g = g.sample(frac=1.0, random_state=SEED)
        n_cal = int(round(len(g) * CAL_FRAC))
        cal_parts.append(g.iloc[:n_cal])
        train_human_parts.append(g.iloc[n_cal:])
    cal_df = pd.concat(cal_parts).reset_index(drop=True)
    train_human = pd.concat(train_human_parts).reset_index(drop=True)

    # Training set: remaining humans + ALL llm rows.
    train_df = pd.concat([train_human, paired_llm]).reset_index(drop=True)

    meta = {
        "task": "R1e fairness: disaggregated FPR at a 1%-calibrated deploy threshold",
        "seed": SEED,
        "target_fpr": TARGET_FPR,
        "calibration": {
            "source": "held-out human slice of paired_multi.parquet (NOT in training, NOT the eval corpus)",
            "frac_of_paired_humans": CAL_FRAC,
            "stratified_by_language": True,
            "n_calibration_humans": int(len(cal_df)),
            "n_cal_by_language": cal_df["language"].value_counts().to_dict(),
        },
        "training": {
            "n_human": int(len(train_human)),
            "n_llm": int(len(paired_llm)),
            "n_total": int(len(train_df)),
            "llm_sources": paired_llm["source"].value_counts().to_dict(),
        },
        "eval_corpus": {
            "file": "human_corpus_multi.parquet",
            "n_total": int(len(human_corpus)),
            "n_by_language": human_corpus["language"].value_counts().to_dict(),
            "n_words_describe": {
                k: float(v) for k, v in human_corpus["n_words"].describe().to_dict().items()
            },
        },
        "n_bootstrap": N_BOOT,
        "length_bands": BAND_ORDER,
    }

    detectors = {
        "tfidf_word_char": TfidfDefender(),
        "stylometric": StylometricDefender(),  # secondary feature-based variant
    }

    results = {}
    for name, det in detectors.items():
        print(f"[r1e] training + evaluating detector: {name}", file=sys.stderr)
        results[name] = evaluate_detector(
            name, det, train_df, cal_df, human_corpus, rng
        )

    out = {"meta": meta, "detectors": results}

    # ---- verdict, computed from the primary (tfidf) detector ----
    prim = results["tfidf_word_char"]
    lang_disp = prim["disparity"]["by_language"]
    band_disp = prim["disparity"]["by_length_band"]
    trend = prim["length_trend"]
    pl = prim["per_language"]
    pb = prim["per_length_band"]

    out["verdict"] = {
        "primary_detector": "tfidf_word_char",
        "overall_fpr_on_corpus": prim["overall_fpr_on_corpus"],
        "calibration_fpr": prim["calibration_fpr_on_heldout_humans"],
        "diligent_human_penalty": {
            "claim": "Do longer (more effortful) answers get flagged more?",
            "band_fprs": dict(zip(BAND_ORDER, trend["band_fprs"])),
            "monotone_nondecreasing": trend["monotone_nondecreasing"],
            "ratio_longest_over_shortest": trend["ratio_longest_over_shortest"],
            "worst_band": band_disp["worst_group"],
            "best_band": band_disp["best_group"],
            "ratio_worst_over_best": band_disp["ratio_worst_over_best"],
        },
        "language_disparity": {
            "claim": "Are non-English (esp. smaller DE/ES) humans flagged more?",
            "lang_fprs": {lang: pl[lang]["fpr"] for lang in ["en", "es", "de"]},
            "worst_language": lang_disp["worst_group"],
            "best_language": lang_disp["best_group"],
            "ratio_worst_over_best": lang_disp["ratio_worst_over_best"],
            "context_note": (
                "Liang et al. 2023 found GPT-detectors are biased against "
                "non-native-English writing; a higher non-EN FPR here would be "
                "the multilingual analogue."
            ),
        },
        "caveats": [
            "Eval corpus is heavily EN-imbalanced (EN 8543 / ES 1444 / DE 682); "
            "small-group FPRs (esp. DE, and tail length bands) have wide bootstrap CIs.",
            "Detector is deliberately simple (TF-IDF + logistic regression, CPU). "
            "A stronger transformer detector could shift absolute FPRs, but the "
            "fairness QUESTION -- does a fixed 1% threshold distribute errors "
            "unequally across humans -- is detector-agnostic and is what we test.",
            "Threshold calibrated on paired_multi humans, which are a different "
            "(survey-probe) human sample than the full eval corpus; overall corpus "
            "FPR can therefore differ from the nominal 1% (distribution shift), "
            "which is itself informative about deploy-time miscalibration.",
            "Word-count bands use the dataset's own n_words column; 25 zero-word "
            "humans fall in the <5 band.",
        ],
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)

    # ---- console summary ----
    print("\n==== R1e FAIRNESS SUMMARY (primary detector: tfidf_word_char) ====")
    print(f"threshold @1% cal FPR = {prim['threshold']:.4f}  "
          f"(cal FPR={prim['calibration_fpr_on_heldout_humans']:.4f})")
    print(f"overall corpus FPR    = {prim['overall_fpr_on_corpus']:.4f}  "
          f"CI95={[round(x,4) for x in prim['overall_fpr_ci95']]}")
    print("\nPer language FPR:")
    for lang in ["en", "es", "de"]:
        d = pl[lang]
        print(f"  {lang}: FPR={d['fpr']:.4f}  CI95={[round(x,4) for x in d['ci95']]}  "
              f"(n={d['n']}, flagged={d['n_flagged']})")
    print(f"  -> worst/best lang ratio = {lang_disp['ratio_worst_over_best']:.2f}x "
          f"({lang_disp['worst_group']} vs {lang_disp['best_group']})")
    print("\nPer length band FPR:")
    for b in BAND_ORDER:
        d = pb[b]
        print(f"  {b:>6}: FPR={d['fpr']:.4f}  CI95={[round(x,4) for x in d['ci95']]}  "
              f"(n={d['n']}, flagged={d['n_flagged']})")
    print(f"  -> monotone nondecreasing with length: {trend['monotone_nondecreasing']}")
    print(f"  -> longest(>40)/shortest(<5) ratio = {trend['ratio_longest_over_shortest']:.2f}x")
    print(f"  -> worst/best band ratio = {band_disp['ratio_worst_over_best']:.2f}x "
          f"({band_disp['worst_group']} vs {band_disp['best_group']})")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
