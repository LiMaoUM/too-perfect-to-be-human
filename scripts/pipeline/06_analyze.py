"""Produce the paper's core result tables from the paired corpus.

Outputs (results/):
  T1_corpus.csv         paired corpus description (counts, length by source/item)
  T2_indomain.csv       in-domain separability by length (OOF cross-validated)
  T3_logo.json          leave-one-generator-out transfer (worst-case headline)
  T4_features.csv       human-vs-LLM feature divergence (Cohen's d) — releasable
  RESULTS.md            human-readable synthesis + verdict
  scores_indomain.csv   per-response OOF scores (for downstream plots)

Everything here is computable from the paired corpus on CPU in ~1 min.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from redteam.defender import StylometricDefender, TfidfDefender
from redteam.eval import evaluate_defender_logo, score_table
from redteam.features import feature_frame


def oof_scores(texts, y, kind, seed=42):
    """Out-of-fold P(machine) — no row scored by a model that trained on it."""
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    if kind == "stylometric":
        X = feature_frame(pd.Series(list(texts))).to_numpy()
        pipe = Pipeline([("s", StandardScaler()),
                         ("lr", LogisticRegression(max_iter=5000, class_weight="balanced"))])
        return cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    pipe = Pipeline([
        ("tfidf", FeatureUnion([
            ("w", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                  sublinear_tf=True, max_features=50000))])),
        ("lr", LogisticRegression(max_iter=5000, class_weight="balanced"))])
    return cross_val_predict(pipe, list(map(str, texts)), y, cv=cv, method="predict_proba")[:, 1]


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 1e-9 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="data/paired_corpus.parquet")
    ap.add_argument("--out", default="results")
    ap.add_argument("--edges", default="20,40", help="short<=a, medium a+1..b, long>b")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    edges = tuple(int(x) for x in args.edges.split(","))

    df = pd.read_parquet(args.paired)
    df = df[df.label.isin(["human", "llm"])].copy()
    df["is_ai"] = (df.label != "human").astype(int)
    gens = sorted(df[df.label == "llm"].source.unique())

    # ---- T1: corpus description ----
    t1 = (df.assign(grp=df.label.where(df.label == "human", df.source))
          .groupby("grp").agg(n=("text", "size"),
                              median_words=("n_words", "median"),
                              mean_words=("n_words", "mean")).round(2))
    t1.to_csv(out / "T1_corpus.csv")

    # ---- T2: in-domain separability by length (OOF CV) ----
    y = df.is_ai.to_numpy()
    rows = []
    for kind in ("stylometric", "tfidf"):
        df[f"score_{kind}"] = oof_scores(df.text, y, kind)
        tbl = score_table(df, f"score_{kind}", edges)
        tbl.insert(0, "detector", kind)
        rows.append(tbl)
    t2 = pd.concat(rows, ignore_index=True)
    t2.to_csv(out / "T2_indomain.csv", index=False)
    df[["uid", "source", "label", "n_words", "score_stylometric", "score_tfidf"]].to_csv(
        out / "scores_indomain.csv", index=False)

    # ---- T3: leave-one-generator-out transfer ----
    t3 = {"stylometric": evaluate_defender_logo(df, lambda: StylometricDefender(), edges),
          "tfidf": evaluate_defender_logo(df, lambda: TfidfDefender(), edges)}
    (out / "T3_logo.json").write_text(json.dumps(t3, indent=2, default=str))

    # ---- T4: human-vs-LLM feature divergence (releasable; aggregate only) ----
    feats = feature_frame(df.text)
    h_mask = (df.label == "human").to_numpy()
    t4 = pd.DataFrame({
        "feature": feats.columns,
        "human_mean": feats[h_mask].mean().values,
        "llm_mean": feats[~h_mask].mean().values,
        "cohens_d_llm_minus_human": [cohens_d(feats[~h_mask][c], feats[h_mask][c])
                                     for c in feats.columns],
    }).sort_values("cohens_d_llm_minus_human", key=abs, ascending=False).round(4)
    t4.to_csv(out / "T4_features.csv", index=False)

    _write_md(out, df, gens, t1, t2, t3, t4, edges)
    print("wrote", out / "RESULTS.md")


def _short(tbl, det):
    r = tbl[(tbl.detector == det) & (tbl.bucket == "short")]
    return r.iloc[0] if len(r) else None


def _write_md(out, df, gens, t1, t2, t3, t4, edges):
    nH = int((df.label == "human").sum()); nL = int((df.label == "llm").sum())
    lines = [f"# Experiment results\n",
             f"Paired corpus: **{nH} human** vs **{nL} LLM** responses from "
             f"{len(gens)} generators ({', '.join(gens)}).",
             f"Length buckets (words): short<={edges[0]}, medium {edges[0]+1}-{edges[1]}, "
             f"long>{edges[1]}. Generation length-matched to the human distribution.\n",
             "## T1 — corpus\n```", t1.to_string(), "```\n",
             "## T2 — in-domain separability by length (out-of-fold CV)\n```",
             t2.to_string(index=False, float_format=lambda x: f"{x:.3f}"), "```\n",
             "## T3 — leave-one-generator-out transfer (worst-case = headline)\n"]
    for det, r in t3.items():
        lines.append(f"- **{det}**: worst-case short AUROC {r['worst_case_short_auroc']:.3f}, "
                     f"mean {r['mean_short_auroc']:.3f}, worst-case short TPR@1%FPR "
                     f"{r['worst_case_short_tpr_at_1fpr']:.3f}")
    lines.append("\n## T4 — top human-vs-LLM feature gaps (Cohen's d, releasable aggregate)\n```")
    lines.append(t4.head(12).to_string(index=False))
    lines.append("```")
    (out / "RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
