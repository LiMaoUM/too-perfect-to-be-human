"""Defender SCORECARD: the detector's own detection metrics (AUROC + TPR@1%FPR +
TPR@5%FPR), with clean train/test splits, against (a) the static generator pool
and (b) the adaptive offender, before and after one hardening round.

The co-evolution script (10) saved offender outputs + AUROCs but not the defender
models or low-FPR metrics; this reconstructs a proper defender scorecard from the
saved artifacts.

Usage:
  uv run --extra defender scripts/pipeline/12_defender_scorecard.py \
      --paired data/paired_corpus.parquet \
      --offenders artifacts/coevolve_qwen4b/offender_r2_responses.parquet:Qwen3-4B \
                  artifacts/coevolve_qwen8b/offender_r2_responses.parquet:Qwen3-8B
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from redteam.metrics import evaluate as bucket_eval


def scorecard(detector, human_df, machine_df, edges=(10, 20)):
    ev = pd.concat([human_df.assign(label="human"), machine_df.assign(label="llm")]).copy()
    ev["is_ai"] = (ev.label != "human").astype(int)
    ev["score"] = detector.predict_proba(ev.text)
    ev["n_words"] = ev.text.astype(str).str.split().str.len()
    a, b = edges
    ev["length_bucket"] = pd.cut(ev.n_words, [0, a, b, np.inf],
                                 labels=["short", "medium", "long"], include_lowest=True)
    t = bucket_eval(ev, "score")
    r = t[t.bucket == "overall"].iloc[0]
    s = t[t.bucket == "short"]
    return {"auroc": round(float(r.auroc), 3),
            "tpr@1%fpr": round(float(r.tpr_at_1fpr), 3),
            "tpr@5%fpr": round(float(r.tpr_at_5fpr), 3),
            "short_auroc": round(float(s.auroc.iloc[0]), 3) if len(s) else None,
            "short_tpr@1%fpr": round(float(s.tpr_at_1fpr.iloc[0]), 3) if len(s) else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="data/paired_corpus.parquet")
    ap.add_argument("--offenders", nargs="+",
                    default=["artifacts/coevolve_qwen4b/offender_r2_responses.parquet:Qwen3-4B",
                             "artifacts/coevolve_qwen8b/offender_r2_responses.parquet:Qwen3-8B"])
    ap.add_argument("--backbone", default="roberta-base")
    ap.add_argument("--out", default="results/T8_defender_scorecard.json")
    args = ap.parse_args()

    from redteam.defender import TransformerDefender

    df = pd.read_parquet(args.paired)
    df = df[df.label.isin(["human", "llm"])]
    human = df[df.label == "human"]; gen = df[df.label == "llm"]
    h_tr = human.sample(frac=0.6, random_state=0); h_te = human.drop(h_tr.index)
    g_tr = gen.sample(frac=0.6, random_state=0); g_te = gen.drop(g_tr.index)
    base_train = pd.concat([h_tr, g_tr])

    print("Training Defender_0 (RoBERTa) on human + generators ...", flush=True)
    d0 = TransformerDefender(backbone=args.backbone, epochs=3).fit(base_train.text, base_train.label)

    out = {"defender_0_vs_generators": scorecard(d0, h_te, g_te)}
    print("Defender_0 vs generator pool:", out["defender_0_vs_generators"], flush=True)

    for spec in args.offenders:
        path, label = spec.rsplit(":", 1)
        if not Path(path).exists():
            print(f"skip {label}: {path} missing"); continue
        off = pd.read_parquet(path)
        off_tr = off.sample(frac=0.5, random_state=1); off_te = off.drop(off_tr.index)
        # (a) frozen Defender_0 on the adaptive offender (before it ever sees it)
        pre = scorecard(d0, h_te, off_te)
        # (b) hardened defender: retrain on base + half the offender text, test on the other half
        dh = TransformerDefender(backbone=args.backbone, epochs=3).fit(
            pd.concat([base_train, off_tr.assign(label="llm")]).text,
            pd.concat([base_train, off_tr.assign(label="llm")]).label)
        post = scorecard(dh, h_te, off_te)
        out[label] = {"pre_harden": pre, "post_harden": post}
        print(f"\n{label} offender:")
        print(f"  Defender_0 (pre-harden):  {pre}")
        print(f"  Defender hardened:        {post}", flush=True)
        del dh
        import gc, torch; gc.collect(); torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
