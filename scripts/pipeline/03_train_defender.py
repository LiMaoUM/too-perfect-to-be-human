"""Round-0 defender: train + leave-one-generator-out evaluation, and the
DeBERTa-vs-RoBERTa backbone bake-off (DESIGN_RL.md Open Question #5).

Usage:
    # fast baselines (CPU)
    uv run scripts/pipeline/03_train_defender.py --paired data/paired_corpus.parquet \
        --backends stylometric tfidf
    # transformer bake-off (GPU)
    uv run --extra defender scripts/pipeline/03_train_defender.py \
        --paired data/paired_corpus.parquet --backends transformer \
        --backbones roberta-base microsoft/deberta-v3-base
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from redteam.defender import StylometricDefender, TfidfDefender
from redteam.eval import evaluate_defender_logo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="data/paired_corpus.parquet")
    ap.add_argument("--backends", nargs="+", default=["stylometric", "tfidf"])
    ap.add_argument("--backbones", nargs="+", default=["roberta-base"])
    ap.add_argument("--out", default="artifacts/defender_eval.json")
    args = ap.parse_args()

    df = pd.read_parquet(args.paired)
    df = df[df.label.isin(["human", "llm"])]
    print(f"{len(df)} rows | human {(df.label=='human').sum()} llm {(df.label=='llm').sum()} "
          f"| generators {sorted(df[df.label=='llm'].source.unique())}")

    results = {}
    factories = {"stylometric": lambda: StylometricDefender(),
                 "tfidf": lambda: TfidfDefender()}
    for b in args.backends:
        if b == "transformer":
            from redteam.defender import TransformerDefender
            for bb in args.backbones:
                name = f"transformer:{bb}"
                print(f"\n=== {name} (LOGO) ===")
                results[name] = evaluate_defender_logo(df, lambda bb=bb: TransformerDefender(
                    backbone=bb, epochs=2))
                _report(name, results[name])
        else:
            print(f"\n=== {b} (LOGO) ===")
            results[b] = evaluate_defender_logo(df, factories[b])
            _report(b, results[b])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2, default=str))
    print(f"\nWrote {args.out}")
    # bake-off winner = highest worst-case short AUROC
    best = max(results, key=lambda k: results[k]["worst_case_short_auroc"])
    print(f"Backbone bake-off winner (worst-case short AUROC): {best} "
          f"= {results[best]['worst_case_short_auroc']:.3f}")


def _report(name, r):
    print(f"  worst-case short AUROC = {r['worst_case_short_auroc']:.3f} | "
          f"mean short AUROC = {r['mean_short_auroc']:.3f} | "
          f"worst-case short TPR@1%FPR = {r['worst_case_short_tpr_at_1fpr']:.3f}")
    for g, v in r["per_generator"].items():
        print(f"    held-out {g:32s} short AUROC {v['short_auroc']:.3f}  "
              f"TPR@1% {v['short_tpr1']:.3f}")


if __name__ == "__main__":
    main()
