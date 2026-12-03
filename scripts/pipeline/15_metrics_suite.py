"""Beyond-AUROC metric suite on the K=20 co-evolution — the metrics a survey
firm actually deploys against.

Part A (from stored history, no compute): per-round short-bucket TPR@1%FPR (pre &
post harden), and DERIVED precision / false-discovery-rate at realistic bot base
rates (AUROC ignores base rate; precision is what "if I flag someone, am I right?"
actually measures).

Part B (re-score, one fixed detector): the REALISTIC deployment scenario — a single
detector trained on human vs today's generators (no future offender text), frozen,
then faced with each round's adaptive offender. Reports a full ROC suite:
TPR@0.1%/1%/5%FPR, EER, partial-AUC(FPR<=10%), and precision@1%FPR at base rates.

Usage: uv run --extra defender scripts/pipeline/15_metrics_suite.py --run artifacts/coevolve_multi_e4b_k20
"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def precision_at_op(tpr, fpr, base_rate):
    """P(bot | flagged) at an operating point, given bot prevalence base_rate."""
    tp = tpr * base_rate
    fp = fpr * (1 - base_rate)
    return tp / (tp + fp) if (tp + fp) > 0 else float("nan")


def roc_suite(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    def tpr_at(f):
        m = fpr <= f
        return float(tpr[m].max()) if m.any() else 0.0
    eer_i = np.argmin(np.abs(fpr - (1 - tpr)))
    eer = float((fpr[eer_i] + (1 - tpr[eer_i])) / 2)
    m = fpr <= 0.10
    _trap = getattr(np, "trapezoid", getattr(np, "trapz", None))
    pauc = float(_trap(tpr[m], fpr[m]) / 0.10) if m.sum() > 1 else float("nan")
    return {"auroc": round(float(roc_auc_score(y, s)), 3),
            "tpr@0.1%fpr": round(tpr_at(0.001), 3),
            "tpr@1%fpr": round(tpr_at(0.01), 3),
            "tpr@5%fpr": round(tpr_at(0.05), 3),
            "eer": round(eer, 3), "pauc@10%fpr": round(pauc, 3),
            "tpr_curve": (fpr, tpr)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="artifacts/coevolve_multi_e4b_k20")
    ap.add_argument("--paired", default="data/paired_multi.parquet")
    ap.add_argument("--backbone", default="FacebookAI/xlm-roberta-base")
    ap.add_argument("--base-rates", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    ap.add_argument("--out", default="results/T10_metric_suite.json")
    args = ap.parse_args()

    out = {"base_rates": args.base_rates}

    # ---- Part A: stored per-round TPR@1%FPR -> precision/FDR at base rates ----
    h = json.loads(Path(f"{args.run}/history.json").read_text())
    rowsA = []
    for r in h:
        if r["round"] < 1 or "pre_harden" not in r:
            continue
        for stage in ("pre_harden", "post_harden"):
            t = r[stage].get("short_tpr_at_1fpr")
            if t is None:
                continue
            prec = {f"prec@{int(b*100)}%base": round(precision_at_op(t, 0.01, b), 3)
                    for b in args.base_rates}
            rowsA.append({"round": r["round"], "stage": stage,
                          "short_tpr@1%fpr": t, "bots_missed": round(1 - t, 3), **prec})
    out["part_A_from_history"] = rowsA
    dfA = pd.DataFrame(rowsA)
    print("=== Part A: operational metrics from stored TPR@1%FPR (short bucket) ===")
    print("Mean over 20 rounds, by stage:")
    print(dfA.groupby("stage").mean(numeric_only=True).round(3).to_string())

    # ---- Part B: fixed deployed detector vs each round's offender ----
    from redteam.defender import TransformerDefender
    df = pd.read_parquet(args.paired)
    df = df[df.label.isin(["human", "llm"])]
    human = df[df.label == "human"]; gen = df[df.label == "llm"]
    h_eval = human.sample(min(250, len(human)), random_state=7)
    base = pd.concat([human.drop(h_eval.index), gen])
    print("\n=== Part B: train ONE fixed deployed detector (human vs today's generators) ===")
    det = TransformerDefender(backbone=args.backbone, epochs=3).fit(base.text, base.label)

    rounds = sorted(int(re.search(r"_r(\d+)_", p).group(1))
                    for p in glob.glob(f"{args.run}/offender_r*_responses.parquet"))
    h_sc = det.predict_proba(h_eval.text)
    rowsB = []
    print("\nFixed deployed detector vs each round's offender:")
    print("rnd | AUROC | TPR@0.1% | TPR@1% | TPR@5% | EER | prec@1%FPR,10%base")
    for r in rounds:
        off = pd.read_parquet(f"{args.run}/offender_r{r}_responses.parquet")
        if "text" not in off.columns or len(off) < 30:
            continue
        o_sc = det.predict_proba(off.text)
        y = np.r_[np.zeros(len(h_eval)), np.ones(len(off))]
        s = np.r_[h_sc, o_sc]
        m = roc_suite(y, s)
        prec10 = precision_at_op(m["tpr@1%fpr"], 0.01, 0.10)
        rowsB.append({"round": r, **{k: v for k, v in m.items() if k != "tpr_curve"},
                      "prec@1%fpr_10%base": round(prec10, 3),
                      "prec@1%fpr_20%base": round(precision_at_op(m["tpr@1%fpr"], 0.01, 0.20), 3)})
        print(f"R{r:<2} | {m['auroc']:.3f} | {m['tpr@0.1%fpr']:.3f} | {m['tpr@1%fpr']:.3f} | "
              f"{m['tpr@5%fpr']:.3f} | {m['eer']:.3f} | {prec10:.3f}")
    out["part_B_fixed_deployed"] = rowsB
    dfB = pd.DataFrame(rowsB)
    print("\nFixed deployed detector — mean / worst over 20 rounds:")
    print(f"  mean   AUROC {dfB['auroc'].mean():.3f} | TPR@1%FPR {dfB['tpr@1%fpr'].mean():.3f} | "
          f"TPR@5%FPR {dfB['tpr@5%fpr'].mean():.3f} | EER {dfB['eer'].mean():.3f} | "
          f"prec@1%FPR@10%base {dfB['prec@1%fpr_10%base'].mean():.3f}")
    print(f"  worst  AUROC {dfB['auroc'].min():.3f} | TPR@1%FPR {dfB['tpr@1%fpr'].min():.3f} | "
          f"TPR@5%FPR {dfB['tpr@5%fpr'].min():.3f} | EER {dfB['eer'].max():.3f}")
    print(f"  rounds where deployed detector is at/below chance (AUROC<=0.5): "
          f"{int((dfB['auroc']<=0.5).sum())}/{len(dfB)}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
