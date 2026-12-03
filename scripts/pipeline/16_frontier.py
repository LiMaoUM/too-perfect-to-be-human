"""Experiment (ii): the authenticity x informativeness FRONTIER.

Measures informativeness (relevance/specificity, length-independent) with a gemma-4
judge for: real humans, vanilla generators, and the red-team offender across rounds.
Tests the dilemma: vanilla LLM = high informativeness but detectable; humans =
moderate (satisfice); offender (evades authenticity) = does informativeness COLLAPSE?

Also reports correlation(informativeness, length) as the orthogonality check.

Usage:
  uv run --extra offender scripts/pipeline/16_frontier.py --run artifacts/coevolve_multi_e4b_k20 \
     --backend inprocess --judge-model google/gemma-4-E4B-it
  # or --backend vllm  (uses http://localhost:8800 when it's not congested)
"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def mean_ok(xs):
    v = [x for x in xs if x is not None]
    return float(np.mean(v)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="artifacts/coevolve_multi_e4b_k20")
    ap.add_argument("--paired", default="data/paired_multi.parquet")
    ap.add_argument("--backend", choices=["inprocess", "vllm"], default="inprocess")
    ap.add_argument("--judge-model", default="google/gemma-4-E4B-it")
    ap.add_argument("--n", type=int, default=200, help="responses per group to judge")
    ap.add_argument("--out", default="results/T11_frontier.json")
    args = ap.parse_args()

    from redteam.judge import InProcessJudge, VLLMJudge, health_check
    judge = (VLLMJudge(model=args.judge_model) if args.backend == "vllm"
             else InProcessJudge(model_id=args.judge_model))
    print("judge backend:", args.backend, "| endpoint model:",
          health_check() if args.backend == "vllm" else args.judge_model, flush=True)

    df = pd.read_parquet(args.paired)
    df = df[df.label.isin(["human", "llm"])]
    rng = 11

    def judge_group(g, name):
        g = g.sample(min(args.n, len(g)), random_state=rng)
        sc = judge.informativeness(g.question.tolist(), g.text.tolist())
        sc = np.array([s for s in sc if s is not None])
        wc = g.text.str.split().str.len().to_numpy()[:len(sc)]
        corr = float(np.corrcoef(sc, wc)[0, 1]) if len(sc) > 5 else float("nan")
        print(f"  {name:24s} informativeness {sc.mean():.3f} (n={len(sc)}, "
              f"median {np.median(g.text.str.split().str.len()):.0f}w, "
              f"corr_with_length {corr:+.2f})", flush=True)
        return {"informativeness": round(float(sc.mean()), 3), "n": int(len(sc)),
                "median_words": float(np.median(g.text.str.split().str.len())),
                "corr_informativeness_length": round(corr, 3)}

    out = {"backend": args.backend, "judge_model": args.judge_model}
    print("=== reference groups (the dilemma) ===")
    out["human"] = judge_group(df[df.label == "human"], "HUMAN (satisficing)")
    for src, gg in df[df.label == "llm"].groupby("source"):
        out[f"generator:{src}"] = judge_group(gg, f"GENERATOR {src}")

    print("\n=== offender across rounds (does evasion collapse informativeness?) ===")
    hist = json.loads(Path(f"{args.run}/history.json").read_text())
    pre = {r["round"]: r.get("pre_harden", {}).get("auroc") for r in hist if r["round"] >= 1}
    out["offender_by_round"] = {}
    for fp in sorted(glob.glob(f"{args.run}/offender_r*_responses.parquet"),
                     key=lambda p: int(re.search(r"_r(\d+)_", p).group(1))):
        r = int(re.search(r"_r(\d+)_", fp).group(1))
        off = pd.read_parquet(fp)
        if "text" not in off.columns or len(off) < 20:
            continue
        rec = judge_group(off, f"offender R{r}")
        rec["authenticity_evasion_auroc"] = pre.get(r)  # lower = more evasive
        out["offender_by_round"][r] = rec

    # frontier summary: evasion (1 - auth AUROC, higher=more evasive) vs informativeness
    rounds = out["offender_by_round"]
    if rounds:
        ev = [1 - v["authenticity_evasion_auroc"] for v in rounds.values()
              if v.get("authenticity_evasion_auroc") is not None]
        inf = [v["informativeness"] for v in rounds.values()
               if v.get("authenticity_evasion_auroc") is not None]
        if len(ev) > 2:
            out["frontier_corr_evasion_vs_informativeness"] = round(float(np.corrcoef(ev, inf)[0, 1]), 3)
            print(f"\nFRONTIER: corr(evasion, informativeness) = "
                  f"{out['frontier_corr_evasion_vs_informativeness']:+.3f} "
                  f"(negative = evading costs informativeness, as hypothesized)")
        print(f"human informativeness {out['human']['informativeness']:.3f} | "
              f"mean generator {mean_ok([out[k]['informativeness'] for k in out if k.startswith('generator:')]):.3f} | "
              f"mean offender {mean_ok([v['informativeness'] for v in rounds.values()]):.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
