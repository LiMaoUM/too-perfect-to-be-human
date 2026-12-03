"""R2: multi-trajectory frontier — does the evasion<->informativeness tradeoff
replicate across INDEPENDENT co-evolution trajectories and across model FAMILIES?

This fixes the R1c caveat (frontier corr came from one trajectory, n_independent~1)
by estimating the correlation separately per trajectory and pooling across them for a
proper between-trajectory CI. Each trajectory contributes:
  - evasion[r]        = 1 - pre_harden AUROC  (in-loop ensemble detector; from history.json)
  - informativeness[r]= held-out judge mean over offender_r{r}_responses.parquet (this script)

Usage:
  CUDA_VISIBLE_DEVICES=2 uv run --extra offender scripts/analysis/r2_frontier.py \
      --judge-model google/gemma-4-E4B-it \
      --traj gemma_k20=artifacts/coevolve_multi_e4b_k20 \
      --traj gemma_s1=artifacts/coevolve_multi_e4b_s1k12 \
      --traj llama_3b=artifacts/coevolve_multi_llama3b_k12 \
      --out results/R2_frontier.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def boot_ci(vals, n=5000, seed=0):
    """Bootstrap CI over a set of per-trajectory correlations (between-traj variance)."""
    vals = np.asarray([v for v in vals if np.isfinite(v)], float)
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [rng.choice(vals, len(vals), replace=True).mean() for _ in range(n)]
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-model", default="google/gemma-4-E4B-it",
                    help="held-out informativeness judge (local). Use a cross-family "
                         "model (e.g. Qwen/Qwen3-8B) for the family-generality check.")
    ap.add_argument("--traj", action="append", default=[],
                    help="name=dir trajectory specs; repeatable")
    ap.add_argument("--out", default="results/R2_frontier.json")
    args = ap.parse_args()

    from redteam.judge import InProcessJudge
    judge = InProcessJudge(model_id=args.judge_model)

    out = {"judge_model": args.judge_model, "trajectories": {}}
    per_traj_corr = []
    for spec in args.traj:
        name, d = spec.split("=", 1)
        d = Path(d)
        hist = json.loads((d / "history.json").read_text())
        ev_by_round = {h["round"]: h for h in hist if h.get("round", 0) >= 1
                       and "pre_harden" in h}
        rows = []
        for r, h in sorted(ev_by_round.items()):
            pq = d / f"offender_r{r}_responses.parquet"
            if not pq.exists():
                continue
            df = pd.read_parquet(pq)
            if "text" not in df or "question" not in df or len(df) < 10:
                continue
            sc = judge.informativeness(df.question.tolist(), df.text.tolist())
            sc = [s for s in sc if s is not None]
            if not sc:
                continue
            inf = float(np.mean(sc))
            evasion = 1.0 - float(h["pre_harden"]["auroc"])
            rows.append({"round": r, "evasion": evasion, "informativeness": inf,
                         "median_words": float(df.text.str.split().str.len().median())})
        corr = pearson([x["evasion"] for x in rows], [x["informativeness"] for x in rows])
        per_traj_corr.append(corr)
        out["trajectories"][name] = {"dir": str(d), "n_rounds": len(rows),
                                     "frontier_corr": corr, "points": rows}
        print(f"{name}: n={len(rows)} frontier_corr={corr:.3f}", flush=True)

    out["pooled"] = {
        "n_trajectories": len([c for c in per_traj_corr if np.isfinite(c)]),
        "mean_frontier_corr": float(np.nanmean(per_traj_corr)),
        "between_traj_ci95": boot_ci(per_traj_corr),
        "per_trajectory_corr": per_traj_corr,
    }
    # also a single pooled correlation over ALL points (within+between), for reference
    allx = [p["evasion"] for t in out["trajectories"].values() for p in t["points"]]
    ally = [p["informativeness"] for t in out["trajectories"].values() for p in t["points"]]
    out["pooled"]["all_points_corr"] = pearson(allx, ally)
    out["pooled"]["all_points_n"] = len(allx)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=str))
    p = out["pooled"]
    print(f"\nPOOLED: {p['n_trajectories']} trajectories, mean frontier corr "
          f"{p['mean_frontier_corr']:.3f}, between-traj 95% CI "
          f"[{p['between_traj_ci95'][0]:.3f},{p['between_traj_ci95'][1]:.3f}]; "
          f"all-points r={p['all_points_corr']:.3f} (n={p['all_points_n']})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
