"""Run the full alternating adversarial loop.

Usage:
    # quick (CPU, plumbing): stylometric defender + paraphrase offender
    uv run scripts/pipeline/05_run_loop.py --paired data/paired_corpus.parquet --mode quick --rounds 2
    # rl (GPU): transformer defender ensemble + GRPO offender
    uv run --extra offender scripts/pipeline/05_run_loop.py \
        --paired data/paired_corpus.parquet --mode rl --rounds 2
"""
import argparse
import json

import pandas as pd

from redteam.loop import run_loop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="data/paired_corpus.parquet")
    ap.add_argument("--mode", choices=["quick", "rl"], default="quick")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--offender-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--defender-backbone", default="roberta-base")
    ap.add_argument("--out", default="artifacts/loop")
    args = ap.parse_args()

    df = pd.read_parquet(args.paired)
    res = run_loop(df, K=args.rounds, mode=args.mode, out_dir=args.out,
                   offender_model=args.offender_model,
                   defender_backbone=args.defender_backbone)
    print("\n=== LOOP SUMMARY ===")
    for h in res["history"]:
        line = (f"Round {h['round']} [{h['phase']}]: worst-case short AUROC "
                f"{h['worst_case_short_auroc']:.3f}, worst-case short TPR@1%FPR "
                f"{h['worst_case_short_tpr_at_1fpr']:.3f}")
        if "null" in h:
            line += f" | central bet supported: {h['null']['central_bet_supported']}"
        print(line)
    print(json.dumps(res["history"][-1], indent=2, default=str)[:500])


if __name__ == "__main__":
    main()
