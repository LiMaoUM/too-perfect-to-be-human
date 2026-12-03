"""Train the GRPO Offender for one round against a frozen Defender ensemble.

Usage:
    uv run --extra offender scripts/pipeline/04_train_offender.py \
        --paired data/paired_corpus.parquet --steps 200 \
        --base Qwen/Qwen3-4B-Instruct-2507 --out artifacts/offender_r1
"""
import argparse
from pathlib import Path

import pandas as pd

from redteam.defender import DefenderEnsemble, StylometricDefender, TfidfDefender
from redteam.loop import _sample_prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="data/paired_corpus.parquet")
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", default="artifacts/offender_r1")
    ap.add_argument("--n-prompts", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.1)
    args = ap.parse_args()

    from redteam.offender import GRPOOffender
    from redteam.reward import CompositeReward, E5Embedder

    df = pd.read_parquet(args.paired)
    sub = df[df.label.isin(["human", "llm"])]
    # frozen reward ensemble (held-IN proxies); transfer defenders held out elsewhere
    ens = DefenderEnsemble(
        [StylometricDefender().fit(sub.text, sub.label),
         TfidfDefender().fit(sub.text, sub.label)], weights=[0.5, 0.5])
    reward = CompositeReward(ens, E5Embedder(), alpha=args.alpha, beta=args.beta)

    prompts = _sample_prompts(df[df.label == "human"], n=args.n_prompts, seed=1)
    offender = GRPOOffender(base_model=args.base, output_dir=args.out)
    offender.train(prompts, reward, steps=args.steps)
    print(f"Saved offender adapter to {args.out}")


if __name__ == "__main__":
    main()
