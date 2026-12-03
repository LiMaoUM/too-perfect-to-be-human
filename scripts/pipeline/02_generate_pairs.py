"""Generate the LLM side of the paired corpus with the local Generators pool.

For each human response we generate a comparable machine response from each
generator, grounded in the same question + the respondent's real demographics,
and length-matched to the human word-count distribution.

Usage (pilot — 2 models, 100 prompts):
    uv run --extra gen scripts/pipeline/02_generate_pairs.py \
        --human data/human_corpus.parquet --out data/paired_corpus.parquet \
        --models Qwen/Qwen2.5-7B-Instruct microsoft/Phi-3.5-mini-instruct \
        --max-prompts 100

Full run: drop --max-prompts and pass the full pool from configs/generators.yaml.
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from redteam.generators import generate_with_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default="data/human_corpus.parquet")
    ap.add_argument("--out", default="data/paired_corpus.parquet")
    ap.add_argument("--models", nargs="*", default=None,
                    help="override model ids; default = pool from --config")
    ap.add_argument("--config", default="configs/generators.yaml")
    ap.add_argument("--max-prompts", type=int, default=None,
                    help="cap human prompts per model (stratified by item) for a pilot")
    ap.add_argument("--per-item-cap", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    human = pd.read_parquet(args.human)
    cfg = yaml.safe_load(open(args.config)) if Path(args.config).exists() else {}
    pool = cfg.get("pool", [])
    models = args.models or [m["id"] for m in pool]
    gen_cfg = cfg.get("generation", {})
    per_model_tokens = {m["id"]: m.get("max_new_tokens") for m in pool}

    prompts = human.copy()
    if args.per_item_cap:
        prompts = (prompts.groupby("item_id", group_keys=False)
                   .head(args.per_item_cap).reset_index(drop=True))
    if args.max_prompts and len(prompts) > args.max_prompts:
        frac = args.max_prompts / len(prompts)
        prompts = (prompts.groupby("item_id", group_keys=False)
                   .sample(frac=frac, random_state=args.seed).reset_index(drop=True))
    print(f"{len(prompts)} prompts x {len(models)} models")

    hwc = human.n_words.tolist()
    all_machine, ok, failed = [], [], []
    for m in models:
        try:
            recs = generate_with_model(
                m, prompts, hwc, seed=args.seed,
                batch_size=gen_cfg.get("batch_size", 16),
                max_new_tokens=per_model_tokens.get(m) or gen_cfg.get("max_new_tokens", 200),
                dtype=gen_cfg.get("dtype", "bfloat16"))
        except Exception as e:  # one bad model must not kill the run
            print(f"!! model {m} FAILED: {type(e).__name__}: {e}")
            failed.append(m)
            continue
        all_machine.extend([r.as_row() for r in recs])
        ok.append(m)
        # checkpoint after each model (heavy step)
        pd.DataFrame(all_machine).to_parquet(args.out.replace(".parquet", "_machine.parquet"))
    print(f"\nGenerators OK: {ok}\nGenerators FAILED: {failed}")

    machine = pd.DataFrame(all_machine)
    paired = pd.concat([human.assign(persona=""), machine], ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    paired.to_parquet(args.out)
    print(f"\nWrote {args.out}: {len(human)} human + {len(machine)} machine")
    if len(machine):
        print("Machine by source:", machine.source.value_counts().to_dict())
        print("Machine word count: median %.0f vs human median %.0f"
              % (machine.n_words.median(), human.n_words.median()))


if __name__ == "__main__":
    main()
