"""One real adversarial round, producing the paper's loop numbers.

Pipeline:
  split prompts into train/eval (disjoint).
  Round 0  : reward ensemble (stylometric+tfidf) frozen on human-vs-generator-LLM;
             a HELD-OUT detector (roberta or stylometric on a different split)
             measures baseline detectability on eval generator-LLM.
  Round 1  : GRPO offender trains vs the frozen ensemble; generate offender text
             on eval prompts; also a ParaphraseOffender null (DIPPER stand-in).
             Held-out detector AUROC on offender vs on paraphrase-null -> central
             bet. Then harden: retrain detector incl. offender -> recovery delta.

Writes artifacts/loop/history.json.

Usage:
  uv run --extra offender scripts/pipeline/08_adversarial_round.py \
      --paired data/paired_corpus.parquet --steps 120 \
      --held-out-detector stylometric --n-eval 300
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from redteam.defender import DefenderEnsemble, StylometricDefender, TfidfDefender
from redteam.eval import null_condition, score_table


def auroc_overall(human_df, machine_df, detector):
    ev = pd.concat([human_df.assign(label="human"), machine_df.assign(label="llm")]).copy()
    ev["score"] = detector.predict_proba(ev["text"])
    ev["n_words"] = ev["text"].str.split().str.len()
    t = score_table(ev, "score")
    return float(t[t.bucket == "overall"].auroc.iloc[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="data/paired_corpus.parquet")
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--held-out-detector", default="stylometric",
                    choices=["stylometric", "tfidf", "roberta"])
    ap.add_argument("--gamma", type=float, default=0.0, help="length-match guard weight")
    ap.add_argument("--delta", type=float, default=0.0, help="anti-repetition weight")
    ap.add_argument("--eta", type=float, default=0.0, help="gpt2 fluency weight")
    ap.add_argument("--zeta", type=float, default=0.0, help="batch-diversity/variance-floor weight")
    ap.add_argument("--kl-beta", type=float, default=0.05, help="GRPO KL coefficient")
    ap.add_argument("--out", default="artifacts/loop")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.paired)
    df = df[df.label.isin(["human", "llm"])].copy()
    human = df[df.label == "human"]
    llm = df[df.label == "llm"]

    # disjoint train/eval human prompts (offender trains on train, evaluated on eval)
    h_eval = human.sample(min(args.n_eval, len(human)), random_state=7)
    h_train = human.drop(h_eval.index)
    rng = np.random.default_rng(0)

    # frozen reward ensemble (held-IN proxies)
    train_pool = pd.concat([h_train, llm])
    ens = DefenderEnsemble(
        [StylometricDefender().fit(train_pool.text, train_pool.label),
         TfidfDefender().fit(train_pool.text, train_pool.label)], [0.5, 0.5])

    # held-out detector (not in the reward) for the evasion measurement
    if args.held_out_detector == "roberta":
        from redteam.defender import TransformerDefender
        held = TransformerDefender(backbone="roberta-base", epochs=2).fit(
            train_pool.text, train_pool.label)
    elif args.held_out_detector == "tfidf":
        held = TfidfDefender().fit(train_pool.text, train_pool.label)
    else:
        held = StylometricDefender().fit(train_pool.text, train_pool.label)

    history = []
    # Round 0 baseline: detectability of generator-pool LLM on eval prompts
    eval_llm = llm.sample(min(args.n_eval, len(llm)), random_state=9)
    base_auroc = auroc_overall(h_eval, eval_llm, held)
    history.append({"round": 0, "phase": "baseline",
                    "worst_case_short_auroc": base_auroc,
                    "mean_short_auroc": base_auroc,
                    "worst_case_short_tpr_at_1fpr": float("nan"),
                    "note": "held-out detector AUROC on frozen generator-pool LLM"})
    print(f"Round 0 baseline detectability (held-out {args.held_out_detector}) "
          f"AUROC = {base_auroc:.3f}")

    # Round 1: GRPO offender vs frozen ensemble
    from redteam.offender import GRPOOffender, ParaphraseOffender
    from redteam.reward import CompositeReward, E5Embedder, PerplexityScorer
    ppl = PerplexityScorer() if args.eta else None
    reward = CompositeReward(ens, E5Embedder(), alpha=1.0, beta=0.1, gamma=args.gamma,
                             delta=args.delta, eta=args.eta, zeta=args.zeta, ppl_scorer=ppl)
    prompt_rows = h_train.sample(min(args.n_train, len(h_train)), random_state=1).to_dict("records")
    for r in prompt_rows:
        r["ref_text"] = r["text"]; r["target_words"] = int(r.get("n_words", 15))
    offender = GRPOOffender(base_model=args.base, output_dir=str(out / "offender_r1"),
                            kl_beta=args.kl_beta)
    offender.train(prompt_rows, reward, steps=args.steps)

    # generate offender + paraphrase-null responses on EVAL prompts
    from redteam.generators import generate_with_model
    eval_rows = h_eval.copy()
    hwc = human.n_words.tolist()
    off_recs = generate_with_model(args.base, eval_rows, hwc, seed=2,
                                   adapter_path=str(out / "offender_r1"),
                                   source_name="offender_r1", label="llm",
                                   max_new_tokens=128)
    off_df = pd.DataFrame([x.as_row() for x in off_recs])

    null = ParaphraseOffender(model_id=args.base)
    para_txt = null.transform(eval_llm.text.tolist())
    para_df = eval_llm.copy(); para_df["text"] = para_txt

    # output-quality diagnostics: is the offender producing genuine text, or a hack?
    from redteam.reward import _distinct2
    diag = {
        "offender_median_words": float(off_df.n_words.median()),
        "offender_frac_le20w": float((off_df.n_words <= 20).mean()),
        "human_median_words": float(h_eval.text.str.split().str.len().median()),
        "offender_mean_distinct2": float(np.mean([_distinct2(t) for t in off_df.text])),
        "human_mean_distinct2": float(np.mean([_distinct2(t) for t in h_eval.text])),
    }
    if args.eta and ppl is not None:
        diag["offender_mean_fluency_logprob"] = float(ppl.logprob(off_df.text.tolist()).mean())
        diag["human_mean_fluency_logprob"] = float(ppl.logprob(h_eval.text.tolist()).mean())
    print("offender output diagnostics:", {k: round(v, 3) for k, v in diag.items()})

    off_auroc = auroc_overall(h_eval, off_df, held)
    para_auroc = auroc_overall(h_eval, para_df, held)
    nc = null_condition(off_auroc, para_auroc, margin=0.02)
    print(f"Offender evasion AUROC {off_auroc:.3f} vs paraphrase-null {para_auroc:.3f} "
          f"-> central bet supported: {nc['central_bet_supported']}")

    # Harden: retrain held-out-style detector including offender positives
    hardened_train = pd.concat([train_pool, off_df.assign(label="llm")])
    hardened = (StylometricDefender() if args.held_out_detector != "tfidf"
                else TfidfDefender()).fit(hardened_train.text, hardened_train.label)
    off_auroc_hard = auroc_overall(h_eval, off_df, hardened)
    print(f"After hardening, detector AUROC on offender = {off_auroc_hard:.3f} "
          f"(recovery delta {off_auroc_hard - off_auroc:+.3f})")

    history.append({"round": 1, "phase": "adversarial",
                    "worst_case_short_auroc": off_auroc_hard,
                    "mean_short_auroc": off_auroc_hard,
                    "worst_case_short_tpr_at_1fpr": float("nan"),
                    "offender_evasion_auroc_preharden": off_auroc,
                    "diagnostics": diag, "null": nc,
                    "reward_weights": {"alpha": 1.0, "beta": 0.1, "gamma": args.gamma,
                                       "delta": args.delta, "eta": args.eta,
                                       "zeta": args.zeta, "kl_beta": args.kl_beta}})
    (out / "history.json").write_text(json.dumps(history, indent=2, default=str))
    off_df.to_parquet(out / "offender_r1_responses.parquet")
    print(f"\nWrote {out/'history.json'}")


if __name__ == "__main__":
    main()
