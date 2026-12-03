"""TRUE K-round adversarial CO-EVOLUTION: an LLM defender and an RL offender that
both adapt, alternately, each round (the RADAR/OUTFOX recipe).

Asymmetric by design (and on purpose):
  * Defender = ENCODER LLM classifier (RoBERTa/DeBERTa), trained SUPERVISED — it
    has ground-truth labels, so SFT dominates RL. Retrained from scratch each
    round on {human} + {generator-pool LLM} + {all offender text so far}.
  * Offender = decoder LLM (Qwen3-4B / gemma-4-31B) + LoRA, trained with GRPO
    against the FROZEN defender from the previous round. Strong KL (the lever
    that turns reward-hacking into genuine humanization, per our ladder).

Each round we measure, on held-out eval prompts:
  - in-reward defender AUROC on the offender's text BEFORE retraining (evasion)
  - the SAME defender AUROC AFTER retraining on offender text (hardening recovery)
  - a HELD-OUT detector (different family) AUROC (cross-detector transfer)
  - offender output quality (length, distinct-bigram, gpt2 fluency vs human)
  - null vs a non-RL paraphrase baseline

Phases are run sequentially with explicit GPU cleanup so a 4B (or 31B) offender,
an encoder defender, and the small reward models coexist within one H100.

Usage (heavy, 4B):
  uv run --extra offender scripts/pipeline/10_coevolve.py --paired data/paired_corpus.parquet \
      --rounds 2 --steps 500 --batch-prompts 4 --kl-beta 0.3 \
      --offender Qwen/Qwen3-4B-Instruct-2507 --defender-backbone roberta-base \
      --out artifacts/coevolve_qwen4b
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd


def auroc(human_df, machine_df, detector):
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.zeros(len(human_df)), np.ones(len(machine_df))]
    s = np.r_[detector.predict_proba(human_df.text), detector.predict_proba(machine_df.text)]
    return float(roc_auc_score(y, s))


def full_metrics(human_df, machine_df, detector, edges=(10, 20)):
    """AUROC + TPR@1%FPR overall and short-bucket — the operational scorecard."""
    from redteam.metrics import evaluate as bucket_eval
    ev = pd.concat([human_df.assign(label="human"), machine_df.assign(label="llm")]).copy()
    ev["is_ai"] = (ev.label != "human").astype(int)
    ev["score"] = detector.predict_proba(ev.text)
    ev["n_words"] = ev.text.astype(str).str.split().str.len()
    a, b = edges
    ev["length_bucket"] = pd.cut(ev.n_words, [0, a, b, np.inf],
                                 labels=["short", "medium", "long"], include_lowest=True)
    t = bucket_eval(ev, "score")
    o = t[t.bucket == "overall"].iloc[0]
    s = t[t.bucket == "short"]
    return {"auroc": round(float(o.auroc), 4),
            "tpr_at_1fpr": round(float(o.tpr_at_1fpr), 4),
            "short_auroc": round(float(s.auroc.iloc[0]), 4) if len(s) else None,
            "short_tpr_at_1fpr": round(float(s.tpr_at_1fpr.iloc[0]), 4) if len(s) else None}


def free():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="data/paired_corpus.parquet")
    ap.add_argument("--offender", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--defender-backbone", default="roberta-base")
    ap.add_argument("--held-out-detector", default="stylometric")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-prompts", type=int, default=4)
    ap.add_argument("--kl-beta", type=float, default=0.3)
    ap.add_argument("--gamma", type=float, default=0.0)   # length guard (the paper's value is withheld)
    ap.add_argument("--beta", type=float, default=0.1,    # E5 semantic; 0 = skip E5 (saves VRAM)
                    help="semantic-reward weight; 0 disables the E5 embedder")
    ap.add_argument("--delta", type=float, default=0.0,
                    help="anti-repetition weight (distinct-bigram; language-agnostic; "
                         "kills 'no no no' and repeated-token hacks)")
    ap.add_argument("--zeta", type=float, default=0.0,
                    help="batch-diversity / variance-floor weight (kills identical-string "
                         "mode-collapse across the group; needs --beta>0 for embeddings)")
    ap.add_argument("--iota", type=float, default=0.0,
                    help="informativeness reward weight (gemma-4 judge) — the JOINT defense: "
                         "offender must be human-like AND relevant. 0 = authenticity-only.")
    ap.add_argument("--judge-model", default="google/gemma-4-E4B-it",
                    help="in-process gemma-4 informativeness judge for --iota>0")
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--defender-epochs", type=int, default=3)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--ensemble", action="store_true",
                    help="in-reward defender = ENSEMBLE [XLM-R + stylometric + tfidf] "
                         "(stylometric catches casing/punct/length hacks XLM-R misses)")
    ap.add_argument("--retrain-retries", type=int, default=2,
                    help="retry XLM-R retraining if it fails to detect generators (instability guard)")
    ap.add_argument("--max-offender-rounds", type=int, default=4,
                    help="cap accumulated offender text to the most recent N rounds (stability)")
    ap.add_argument("--seed", type=int, default=0, help="offsets sampling RNG for multi-seed runs")
    ap.add_argument("--out", default="artifacts/coevolve")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    from redteam.defender import StylometricDefender, TfidfDefender, TransformerDefender
    from redteam.reward import _distinct2

    df = pd.read_parquet(args.paired)
    df = df[df.label.isin(["human", "llm"])].copy()
    human = df[df.label == "human"]; llm = df[df.label == "llm"]
    h_eval = human.sample(min(args.n_eval, len(human)), random_state=7+args.seed)
    h_train = human.drop(h_eval.index)
    eval_llm = llm.sample(min(args.n_eval, len(llm)), random_state=9)

    from redteam.defender import DefenderEnsemble

    def balance(d, seed=0, cap=2000):
        """Class-balanced training set (equal human/machine), machine capped — the
        accumulating, imbalanced, hack-contaminated data was destabilizing XLM-R."""
        h = d[d.label == "human"]; m = d[d.label != "human"]
        if len(m) > cap:
            m = m.sample(cap, random_state=seed)
        n = min(len(h), len(m))
        return pd.concat([h.sample(n, random_state=seed) if len(h) > n else h,
                          m.sample(n, random_state=seed) if len(m) > n else m]
                         ).reset_index(drop=True)

    def build_defender(train_df):
        """Deployed + in-reward defender. With --ensemble: [XLM-R, stylometric, tfidf]
        so casing/punct/length hacks (which XLM-R alone misses) are penalized. XLM-R
        is retrained ROBUSTLY: if it fails to detect the static generators it is
        retrained (the R5 instability guard)."""
        tr = balance(train_df)
        best, best_auc = None, -1.0
        for attempt in range(args.retrain_retries + 1):
            xlmr = TransformerDefender(backbone=args.defender_backbone,
                                       epochs=args.defender_epochs + attempt).fit(tr.text, tr.label)
            a = auroc(h_eval, eval_llm, xlmr)
            if a > best_auc:
                best, best_auc = xlmr, a
            if a >= 0.92:
                break
            print(f"  [robust] XLM-R attempt {attempt}: gen-AUROC {a:.3f} < 0.92 — retrying", flush=True)
            del xlmr; free()
        if not args.ensemble:
            return best
        stylo = StylometricDefender().fit(tr.text, tr.label)
        tfidf = TfidfDefender().fit(tr.text, tr.label)
        return DefenderEnsemble([best, stylo, tfidf], weights=[0.5, 0.25, 0.25])

    def make_heldout():
        return {"stylometric": StylometricDefender, "tfidf": TfidfDefender}[
            args.held_out_detector]()

    # informativeness judge (the second defense axis) — loaded once, reused each round
    judge = None
    if args.iota > 0:
        from redteam.judge import InProcessJudge
        print(f"== loading informativeness judge {args.judge_model} (JOINT defense) ==", flush=True)
        judge = InProcessJudge(model_id=args.judge_model)

    history = []
    accumulated_offender = []          # offender text from all rounds (for defender SFT)
    pool = pd.concat([h_train, llm])   # base training pool (human + generators)

    # ---- Round 0: train Defender_0 (encoder LLM / ensemble) on human vs generators ----
    print("== Round 0: train defender (%s) ==" % ("ensemble" if args.ensemble else "XLM-R"),
          flush=True)
    defender = build_defender(pool)
    base_auroc = auroc(h_eval, eval_llm, defender)
    held = make_heldout().fit(pool.text, pool.label)
    history.append({"round": 0, "defender_auroc_on_generators": base_auroc,
                    "heldout_auroc_on_generators": auroc(h_eval, eval_llm, held)})
    print(f"Round 0: encoder defender AUROC on generator pool = {base_auroc:.3f}", flush=True)

    for r in range(1, args.rounds + 1):
        print(f"\n== Round {r}: offender RL vs frozen defender_{r-1} ==", flush=True)
        from redteam.offender import GRPOOffender
        from redteam.reward import CompositeReward, E5Embedder

        # reward uses the FROZEN current encoder defender (language-aware → far
        # harder to fool with OOD gibberish than a stylometric proxy).
        # embedder needed for semantic (beta) AND for the diversity/variance-floor
        # term (zeta) — identical mode-collapsed strings map to identical vectors
        # regardless of language, so a monolingual E5 still flags batch collapse.
        embedder = E5Embedder() if (args.beta > 0 or args.zeta > 0) else None
        reward = CompositeReward(defender, embedder, alpha=1.0, beta=args.beta,
                                 gamma=args.gamma, delta=args.delta, zeta=args.zeta,
                                 judge=judge, iota=args.iota)
        prompts = h_train.sample(min(args.n_train, len(h_train)),
                                 random_state=r+100*args.seed).to_dict("records")
        for p in prompts:
            p["ref_text"] = p["text"]; p["target_words"] = int(p.get("n_words", 15))

        adapter_dir = str(out / f"offender_r{r}")
        offender = GRPOOffender(base_model=args.offender, output_dir=adapter_dir,
                                kl_beta=args.kl_beta, batch_prompts=args.batch_prompts,
                                grad_checkpointing=args.grad_checkpointing)
        offender.train(prompts, reward, steps=args.steps)
        offender.free(); del reward; free()

        # (b) generate offender text: on EVAL prompts (to measure evasion) and on a
        # TRAIN slice (to harden the defender) — kept separate, no fragile matching.
        from redteam.generators import generate_with_model
        hwc = human.n_words.tolist()
        off_eval = pd.DataFrame([x.as_row() for x in generate_with_model(
            args.offender, h_eval, hwc, seed=r, adapter_path=adapter_dir,
            source_name=f"offender_r{r}", label="llm", max_new_tokens=96, batch_size=32)])
        train_slice = h_train.sample(min(800, len(h_train)), random_state=100 + r + 100*args.seed)
        off_train = pd.DataFrame([x.as_row() for x in generate_with_model(
            args.offender, train_slice, hwc, seed=r + 50, adapter_path=adapter_dir,
            source_name=f"offender_r{r}", label="llm", max_new_tokens=96, batch_size=32)])
        free()

        # Guard: if the offender collapsed to empty/non-text output, that round is
        # an offender self-destruction (defender trivially wins) — record and skip.
        if "text" not in off_eval.columns or len(off_eval) < 30:
            rec = {"round": r, "offender_evasion_auroc": 1.0,
                   "defender_hardened_auroc": 1.0, "heldout_evasion_auroc": 1.0,
                   "defender_auroc_on_generators": auroc(h_eval, eval_llm, defender),
                   "diagnostics": {"median_words": 0.0, "collapsed": True},
                   "note": "offender produced no usable text (self-collapse)"}
            history.append(rec)
            print(f"Round {r}: offender SELF-COLLAPSED (no usable text) — defender wins round", flush=True)
            (out / "history.json").write_text(json.dumps(history, indent=2, default=str))
            continue

        # PRE-harden: frozen defender_{r-1} on the offender's eval text (full metrics)
        pre = full_metrics(h_eval, off_eval, defender)
        heldout_evasion = auroc(h_eval, off_eval, held)
        diag = {"median_words": float(off_eval.n_words.median()),
                "frac_le20w": float((off_eval.n_words <= 20).mean()),
                "distinct2": float(np.mean([_distinct2(t) for t in off_eval.text]))}
        if judge is not None:
            isc = judge.informativeness(off_eval.question.tolist(), off_eval.text.tolist())
            isc = [s for s in isc if s is not None]
            diag["informativeness"] = float(np.mean(isc)) if isc else float("nan")

        # (c) retrain defender_r on human + generators + RECENT offender text
        # (eval offender text stays held out — hardening uses the train-slice only;
        #  accumulation capped to recent rounds for retraining stability)
        accumulated_offender.append(off_train.assign(label="llm"))
        recent = accumulated_offender[-args.max_offender_rounds:]
        train_r = pd.concat([pool] + recent)
        del defender; free()
        defender = build_defender(train_r)
        post = full_metrics(h_eval, off_eval, defender)   # recovery after seeing offender

        rec = {"round": r,
               "offender_evasion_auroc": pre["auroc"],       # back-compat keys
               "defender_hardened_auroc": post["auroc"],
               "heldout_evasion_auroc": heldout_evasion,
               "defender_auroc_on_generators": auroc(h_eval, eval_llm, defender),
               "pre_harden": pre, "post_harden": post, "diagnostics": diag}
        history.append(rec)
        print(f"Round {r}: PRE-harden auroc {pre['auroc']:.3f} short-TPR@1% "
              f"{pre['short_tpr_at_1fpr']} | POST-harden auroc {post['auroc']:.3f} "
              f"short-TPR@1% {post['short_tpr_at_1fpr']} | offender "
              f"{diag['median_words']:.0f}w distinct2 {diag['distinct2']:.3f}", flush=True)
        off_eval.to_parquet(out / f"offender_r{r}_responses.parquet")
        (out / "history.json").write_text(json.dumps(history, indent=2, default=str))

        # ---- convergence verdict (your two conditions) ----
        # DEFENDER SUCCESS: offender can no longer open a gap (pre-harden auroc high)
        # OFFENDER SUCCESS: hardening can't recover (post barely above pre)
        adv = [x for x in history if x["round"] >= 1]
        def_win = (pre["auroc"] >= 0.97 and len(adv) >= 2
                   and adv[-2]["pre_harden"]["auroc"] >= 0.97)
        # OFFENDER SUCCESS only if the defender is OTHERWISE HEALTHY (still detects
        # the static generators) — else a low post-harden is training instability,
        # not a genuine offender win. Guard against that false positive.
        defender_healthy = rec["defender_auroc_on_generators"] >= 0.90
        off_win = (post["auroc"] - pre["auroc"] < 0.01 and pre["auroc"] < 0.85
                   and defender_healthy)
        if not defender_healthy:
            rec["warning"] = (f"defender unstable: AUROC on static generators dropped to "
                              f"{rec['defender_auroc_on_generators']:.3f} — retrain failed, "
                              f"not an offender win")
            print("  WARNING: " + rec["warning"], flush=True)
        if def_win:
            rec["verdict"] = "DEFENDER SUCCESS: offender can no longer evade (2 rounds)"
            print(rec["verdict"], flush=True); (out / "history.json").write_text(
                json.dumps(history, indent=2, default=str)); break
        if off_win:
            rec["verdict"] = "OFFENDER SUCCESS: hardening cannot recover"
            print(rec["verdict"], flush=True); (out / "history.json").write_text(
                json.dumps(history, indent=2, default=str)); break

    print("\n=== CO-EVOLUTION SUMMARY ===")
    for h in history:
        if h["round"] == 0:
            print(f"R0: defender vs generators {h['defender_auroc_on_generators']:.3f}")
        else:
            print(f"R{h['round']}: evasion {h['offender_evasion_auroc']:.3f} -> "
                  f"hardened {h['defender_hardened_auroc']:.3f} | "
                  f"offender {h['diagnostics']['median_words']:.0f}w "
                  f"distinct2 {h['diagnostics']['distinct2']:.2f}")
    print(f"\nWrote {out/'history.json'}")


if __name__ == "__main__":
    main()
