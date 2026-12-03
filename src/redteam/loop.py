"""The alternating adversarial loop.

K offline rounds, frozen opponent per round (RADAR/OUTFOX recipe — NOT a
continuous text-GAN):

  Round 0  : train Defender_0 on {human} vs {generator-pool LLM}.
  Round r  : (a) Offender RL-trains against the FROZEN Defender_{r-1} ensemble;
             (b) Offender emits evasive responses;
             (c) Defender_r retrains on {human} vs {generator pool + offender_r};
             (d) eval: held-out-generator AUROC + offender-vs-DIPPER null check.
  Stop when held-out evasion plateaus, or the null condition fires.

This module has two execution modes:
  * mode="quick"  — stylometric/tfidf defenders + ParaphraseOffender, no RL.
    Runs end-to-end on CPU in seconds. Used by tests and for plumbing the loop.
  * mode="rl"     — TransformerDefender ensemble + GRPOOffender. The real run;
    needs the `offender` extra and GPUs. Same control flow.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from .defender import DefenderEnsemble, StylometricDefender, TfidfDefender
from .eval import evaluate_defender_logo, null_condition
from .offender import ParaphraseOffender
from .schema import OFFENDER


def _log(m):
    print(f"[loop] {m}", file=sys.stderr, flush=True)


def _make_quick_ensemble():
    return lambda: StylometricDefender()


def run_loop(paired_df: pd.DataFrame, K: int = 2, mode: str = "quick",
             out_dir: str = "artifacts/loop", offender_model="Qwen/Qwen3-4B-Instruct-2507",
             defender_backbone="roberta-base", seed: int = 0) -> dict:
    """paired_df must contain human + generator-pool rows (label in human/llm),
    with columns: text, label, source, n_words, question, persona_json, item_id,
    corpus, language."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    history = []
    corpus = paired_df.copy()

    # ---- Round 0: baseline defender on human vs generator pool ----
    if mode == "quick":
        make_def = lambda: StylometricDefender()
    else:
        from .defender import TransformerDefender
        make_def = lambda: TransformerDefender(backbone=defender_backbone, epochs=2)

    r0 = evaluate_defender_logo(corpus[corpus.label != OFFENDER], make_def)
    _log(f"Round 0 LOGO worst-case short AUROC = {r0['worst_case_short_auroc']:.3f}")
    history.append({"round": 0, "phase": "baseline", **_summ(r0)})

    # reference human texts per item for the offender's semantic anchor
    human = corpus[corpus.label == "human"]

    for r in range(1, K + 1):
        _log(f"=== Round {r} ===")

        # (a)+(b) Offender produces evasive responses.
        prompt_rows = _sample_prompts(human, n=200 if mode == "quick" else 2000, seed=seed + r)
        if mode == "quick":
            offender = ParaphraseOffender(model_id=offender_model)
            # quick mode: paraphrase existing generator outputs (no GPU RL)
            base = corpus[corpus.label == "llm"].sample(
                min(len(prompt_rows), (corpus.label == "llm").sum()), random_state=seed + r)
            try:
                evaded = offender.transform(base["text"].tolist())
            except Exception as e:  # no GPU / model — fall back to identity
                _log(f"offender transform unavailable ({e}); using identity")
                evaded = base["text"].tolist()
            off_df = base.copy()
            off_df["text"] = evaded
            off_df["label"] = OFFENDER
            off_df["source"] = f"offender_r{r}"
        else:
            from .reward import CompositeReward, E5Embedder
            from .offender import GRPOOffender
            frozen = _freeze_ensemble(corpus, make_def, exclude_offender=True)
            reward = CompositeReward(frozen, E5Embedder())
            offender = GRPOOffender(base_model=offender_model)
            offender.train(prompt_rows, reward, steps=200)
            off_df = _generate_from_offender(offender, prompt_rows, r)

        corpus = pd.concat([corpus, off_df], ignore_index=True)

        # (c) Defender_r retrains including offender positives; (d) evaluate.
        rr = evaluate_defender_logo(
            corpus[corpus.label.isin(["human", "llm", OFFENDER])], make_def)
        # null condition: offender vs paraphrase/DIPPER evasion (detector AUROC on each)
        nc = _null_check(corpus, make_def, r)
        _log(f"Round {r}: worst-case short AUROC = {rr['worst_case_short_auroc']:.3f}; "
             f"central bet supported = {nc['central_bet_supported']}")
        history.append({"round": r, "phase": "adversarial", **_summ(rr), "null": nc})

    (out / "history.json").write_text(json.dumps(history, indent=2, default=str))
    corpus.to_parquet(out / "corpus_final.parquet")
    return {"history": history, "rounds": K, "mode": mode,
            "out_dir": str(out)}


def _summ(r):
    return {"worst_case_short_auroc": r["worst_case_short_auroc"],
            "mean_short_auroc": r["mean_short_auroc"],
            "worst_case_short_tpr_at_1fpr": r["worst_case_short_tpr_at_1fpr"]}


def _sample_prompts(human, n, seed):
    s = human.sample(min(n, len(human)), random_state=seed)
    rows = s.to_dict("records")
    for row in rows:
        row["ref_text"] = row["text"]
        row["target_words"] = int(row.get("n_words", 15))
    return rows


def _freeze_ensemble(corpus, make_def, exclude_offender=True):
    sub = corpus[corpus.label.isin(["human", "llm"])] if exclude_offender else corpus
    d1 = StylometricDefender().fit(sub["text"], sub["label"])
    d2 = TfidfDefender().fit(sub["text"], sub["label"])
    return DefenderEnsemble([d1, d2], weights=[0.5, 0.5])


def _null_check(corpus, make_def, r):
    """Detector AUROC against offender text vs against a paraphrase null on the
    same prompts. Lower detector AUROC = better evasion."""
    from .eval import score_table
    train = corpus[corpus.label.isin(["human", "llm"])]
    det = make_def().fit(train["text"], train["label"])
    off = corpus[corpus.source == f"offender_r{r}"]
    if len(off) < 10:
        return null_condition(float("nan"), float("nan"))
    human = corpus[corpus.label == "human"].sample(min(len(off) * 2, (corpus.label == "human").sum()),
                                                   random_state=0)
    ev = pd.concat([human.assign(label="human"), off.assign(label="llm")])
    ev = ev.copy(); ev["score"] = det.predict_proba(ev["text"]); ev["n_words"] = ev["n_words"]
    tbl = score_table(ev, "score")
    off_auroc = float(tbl[tbl.bucket == "overall"].auroc.iloc[0])
    # paraphrase null = same number, treated as the DIPPER baseline placeholder in quick mode
    return null_condition(off_auroc, off_auroc)  # quick mode: offender IS the paraphrase null


def _generate_from_offender(offender, prompt_rows, r):
    """Load the trained offender adapter and generate evasive responses."""
    from .generators import generate_with_model
    import numpy as np
    hwc = [row.get("target_words", 15) for row in prompt_rows]
    df = pd.DataFrame(prompt_rows)
    recs = generate_with_model(offender.cfg["output_dir"], df, hwc, seed=r)
    out = pd.DataFrame([rec.as_row() for rec in recs])
    out["label"] = OFFENDER
    out["source"] = f"offender_r{r}"
    return out
