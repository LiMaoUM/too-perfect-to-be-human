"""Held-out generalization test: is the offender's evasion GENUINE (transfers to
detectors it NEVER trained against) or just overfit to the co-trained defender?

For each round's offender text, score human-vs-offender with detectors that did
NOT participate in the co-evolution:
  - J_xlmr   : fresh XLM-R trained on human vs GENERATORS only (no offender text)
  - J_stylo  : fresh stylometric on human vs generators only
  - J_llm    : a decoder-LLM ZERO-SHOT judge (never trained on anything) that just
               reads the text and rates P(AI). The strongest "is it really human" test.

Low AUROC for a held-out judge on the offender = the offender moved genuinely toward
the human distribution (not just gaming the co-trained detector).

Usage:
  uv run --extra offender scripts/pipeline/14_heldout_judge.py \
     --run artifacts/coevolve_multi_e4b_full --judge-model google/gemma-4-E4B-it \
     --judge-rounds 5 10 --n-judge 150
"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def auroc(human, machine, det):
    y = np.r_[np.zeros(len(human)), np.ones(len(machine))]
    s = np.r_[det.predict_proba(human.text), det.predict_proba(machine.text)]
    return float(roc_auc_score(y, s))


def llm_judge_scores(model, tok, texts, questions, device="cuda", batch_size=16):
    """Zero-shot P(AI) in [0,1] from a decoder-LLM judge."""
    import torch
    sys_p = ("You detect AI-generated survey responses. Given a survey question and a "
             "response, output ONLY an integer 0-100 = the probability the response was "
             "AI-generated (0 = definitely a real human, 100 = definitely AI).")
    out = []
    for i in range(0, len(texts), batch_size):
        chats = [[{"role": "system", "content": sys_p},
                  {"role": "user", "content": f"Question: {q}\nResponse: {t}\nP(AI) ="}]
                 for t, q in zip(texts[i:i+batch_size], questions[i:i+batch_size])]
        prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                   for c in chats]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=512).to(device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=6, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        for row in tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True):
            m = re.search(r"\d+", row)
            out.append(min(100, int(m.group())) / 100.0 if m else 0.5)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="artifacts/coevolve_multi_e4b_full")
    ap.add_argument("--paired", default="data/paired_multi.parquet")
    ap.add_argument("--backbone", default="FacebookAI/xlm-roberta-base")
    ap.add_argument("--judge-model", default="google/gemma-4-E4B-it")
    ap.add_argument("--judge-rounds", nargs="*", type=int, default=[5, 10])
    ap.add_argument("--n-judge", type=int, default=150)
    ap.add_argument("--out", default="results/T9_heldout_judge.json")
    args = ap.parse_args()

    from redteam.defender import StylometricDefender, TransformerDefender

    df = pd.read_parquet(args.paired)
    df = df[df.label.isin(["human", "llm"])]
    human = df[df.label == "human"]; gen = df[df.label == "llm"]
    h_eval = human.sample(min(250, len(human)), random_state=7)
    base = pd.concat([human.drop(h_eval.index), gen])   # human + generators, NO offender

    print("Training held-out judges on human vs GENERATORS only (never see offender)...", flush=True)
    j_xlmr = TransformerDefender(backbone=args.backbone, epochs=3).fit(base.text, base.label)
    j_stylo = StylometricDefender().fit(base.text, base.label)

    rounds = sorted(int(re.search(r"_r(\d+)_", p).group(1))
                    for p in glob.glob(f"{args.run}/offender_r*_responses.parquet"))
    result = {"per_round": {}}
    for r in rounds:
        off = pd.read_parquet(f"{args.run}/offender_r{r}_responses.parquet")
        if "text" not in off.columns or len(off) < 30:
            continue
        result["per_round"][r] = {
            "J_xlmr_auroc": round(auroc(h_eval, off, j_xlmr), 3),
            "J_stylo_auroc": round(auroc(h_eval, off, j_stylo), 3),
        }
        print(f"R{r}: held-out XLM-R {result['per_round'][r]['J_xlmr_auroc']:.3f} | "
              f"held-out stylo {result['per_round'][r]['J_stylo_auroc']:.3f}", flush=True)

    # free the encoder judges before loading the decoder-LLM judge
    del j_xlmr; import gc, torch; gc.collect(); torch.cuda.empty_cache()

    if args.judge_rounds:
        print(f"\nLoading decoder-LLM judge {args.judge_model} (zero-shot)...", flush=True)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.judge_model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        jm = AutoModelForCausalLM.from_pretrained(args.judge_model, dtype=torch.bfloat16,
                                                  device_map="cuda").eval()
        hj = h_eval.sample(min(args.n_judge, len(h_eval)), random_state=3)
        h_scores = llm_judge_scores(jm, tok, hj.text.tolist(), hj.question.tolist())
        for r in args.judge_rounds:
            fp = f"{args.run}/offender_r{r}_responses.parquet"
            if not Path(fp).exists():
                continue
            off = pd.read_parquet(fp).sample(min(args.n_judge, 250), random_state=3)
            o_scores = llm_judge_scores(jm, tok, off.text.tolist(), off.question.tolist())
            y = np.r_[np.zeros(len(hj)), np.ones(len(off))]
            a = float(roc_auc_score(y, np.r_[h_scores, o_scores]))
            result["per_round"].setdefault(r, {})["J_llm_auroc"] = round(a, 3)
            print(f"R{r}: decoder-LLM judge AUROC = {a:.3f} "
                  f"(human mean P(AI) {h_scores.mean():.2f} vs offender {o_scores.mean():.2f})",
                  flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
