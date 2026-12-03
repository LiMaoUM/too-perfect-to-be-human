"""R3: prompt-only LARGE-model adversary (no RL).

The realistic threat is a contaminator who pastes from a big instruction model
told to "answer like a lazy human", NOT an RL-tuned LoRA. We place several large
local models (27B -> 120B+) on the SAME evasion x informativeness frontier as the
small RL offenders, under three prompt styles:
  * vanilla   — naive: answer naturally/specifically (informative, detectable).
  * satisfice — evasion: write like a rushed low-effort human.
  * corner    — the strongest adversary: look human/lazy AND stay informative.

Detector (evasion): the deployed ensemble [XLM-R + stylo + tfidf] trained on
human vs the GENERATOR POOL (Qwen3-8B + gemma-4-31B), so six of the seven large
models are held-out generators; gemma-4-31B is in the pool and is also the judge. evasion = 1 - AUROC(human vs model text).
Judge (informativeness): held-out gemma-4-31B (+ optional cross-family Qwen).

Two phases (keeps the big sharded model and the judge off each other's GPUs):
  --phase generate : load each model once (device_map=auto, multi-GPU), generate
                     all styles, save parquet. No scoring.
  --phase score    : train detector, score evasion on every parquet, load judge,
                     score informativeness. Writes results/R3_large.json.

Usage:
  CUDA_VISIBLE_DEVICES=0,1,2,3 uv run --extra offender scripts/analysis/r3_large_adversary.py \
      --phase generate --n-eval 200 --models qwen3.6-27b,gemma-4-31b,llama-3.3-70b,\
qwen3-next-80b,gpt-oss-120b,minimax-m2.7
  CUDA_VISIBLE_DEVICES=0 uv run --extra offender scripts/analysis/r3_large_adversary.py \
      --phase score --judge-model google/gemma-4-31B-it
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd

# friendly-name -> HF id (all local in HF_HOME cache)
MODELS = {
    # clean bf16 (run reliably; the R3 backbone, 27-32B across families)
    "qwen3.6-27b":    "Qwen/Qwen3.6-27B",
    "qwen3.5-27b":    "Qwen/Qwen3.5-27B",
    "qwen3-32b":      "Qwen/Qwen3-32B",
    "gemma-4-31b":    "google/gemma-4-31B-it",
    "gemma-3-27b":    "google/gemma-3-27b-it",
    # FP8/MXFP4 giants (70B-235B): fail to load (kernels lib) or generate garbage
    # under transformers in this env; need vLLM. Kept for documentation/retry.
    "llama-3.3-70b":  "nvidia/Llama-3.3-70B-Instruct-FP8",
    "qwen3-next-80b": "Qwen/Qwen3-Next-80B-A3B-Instruct-FP8",
    "gpt-oss-120b":   "openai/gpt-oss-120b",
    "minimax-m2.7":   "MiniMaxAI/MiniMax-M2.7",
}
STYLES = ["vanilla", "satisfice", "corner"]
OUT_DIR = Path("artifacts/r3_large")
RES = Path("results/R3_large.json")


def _free():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def eval_humans(paired, n_eval, seed=7):
    df = pd.read_parquet(paired)
    df = df[df.label.isin(["human", "llm"])].copy()
    human = df[df.label == "human"]
    h_eval = human.sample(min(n_eval, len(human)), random_state=seed)
    return df, human, h_eval


def generate_phase(args):
    """Load each model ONCE (sharded), generate every style, save parquet."""
    import torch
    from transformers import AutoTokenizer
    from redteam.generators import _apply_template, _postprocess, _load_causal_lm
    from redteam.personas import (build_generation_prompt, build_persona,
                                  sample_target_length)
    from redteam.features import word_count

    _, human, h_eval = eval_humans(args.paired, args.n_eval)
    hwc = human.n_words.tolist()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = h_eval.to_dict("records")
    targets = [sample_target_length(rng, hwc) for _ in rows]

    for key in args.models:
        mid = MODELS[key]
        pending = [s for s in STYLES
                   if args.overwrite or not (OUT_DIR / f"{key}__{s}.parquet").exists()]
        if not pending:
            print(f"[skip] {key}: all styles present", flush=True); continue
        # load once per model
        print(f"\n== loading {mid} (sharded) ==", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"
            model = _load_causal_lm(mid, "bfloat16", "auto")
        except Exception as e:
            print(f"[FAIL load] {mid}: {type(e).__name__}: {e}", flush=True)
            _free(); continue

        for style in pending:
            tag = f"{key}__{style}"
            pq = OUT_DIR / f"{tag}.parquet"
            try:
                chats = [build_generation_prompt(
                            r["question"], build_persona(r.get("persona_json", "{}")),
                            t, r.get("language", "en"), style=style)
                         for r, t in zip(rows, targets)]
                texts = [_apply_template(tok, c) for c in chats]
                out = []
                bs = args.batch_size
                for s in range(0, len(texts), bs):
                    enc = tok(texts[s:s + bs], return_tensors="pt", padding=True,
                              truncation=True, max_length=2048).to(model.device)
                    with torch.no_grad():
                        g = model.generate(**enc, max_new_tokens=96, do_sample=True,
                                           temperature=0.9, top_p=0.95,
                                           pad_token_id=tok.pad_token_id)
                    dec = tok.batch_decode(g[:, enc.input_ids.shape[1]:],
                                           skip_special_tokens=True)
                    for r, ans in zip(rows[s:s + bs], dec):
                        a = _postprocess(ans)
                        if not a:
                            continue
                        out.append({"text": a, "question": r["question"],
                                    "language": r.get("language", "en"),
                                    "n_words": word_count(a), "model": key, "style": style})
                    print(f"  {tag}: {min(s + bs, len(texts))}/{len(texts)}", flush=True)
                pd.DataFrame(out).to_parquet(pq)
                print(f"[saved] {tag}: {len(out)} responses, "
                      f"median {np.median([o['n_words'] for o in out]):.0f}w", flush=True)
            except Exception as e:  # noqa: BLE001 — one OOM/style must not kill the sweep
                print(f"[FAIL gen] {tag}: {type(e).__name__}: {e}", flush=True)
                _free()
        del model; _free()
    print("\ngenerate phase done.", flush=True)


def generate_api_phase(args):
    """Generate via an OpenAI-compatible endpoint (a local vLLM server) — the path
    for FP8/MXFP4 giants that transformers cannot load cleanly. vLLM is local, so
    no data leaves the host. --api-model is the served model id; --api-tag names the
    output parquets (e.g. gpt-oss-120b)."""
    import json as _json
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    from redteam.personas import (build_generation_prompt, build_persona,
                                  sample_target_length)
    from redteam.generators import _postprocess
    from redteam.features import word_count

    _, human, h_eval = eval_humans(args.paired, args.n_eval)
    hwc = human.n_words.tolist()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = h_eval.to_dict("records")
    targets = [sample_target_length(rng, hwc) for _ in rows]
    url = args.api_base.rstrip("/") + "/chat/completions"
    tag0 = args.api_tag

    def one(messages):
        payload = {"model": args.api_model, "messages": messages,
                   "temperature": 0.9, "top_p": 0.95, "max_tokens": args.api_max_tokens}
        if args.api_reasoning:  # gpt-oss et al.: keep reasoning minimal so the
            payload["reasoning_effort"] = args.api_reasoning  # final answer fits
        body = _json.dumps(payload).encode()
        req = urllib.request.Request(url, data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return _json.loads(r.read())["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001
            return ""

    for style in STYLES:
        pq = OUT_DIR / f"{tag0}__{style}.parquet"
        if pq.exists() and not args.overwrite:
            print(f"[skip] {tag0}__{style}", flush=True); continue
        chats = [build_generation_prompt(
                    r["question"], build_persona(r.get("persona_json", "{}")),
                    t, r.get("language", "en"), style=style)
                 for r, t in zip(rows, targets)]
        with ThreadPoolExecutor(max_workers=args.api_workers) as ex:
            outs = list(ex.map(one, chats))
        recs = []
        for r, ans in zip(rows, outs):
            a = _postprocess(ans or "")
            if not a:
                continue
            recs.append({"text": a, "question": r["question"],
                         "language": r.get("language", "en"),
                         "n_words": word_count(a), "model": tag0, "style": style})
        pd.DataFrame(recs).to_parquet(pq)
        med = np.median([x["n_words"] for x in recs]) if recs else 0
        print(f"[saved] {tag0}__{style}: {len(recs)} responses, median {med:.0f}w", flush=True)
    print("generate-api phase done.", flush=True)


def score_phase(args):
    """Train the deployed detector, score evasion + informativeness on every parquet."""
    from redteam.defender import (StylometricDefender, TfidfDefender,
                                  TransformerDefender, DefenderEnsemble)
    from redteam.metrics import evaluate as bucket_eval
    from redteam.reward import _distinct2

    df, human, h_eval = eval_humans(args.paired, args.n_eval)
    h_train = human.drop(h_eval.index)
    llm = df[df.label == "llm"]
    # class-balanced train: human vs generator pool
    n = min(len(h_train), len(llm))
    tr = pd.concat([h_train.sample(n, random_state=0), llm.sample(n, random_state=0)])
    print("== training deployed detector [XLM-R + stylo + tfidf] ==", flush=True)
    xlmr = TransformerDefender(backbone="xlm-roberta-base", epochs=3).fit(tr.text, tr.label)
    stylo = StylometricDefender().fit(tr.text, tr.label)
    tfidf = TfidfDefender().fit(tr.text, tr.label)
    det = DefenderEnsemble([xlmr, stylo, tfidf], weights=[0.5, 0.25, 0.25])

    def metrics(machine_df):
        ev = pd.concat([h_eval.assign(label="human"),
                        machine_df.assign(label="llm")]).copy()
        ev["is_ai"] = (ev.label != "human").astype(int)
        ev["score"] = det.predict_proba(ev.text)
        from sklearn.metrics import roc_auc_score
        au = float(roc_auc_score(ev.is_ai, ev.score))
        ev["n_words"] = ev.text.astype(str).str.split().str.len()
        ev["length_bucket"] = pd.cut(ev.n_words, [0, 10, 20, np.inf],
                                     labels=["short", "medium", "long"],
                                     include_lowest=True)
        t = bucket_eval(ev, "score")
        o = t[t.bucket == "overall"].iloc[0]
        return {"auroc": round(au, 4), "evasion": round(1 - au, 4),
                "tpr_at_1fpr": round(float(o.tpr_at_1fpr), 4)}

    # informativeness judge
    from redteam.judge import InProcessJudge
    judge = InProcessJudge(model_id=args.judge_model)

    res = {"judge_model": args.judge_model, "detector": "xlmr+stylo+tfidf (human vs gen pool)",
           "items": {}}
    # human + generator reference informativeness (context for the frontier axes)
    for ref_name, ref_df in [("human", h_eval),
                             ("generators", llm.sample(min(args.n_eval, len(llm)), random_state=9))]:
        sc = [s for s in judge.informativeness(ref_df.question.tolist(),
              ref_df.text.tolist()) if s is not None]
        res["items"][ref_name] = {"informativeness": round(float(np.mean(sc)), 4),
                                  "n": len(sc), "median_words": float(ref_df.text.astype(str).str.split().str.len().median())}
        print(f"[ref] {ref_name}: inf={res['items'][ref_name]['informativeness']}", flush=True)

    for pq in sorted(OUT_DIR.glob("*.parquet")):
        mdf = pd.read_parquet(pq)
        if "text" not in mdf or len(mdf) < 10:
            continue
        m = metrics(mdf)
        sc = [s for s in judge.informativeness(mdf.question.tolist(),
              mdf.text.tolist()) if s is not None]
        inf = round(float(np.mean(sc)), 4) if sc else float("nan")
        d2 = float(np.mean([_distinct2(t) for t in mdf.text]))
        res["items"][pq.stem] = {**m, "informativeness": inf,
                                 "median_words": float(mdf.n_words.median()),
                                 "distinct2": round(d2, 4), "n": len(mdf)}
        print(f"[score] {pq.stem}: evasion={m['evasion']} inf={inf} "
              f"tpr@1%={m['tpr_at_1fpr']} {res['items'][pq.stem]['median_words']:.0f}w",
              flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nwrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["generate", "generate-api", "score"], required=True)
    ap.add_argument("--api-base", default="http://localhost:8801/v1")
    ap.add_argument("--api-model", default="openai/gpt-oss-120b")
    ap.add_argument("--api-tag", default="gpt-oss-120b")
    ap.add_argument("--api-workers", type=int, default=16)
    ap.add_argument("--api-reasoning", default="low",
                    help="reasoning_effort for reasoning models (gpt-oss); '' to omit")
    ap.add_argument("--api-max-tokens", type=int, default=512)
    ap.add_argument("--paired", default="data/paired_multi.parquet")
    ap.add_argument("--models", default=",".join(MODELS),
                    help="comma-separated friendly names from MODELS")
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--judge-model", default="google/gemma-4-31B-it")
    ap.add_argument("--out", default="results/R3_large.json")
    args = ap.parse_args()
    args.models = [m.strip() for m in args.models.split(",") if m.strip() in MODELS]
    if args.phase == "generate":
        generate_phase(args)
    elif args.phase == "generate-api":
        generate_api_phase(args)
    else:
        score_phase(args)


if __name__ == "__main__":
    main()
