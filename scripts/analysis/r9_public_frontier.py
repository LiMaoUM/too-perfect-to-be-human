"""R9: reproducible frontier-DIRECTION check on the PUBLIC Zhang-Xu-Alvero corpus
(closed models GPT-4o/Claude/Gemini), so the satisficing mechanism is externally
verifiable without our access-restricted human data.

Shows: (1) the informativeness GAP with CLOSED frontier models (closed-LLM >> human,
held-out judge) -- the 'too good' premise on public data; (2) the tradeoff DIRECTION:
length-matched *satisfice*-prompted generation on the same public questions collapses
informativeness toward the human floor, while a stylometric detector's evasion rises.
"""
import argparse, json
import numpy as np, pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", default="../detection-premise-check/data/zhang2025_paired.csv")
    ap.add_argument("--gen-model", default="google/gemma-4-E4B-it")
    ap.add_argument("--judge-model", default="google/gemma-4-31B-it")
    ap.add_argument("--per-q", type=int, default=60)
    ap.add_argument("--judge-url", default="", help="OpenAI-compatible endpoint serving the judge; empty loads it in process")
    ap.add_argument("--save-gen", default="", help="optional CSV for the generated answers")
    ap.add_argument("--out", default="results/R9_public_frontier.json")
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer
    from redteam.generators import _load_causal_lm, _apply_template, _postprocess
    from redteam.personas import build_generation_prompt
    from redteam.judge import InProcessJudge, VLLMJudge
    from redteam.defender import StylometricDefender
    from sklearn.metrics import roc_auc_score
    from redteam.features import word_count

    df = pd.read_csv(a.public)
    human = df[df.label == "human"].copy(); llm = df[df.label != "human"].copy()
    qs = sorted(df.question.dropna().unique())
    hwc = human.response.astype(str).str.split().str.len()
    hwc = hwc[(hwc >= 2) & (hwc <= 60)].tolist()
    rng = np.random.default_rng(0)

    # length-matched local generation on the public questions
    tok = AutoTokenizer.from_pretrained(a.gen_model)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = _load_causal_lm(a.gen_model, "bfloat16", "cuda")
    def gen(style):
        rows = []
        for q in qs:
            chats = [build_generation_prompt(q, "a survey respondent", int(rng.choice(hwc)), "en", style=style)
                     for _ in range(a.per_q)]
            texts = [_apply_template(tok, c) for c in chats]
            for s in range(0, len(texts), 4):
                enc = tok(texts[s:s+4], return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=96, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tok.pad_token_id)
                for q_, ans in zip([q]*4, tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)):
                    t = _postprocess(ans)
                    if t: rows.append({"question": q_, "response": t})
        return pd.DataFrame(rows)
    vanilla, satisfice = gen("vanilla"), gen("satisfice")
    del model; torch.cuda.empty_cache()

    if a.save_gen:
        pd.concat([vanilla.assign(style="vanilla"), satisfice.assign(style="satisfice")]).to_csv(a.save_gen, index=False)
    judge = (VLLMJudge(url=a.judge_url, model=a.judge_model, max_workers=16) if a.judge_url
             else InProcessJudge(model_id=a.judge_model, batch_size=4))
    def inf(d, n=300):
        s = d.sample(min(n, len(d)), random_state=7)
        sc = [x for x in judge.informativeness(s.question.tolist(), s.response.tolist()) if x is not None]
        return round(float(np.mean(sc)), 3), round(float(s.response.astype(str).str.split().str.len().median()), 0)
    res = {"corpus": "Zhang-Xu-Alvero (public; closed models)", "n_questions": len(qs),
           "informativeness_0_1": {}, "median_words": {}}
    for name, d in [("human", human), ("closed_llm", llm), ("local_vanilla", vanilla), ("local_satisfice", satisfice)]:
        m, w = inf(d.rename(columns={"response": "response"}))
        res["informativeness_0_1"][name] = m; res["median_words"][name] = w

    # evasion direction: stylometric detector trained on one half of the public humans and one
    # half of the local vanilla answers; every class is scored on text the detector never saw
    # (the other human half, the other vanilla half, all satisfice answers).
    h_tr = human.sample(frac=0.5, random_state=11); h_te = human.drop(h_tr.index)
    v_tr = vanilla.sample(frac=0.5, random_state=11); v_te = vanilla.drop(v_tr.index)
    tr = pd.concat([h_tr[["response"]].assign(label="human"), v_tr[["response"]].assign(label="llm")])
    det = StylometricDefender().fit(tr.response, tr.label)
    he = h_te.sample(min(300, len(h_te)), random_state=11)
    def evasion(d):
        s = d.sample(min(300, len(d)), random_state=5)
        y = np.r_[np.zeros(len(he)), np.ones(len(s))]; sc = np.r_[det.predict_proba(he.response), det.predict_proba(s.response)]
        return round(1 - float(roc_auc_score(y, sc)), 3)
    res["evasion_1_minus_auroc"] = {"local_vanilla": evasion(v_te), "local_satisfice": evasion(satisfice)}
    res["evasion_split"] = {"train_humans": len(h_tr), "train_vanilla": len(v_tr), "test_humans": len(he),
                            "test_vanilla": min(300, len(v_te)), "test_satisfice": min(300, len(satisfice))}
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
