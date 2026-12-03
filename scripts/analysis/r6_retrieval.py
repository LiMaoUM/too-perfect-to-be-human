"""R6a: retrieval-based detector vs the adaptive offender (the Krishna et al. defense).

A reviewer's natural objection: retrieval beats paraphrase/humanization evasion, and
a survey firm owns its generation corpus, so why not retrieval? We test it. Detector
score = max cosine (multilingual-E5) of a candidate to a database of known LLM
generations (the generator pool). High = near a known machine generation = flag.
We report AUROC + TPR@1%FPR for (a) held-out generator samples (sanity: retrieval
should catch these) and (b) the RL offender (the real test).
"""
import argparse, glob, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="data/paired_multi.parquet")
    ap.add_argument("--offender-dir", default="artifacts/coevolve_multi_e4b_k20")
    ap.add_argument("--out", default="results/R6_retrieval.json")
    a = ap.parse_args()
    from redteam.reward import E5Embedder
    emb = E5Embedder()

    def E(texts):
        v = np.asarray(emb.embed(list(texts)))
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)

    df = pd.read_parquet(a.paired); df = df[df.label.isin(["human", "llm"])]
    human = df[df.label == "human"]; llm = df[df.label == "llm"]
    h_eval = human.sample(min(300, len(human)), random_state=7)
    gen_eval = llm.sample(min(300, len(llm)), random_state=9)
    db = llm.drop(gen_eval.index)                       # known-LLM DB, disjoint from gen_eval
    offs = [pd.read_parquet(f) for f in sorted(glob.glob(a.offender_dir + "/offender_r*_responses.parquet"))]
    off = pd.concat(offs)

    db_e = E(db.text)
    def score(texts):                                  # max cosine to the LLM DB
        e = E(texts); return (e @ db_e.T).max(1)
    s_h = score(h_eval.text); s_gen = score(gen_eval.text); s_off = score(off.text)
    thr = float(np.quantile(s_h, 0.99))                 # 1% FPR threshold on humans

    def m(s_pos):
        y = np.r_[np.zeros(len(s_h)), np.ones(len(s_pos))]; s = np.r_[s_h, s_pos]
        return {"auroc": round(float(roc_auc_score(y, s)), 4),
                "tpr_at_1fpr": round(float((np.asarray(s_pos) >= thr).mean()), 4),
                "n": int(len(s_pos))}
    res = {"detector": "retrieval: max E5 cosine to generator-pool DB",
           "db_size": int(len(db)), "threshold_1pct_fpr": round(thr, 4),
           "vs_generators_heldout": m(s_gen),          # sanity: retrieval should catch known-family LLM
           "vs_offender": m(s_off),                    # the real test: does retrieval catch the RL evader?
           "offender_dir": a.offender_dir}
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
