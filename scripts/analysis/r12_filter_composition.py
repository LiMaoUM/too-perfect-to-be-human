"""R12 (AAAI-27 rebuttal): what an authenticity filter, an informativeness filter and
the joint filter do to the human sample, on the English paired corpus.

Inputs (all tied to the access-restricted corpus and unreleased): the per-item output of
r10_score_all.py at results/R10_informativeness_all.csv (held-out gemma-4-31B judge, every item),
results/scores_indomain.csv (out-of-fold stylometric and TF-IDF P(machine)),
data/paired_corpus.parquet (program, demographics; never written out).
Rules: A = flag if detector score >= the 1%-FPR threshold calibrated on a held-out
half of the humans; I = drop if informativeness < tau (strictly below); J = A or I. Outputs: human retention and composition,
FPR by human informativeness quartile, P(human | retained) at a 10% bot prevalence.
"""
import json
import numpy as np, pandas as pd

inf = pd.read_csv("results/R10_informativeness_all.csv")
sc = pd.read_csv("results/scores_indomain.csv")
pc = pd.read_parquet("data/paired_corpus.parquet")[["uid", "persona_json"]]
d = inf.merge(sc[["uid", "score_stylometric", "score_tfidf"]], on="uid").merge(pc, on="uid")
pj = d.persona_json.apply(lambda s: json.loads(s) if s else {})
d["age"] = pj.apply(lambda p: p.get("age")); d["education"] = pj.apply(lambda p: p.get("education"))
d["sex"] = pj.apply(lambda p: p.get("sex"))
d["age_band"] = pd.cut(pd.to_numeric(d.age, errors="coerce"), [0, 29, 49, 64, 200], labels=["18-29", "30-49", "50-64", "65+"])
d["len_band"] = pd.cut(d.n_words, [0, 4, 10, 20, 10000], labels=["1-4", "5-10", "11-20", "21+"])
H = d[d.label == "human"].copy(); G = d[d.label != "human"].copy()
out = {"n_human": int(len(H)), "n_generator": int(len(G)), "missing_judge": int(d.judge_inf.isna().sum())}
out["informativeness_by_group"] = {"human": float(H.judge_inf.mean()), "generator": float(G.judge_inf.mean()),
    "human_by_program": H.groupby("corpus").judge_inf.mean().round(3).to_dict(),
    "generator_by_program": G.groupby("corpus").judge_inf.mean().round(3).to_dict(),
    "human_quartiles": H.judge_inf.quantile([.25, .5, .75]).round(2).to_dict(),
    "human_frac_at_or_below_0.3": float((H.judge_inf <= 0.3).mean()),
    "generator_frac_at_or_below_0.3": float((G.judge_inf <= 0.3).mean())}
# Calibrate the 1%-FPR threshold on a random half of the humans and evaluate on the
# other half, so the FPR figures are out of sample; the generator side is unaffected.
rng = np.random.default_rng(20261028)
cal = rng.random(len(H)) < 0.5
thr = {m: float(np.quantile(H.loc[cal, f"score_{m}"], 0.99)) for m in ("stylometric", "tfidf")}
H = H[~cal].copy()
out["thresholds_1pct_fpr"] = thr; out["n_human_calibration"] = int(cal.sum()); out["n_human_eval"] = int(len(H))
TAUS = [0.3, 0.5]
res = {}
for m in ("stylometric", "tfidf"):
    H[f"A_{m}"] = H[f"score_{m}"] >= thr[m]; G[f"A_{m}"] = G[f"score_{m}"] >= thr[m]
    r = {"tpr_vanilla_generators": float(G[f"A_{m}"].mean())}
    # FPR by human informativeness quartile
    H["inf_q"] = pd.qcut(H.judge_inf.rank(method="first"), 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    r["fpr_by_human_informativeness_quartile"] = H.groupby("inf_q", observed=True)[f"A_{m}"].mean().round(4).to_dict()
    r["fpr_by_len_band"] = H.groupby("len_band", observed=True)[f"A_{m}"].mean().round(4).to_dict()
    for tau in TAUS:
        H["I"] = H.judge_inf < tau; G["I"] = G.judge_inf < tau
        H["J"] = H[f"A_{m}"] | H["I"]; G["J"] = G[f"A_{m}"] | G["I"]
        rr = {}
        for rule in ("A", "I", "J"):
            col = f"A_{m}" if rule == "A" else rule
            keepH = ~H[col]; keepG = ~G[col]
            comp = {}
            for v in ("corpus", "age_band", "education", "sex", "len_band"):
                full = H[v].value_counts(normalize=True, dropna=True)
                kept = H[keepH][v].value_counts(normalize=True, dropna=True)
                comp[v] = {str(k): {"share_full": round(float(full[k]), 3), "share_kept": round(float(kept.get(k, 0)), 3),
                                    "retention": round(float(H[keepH][v].eq(k).sum() / H[v].eq(k).sum()), 3)} for k in full.index}
            pi = 0.10
            ph = (keepH.mean() * (1 - pi)) / (keepH.mean() * (1 - pi) + keepG.mean() * pi)
            rr[rule] = {"human_retention": round(float(keepH.mean()), 4), "generator_retention": round(float(keepG.mean()), 4),
                        "p_human_given_retained_at_10pct_bots": round(float(ph), 4),
                        "mean_words_full": round(float(H.n_words.mean()), 2), "mean_words_kept": round(float(H[keepH].n_words.mean()), 2),
                        "composition": comp}
        r[f"tau_{tau}"] = rr
    res[m] = r
out["rules"] = res
json.dump(out, open("results/R12_filter_composition.json", "w"), indent=1, default=str)
# summary
print("informativeness", out["informativeness_by_group"])
print("thresholds", thr)
for m in res:
    print("==", m, "TPR vanilla", res[m]["tpr_vanilla_generators"])
    print(" FPR by human inf quartile", res[m]["fpr_by_human_informativeness_quartile"])
    print(" FPR by length", res[m]["fpr_by_len_band"])
    for tau in TAUS:
        for rule in ("A", "I", "J"):
            x = res[m][f"tau_{tau}"][rule]
            print(f" tau={tau} {rule}: keepH {x['human_retention']} keepG {x['generator_retention']} P(human|kept) {x['p_human_given_retained_at_10pct_bots']} words {x['mean_words_full']}->{x['mean_words_kept']}")
            if rule in ("I", "J") and tau == 0.3:
                for v in ("corpus", "age_band", "education"):
                    print("   ", v, {k: c["retention"] for k, c in x["composition"][v].items()})
