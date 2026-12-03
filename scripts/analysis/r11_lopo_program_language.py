"""R11 (AAAI-27 rebuttal): leave-one-program-out and per-language transfer of the
static (non-adaptive) stylometric and TF-IDF detectors.

Program split: train on two survey programs, test on the held-out third. The
SRH5 program has no generator pairs, so it is tested as a human-only set (FPR at
the 1%-FPR threshold calibrated on training humans).
Language split (multilingual corpus): train on two languages, test on the third;
and within-language 5-fold CV for reference.
"""
import json, sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, "src")
from redteam.defender import StylometricDefender, TfidfDefender
from redteam.metrics import tpr_at_fpr
from sklearn.metrics import roc_auc_score

def fit_eval(train, test):
    """Texts that occur in both train and test (186 human answers appear in more than
    one program) are removed from the test side before scoring. The 1%-FPR threshold is
    the 99th percentile of training-human scores (frozen); TPR is reported both at that
    frozen threshold and at the test set's own 1%-FPR point."""
    test = test[~test.text.isin(set(train.text))]
    out = {}
    for D in (StylometricDefender, TfidfDefender):
        m = D().fit(train.text, train.label)
        s = m.predict_proba(test.text)
        y = (test.label != "human").astype(int).values
        thr = np.quantile(m.predict_proba(train[train.label == "human"].text), 0.99)
        r = {"n_test": int(len(test)), "n_llm": int(y.sum()),
             "fpr_at_train1pct_thr": float((s[y == 0] >= thr).mean())}
        if y.sum() > 0:
            r["auroc"] = float(roc_auc_score(y, s)); r["tpr_at_1fpr"] = float(tpr_at_fpr(y, s, 0.01))
            r["tpr_at_train1pct_thr"] = float((s[y == 1] >= thr).mean())
        out[m.name] = r
    return out

res = {}
en = pd.read_parquet("data/paired_corpus.parquet")
res["leave_one_program_out"] = {}
for prog in en.corpus.unique():
    res["leave_one_program_out"][prog] = fit_eval(en[en.corpus != prog], en[en.corpus == prog])
    print(prog, res["leave_one_program_out"][prog], flush=True)
multi = pd.read_parquet("data/paired_multi.parquet")
res["leave_one_language_out"] = {}; res["within_language_cv"] = {}
for lang in sorted(multi.language.unique()):
    res["leave_one_language_out"][lang] = fit_eval(multi[multi.language != lang], multi[multi.language == lang])
    sub = multi[multi.language == lang].reset_index(drop=True)
    y = (sub.label != "human").astype(int).values
    cv = {}
    for D in (StylometricDefender, TfidfDefender):
        s = np.zeros(len(sub))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(sub, y):
            s[te] = D().fit(sub.text.iloc[tr], sub.label.iloc[tr]).predict_proba(sub.text.iloc[te])
        cv[D.name] = {"auroc": float(roc_auc_score(y, s)), "tpr_at_1fpr": float(tpr_at_fpr(y, s, 0.01)), "n": int(len(sub))}
    res["within_language_cv"][lang] = cv
    print(lang, res["leave_one_language_out"][lang], cv, flush=True)
json.dump(res, open("results/R11_lopo_program_language.json", "w"), indent=1)
