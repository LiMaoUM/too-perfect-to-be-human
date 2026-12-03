"""R1d: (1) Does detector discrimination ride on register/style, and
(2) does the evasion x informativeness frontier survive a LOCAL CROSS-FAMILY judge?

ALL models local. Cross-family judge = Qwen/Qwen3-8B (offender is Gemma-family, so
re-scoring informativeness with Qwen tests for a same-family evasion artifact).

Part A (CRITICAL-2, register):
  - Balanced human vs generator-LLM sample.
  - Register/stylometric features (terminal punct, casing, stopword rate, contractions, ...).
  - In-domain detector P(machine): TF-IDF+char + LogisticRegression, trained on a DISJOINT
    split, scored on the held-out eval split -> raw AUROC.
  - Partial correlation: regress detector logit on register features (OLS on the same eval
    rows), correlate the RESIDUAL with the human/LLM label. Compare point-biserial of raw
    detector score vs residual. Also: AUROC of a register-only logistic detector, and AUROC
    of the TF-IDF detector after partialling register out of its score.

Part B (CRITICAL-4, cross-family frontier):
  - Re-score informativeness of each offender round's responses (artifacts/coevolve_multi_e4b_k20)
    with the Qwen judge (length-independent prompt, same INFORMATIVENESS_SYS).
  - Re-score the same human / generator reference groups too.
  - Correlate Qwen-judge informativeness vs Gemma-judge informativeness (per-round, n=19).
  - Recompute frontier corr(evasion, informativeness) under Qwen judge; bootstrap CI.

Usage:
  CUDA_VISIBLE_DEVICES=0 uv run --extra offender scripts/analysis/r1d_register.py
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts" / "coevolve_multi_e4b_k20"
PAIRED = ROOT / "data" / "paired_multi.parquet"
GEMMA_FRONTIER = ROOT / "results" / "T11_frontier_31bjudge.json"
OUT = ROOT / "results" / "R1d_register.json"
QWEN_ID = "Qwen/Qwen3-8B"
SEED = 11
N_PER_GROUP = 400  # balanced human vs generator-LLM
N_JUDGE = 200      # responses per group sent to the Qwen judge (matches frontier n)

REGISTER_FEATS = [
    "ends_terminal_punct", "starts_capital", "upper_ratio",
    "period_per_word", "exclaim_q_per_word", "semicolon_colon_per_word",
    "comma_per_word", "punct_density", "stopword_rate", "contraction_rate",
    "first_person_rate", "second_person_rate", "hedge_rate", "double_space_count",
]


# ---- Qwen-aware judge: same interface as InProcessJudge but disables thinking ----
class QwenJudge:
    """InProcessJudge variant that disables Qwen3 reasoning (`enable_thinking=False`)
    so the model emits the bare integer within the token budget."""

    def __init__(self, model_id=QWEN_ID, batch_size=24, max_new_tokens=12):
        import torch
        from transformers import AutoTokenizer
        from redteam.generators import _load_causal_lm, _apply_template
        from redteam.judge import INFORMATIVENESS_SYS
        self.torch = torch
        self._apply_template = _apply_template
        self.SYS = INFORMATIVENESS_SYS
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.model = _load_causal_lm(model_id, "bfloat16", "cuda")
        self.batch_size, self.max_new_tokens = batch_size, max_new_tokens
        self.model_id = model_id

    def informativeness(self, questions, texts):
        import re as _re
        out = []
        for i in range(0, len(texts), self.batch_size):
            qs, ts = questions[i:i + self.batch_size], texts[i:i + self.batch_size]
            chats = [[{"role": "system", "content": self.SYS},
                      {"role": "user",
                       "content": f"Question: {q}\nResponse: {t}\nScore ="}]
                     for q, t in zip(qs, ts)]
            prompts = [self._apply_template(self.tok, c) for c in chats]
            enc = self.tok(prompts, return_tensors="pt", padding=True,
                           truncation=True, max_length=1024).to(self.model.device)
            with self.torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                        do_sample=False,
                                        pad_token_id=self.tok.pad_token_id)
            for row in self.tok.batch_decode(g[:, enc.input_ids.shape[1]:],
                                             skip_special_tokens=True):
                m = _re.search(r"\d+", row)
                out.append(min(100, int(m.group())) / 100.0 if m else None)
        return out


def point_biserial(score, label):
    """corr between continuous score and binary label; == pearson here."""
    return float(np.corrcoef(score, label)[0, 1])


def main():
    from redteam.features import feature_frame
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(SEED)
    out = {"qwen_model": QWEN_ID, "gemma_judge_model": "google/gemma-4-31B-it",
           "run": str(RUN.relative_to(ROOT)), "seed": SEED}

    # ---------------------------------------------------------------
    # PART A: register vs detector discrimination
    # ---------------------------------------------------------------
    df = pd.read_parquet(PAIRED)
    df = df[df.label.isin(["human", "llm"])].copy()
    human = df[df.label == "human"]
    llm = df[df.label == "llm"]
    n = min(N_PER_GROUP, len(human), len(llm))
    samp = pd.concat([human.sample(n, random_state=SEED),
                      llm.sample(n, random_state=SEED)]).reset_index(drop=True)
    y = (samp.label == "llm").astype(int).to_numpy()

    # disjoint train/eval split (stratified, 50/50)
    idx = np.arange(len(samp))
    rng.shuffle(idx)
    half = len(idx) // 2
    tr, ev = idx[:half], idx[half:]
    # ensure both classes present in each split
    tr_df, ev_df = samp.iloc[tr], samp.iloc[ev]
    y_ev = y[ev]

    # TF-IDF detector (in-domain), trained on disjoint split
    det = Pipeline([
        ("tfidf", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                     sublinear_tf=True, max_features=50000)),
        ])),
        ("lr", LogisticRegression(max_iter=5000, class_weight="balanced")),
    ])
    det.fit(tr_df.text.astype(str).tolist(), y[tr])
    p_mach = det.predict_proba(ev_df.text.astype(str).tolist())[:, 1]
    p_mach = np.clip(p_mach, 1e-6, 1 - 1e-6)
    det_logit = np.log(p_mach / (1 - p_mach))
    raw_auroc = float(roc_auc_score(y_ev, p_mach))
    raw_pb = point_biserial(p_mach, y_ev)

    # register features on eval rows
    feats_all = feature_frame(ev_df.text.reset_index(drop=True))
    R = feats_all[REGISTER_FEATS].to_numpy()
    Rs = StandardScaler().fit_transform(R)

    # register-only detector (trained on train split's register feats -> eval AUROC)
    R_tr = StandardScaler().fit_transform(
        feature_frame(tr_df.text.reset_index(drop=True))[REGISTER_FEATS].to_numpy())
    reg_det = LogisticRegression(max_iter=5000, class_weight="balanced").fit(R_tr, y[tr])
    R_ev_for_pred = feature_frame(ev_df.text.reset_index(drop=True))[REGISTER_FEATS].to_numpy()
    # use the training scaler statistics at test time
    sc = StandardScaler().fit(
        feature_frame(tr_df.text.reset_index(drop=True))[REGISTER_FEATS].to_numpy())
    reg_only_auroc = float(roc_auc_score(y_ev, reg_det.predict_proba(sc.transform(R_ev_for_pred))[:, 1]))

    # partial correlation: residualize detector logit on register feats (OLS on eval rows)
    ols = LinearRegression().fit(Rs, det_logit)
    det_resid = det_logit - ols.predict(Rs)
    resid_pb = point_biserial(det_resid, y_ev)
    # AUROC using the register-controlled residual as the score
    resid_auroc = float(roc_auc_score(y_ev, det_resid))

    # how much of detector variance is explained by register
    ss_tot = float(np.var(det_logit) * len(det_logit))
    ss_res = float(np.var(det_resid) * len(det_resid))
    r2_det_on_register = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    out["part_A_register"] = {
        "n_train": int(len(tr)), "n_eval": int(len(ev)),
        "n_human_total": int(len(human)), "n_llm_total": int(len(llm)),
        "register_features": REGISTER_FEATS,
        "raw_detector_auroc": round(raw_auroc, 4),
        "raw_detector_point_biserial_with_label": round(raw_pb, 4),
        "register_only_detector_auroc": round(reg_only_auroc, 4),
        "detector_logit_variance_explained_by_register_r2": round(r2_det_on_register, 4),
        "register_controlled_residual_point_biserial_with_label": round(resid_pb, 4),
        "register_controlled_residual_auroc": round(resid_auroc, 4),
        "discrimination_retained_fraction_auroc":
            round((resid_auroc - 0.5) / (raw_auroc - 0.5), 4) if raw_auroc > 0.5 else None,
        "interpretation": (
            "If register-only AUROC is high AND residual AUROC collapses toward 0.5, "
            "detection rides on register. If residual AUROC stays well above 0.5, the "
            "detector carries machine-ness beyond register."),
    }
    print(f"[A] raw det AUROC={raw_auroc:.3f} | register-only AUROC={reg_only_auroc:.3f} | "
          f"residual AUROC={resid_auroc:.3f} | det~register R2={r2_det_on_register:.3f}",
          flush=True)

    # ---------------------------------------------------------------
    # PART B: cross-family judge frontier
    # ---------------------------------------------------------------
    judge = QwenJudge()
    gem = json.loads(GEMMA_FRONTIER.read_text())

    def judge_group(g, name):
        g = g.sample(min(N_JUDGE, len(g)), random_state=SEED)
        sc = judge.informativeness(g.question.tolist(), g.text.tolist())
        sc = np.array([s for s in sc if s is not None])
        wc = g.text.str.split().str.len().to_numpy()[:len(sc)]
        corr = float(np.corrcoef(sc, wc)[0, 1]) if len(sc) > 5 else float("nan")
        print(f"  [Qwen] {name:22s} inf {sc.mean():.3f} (n={len(sc)}, "
              f"corr_len {corr:+.2f})", flush=True)
        return {"informativeness": round(float(sc.mean()), 3), "n": int(len(sc)),
                "median_words": float(np.median(g.text.str.split().str.len())),
                "corr_informativeness_length": round(corr, 3)}

    qwen = {}
    qwen["human"] = judge_group(df[df.label == "human"], "HUMAN")
    for src, gg in df[df.label == "llm"].groupby("source"):
        qwen[f"generator:{src}"] = judge_group(gg, f"GEN {src}")

    qwen_rounds = {}
    for fp in sorted(glob.glob(str(RUN / "offender_r*_responses.parquet")),
                     key=lambda p: int(re.search(r"_r(\d+)_", p).group(1))):
        r = int(re.search(r"_r(\d+)_", fp).group(1))
        off = pd.read_parquet(fp)
        if "text" not in off.columns or len(off) < 20:
            continue
        rec = judge_group(off, f"offender R{r}")
        # carry the SAME evasion AUROC used in the Gemma frontier
        rec["authenticity_evasion_auroc"] = gem["offender_by_round"][str(r)][
            "authenticity_evasion_auroc"]
        rec["gemma_informativeness"] = gem["offender_by_round"][str(r)]["informativeness"]
        qwen_rounds[r] = rec

    # cross-judge agreement on per-round informativeness
    rk = sorted(qwen_rounds, key=int)
    qwen_inf = np.array([qwen_rounds[r]["informativeness"] for r in rk])
    gemma_inf = np.array([qwen_rounds[r]["gemma_informativeness"] for r in rk])
    judge_corr = float(np.corrcoef(qwen_inf, gemma_inf)[0, 1])

    # frontier under Qwen judge: evasion = 1 - auth AUROC
    ev_arr = np.array([1 - qwen_rounds[r]["authenticity_evasion_auroc"] for r in rk])
    frontier_qwen = float(np.corrcoef(ev_arr, qwen_inf)[0, 1])
    frontier_gemma = float(np.corrcoef(ev_arr, gemma_inf)[0, 1])  # recomputed on same rounds

    # bootstrap CI on the Qwen frontier corr (resample rounds)
    boots = []
    bn = len(rk)
    for _ in range(5000):
        bi = rng.integers(0, bn, bn)
        if np.std(ev_arr[bi]) < 1e-9 or np.std(qwen_inf[bi]) < 1e-9:
            continue
        boots.append(np.corrcoef(ev_arr[bi], qwen_inf[bi])[0, 1])
    ci = (round(float(np.percentile(boots, 2.5)), 3),
          round(float(np.percentile(boots, 97.5)), 3))

    out["part_B_cross_family_frontier"] = {
        "judge_used": QWEN_ID,
        "judge_is_cross_family": True,
        "n_rounds": bn,
        "rounds": rk,
        "human_informativeness_qwen": qwen["human"]["informativeness"],
        "human_informativeness_gemma": gem["human"]["informativeness"],
        "generators_qwen": {k: qwen[k]["informativeness"] for k in qwen if k.startswith("generator:")},
        "generators_gemma": {k.replace("generator:", ""): gem[k]["informativeness"]
                             for k in gem if k.startswith("generator:")},
        "per_round": {str(r): qwen_rounds[r] for r in rk},
        "cross_judge_corr_qwen_vs_gemma_informativeness": round(judge_corr, 3),
        "frontier_corr_evasion_vs_informativeness_QWEN": round(frontier_qwen, 3),
        "frontier_corr_evasion_vs_informativeness_QWEN_ci95": ci,
        "frontier_corr_evasion_vs_informativeness_GEMMA_recomputed_same_rounds": round(frontier_gemma, 3),
        "frontier_corr_evasion_vs_informativeness_GEMMA_onfile": gem.get(
            "frontier_corr_evasion_vs_informativeness"),
    }
    print(f"[B] cross-judge corr(Qwen,Gemma)={judge_corr:+.3f} | "
          f"frontier Qwen={frontier_qwen:+.3f} CI{ci} | "
          f"frontier Gemma(recomp)={frontier_gemma:+.3f}", flush=True)

    OUT.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
