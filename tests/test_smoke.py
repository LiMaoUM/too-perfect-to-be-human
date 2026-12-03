"""CPU-only smoke tests — no model downloads, no GPU. Exercise the data path,
persona construction, defender training, reward math, eval, and the quick loop
on a tiny synthetic corpus. These prove the plumbing; they are NOT results.
"""

import numpy as np
import pandas as pd

from redteam.defender import DefenderEnsemble, StylometricDefender, TfidfDefender
from redteam.eval import evaluate_defender_logo, null_condition, score_table
from redteam.features import word_count
from redteam.loop import run_loop
from redteam.personas import build_generation_prompt, build_persona
from redteam.reward import CompositeReward


def _toy(n=120, seed=0):
    rng = np.random.default_rng(seed)
    human_bits = ["idk really", "my back hurts sometimes but im ok", "good i guess",
                  "i eat healthy and walk a lot", "not great, stressed at work lately"]
    llm_bits = ["I would describe my health as generally good, owing to regular exercise.",
                "My overall wellbeing is satisfactory, reflecting balanced habits and care.",
                "I consider myself reasonably healthy, given my active and mindful lifestyle."]
    rows = []
    gens = ["modelA", "modelB", "modelC"]
    for i in range(n):
        h = rng.choice(human_bits) + (" " + rng.choice(human_bits) if i % 2 else "")
        rows.append(dict(text=h, label="human", source="human", corpus="toy",
                         item_id="srh_probe", question="why?", language="en",
                         persona_json='{"age":40,"sex":"female"}', n_words=word_count(h)))
        l = rng.choice(llm_bits) + (" " + rng.choice(llm_bits) if i % 3 else "")
        rows.append(dict(text=l, label="llm", source=gens[i % 3], corpus="toy",
                         item_id="srh_probe", question="why?", language="en",
                         persona_json='{"age":40,"sex":"female"}', n_words=word_count(l)))
    return pd.DataFrame(rows)


def test_persona_and_prompt():
    p = build_persona('{"age":35,"sex":"female","country":"Germany","education":"higher education"}')
    assert "35" in p and "female" in p and "Germany" in p
    msgs = build_generation_prompt("Why do you say that?", p, 12, "en")
    assert msgs[0]["role"] == "system" and "survey" in msgs[1]["content"].lower()
    assert "12 words" in msgs[1]["content"]


def test_defenders_learn_signal():
    df = _toy()
    for D in (StylometricDefender, TfidfDefender):
        det = D().fit(df.text, df.label)
        p = det.predict_proba(df.text)
        auc = score_table(df.assign(score=p), "score")
        overall = auc[auc.bucket == "overall"].auroc.iloc[0]
        assert overall > 0.8, f"{D.__name__} overall AUROC {overall}"


def test_ensemble_and_reward_math():
    df = _toy()
    ens = DefenderEnsemble([StylometricDefender().fit(df.text, df.label),
                            TfidfDefender().fit(df.text, df.label)], [0.5, 0.5])
    p = ens.predict_proba(df.text.tolist())
    assert ((p >= 0) & (p <= 1)).all()
    # reward without embedder: standardized R_det only
    reward = CompositeReward(ens, embedder=None, alpha=1.0, beta=0.0)
    r = reward(df.text.tolist())
    assert len(r) == len(df) and abs(r.mean()) < 1e-6  # z-scored => mean ~0
    # human rows should earn higher reward (look human) than llm rows on average
    rh = r[(df.label == "human").to_numpy()].mean()
    rl = r[(df.label == "llm").to_numpy()].mean()
    assert rh > rl


def test_logo_eval():
    df = _toy()
    res = evaluate_defender_logo(df, lambda: StylometricDefender())
    assert set(res["per_generator"]) == {"modelA", "modelB", "modelC"}
    assert 0 <= res["worst_case_short_auroc"] <= 1


def test_null_condition():
    nc = null_condition(0.70, 0.85, margin=0.02)  # RL evades more (lower AUROC)
    assert nc["central_bet_supported"]
    nc2 = null_condition(0.84, 0.85, margin=0.02)
    assert not nc2["central_bet_supported"]


def test_quick_loop_runs():
    df = _toy()
    res = run_loop(df, K=1, mode="quick", out_dir="artifacts/test_loop")
    assert res["rounds"] == 1
    assert any(h["phase"] == "adversarial" for h in res["history"])
