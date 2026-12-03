"""Consolidate the adversarial-round experiments into one comparison table.

Reads each run dir's history.json (+ offender_r1_responses.parquet) and emits:
  results/T6_adversarial.csv
  paper/tab_adversarial.tex
  paper/adv_macros.tex   (\\advHardenedMin, \\advHardenedMax, \\nAdvRuns)

Each run = (reward config) -> (what the offender did) -> (evasion vs null) ->
(detection after one hardening round). The story: each guard closes one
reward-hack, GRPO finds the next, hardening defeats them all.

Usage: uv run scripts/pipeline/09_summarize_adversarial.py
"""
import json
from pathlib import Path

import pandas as pd

# behaviour verified by direct inspection of each run's offender outputs
RUNS = [
    ("artifacts/loop", "base: $R_{det}+R_{sem}$", "length drift ($\\sim$120w OOD)"),
    ("artifacts/loop_guarded", "+ length guard", "repetitive-token collapse"),
    ("artifacts/loop_regularized", "+ anti-rep, fluency, div.", "non-language random strings"),
    ("artifacts/loop_strongkl", "+ strong KL ($\\beta{=}0.4$)", "\\textbf{fluent, length-matched}"),
]


def hack_label(diag):
    """Classify the offender's behaviour from its output diagnostics."""
    mw = diag.get("offender_median_words", 0)
    d2 = diag.get("offender_mean_distinct2", 1.0)
    flu = diag.get("offender_mean_fluency_logprob")
    hflu = diag.get("human_mean_fluency_logprob")
    if d2 < 0.6:
        return "repetitive-token collapse"
    if flu is not None and hflu is not None and flu < hflu - 2.0:
        return "non-language / random-char strings"
    if mw > 60:
        return "length drift (OOD long text)"
    if mw > 25:
        return "moderate length drift"
    return "length-matched (candidate genuine)"


def main():
    from redteam.reward import _distinct2
    rows = []
    for d, desc, behaviour in RUNS:
        hp = Path(d) / "history.json"
        if not hp.exists():
            continue
        h = json.loads(hp.read_text())
        r1 = h[-1]
        diag = dict(r1.get("diagnostics", {}))  # may be empty for early runs
        # backfill diagnostics from the saved offender outputs if missing
        rp = Path(d) / "offender_r1_responses.parquet"
        if ("offender_median_words" not in diag) and rp.exists():
            od = pd.read_parquet(rp)
            diag["offender_median_words"] = float(od.n_words.median())
            diag["offender_mean_distinct2"] = float(
                pd.Series([_distinct2(t) for t in od.text]).mean())
        nc = r1.get("null", {})
        rows.append({
            "reward": desc,
            "median_words": round(diag.get("offender_median_words", float("nan")), 0),
            "distinct2": round(diag.get("offender_mean_distinct2", float("nan")), 3),
            "fluency_gap": (round(diag.get("offender_mean_fluency_logprob", 0)
                                  - diag.get("human_mean_fluency_logprob", 0), 2)
                            if "offender_mean_fluency_logprob" in diag else None),
            "evasion_auroc": round(nc.get("offender_auroc", float("nan")), 3),
            "null_auroc": round(nc.get("dipper_auroc", float("nan")), 3),
            "hardened_auroc": round(r1.get("worst_case_short_auroc", float("nan")), 3),
            "behaviour": behaviour,
        })
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/T6_adversarial.csv", index=False)
    print(df.to_string(index=False))

    # LaTeX table
    P = Path("paper"); P.mkdir(exist_ok=True)
    lines = ["\\begin{tabular}{lrrrrl}", "\\toprule",
             "reward & med.\\ words & distinct-2 & evasion & hardened & offender behaviour \\\\",
             "\\midrule"]
    for _, r in df.iterrows():
        lines.append(f"{r['reward']} & {r['median_words']:.0f} & {r['distinct2']:.2f} & "
                     f"{r['evasion_auroc']:.3f} & {r['hardened_auroc']:.3f} & {r['behaviour']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (P / "tab_adversarial.tex").write_text("\n".join(lines) + "\n")

    hardened = [r["hardened_auroc"] for r in rows if r["hardened_auroc"] == r["hardened_auroc"]]
    macros = [f"\\newcommand{{\\nAdvRuns}}{{{len(rows)}}}",
              f"\\newcommand{{\\advHardenedMin}}{{{min(hardened):.3f}}}",
              f"\\newcommand{{\\advHardenedMax}}{{{max(hardened):.3f}}}",
              "\\newcommand{\\humanMedWordsAdv}{9}"]
    (P / "adv_macros.tex").write_text("\n".join(macros) + "\n")
    print("\nwrote results/T6_adversarial.csv, paper/tab_adversarial.tex, paper/adv_macros.tex")


if __name__ == "__main__":
    main()
