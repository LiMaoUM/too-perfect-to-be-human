"""Consolidate K-round co-evolution runs into a per-round table for the paper.

Reads each artifacts/coevolve_*/history.json and emits:
  results/T7_coevolve.csv
  paper/tab_coevolve.tex
  paper/coev_macros.tex  (\\coevRoneEvasion, \\coevRtwoEvasion, \\coevHardened, \\coevDefBase)

Story: with a language-aware encoder-LLM defender in the reward + strong KL, the
offender produces GENUINE fluent length-matched evasion (no reward-hacking), and
the defender hardens each round so evasion gets harder over rounds.

Usage: uv run scripts/pipeline/11_summarize_coevolve.py
"""
import json
from pathlib import Path

import pandas as pd

RUNS = [("artifacts/coevolve_qwen4b", "Qwen3-4B"),
        ("artifacts/coevolve_qwen8b", "Qwen3-8B")]


def main():
    rows = []
    for d, label in RUNS:
        hp = Path(d) / "history.json"
        if not hp.exists():
            continue
        h = json.loads(hp.read_text())
        base = next((r["defender_auroc_on_generators"] for r in h if r["round"] == 0), float("nan"))
        for r in h:
            if r["round"] == 0:
                continue
            dg = r.get("diagnostics", {})
            rows.append({
                "offender": label, "round": r["round"],
                "defender_base_auroc": round(base, 3),
                "evasion_auroc": round(r["offender_evasion_auroc"], 3),
                "heldout_evasion_auroc": round(r["heldout_evasion_auroc"], 3),
                "hardened_auroc": round(r["defender_hardened_auroc"], 3),
                "offender_median_words": round(dg.get("median_words", float("nan")), 0),
                "offender_distinct2": round(dg.get("distinct2", float("nan")), 3),
            })
    if not rows:
        print("no co-evolution runs found")
        return
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/T7_coevolve.csv", index=False)
    print(df.to_string(index=False))

    P = Path("paper"); P.mkdir(exist_ok=True)
    lines = ["\\begin{tabular}{llrrrrr}", "\\toprule",
             "offender & round & def.\\ base & evasion & held-out & hardened & offender words \\\\",
             "\\midrule"]
    for _, r in df.iterrows():
        lines.append(f"{r['offender']} & {r['round']} & {r['defender_base_auroc']:.3f} & "
                     f"{r['evasion_auroc']:.3f} & {r['heldout_evasion_auroc']:.3f} & "
                     f"{r['hardened_auroc']:.3f} & {r['offender_median_words']:.0f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (P / "tab_coevolve.tex").write_text("\n".join(lines) + "\n")

    # macros from the primary (4B) run
    q4 = df[df.offender == "Qwen3-4B"]
    def cell(rnd, col, default="\\TBD"):
        s = q4[q4["round"] == rnd]
        return f"{s[col].iloc[0]:.3f}" if len(s) else default
    macros = [
        f"\\newcommand{{\\coevDefBase}}{{{q4['defender_base_auroc'].iloc[0]:.3f}}}" if len(q4) else "\\newcommand{\\coevDefBase}{\\TBD}",
        f"\\newcommand{{\\coevRoneEvasion}}{{{cell(1,'evasion_auroc')}}}",
        f"\\newcommand{{\\coevRtwoEvasion}}{{{cell(2,'evasion_auroc')}}}",
        f"\\newcommand{{\\coevRoneHardened}}{{{cell(1,'hardened_auroc')}}}",
        f"\\newcommand{{\\coevRtwoHardened}}{{{cell(2,'hardened_auroc')}}}",
    ]
    (P / "coev_macros.tex").write_text("\n".join(macros) + "\n")
    print("\nwrote results/T7_coevolve.csv, paper/tab_coevolve.tex, paper/coev_macros.tex")


if __name__ == "__main__":
    main()
