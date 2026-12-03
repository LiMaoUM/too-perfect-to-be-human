#!/usr/bin/env python3
"""R1b: re-report joint-defense (B) on OPERATIONAL metrics, not AUROC.

Reviewer flagged a "metric inconsistency": (B) was reported as an AUROC floor,
but the paper itself argues AUROC is the wrong operating metric. This script
re-reports (B) on operational metrics:
  - short_tpr_at_1fpr (TPR @ 1% FPR on the short-text slice, the hard regime)
  - tpr_at_1fpr (overall)
  - precision at realistic bot base rates (5/10/20%), derived from TPR @ 1% FPR.

For each coevolution round r>=1 we have a pre_harden (offender has just evaded
the current defender) and post_harden (defender retrained on the new attacks)
measurement. We aggregate mean +/- sd across 3 seeds, separately for the pre-
and post-harden states, and then reconcile against the AUROC-floor narrative.

Precision model: by construction the threshold is set at FPR = 0.01, so
    precision = TPR*pi / (TPR*pi + 0.01*(1 - pi))
where pi is the bot base rate (prevalence) and TPR is TPR@1%FPR.
"""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEEDS = ["coevolve_joint_e4b", "coevolve_joint_e4b_s1", "coevolve_joint_e4b_s2"]
BASE_RATES = [0.05, 0.10, 0.20]
FPR = 0.01  # threshold set at 1% FPR by construction


def precision_at_prevalence(tpr: float, pi: float, fpr: float = FPR) -> float:
    num = tpr * pi
    den = tpr * pi + fpr * (1.0 - pi)
    return num / den if den > 0 else 0.0


def mean_sd(xs):
    xs = list(xs)
    m = st.mean(xs)
    s = st.pstdev(xs) if len(xs) < 2 else st.stdev(xs)
    return m, s


def collect():
    """Return per-(seed,round) records for pre and post harden."""
    recs = {"pre_harden": [], "post_harden": []}
    for seed in SEEDS:
        hist = json.loads((ROOT / "artifacts" / seed / "history.json").read_text())
        for r in hist:
            if r.get("round", 0) < 1:
                continue
            for phase in ("pre_harden", "post_harden"):
                d = r[phase]
                recs[phase].append(
                    {
                        "seed": seed,
                        "round": r["round"],
                        "short_tpr_at_1fpr": d["short_tpr_at_1fpr"],
                        "tpr_at_1fpr": d["tpr_at_1fpr"],
                        "short_auroc": d["short_auroc"],
                        "auroc": d["auroc"],
                    }
                )
    return recs


def summarize(recs):
    out = {}
    for phase, rows in recs.items():
        short_tprs = [x["short_tpr_at_1fpr"] for x in rows]
        tprs = [x["tpr_at_1fpr"] for x in rows]
        aurocs = [x["auroc"] for x in rows]
        short_aurocs = [x["short_auroc"] for x in rows]

        m_short_tpr, s_short_tpr = mean_sd(short_tprs)
        m_tpr, s_tpr = mean_sd(tprs)
        m_auroc, s_auroc = mean_sd(aurocs)
        m_short_auroc, s_short_auroc = mean_sd(short_aurocs)

        # Precision computed two ways:
        #  (a) from the mean TPR (operating-point summary)
        #  (b) per-measurement then averaged (distribution of precision across measurements)
        prec_from_mean = {
            f"{int(pi*100)}pct": precision_at_prevalence(m_tpr, pi) for pi in BASE_RATES
        }
        prec_avg = {}
        for pi in BASE_RATES:
            per = [precision_at_prevalence(x["tpr_at_1fpr"], pi) for x in rows]
            pm, ps = mean_sd(per)
            prec_avg[f"{int(pi*100)}pct"] = {"mean": pm, "sd": ps}

        out[phase] = {
            "n_measurements": len(rows),
            "short_tpr_at_1fpr": {"mean": m_short_tpr, "sd": s_short_tpr},
            "tpr_at_1fpr": {"mean": m_tpr, "sd": s_tpr},
            "auroc": {"mean": m_auroc, "sd": s_auroc},
            "short_auroc": {"mean": m_short_auroc, "sd": s_short_auroc},
            "precision_at_baserate_from_mean_tpr": prec_from_mean,
            "precision_at_baserate_per_measurement_avg": prec_avg,
            "frac_measurements_short_tpr_below_0.05": sum(
                1 for x in rows if x["short_tpr_at_1fpr"] < 0.05
            )
            / len(rows),
        }
    return out


def main():
    recs = collect()
    summary = summarize(recs)

    pre = summary["pre_harden"]
    post = summary["post_harden"]

    # Does the AUROC floor translate into operational gain?
    # The AUROC floor narrative: even after the offender evades, AUROC stays high.
    # Operational truth: at the moment of evasion (pre_harden) TPR@1%FPR collapses
    # toward 0 despite a non-trivial AUROC; only after re-hardening does TPR recover.
    conclusion = (
        "(B)'s AUROC 'floor' does NOT correspond to a standing operational floor: "
        "at the point of successful evasion (pre-harden) TPR@1%FPR collapses to "
        f"{pre['short_tpr_at_1fpr']['mean']*100:.1f}% short / "
        f"{pre['tpr_at_1fpr']['mean']*100:.1f}% overall "
        "(precision @10% prevalence "
        f"~{pre['precision_at_baserate_from_mean_tpr']['10pct']*100:.0f}%), "
        "so the defender is operationally blind to fresh attacks; the joint defense "
        "only delivers operational value AFTER re-hardening, where short-TPR@1%FPR "
        f"recovers to {post['short_tpr_at_1fpr']['mean']*100:.1f}% "
        f"(+/-{post['short_tpr_at_1fpr']['sd']*100:.1f}) and precision @10% prevalence "
        f"reaches ~{post['precision_at_baserate_from_mean_tpr']['10pct']*100:.0f}% -- "
        "i.e. the gain is reactive (catch-up after retraining), not a continuous floor."
    )

    result = {
        "description": "Joint defense (B) re-reported on operational metrics (TPR@1%FPR, "
        "precision at bot base rates) instead of AUROC floor.",
        "seeds": SEEDS,
        "fpr_operating_point": FPR,
        "base_rates": BASE_RATES,
        "precision_formula": "TPR*pi / (TPR*pi + 0.01*(1-pi))",
        "summary": summary,
        "conclusion": conclusion,
        "raw_per_measurement": recs,
    }

    out_path = ROOT / "results" / "R1b_jointops.json"
    out_path.write_text(json.dumps(result, indent=2))

    # Compact console table
    def fmt(m, s):
        return f"{m*100:5.1f}% +/- {s*100:4.1f}"

    print("Joint defense (B) -- operational re-report (3 seeds, 5 rounds each)")
    print(f"{'phase':<12} {'short-TPR@1%FPR':>18} {'TPR@1%FPR':>16} "
          f"{'prec@10%':>10} {'AUROC':>14}")
    for phase in ("pre_harden", "post_harden"):
        x = summary[phase]
        print(
            f"{phase:<12} "
            f"{fmt(x['short_tpr_at_1fpr']['mean'], x['short_tpr_at_1fpr']['sd']):>18} "
            f"{fmt(x['tpr_at_1fpr']['mean'], x['tpr_at_1fpr']['sd']):>16} "
            f"{x['precision_at_baserate_from_mean_tpr']['10pct']*100:8.1f}% "
            f"{fmt(x['auroc']['mean'], x['auroc']['sd']):>14}"
        )
    print()
    print("Precision at base rates (from mean overall TPR@1%FPR):")
    for phase in ("pre_harden", "post_harden"):
        p = summary[phase]["precision_at_baserate_from_mean_tpr"]
        print(f"  {phase:<12} 5%={p['5pct']*100:5.1f}%  "
              f"10%={p['10pct']*100:5.1f}%  20%={p['20pct']*100:5.1f}%")
    print()
    print("CONCLUSION:")
    print(" ", conclusion)
    print()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
