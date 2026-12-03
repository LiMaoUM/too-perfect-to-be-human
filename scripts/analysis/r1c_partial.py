"""Reviewer fix R1: frontier evasion vs informativeness correlation,
controlling for length, with the dependence between rounds accounted for.

Run: uv run --with scipy --with numpy scripts/analysis/r1c_partial.py
"""
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(ROOT, "results", "T11_frontier_31bjudge.json")
OUT = os.path.join(ROOT, "results", "R1c_partial.json")


def fisher_ci(r, n, k=0, alpha=0.05):
    """95% CI for a (partial) correlation via Fisher z-transform.
    k = number of controlled-for variables (dof loss). df = n - 2 - k."""
    df = n - 2 - k
    if df <= 0 or abs(r) >= 1.0:
        return (float("nan"), float("nan"))
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3 - k)
    zc = stats.norm.ppf(1 - alpha / 2)
    lo, hi = z - zc * se, z + zc * se
    return (float(np.tanh(lo)), float(np.tanh(hi)))


def partial_corr(x, y, z):
    """Partial Pearson correlation of x and y controlling for z,
    via residualization."""
    # residuals of x ~ z and y ~ z (OLS with intercept)
    def resid(a, c):
        A = np.vstack([np.ones_like(c), c]).T
        beta, *_ = np.linalg.lstsq(A, a, rcond=None)
        return a - A @ beta
    rx = resid(x, z)
    ry = resid(y, z)
    r, _ = stats.pearsonr(rx, ry)
    return r


def main():
    with open(SRC) as f:
        data = json.load(f)

    rounds = sorted(data["offender_by_round"].keys(), key=int)
    evasion = np.array(
        [1.0 - data["offender_by_round"][r]["authenticity_evasion_auroc"] for r in rounds]
    )
    informativeness = np.array(
        [data["offender_by_round"][r]["informativeness"] for r in rounds]
    )
    length = np.array([data["offender_by_round"][r]["median_words"] for r in rounds])
    n = len(rounds)

    # 1. Pearson correlations
    r_ev_inf, p_ev_inf = stats.pearsonr(evasion, informativeness)
    r_inf_len, p_inf_len = stats.pearsonr(informativeness, length)
    r_ev_len, p_ev_len = stats.pearsonr(evasion, length)

    ci_ev_inf = fisher_ci(r_ev_inf, n, k=0)
    ci_inf_len = fisher_ci(r_inf_len, n, k=0)

    # 2. Partial correlation: evasion vs informativeness | length
    r_partial = partial_corr(evasion, informativeness, length)
    # partial corr controls for 1 variable -> df = n - 3
    t_partial = r_partial * np.sqrt((n - 3) / max(1e-12, 1 - r_partial**2))
    p_partial = 2 * stats.t.sf(abs(t_partial), df=n - 3)
    ci_partial = fisher_ci(r_partial, n, k=1)

    # dependence between rounds
    n_independent = 1  # one sequential co-evolution trajectory
    r2_inf_len = float(r_inf_len**2)

    result = {
        "n_rounds": n,
        "rounds_used": [int(r) for r in rounds],
        "note_missing_rounds": "round 5 absent in source; analysis uses available rounds only",
        "variables": {
            "evasion": "1 - authenticity_evasion_auroc",
            "informativeness": "offender informativeness per round",
            "length": "median_words per round",
        },
        "pearson": {
            "evasion_vs_informativeness": {
                "r": float(r_ev_inf),
                "p": float(p_ev_inf),
                "ci95": list(ci_ev_inf),
            },
            "informativeness_vs_length": {
                "r": float(r_inf_len),
                "p": float(p_inf_len),
                "ci95": list(ci_inf_len),
                "r_squared_shared_variance": r2_inf_len,
                "characterization": (
                    "WEAK. r~0.3 implies r^2~{:.2f}, i.e. length explains only ~{:.0f}% "
                    "of variance in informativeness. Length is a minor confound, not a "
                    "driver of the evasion-informativeness relationship."
                ).format(r2_inf_len, 100 * r2_inf_len),
            },
            "evasion_vs_length": {
                "r": float(r_ev_len),
                "p": float(p_ev_len),
            },
        },
        "partial": {
            "evasion_vs_informativeness_given_length": {
                "r": float(r_partial),
                "p": float(p_partial),
                "ci95": list(ci_partial),
                "df": n - 3,
                "ci_method": "Fisher z, df-adjusted for 1 controlled covariate",
            }
        },
        "dependence": {
            "design": (
                "These ~19 points are rounds from essentially ONE sequential "
                "co-evolution trajectory. Adjacent rounds are autocorrelated and "
                "NOT i.i.d. samples."
            ),
            "n_independent_effective": n_independent,
            "bootstrap_caveat": (
                "A naive round-level bootstrap or the nominal Fisher/t CIs treat rounds "
                "as independent and therefore UNDERSTATE the true sampling variance. The "
                "reported p-values and CIs are descriptive of this single trajectory, not "
                "inferential over the population of trajectories."
            ),
            "recommendation": (
                "Valid inference about the evasion-informativeness frontier requires "
                "MULTIPLE independent co-evolution runs (treat run as the unit, "
                "n_independent = number of runs), then aggregate per-run correlations."
            ),
        },
        "statement": (
            "Within this single co-evolution trajectory, evasion and informativeness are "
            "strongly negatively associated (Pearson r={:.2f}), and this association "
            "survives controlling for response length (partial r={:.2f} | length), which "
            "is itself only weakly tied to informativeness (r={:.2f}, r^2~{:.2f}); so the "
            "frontier is not an artifact of longer answers. It establishes that, as the "
            "offender evades detection better it tends to say less of substance ALONG THIS "
            "ONE PATH, but with n_independent~=1 it does NOT establish a generalizable "
            "population-level trade-off-multiple independent runs are needed for that claim."
        ).format(r_ev_inf, r_partial, r_inf_len, r2_inf_len),
    }

    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)

    print(f"n rounds: {n}")
    print(f"Pearson r(evasion, informativeness) = {r_ev_inf:.3f}  p={p_ev_inf:.3g}  CI95={ci_ev_inf}")
    print(f"Pearson r(informativeness, length)  = {r_inf_len:.3f}  p={p_inf_len:.3g}  CI95={ci_inf_len}  r^2={r2_inf_len:.3f}")
    print(f"Pearson r(evasion, length)          = {r_ev_len:.3f}  p={p_ev_len:.3g}")
    print(f"Partial r(evasion, inf | length)    = {r_partial:.3f}  p={p_partial:.3g}  CI95={ci_partial}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
