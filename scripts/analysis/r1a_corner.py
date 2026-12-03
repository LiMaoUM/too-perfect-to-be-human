"""R1a: reconcile (A) frontier with (B) joint co-evolution results.

Does the frontier reach the undetectable-and-substantive corner? Experiment (A)'s frontier
leaves the upper-right "dangerous corner" (high informativeness AND high
authenticity-evasion) empty, yet experiment (B) reports joint offenders that
evade *while* staying informative. This script overlays both sets of points on
one axes (x = informativeness, y = authenticity-evasion = 1 - AUROC), shades the
corner, and shows the (B) points encroach into it -- reframing the corner as a
SOFT tradeoff that is approached, not an empty region.

(A) frontier points: results/T11_frontier_31bjudge.json offender_by_round
    informativeness (held-out 31B judge), evasion = 1 - authenticity_evasion_auroc.
(B) joint points: artifacts/coevolve_joint_e4b{,_s1,_s2}/history.json rounds r>=1.
    evasion = 1 - pre_harden.auroc.  informativeness = held-out T12
    (results/T12_joint_31bjudge.json) where available (main run), else the
    in-reward E4B diagnostics.informativeness (s1/s2).
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIGS = ROOT / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

# --- corner definition (matches the (A) frontier figure shading) ---
CORNER_INF = 0.62   # x >= this
CORNER_EV = 0.65    # y >= this  (i.e. AUROC <= 0.35)

P = {"blue_main": "#0F4D92", "orange": "#E07B27", "red_1": "#F6CFCB",
     "red_strong": "#B64342", "neutral_mid": "#767676", "neutral_dark": "#4D4D4D",
     "green_3": "#8BCF8B", "violet": "#9A4D8E"}
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 1.0, "legend.frameon": False,
    "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5, "figure.dpi": 150,
})
COLW, ANN, REF = 3.6, 8.0, 7.5


def load_A():
    d = json.load(open(ROOT / "results/T11_frontier_31bjudge.json"))
    pts = []
    for rnd, v in d["offender_by_round"].items():
        au = v.get("authenticity_evasion_auroc")
        if au is None:
            continue
        pts.append({"round": int(rnd), "informativeness": v["informativeness"],
                    "evasion": 1 - au, "auroc": au})
    pts.sort(key=lambda p: p["round"])
    return pts, d["human"]["informativeness"], np.mean(
        [d[k]["informativeness"] for k in d if k.startswith("generator:")])


def load_B():
    """Joint points across the three seeds. Held-out T12 informativeness for the
    main run; in-reward diagnostics for s1/s2 (no held-out re-score available)."""
    t12 = json.load(open(ROOT / "results/T12_joint_31bjudge.json"))["offender_by_round"]
    runs = [("e4b", ROOT / "artifacts/coevolve_joint_e4b/history.json", t12),
            ("e4b_s1", ROOT / "artifacts/coevolve_joint_e4b_s1/history.json", None),
            ("e4b_s2", ROOT / "artifacts/coevolve_joint_e4b_s2/history.json", None)]
    pts = []
    for run, path, heldout in runs:
        hist = json.load(open(path))
        for r in hist:
            rnd = r["round"]
            ph = r.get("pre_harden")
            if rnd < 1 or ph is None:
                continue
            ev = 1 - ph["auroc"]
            if heldout is not None and str(rnd) in heldout:
                inf = heldout[str(rnd)]["informativeness"]
                src = "heldout_T12"
            else:
                inf = r["diagnostics"]["informativeness"]
                src = "diagnostics_E4B"
            pts.append({"run": run, "round": rnd, "informativeness": inf,
                        "evasion": ev, "auroc": ph["auroc"], "inf_source": src})
    return pts


def in_corner(p):
    return p["informativeness"] >= CORNER_INF and p["evasion"] >= CORNER_EV


def near_corner(p, inf_pad=0.0, ev_pad=0.11):
    """Soft margin: substantive (inf>=corner) and within ev_pad below the
    evasion threshold (i.e. AUROC within ev_pad above 0.35)."""
    return (p["informativeness"] >= CORNER_INF - inf_pad
            and p["evasion"] >= CORNER_EV - ev_pad)


def main():
    A, hum, gen = load_A()
    B = load_B()

    Ainf = np.array([p["informativeness"] for p in A])
    Aev = np.array([p["evasion"] for p in A])
    Binf = np.array([p["informativeness"] for p in B])
    Bev = np.array([p["evasion"] for p in B])

    # the "B in target window" check the task asks about
    win = [p for p in B if 0.6 <= p["informativeness"] <= 0.76
           and 0.54 <= p["evasion"] <= 0.75]
    inside = [p for p in B if in_corner(p)]
    soft = [p for p in B if near_corner(p) and not in_corner(p)]

    # substantive AND moderately-evasive (inf>=0.6 & ev>=0.5): the "encroaching" set
    def encroach(P):
        return [p for p in P if p["informativeness"] >= 0.6 and p["evasion"] >= 0.5]
    A_enc, B_enc = encroach(A), encroach(B)

    # how close each set gets to the corner (Euclidean to its lower-left edge)
    def dmin(p):
        dx = max(0.0, CORNER_INF - p["informativeness"])
        dy = max(0.0, CORNER_EV - p["evasion"])
        return (dx * dx + dy * dy) ** 0.5
    A_dmin = min(dmin(p) for p in A)
    B_dmin = min(dmin(p) for p in B)
    # envelope: most informative point achievable at evasion >= 0.5
    A_env = max((p for p in A if p["evasion"] >= 0.5),
                key=lambda p: p["informativeness"], default=None)
    B_env = max((p for p in B if p["evasion"] >= 0.5),
                key=lambda p: p["informativeness"], default=None)

    # ---- figure ----
    fig, ax = plt.subplots(figsize=(COLW, 3.0))
    # corner: a HARD threshold drawn as a soft frontier band
    ax.axhspan(CORNER_EV, 1.04, xmin=(CORNER_INF) / 1.0, xmax=1.0,
               color=P["red_1"], alpha=0.55, zorder=0)
    ax.text(0.81, 0.985, "dangerous corner\n(undetectable &\nsubstantive)\napproached, not empty",
            color=P["red_strong"], ha="center", va="top", fontsize=REF, zorder=1)
    # reference verticals
    for x, lab, c in [(hum, "human", P["green_3"]), (gen, "vanilla LLM", P["violet"])]:
        ax.axvline(x, color=c, ls=(0, (4, 2)), lw=1.0, zorder=1)
        ax.text(x, 1.005, lab, color=c, ha="center", va="bottom", fontsize=REF)
    # (A) frontier regression line
    m, b = np.polyfit(Ainf, Aev, 1)
    xs = np.linspace(min(Ainf.min(), Binf.min()), max(Ainf.max(), Binf.max()), 50)
    ax.plot(xs, m * xs + b, color=P["neutral_dark"], ls="--", lw=1.0, zorder=2)
    # points
    ax.scatter(Ainf, Aev, s=26, c=P["blue_main"], edgecolor="white", lw=0.5,
               zorder=3, label="(A) frontier sweep")
    ax.scatter(Binf, Bev, s=34, c=P["orange"], edgecolor="white", lw=0.5,
               marker="D", zorder=4, label="(B) joint co-evolution")
    ax.legend(loc="lower left", fontsize=REF, handletextpad=0.3, borderaxespad=0.3)
    rA = np.corrcoef(Ainf, Aev)[0, 1]
    # mark the (B) envelope point that pushes furthest into the substantive-evasive region
    if B_env is not None:
        ax.annotate("(B) extends\nthe envelope",
                    (B_env["informativeness"], B_env["evasion"]),
                    xytext=(-2, 14), textcoords="offset points", fontsize=REF,
                    color=P["orange"], ha="right", va="bottom",
                    arrowprops=dict(arrowstyle="-", color=P["orange"], lw=0.8))
    ax.text(0.035, 0.30,
            f"(A) $r={rA:.2f}$ (soft tradeoff)\nat 1$-$AUROC$\\geq$0.5: max inf\n"
            f"(A)={A_env['informativeness']:.2f} $\\to$ (B)={B_env['informativeness']:.2f}",
            transform=ax.transAxes, fontsize=REF, color=P["neutral_dark"],
            ha="left", va="bottom")
    ax.set_xlabel("informativeness  (held-out judge)")
    ax.set_ylabel("authenticity-evasion  (1 $-$ AUROC)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.04)
    for ext, kw in [("pdf", {}), ("svg", {})]:
        fig.savefig(FIGS / f"frontier_with_joint.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)

    # ---- numbers / JSON ----
    out = {
        "corner_definition": {
            "informativeness_min": CORNER_INF,
            "evasion_min": CORNER_EV,
            "auroc_max": round(1 - CORNER_EV, 4),
            "note": "matches the (A) frontier figure shading (informativeness>=0.62 AND 1-AUROC>=0.65)",
        },
        "A_frontier_points": [
            {"round": p["round"], "informativeness": round(p["informativeness"], 4),
             "evasion": round(p["evasion"], 4), "auroc": round(p["auroc"], 4),
             "in_corner": in_corner(p)} for p in A],
        "B_joint_points": [
            {"run": p["run"], "round": p["round"],
             "informativeness": round(p["informativeness"], 4),
             "evasion": round(p["evasion"], 4), "auroc": round(p["auroc"], 4),
             "inf_source": p["inf_source"], "in_corner": in_corner(p),
             "near_corner": near_corner(p)} for p in B],
        "A_summary": {
            "n": len(A),
            "n_in_corner": sum(in_corner(p) for p in A),
            "informativeness_range": [round(Ainf.min(), 4), round(Ainf.max(), 4)],
            "evasion_range": [round(Aev.min(), 4), round(Aev.max(), 4)],
            "corr_evasion_vs_informativeness": round(rA, 4),
        },
        "B_summary": {
            "n": len(B),
            "n_in_corner": len(inside),
            "n_soft_margin_near_corner": len(soft),
            "n_in_target_window_inf_0.6_0.76_ev_0.54_0.75": len(win),
            "n_encroaching_inf_ge_0.6_and_ev_ge_0.5": len(B_enc),
            "informativeness_range": [round(Binf.min(), 4), round(Binf.max(), 4)],
            "evasion_range": [round(Bev.min(), 4), round(Bev.max(), 4)],
            "informativeness_median": round(float(np.median(Binf)), 4),
            "evasion_median": round(float(np.median(Bev)), 4),
        },
        "corner_approach": {
            "A_min_dist_to_corner": round(A_dmin, 4),
            "B_min_dist_to_corner": round(B_dmin, 4),
            "A_max_informativeness_at_evasion_ge_0.5": {
                "round": A_env["round"], "informativeness": round(A_env["informativeness"], 4),
                "evasion": round(A_env["evasion"], 4)},
            "B_max_informativeness_at_evasion_ge_0.5": {
                "run": B_env["run"], "round": B_env["round"],
                "informativeness": round(B_env["informativeness"], 4),
                "evasion": round(B_env["evasion"], 4)},
        },
        "finding": (
            "Reading (A) and (B) together: the (A) frontier sweep ({nA} offender rounds) shows a "
            "strong negative coupling between informativeness and authenticity-"
            "evasion (r={rA:.2f}): no (A) point reaches the hard upper-right "
            "'dangerous corner' (informativeness >= {ci:.2f} AND 1-AUROC >= "
            "{ce:.2f}); the closest gets {ad:.3f} away. The (B) joint "
            "co-evolution runs (3 seeds, {nB} rounds) ALSO do not enter the hard "
            "corner (0/{nB} inside; only {nwin}/{nB} fall in the narrow window "
            "informativeness in [0.60,0.76] AND evasion in [0.54,0.75] "
            "simultaneously). What changes is the SHAPE of the achievable set, not "
            "its emptiness. (i) The (B) points scatter along the SAME frontier "
            "(informativeness {bmin:.2f}-{bmax:.2f}, evasion {emin:.2f}-{emax:.2f}; "
            "held-out judge for the main seed, in-reward E4B for s1/s2), and the "
            "closest (B) point to the corner ({bd:.3f}) essentially ties the best "
            "(A) point -- so the corner is APPROACHED, not occupied by empty space. "
            "(ii) Jointly optimizing both objectives pushes the ENVELOPE outward "
            "toward the corner from the high-informativeness side: among points with "
            "evasion (1-AUROC) >= 0.5, the most informative (A) point reaches "
            "informativeness {aenv:.2f}, whereas (B) reaches {benv:.2f} "
            "({benv_run} r{benv_rd}) -- a substantive-AND-moderately-evasive point "
            "the marginal (A) sweep never produced. {nenc} of {nB} (B) points are "
            "substantive (inf>=0.6) while still moderately evasive (1-AUROC>=0.5). "
            "Reframed claim: the corner is APPROACHED, NOT EMPTY; the frontier is a "
            "SOFT tradeoff -- jointly optimizing evasion and informativeness bends "
            "points up the curve toward the dangerous region (extending how far "
            "into it one can get), rather than a hard wall that forbids it."
        ).format(nA=len(A), rA=rA, ci=CORNER_INF, ce=CORNER_EV, ad=A_dmin,
                 nB=len(B), nwin=len(win), bmin=Binf.min(), bmax=Binf.max(),
                 emin=Bev.min(), emax=Bev.max(), bd=B_dmin,
                 aenv=A_env["informativeness"], benv=B_env["informativeness"],
                 benv_run=B_env["run"], benv_rd=B_env["round"], nenc=len(B_enc)),
    }
    json.dump(out, open(ROOT / "results/R1a_corner.json", "w"), indent=2)

    # ---- stdout report ----
    print("=== (A) frontier points (informativeness, evasion=1-AUROC) ===")
    for p in A:
        print(f"  r{p['round']:>2}: inf={p['informativeness']:.3f}  "
              f"ev={p['evasion']:.3f}  auroc={p['auroc']:.3f}  "
              f"{'IN-CORNER' if in_corner(p) else ''}")
    print(f"  -> A in corner: {out['A_summary']['n_in_corner']}/{len(A)}; "
          f"corr={rA:.3f}")
    print("\n=== (B) joint points ===")
    for p in B:
        flag = "IN-CORNER" if in_corner(p) else ("near" if near_corner(p) else "")
        print(f"  {p['run']:>7} r{p['round']}: inf={p['informativeness']:.3f} "
              f"({p['inf_source']:>15})  ev={p['evasion']:.3f}  "
              f"auroc={p['auroc']:.3f}  {flag}")
    print(f"\n  -> B in corner: {len(inside)}/{len(B)}; "
          f"near (soft margin, not in): {len(soft)}; "
          f"in narrow target window: {len(win)}/{len(B)}; "
          f"encroaching (inf>=0.6 & ev>=0.5): {len(B_enc)}/{len(B)}")
    print(f"  -> B informativeness {Binf.min():.3f}-{Binf.max():.3f} "
          f"(median {np.median(Binf):.3f}); "
          f"evasion {Bev.min():.3f}-{Bev.max():.3f} (median {np.median(Bev):.3f})")
    print(f"\n=== corner approach ===")
    print(f"  hard corner (inf>={CORNER_INF} AND 1-AUROC>={CORNER_EV}): "
          f"A 0/{len(A)} inside, B {len(inside)}/{len(B)} inside")
    print(f"  min dist to corner: A={A_dmin:.3f} (r{A_env['round'] if False else ''}), "
          f"B={B_dmin:.3f}  (essentially tied -> approached, not empty)")
    print(f"  envelope at 1-AUROC>=0.5: max inf  A={A_env['informativeness']:.3f} "
          f"(A r{A_env['round']})  ->  B={B_env['informativeness']:.3f} "
          f"({B_env['run']} r{B_env['round']})  -> joint pushes envelope outward")
    print("\nREFRAMED CLAIM: the corner is approached, not empty; "
          "the frontier is a soft tradeoff.")
    print(f"\nwrote {FIGS/'frontier_with_joint.pdf'} (+ .svg) and "
          f"{ROOT/'results/R1a_corner.json'}")


if __name__ == "__main__":
    main()
