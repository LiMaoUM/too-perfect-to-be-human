"""Camera-ready figures at printed size (AAAI-27): column figures are 3.3 in wide, the
framework figure 7 in wide, and every text element is at least 9 pt, so LaTeX includes
them unscaled. The trajectory data come from results/T13_trajectory_from_figure.csv
(recovered from the vector figure of the submitted paper; the run's history file was deleted).
Run from the repository root: uv run scripts/figures/20_figures_camera_ready.py
(the framework figure needs five icon images under figs/icons/, which are not included)
"""
import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FIGS = Path("figs"); IC = FIGS / "icons"; FIGS.mkdir(exist_ok=True)
P = {"blue_main": "#0F4D92", "green_3": "#8BCF8B", "green_text": "#3E8E3E", "red_1": "#F6CFCB",
     "red_strong": "#B64342", "neutral_light": "#CFCECE", "neutral_mid": "#767676",
     "neutral_dark": "#4D4D4D", "violet": "#9A4D8E"}
FS = 9.0
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": FS, "axes.labelsize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3, "ytick.major.size": 3,
})
COLW, TEXTW = 3.3, 7.0


def save(fig, name):
    for ext in ("pdf", "svg"):
        fig.savefig(FIGS / f"{name}.{ext}")
    fig.savefig(FIGS / f"{name}.png", dpi=300)
    plt.close(fig)


def fig_dilemma():
    fig, ax = plt.subplots(figsize=(COLW, 2.0), layout="constrained")
    ax.axhspan(0.5, 1, xmin=0.5, xmax=1, color=P["red_1"], alpha=0.5, zorder=0)
    ax.axhline(0.5, color=P["neutral_light"], lw=0.8); ax.axvline(0.5, color=P["neutral_light"], lw=0.8)
    pts = {"vanilla LLM": (0.80, 0.20, P["violet"], (0, -19), "center"),
           "satisficing human": (0.10, 0.88, P["green_3"], (8, -4), "left"),
           "evading LLM": (0.30, 0.60, P["blue_main"], (-2, 6), "center")}
    for name, (x, y, c, off, ha) in pts.items():
        ax.scatter([x], [y], s=55, c=c, edgecolor="white", lw=0.6, zorder=3)
        ax.annotate(name, (x, y), fontsize=FS, ha=ha, va="bottom", xytext=off,
                    textcoords="offset points", color=P["neutral_dark"])
    ax.add_patch(FancyArrowPatch((0.75, 0.24), (0.36, 0.57), arrowstyle="-|>", mutation_scale=9,
                 lw=1.1, color=P["neutral_mid"], ls="--", zorder=2))
    ax.text(0.75, 0.75, "dangerous\n(reached once\nin 88 rounds)", color=P["red_strong"],
            ha="center", va="center", fontsize=FS, weight="bold")
    ax.set_xlabel(r"informativeness $\rightarrow$"); ax.set_ylabel(r"undetectability $\rightarrow$")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
    save(fig, "dilemma")


def fig_frontier():
    d = json.load(open("results/T11_frontier_31bjudge.json"))
    r = [v for v in d["offender_by_round"].values() if v.get("authenticity_evasion_auroc") is not None]
    inf = np.array([v["informativeness"] for v in r]); ev = np.array([1 - v["authenticity_evasion_auroc"] for v in r])
    hum = d["human"]["informativeness"]
    gen = np.mean([d[k]["informativeness"] for k in d if k.startswith("generator:")])
    corr = np.corrcoef(inf, ev)[0, 1]
    fig, ax = plt.subplots(figsize=(COLW, 2.3), layout="constrained")
    ax.axhspan(0.65, 1.0, xmin=0.62, xmax=1.0, color=P["red_1"], alpha=0.55, zorder=0)
    ax.text(0.76, 0.83, "dangerous\ncorner", color=P["red_strong"], ha="center", va="center", fontsize=FS)
    ax.axvline(hum, color=P["green_3"], ls=(0, (4, 2)), lw=1.1, zorder=1)
    ax.text(hum - 0.015, 1.01, "human", color=P["green_text"], ha="right", va="bottom", fontsize=FS)
    ax.axvline(gen, color=P["violet"], ls=(0, (4, 2)), lw=1.1, zorder=1)
    ax.text(1.0, 1.01, "vanilla LLM", color=P["violet"], ha="right", va="bottom", fontsize=FS)
    xs = np.linspace(inf.min(), inf.max(), 50); m, b = np.polyfit(inf, ev, 1)
    ax.plot(xs, m * xs + b, color=P["neutral_dark"], ls="--", lw=1.1, zorder=2)
    ax.scatter(inf, ev, s=22, c=P["blue_main"], edgecolor="white", lw=0.5, zorder=3)
    ax.text(0.03, 0.04, f"$r={corr:.2f}$", transform=ax.transAxes, fontsize=FS,
            color=P["neutral_dark"], va="bottom")
    ax.set_xlabel("informativeness (held-out judge)"); ax.set_ylabel("evasion (1 $-$ AUROC)")
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.0)
    save(fig, "frontier"); print(f"frontier n={len(r)} r={corr:.3f}")


def fig_trajectory():
    t = pd.read_csv("results/T13_trajectory_from_figure.csv")
    x = t["round"].to_numpy(); pre = t.pre_harden_auroc.to_numpy(); post = t.post_harden_auroc.to_numpy()
    gen = t.defender_auroc_on_generators.to_numpy(); slope = np.polyfit(x, pre, 1)[0]
    fig, ax = plt.subplots(figsize=(COLW, 2.2), layout="constrained")
    ax.fill_between(x, pre, post, color=P["neutral_light"], alpha=0.45, lw=0, zorder=0)
    ax.plot(x, gen, color=P["neutral_dark"], lw=1.2, marker="s", ms=2.8, zorder=3)
    ax.plot(x, post, color=P["green_3"], lw=1.2, marker="^", ms=3.2, zorder=3)
    ax.plot(x, pre, color=P["blue_main"], lw=1.3, marker="o", ms=3.0, zorder=3)
    ax.axhline(0.5, color=P["neutral_mid"], ls=":", lw=0.9)
    lx = x[-1] + 0.6
    ax.text(lx, 1.03, "generators", color=P["neutral_dark"], fontsize=FS, va="center")
    ax.text(lx, 0.88, "post-harden", color=P["green_text"], fontsize=FS, va="center")
    ax.text(lx, 0.37, "pre-harden", color=P["blue_main"], fontsize=FS, va="center")
    ax.text(lx, 0.56, "chance", color=P["neutral_mid"], fontsize=FS, va="center")
    ax.text(0.03, 0.03, f"pre-harden slope ${slope:+.3f}$/round", transform=ax.transAxes, fontsize=FS,
            color=P["neutral_dark"], va="bottom")
    ax.set_xlabel("co-evolution round"); ax.set_ylabel("detector AUROC")
    ax.set_xlim(0.5, 29.5); ax.set_ylim(0, 1.08); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    save(fig, "trajectory"); print(f"trajectory slope={slope:+.4f}")


def fig_framework():
    ORANGE, GREEN, BLUE, INK, GREY = "#C8651B", "#2E7D32", "#2F5AA8", "#222222", "#555555"
    icons = {n: mpimg.imread(IC / f"{n}.png") for n in ["clipboard", "robot", "offender", "shield", "brain"]}
    fig = plt.figure(figsize=(TEXTW, 1.95)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 14.4); ax.set_ylim(0.2, 4.1); ax.axis("off")
    def icon(name, x, y, zoom): ax.add_artist(AnnotationBbox(OffsetImage(icons[name], zoom=zoom), (x, y), frameon=False, zorder=5))
    def cap(x, y, t, color=INK, weight="bold"): ax.text(x, y, t, ha="center", va="center", color=color, fontsize=FS, weight=weight)
    def arrow(p1, p2, color, rad=0.0): ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=11, lw=1.4, color=color, connectionstyle=f"arc3,rad={rad}", zorder=2))
    Z = 0.058
    icon("clipboard", 1.65, 3.05, Z); cap(1.65, 3.85, "Human corpus")
    icon("robot", 1.65, 1.25, Z); cap(1.65, 2.07, "Frozen generators"); cap(1.65, 0.45, "Qwen/Gemma", GREY, "normal")
    ox, dx, ly = 4.5, 7.8, 2.15
    icon("offender", ox, ly, Z + 0.008); cap(ox, ly + 1.0, "Offender"); cap(ox, ly - 1.0, "GRPO + LoRA", GREY, "normal")
    icon("shield", dx, ly, Z + 0.008); cap(dx, ly + 1.0, "Defender"); cap(dx, ly - 1.0, "supervised", GREY, "normal")
    arrow((dx - 0.6, ly + 0.3), (ox + 0.6, ly + 0.3), "#6d28d9", rad=0.4); cap((ox + dx) / 2, ly + 1.0, "evade", "#6d28d9")
    arrow((ox + 0.6, ly - 0.3), (dx - 0.6, ly - 0.3), "#1e3a5f", rad=0.4); cap((ox + dx) / 2, ly - 1.0, "harden", "#1e3a5f")
    cap((ox + dx) / 2, ly, "K rounds", "#c2410c")
    arrow((2.5, 2.9), (3.8, 2.35), INK, rad=-0.12); arrow((2.5, 1.4), (3.8, 1.95), INK, rad=0.12)
    jx = 9.8
    icon("brain", jx, ly, Z - 0.008); cap(jx, ly + 0.95, "Held-out judge"); cap(jx, ly - 0.95, "informativeness", GREY, "normal")
    arrow((dx + 0.6, ly), (jx - 0.6, ly), INK)
    rx, w, h = 12.85, 2.9, 1.0
    for y, c, title, sub in [(3.45, ORANGE, "No operating point", "TPR@1%FPR = 0.008"), (2.15, GREEN, "Frontier", "r = $-$0.63"), (0.85, BLUE, "Joint filter", "both axes")]:
        ax.add_patch(FancyBboxPatch((rx - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fill=False, edgecolor=c, lw=1.3, linestyle=(0, (5, 3)), zorder=3))
        ax.text(rx, y + 0.2, title, ha="center", va="center", color=c, weight="bold", fontsize=FS)
        ax.text(rx, y - 0.24, sub, ha="center", va="center", color=c, fontsize=FS)
    arrow((jx + 0.6, ly + 0.2), (rx - w / 2 - 0.08, 3.4), ORANGE)
    arrow((jx + 0.55, ly), (rx - w / 2 - 0.08, 2.15), GREEN)
    arrow((jx + 0.6, ly - 0.2), (rx - w / 2 - 0.08, 0.9), BLUE)
    save(fig, "framework_cartoon")


if __name__ == "__main__":
    fig_dilemma(); fig_frontier(); fig_trajectory()
    if IC.is_dir():
        fig_framework()
    else:
        print("figs/icons/ not found: skipping the framework figure")
