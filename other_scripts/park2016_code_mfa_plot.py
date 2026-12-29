#!/usr/bin/env python3
"""
Figures of the Park 2016 CODE-MFA fits (park2016_code_mfa.py), written to
results/other_scripts/park2016_code_mfa/figures/:
  dG_comparison     dG of the near-equilibrium reactions, aggregated vs mechanistic vs published
  step_energies     split reactions: overall dG and its two steps
  fba_profiles      profile likelihood of the FBA energies
  dG0_correlation   multiTFA correlation matrix of dG0'

Run: uv run python other_scripts/park2016_code_mfa_plot.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                              # noqa: E402
import numpy as np                                                           # noqa: E402
import pandas as pd                                                          # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "paper_scripts" / "common"))
sys.path.insert(0, str(PROJECT_DIR / "other_scripts"))
from style import DOUBLE_COL, SINGLE_COL, apply_style                        # noqa: E402
from park2016_setup import HALF_STEPS                                        # noqa: E402

OUT_DIR = PROJECT_DIR / "results" / "other_scripts" / "park2016_code_mfa"
FIG_DIR = OUT_DIR / "figures"
THERMO_DIR = PROJECT_DIR / "models" / "literature" / "park2016" / "thermo"
COLOR = {"aggregated": "#257de0", "mechanistic": "#f47230"}     # validated categorical slots 1, 2
INK, MUTED = "#191919", "#999999"
NEAR = ["pgi", "fba", "tpi", "rpi", "rpe", "tkt1", "tkt2", "tal", "sbpase", "fum", "mdh"]
STEPS = {"fba": ("fba_1", "fba_2"), "icdh": ("icdh_1", "icdh_2"), "me": ("me_1", "me_2"),
         **HALF_STEPS}
DELTA = 3.841


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_dg(dg):
    fig, ax = plt.subplots(figsize=(SINGLE_COL * 1.3, 4.6))
    y = np.arange(len(NEAR))[::-1]
    for k, (v, t) in enumerate(dg.items()):
        t = t.loc[NEAR]
        yy = y + (0.24 if k == 0 else 0.0)
        ax.hlines(yy, t.lo95, t.hi95, color=COLOR[v], lw=2)
        ax.plot(t.dG, yy, "o", ms=5, color=COLOR[v], label=v.capitalize())
    park = dg["aggregated"].loc[NEAR]
    ax.hlines(y - 0.24, park.park_lo, park.park_hi, color=INK, lw=2)
    ax.plot(park.park_dG, y - 0.24, "D", ms=4, color=INK, label="Park et al. 2016")
    ax.axvline(0, color=MUTED, lw=0.8, zorder=0)
    ax.set_yticks(y, [r.upper() for r in NEAR])
    ax.set_xlabel("ΔG (kJ/mol)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7,
              handletextpad=0.3, columnspacing=1.0)
    save(fig, "dG_comparison")


def number(v):
    return (f"{v:.2f}" if abs(v) >= 0.01 else f"{v:.0e}").replace("-", "−")


def plot_steps(dg):
    """One panel per split reaction: overall dG, then step 1 and step 2 end to end."""
    a, m = dg["aggregated"], dg["mechanistic"]
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE_COL, 3.7), layout="constrained")
    for ax, (r, (s1, s2)) in zip(axes.flat, STEPS.items()):
        total, one, two = m.dG[r], m.dG[s1], m.dG[s2]
        ax.barh(2, a.dG[r], height=0.5, color=COLOR["aggregated"])
        ax.barh(1, total, height=0.5, color=COLOR["mechanistic"])
        ax.barh(0, one, height=0.5, color=COLOR["mechanistic"], alpha=0.75, ec="white", lw=1.5)
        ax.barh(0, two, left=one, height=0.5, color=COLOR["mechanistic"], alpha=0.4, ec="white",
                lw=1.5)
        for yy, text in ((2, number(a.dG[r])), (1, number(total)), (0, f"{number(one)}  +  {number(two)}")):
            ax.text(0.02, yy + 0.29, text, fontsize=6.5, color=INK, va="bottom", ha="right")
        ax.set_yticks([2, 1, 0], ["Aggregated", "Mechanistic,\noverall", "Step 1 + step 2"])
        ax.set_ylim(-0.4, 2.75)
        ax.set_xlim(1.12 * min(total, a.dG[r]), 0)
        ax.set_title(r.upper(), fontsize=8)
        ax.set_xlabel("ΔG (kJ/mol)")
        if ax not in axes[:, 0]:
            ax.set_yticklabels([])
    save(fig, "step_energies")


def plot_profiles(points, summary):
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.5), sharey=True, layout="constrained")
    lines = [(axes[0], "aggregated", "dG:fba", "-", "Aggregated"),
             (axes[0], "mechanistic", "dG:fba", "-", "Mechanistic"),
             (axes[1], "mechanistic", "dG:fba_1", "-", "Step 1 (GAP release)"),
             (axes[1], "mechanistic", "dG:fba_2", "--", "Step 2 (DHAP release)")]
    for ax, v, q, ls, label in lines:
        t = points[v]
        t = t[(t.quantity == q) & (t.vector == 0)].sort_values("value")
        ax.plot(t.value, t.SSR - summary.SSR[v], ls, marker="o", ms=3, lw=2, color=COLOR[v],
                label=label)
    for ax, title in zip(axes, ("FBA, overall", "Steps of the mechanistic FBA")):
        ax.axhline(DELTA, color=MUTED, lw=0.8, ls=":")
        ax.set_ylim(-0.3, 10)
        ax.set_xlabel("ΔG (kJ/mol)")
        ax.set_title(title, fontsize=8)
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("SSR − best SSR")
    axes[0].text(0.01, DELTA + 0.15, "95%", transform=axes[0].get_yaxis_transform(), fontsize=6.5)
    save(fig, "fba_profiles")


def plot_correlation():
    corr = pd.read_csv(THERMO_DIR / "correlation.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(DOUBLE_COL * 0.75, DOUBLE_COL * 0.68))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "div", ["#257de0", "#f0f0f0", "#f47230"])
    im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
    names = [r.upper() for r in corr.index]
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(names)), names, fontsize=6)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Correlation of ΔG'° (multiTFA)")
    save(fig, "dG0_correlation")


def main():
    apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    dg = {v: pd.read_csv(OUT_DIR / v / "dG.csv", index_col="reaction") for v in COLOR}
    points = {v: pd.read_csv(OUT_DIR / v / "profile_points.csv") for v in COLOR}
    plot_dg(dg)
    plot_steps(dg)
    plot_profiles(points, pd.read_csv(OUT_DIR / "fit_summary.csv", index_col="variant"))
    plot_correlation()


if __name__ == "__main__":
    main()
