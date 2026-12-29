#!/usr/bin/env python3
"""
Compare the lumped and mechanistic INCA fits of the literature problems
(model_fits/fluxomics/literature_inca_fit.m), as plot_park2019.py does for Park et al. 2019.

For every problem (study/fit):
  - SSR of each variant (SSR_verified: re-simulated at the fitted fluxes), the drop
    ΔSSR = SSR_lumped - SSR_mechanistic, the number of extra parameters Δk, the
    likelihood-ratio test p = P(χ²(Δk) > ΔSSR) (the fits are nested: each release step at
    equilibrium gives the lumped network), and BIC_lumped - BIC_mechanistic
    = ΔSSR - Δk·ln(n_meas) (positive favours the mechanistic network);
  - the χ² acceptance of each fit and the published SSR, where there is one;
  - the fitted ΔG = -RT ln(v_f/v_b) of every decomposed reaction: the lumped reaction's, and
    the mechanistic network's step 1, step 2 (release) and their sum. Where the published
    network writes the back reaction separately (Long 2019 ICDH v24/v25), v_b is that
    reaction's flux. RT at 37 °C, as the fit script.
  - every fitted net flux of both variants against the published best fit and its 95%
    interval (the problem file's "initial" fluxes; Toya's have no intervals). Fixed fluxes
    are left out. A decomposed reaction's mechanistic net is its release step's (equal to
    the overall net at steady state). A reaction published as a forward/backward pair
    (Long 2019 ICDH v24/v25) is compared as forward − backward, without an interval.
    Fluxes are on the studies' own scale (substrate uptake 100).

Outputs, in results/model_fits/literature_inca/:
  model_comparison.csv          one row per problem
  dG_comparison.csv             one row per problem and decomposed reaction
  flux_comparison.csv           one row per problem, variant and published net flux:
                                published, lb, ub, fitted, diff = fitted − published, inside
  flux_comparison_summary.csv   one row per problem and variant: number compared, share
                                inside the published interval, median |diff|; the same for
                                carbon fluxes only (atom-mapped reactions; cofactor, energy
                                and nitrogen balances left out) with the 90th percentile and
                                the largest |diff|; the largest |mechanistic − lumped|
  figures/model_comparison.png/pdf
        left: ΔSSR per problem (filled: LRT p < 0.05; grey tick: the 95% χ²(Δk) threshold);
        right: fitted -ΔG of aldolase, lumped and the two mechanistic steps (log scale;
        an irreversible step, -ΔG = ∞, sits at the right edge)
  figures/flux_comparison.png/pdf
        fitted against published carbon net flux (atom-mapped reactions), one panel per
        study, lumped and mechanistic, with the share inside the published intervals

Run: uv run python model_fits/model_comparison/literature_inca_compare.py
"""

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR / "paper_scripts" / "common"))
from style import DOUBLE_COL, apply_style  # noqa: E402

MODEL_ROOT = PROJECT_DIR / "models" / "literature"
RESULTS = PROJECT_DIR / "results" / "model_fits" / "literature_inca"
FIG_DIR = RESULTS / "figures"
RT = 8.314e-3 * 310.15
ALPHA = 0.05
ENZYME = {"FBA_DHAP": "FBA", "ICDH_AKG": "ICDH", "MaeB_Pyr": "MaeB", "MaeA_Pyr": "MaeA",
          "ME_Pyr": "ME"}
STUDY_LABEL = {"gonzalez2017": "Gonzalez 2017", "leighty2012": "Leighty 2012",
               "leighty2013": "Leighty 2013", "long2016": "Long 2016",
               "long2019": "Long 2019", "toya2010": "Toya 2010", "park2016": "Park 2016"}
COLOR_STEP1 = "#257de0"     # validated categorical slots 1 and 2 (dataviz default palette)
COLOR_STEP2 = "#f47230"
COLOR_LUMPED = "#191919"
COLOR_MUTED = "#999999"
NEG_DG_RANGE = (1e-4, 1e2)  # x range of the -ΔG panel (kJ/mol)
INTERVAL_TOL = 1e-3         # published intervals are printed to ~6 digits
FLUX_LIM = 1000.0           # axis limit of the flux panels; fluxes beyond it sit at the edge
FLUX_TICKS = [-100, -10, -1, 0, 1, 10, 100, 1000]


def dg(vf, vb):
    if vb <= 0:
        return -math.inf
    if vf <= 0:
        return math.inf
    return -RT * math.log(vf / vb)


def load_fluxes(study, fit, variant):
    path = RESULTS / study / fit / variant / "fitted_fluxes.csv"
    return pd.read_csv(path).set_index("reaction")


def reaction_dg(fl, rid, back=None):
    """ΔG of reaction rid; with back, the reverse direction is that reaction."""
    vf = fl.at[rid, "v_f"]
    vb = fl.at[back, "v_f"] if back else fl.at[rid, "v_b"]
    return dg(vf, vb)


def compare_fluxes(spec, fl, fm):
    """Rows of fitted against published net flux for one problem (both variants)."""
    pub = spec["initial"]
    fixed = set(spec["fixed"])
    decomposed = {d["reaction"]: d for d in spec["decompositions"]}
    backs = {d["backward"] for d in spec["decompositions"] if d.get("backward")}
    equation = {r["id"]: r["equation"] for r in spec["networks"]["lumped"]}
    rows, missing = [], []
    for rid, p in pub.items():
        if "net" not in p or rid in fixed or rid in backs or p.get("compare") is False:
            continue
        if rid not in fl.index:
            missing.append(rid)
            continue
        back = decomposed.get(rid, {}).get("backward")
        if back:
            value, lb, ub = p["net"] - pub[back]["net"], math.nan, math.nan
        else:
            value, lb, ub = p["net"], p.get("net_lb", math.nan), p.get("net_ub", math.nan)
        fitted = {"lumped": fl.at[rid, "net"] - (fl.at[back, "net"] if back else 0.0),
                  "mechanistic": fm.at[f"{rid}_2" if rid in decomposed else rid, "net"]}
        for variant, v in fitted.items():
            inside = (lb - INTERVAL_TOL <= v <= ub + INTERVAL_TOL) if np.isfinite(lb) else None
            rows.append({"study": spec["study"], "fit": spec["fit"], "variant": variant,
                         "reaction": f"{rid}-{back}" if back else rid,
                         "carbon": "(" in equation[rid], "equation": equation[rid],
                         "published": value, "lb": lb, "ub": ub, "fitted": v,
                         "diff": v - value, "inside": inside,
                         "published_outside_own_interval":
                             bool(np.isfinite(lb) and not lb - INTERVAL_TOL <= value <= ub + INTERVAL_TOL)})
    if missing:
        print(f"{spec['study']}/{spec['fit']}: published fluxes not in the model: {', '.join(missing)}")
    return rows


def frac_inside(g):
    has = g[g.inside.notna()]
    return has.inside.astype(bool).mean() if len(has) else math.nan


def flux_summary(fluxes):
    """Per problem and variant; the *_carbon columns use only reactions with an atom map
    (carbon fluxes), leaving out cofactor, energy and nitrogen balances (ATP drain,
    transhydrogenase, NH3 uptake, biomass), which the labelling does not determine."""
    rows = []
    for (study, fit, variant), g in fluxes.groupby(["study", "fit", "variant"], sort=False):
        c = g[g.carbon.astype(bool)]
        k = c["diff"].abs().idxmax()
        other = fluxes[(fluxes.study == study) & (fluxes.fit == fit) & (fluxes.variant != variant)]
        rows.append({"study": study, "fit": fit, "variant": variant, "n_compared": len(g),
                     "n_with_interval": int(g.inside.notna().sum()),
                     "n_inside": int(g.inside.astype("boolean").sum()),
                     "frac_inside": frac_inside(g), "median_abs_diff": g["diff"].abs().median(),
                     "n_carbon": len(c), "frac_inside_carbon": frac_inside(c),
                     "median_abs_diff_carbon": c["diff"].abs().median(),
                     "p90_abs_diff_carbon": c["diff"].abs().quantile(0.9),
                     "max_abs_diff_carbon": abs(c.at[k, "diff"]),
                     "max_reaction_carbon": c.at[k, "reaction"],
                     "max_published_carbon": c.at[k, "published"],
                     "max_fitted_carbon": c.at[k, "fitted"],
                     "max_abs_mech_minus_lumped": np.abs(g.fitted.to_numpy()
                                                         - other.fitted.to_numpy()).max()})
    return pd.DataFrame(rows)


def compare_ssr(problem, L, M):
    """SSRs of the lumped (L) and mechanistic (M) fit of one problem, LRT and BIC."""
    dssr = L.SSR_verified - M.SSR_verified
    dk = int(M.n_params - L.n_params)
    return {"study": problem.study, "fit": problem.fit, "n_meas": int(L.n_meas),
            "SSR_lumped": L.SSR_verified, "SSR_mechanistic": M.SSR_verified,
            "dSSR": dssr, "dk": dk, "LRT_p": chi2.sf(max(dssr, 0.0), dk),
            "LRT_threshold": chi2.ppf(1 - ALPHA, dk), "dBIC": dssr - dk * math.log(L.n_meas),
            "dof_lumped": int(L.dof), "dof_mechanistic": int(M.dof),
            "chi2_hi_lumped": L.chi2_hi, "chi2_hi_mechanistic": M.chi2_hi,
            "accepted_lumped": bool(L.accepted), "accepted_mechanistic": bool(M.accepted),
            "consistent": bool(L.consistent and M.consistent),
            "best_origin_mechanistic": M.best_origin,
            "n_within_1_lumped": int(L.n_within_1), "n_within_1_mechanistic": int(M.n_within_1),
            "published_SSR": problem.published_ssr}


def compare_dg(problem, spec, fl, fm):
    """Fitted dG of every split reaction: lumped, step 1, step 2 and their sum."""
    rows = []
    for d in spec["decompositions"]:
        rid, back = d["reaction"], d.get("backward")
        separate = f"{rid}_1b" if f"{rid}_1b" in fm.index else None    # reverse of step 1
        step1, step2 = reaction_dg(fm, f"{rid}_1", separate), reaction_dg(fm, f"{rid}_2")
        rows.append({
            "study": problem.study, "fit": problem.fit, "enzyme": ENZYME[d["bound"]],
            "reaction": rid, "net_lumped": fl.at[rid, "net"] - (fl.at[back, "net"] if back else 0.0),
            "dG_lumped": reaction_dg(fl, rid, back), "dG_step1": step1, "dG_step2": step2,
            "dG_mechanistic": step1 + step2, "net_step2": fm.at[f"{rid}_2", "net"]})
    return rows


def compare():
    """The four tables of the module docstring, also written to RESULTS."""
    summary = pd.read_csv(RESULTS / "summary.csv").set_index(["study", "fit", "variant"])
    ssr_rows, dg_rows, flux_rows = [], [], []
    for problem in pd.read_csv(MODEL_ROOT / "inca_problems.csv").itertuples():
        key = problem.study, problem.fit
        if not {(*key, "lumped"), (*key, "mechanistic")} <= set(summary.index):
            print(f"{problem.study}/{problem.fit}: not fitted yet")
            continue
        spec = json.loads((MODEL_ROOT / problem.study / f"{problem.fit}.json").read_text())
        fl, fm = load_fluxes(*key, "lumped"), load_fluxes(*key, "mechanistic")
        ssr_rows.append(compare_ssr(problem, summary.loc[(*key, "lumped")],
                                    summary.loc[(*key, "mechanistic")]))
        dg_rows += compare_dg(problem, spec, fl, fm)
        flux_rows += compare_fluxes(spec, fl, fm)
    table, dgs, fluxes = pd.DataFrame(ssr_rows), pd.DataFrame(dg_rows), pd.DataFrame(flux_rows)
    fsum = flux_summary(fluxes)
    table.to_csv(RESULTS / "model_comparison.csv", index=False)
    dgs.to_csv(RESULTS / "dG_comparison.csv", index=False)
    fluxes.to_csv(RESULTS / "flux_comparison.csv", index=False)
    fsum.to_csv(RESULTS / "flux_comparison_summary.csv", index=False)
    return table, dgs, fluxes, fsum


def neg_dg_for_plot(x):
    """-ΔG clipped into the panel; ∞ (irreversible) at the right edge."""
    lo, hi = NEG_DG_RANGE
    v = -x
    return min(max(v, lo), hi) if np.isfinite(v) else hi


def plot(table, dgs):
    apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    n = len(table)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL, 1.2 + 0.16 * n), sharey=True,
                                   gridspec_kw={"width_ratios": [1, 1]})
    y = np.arange(n)[::-1]
    labels = [f"{STUDY_LABEL.get(r.study, r.study)}  {r.fit.replace('_', ' ')}"
              for r in table.itertuples()]

    # ΔSSR
    for yi, r in zip(y, table.itertuples()):
        sig = r.LRT_p < ALPHA
        ax1.plot([r.LRT_threshold], [yi], marker="|", ms=7, color=COLOR_MUTED, ls="none")
        ax1.plot([r.dSSR], [yi], marker="o", ms=4.5, ls="none", color=COLOR_LUMPED,
                 mfc=COLOR_LUMPED if sig else "white")
    ax1.set_xscale("symlog", linthresh=0.1)
    ax1.axvline(0, color=COLOR_MUTED, lw=0.6, zorder=0)
    ax1.set_xlabel("ΔSSR = SSR(lumped) − SSR(mechanistic)")
    ax1.plot([], [], marker="o", ms=4.5, ls="none", color=COLOR_LUMPED, label=f"LRT p < {ALPHA}")
    ax1.plot([], [], marker="o", ms=4.5, ls="none", color=COLOR_LUMPED, mfc="white",
             label=f"LRT p ≥ {ALPHA}")
    ax1.plot([], [], marker="|", ms=7, ls="none", color=COLOR_MUTED, label="95% χ²(Δk)")
    ax1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=6.5, frameon=False,
               handletextpad=0.2, columnspacing=1.0)

    # aldolase -ΔG
    fba = dgs[dgs.enzyme == "FBA"].set_index(["study", "fit"])
    for yi, r in zip(y, table.itertuples()):
        if (r.study, r.fit) not in fba.index:
            continue
        g = fba.loc[(r.study, r.fit)]
        ax2.plot([neg_dg_for_plot(g.dG_lumped)], [yi], marker="o", ms=4.5, mfc="white",
                 color=COLOR_LUMPED, ls="none")
        ax2.plot([neg_dg_for_plot(g.dG_step1)], [yi + 0.12], marker=">", ms=4, color=COLOR_STEP1,
                 ls="none")
        ax2.plot([neg_dg_for_plot(g.dG_step2)], [yi - 0.12], marker="<", ms=4, color=COLOR_STEP2,
                 ls="none")
    ax2.set_xscale("log")
    ax2.set_xlim(*NEG_DG_RANGE)
    ax2.set_xlabel("Aldolase −ΔG (kJ/mol)")
    ax2.plot([], [], marker="o", ms=4.5, mfc="white", color=COLOR_LUMPED, ls="none", label="lumped FBA")
    ax2.plot([], [], marker=">", ms=4, color=COLOR_STEP1, ls="none", label="FBA1 (cleavage)")
    ax2.plot([], [], marker="<", ms=4, color=COLOR_STEP2, ls="none", label="FBA2 (DHAP release)")
    ax2.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=6.5, frameon=False,
               handletextpad=0.2, columnspacing=1.0)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=6.5)
    ax1.set_ylim(-0.7, n - 0.3)
    studies = table.study.tolist()
    for i in range(1, n):
        if studies[i] != studies[i - 1]:
            for ax in (ax1, ax2):
                ax.axhline(y[i] + 0.5, color=COLOR_MUTED, lw=0.5)
    for ax in (ax1, ax2):
        ax.grid(axis="x", color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"model_comparison.{ext}", dpi=300)
    plt.close(fig)


def plot_fluxes(fluxes):
    """Fitted against published carbon net fluxes, one panel per study (symlog axes)."""
    apply_style()
    studies = list(dict.fromkeys(fluxes.study))
    ncol = 3
    nrow = math.ceil(len(studies) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(DOUBLE_COL, 2.35 * nrow + 0.3))
    axes = np.atleast_1d(axes).ravel()
    c = fluxes[fluxes.carbon.astype(bool)]
    lim = FLUX_LIM

    def clip(x):
        return np.clip(x, -lim, lim)

    for ax, study in zip(axes, studies):
        g = c[c.study == study]
        ax.plot([-lim, lim], [-lim, lim], color=COLOR_MUTED, lw=0.6, zorder=0)
        L, M = g[g.variant == "lumped"], g[g.variant == "mechanistic"]
        ax.plot(clip(L.published), clip(L.fitted), "o", ms=3, mfc="none", mew=0.6,
                color=COLOR_LUMPED, ls="none", label="lumped", clip_on=False)
        ax.plot(clip(M.published), clip(M.fitted), "o", ms=1.4, color=COLOR_STEP2, ls="none",
                label="mechanistic", clip_on=False)
        for a in ("x", "y"):
            getattr(ax, f"set_{a}scale")("symlog", linthresh=1)
            getattr(ax, f"set_{a}lim")(-lim, lim)
            getattr(ax, f"set_{a}ticks")(FLUX_TICKS)
            getattr(ax, f"set_{a}ticklabels")([f"{t:g}".replace("-", "−") for t in FLUX_TICKS])
            getattr(ax, f"set_{a}ticks")([], minor=True)
        n = g.groupby(["fit"]).ngroups
        text = [f"{n} fit{'s' if n > 1 else ''}"]
        if g.inside.notna().any():
            text.append(f"in published 95% CI: {frac_inside(L):.0%} | {frac_inside(M):.0%}")
        text.append(f"median |diff|: {L['diff'].abs().median():.2f} | "
                    f"{M['diff'].abs().median():.2f}")
        ax.text(0.03, 0.97, "\n".join(text), transform=ax.transAxes, va="top", fontsize=5.5)
        ax.set_title(STUDY_LABEL.get(study, study), fontsize=7.5)
        ax.grid(color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=6)
    for ax in axes[len(studies):]:
        ax.axis("off")
    for ax in axes[(nrow - 1) * ncol:]:
        ax.set_xlabel("Published net flux", fontsize=7)
    for ax in axes[::ncol]:
        ax.set_ylabel("Fitted net flux", fontsize=7)
    axes[0].legend(loc="lower right", fontsize=6, frameon=False, handletextpad=0.2)
    fig.text(0.5, 0.005, "Carbon net fluxes (atom-mapped reactions) in each study's units (substrate uptake "
             "= 100; Park 2016: 1.2); "
             f"fluxes beyond ±{lim:g} drawn at the edge; statistics: lumped | mechanistic",
             ha="center", fontsize=6, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"flux_comparison.{ext}", dpi=300)
    plt.close(fig)


def main():
    table, dgs, fluxes, fsum = compare()
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(table[["study", "fit", "SSR_lumped", "SSR_mechanistic", "dSSR", "dk", "LRT_p",
                     "accepted_lumped", "accepted_mechanistic", "consistent",
                     "published_SSR"]].round(4).to_string(index=False))
        print(dgs.round(4).to_string(index=False))
        print(fsum[["study", "fit", "variant", "n_compared", "frac_inside", "n_carbon",
                    "frac_inside_carbon", "median_abs_diff_carbon", "p90_abs_diff_carbon",
                    "max_reaction_carbon", "max_published_carbon", "max_fitted_carbon"]]
              .round(3).to_string(index=False))
    plot(table, dgs)
    plot_fluxes(fluxes)
    print(f"wrote {(RESULTS / 'model_comparison.csv').relative_to(PROJECT_DIR)}, "
          f"dG_comparison.csv, flux_comparison.csv, flux_comparison_summary.csv, "
          f"figures/model_comparison.png/pdf, figures/flux_comparison.png/pdf")


if __name__ == "__main__":
    main()
