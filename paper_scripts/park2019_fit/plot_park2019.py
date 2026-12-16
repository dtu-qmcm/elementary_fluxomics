#!/usr/bin/env python3
"""Plot the Park et al. (2019) fits (run fit_park2019.py first).

Reads results/paper_scripts/park2019_fit/ (dG_summary.csv, ssr_summary.csv and each
<variant>/<condition>/mid_fit.csv) and models/park2019/published/dG_si.csv, and writes to
results/paper_scripts/park2019_fit/figures/:
  dG_comparison.png/pdf   per condition, the paper's dG (+-2 s.e., i.e. its 95% interval)
                          next to the lumped and elementary fits (best fit and 95% profile
                          interval; an open end marks a side set by the flux bounds). The
                          steps are those the SI reports; the axis is symlog (linear within
                          +-1 kJ/mol)
  cumulative_dG.png/pdf   cumulative best-fit dG along glycolysis (G6P -> PEP), per condition
  mid_parity.png/pdf      measured vs simulated isotopologues, per tracer and variant
  fba_split.png/pdf       FBA1, FBA2 and FBA dG of the elementary fits, and FBA of the lumped
                          (reference) fits, with 95% intervals
  ssr_models.png/pdf      best SSR of each fit against its 95% chi2 upper bound
  model_comparison.png/pdf  SSR drop from the lumped (reference) to the elementary
                          (mechanistic FBA) fit per condition, against the 95% critical values
  model_summary.png/pdf   model_comparison.csv as one figure, per condition, with Agg. the
                          reference (aggregated, lumped FBA) and Mech. the mechanistic fit:
                          (a) Delta SSR = SSR(Mech.) - SSR(Agg.), against the 95% likelihood-
                              ratio critical value;
                          (b, c) Delta_r G of FBA in the Agg. and the Mech. fit (FBA1 + FBA2):
                              best fit and 95% profile interval, labelled [lb, ub] to 1 decimal
  conditions/<condition>.png/pdf  one figure per condition comparing the two fits:
                          (a) dG of every reported quantity with its 95% profile interval, and
                              the paper's;
                          (b) the FBA profile likelihoods (SSR vs dG of the reference FBA and the
                              mechanistic FBA, FBA1 and FBA2) with each fit's 95% threshold;
                          (c) the SSR split by tracer and metabolite, plus the measured fluxes;
                          (d) the normalised residual of every isotopologue.
                          It reads each <variant>/<condition>/ folder directly, so it works while a
                          run is still going; intervals whose profiles are not from the saved fit
                          are left out.
and to results/paper_scripts/park2019_fit/:
  model_summary.csv/.tex  the same columns as a table, plus BIC: Delta SSR (Mech. - Agg.), BIC
                          (Mech. - Agg., headed "BIC"; see bic()) and Delta_r G FBA of each fit
                          as [lb, ub], all to 1 decimal
  model_comparison.csv    per condition: both SSRs, the drop, its likelihood-ratio test (chi2
                          with the extra parameters as dof; for one parameter also halved, since
                          FBA2 at equilibrium, the lumped limit, is on the boundary), the F-test
                          (insensitive to the scale of the SDs), BIC of both fits and their
                          difference (see bic()), and FBA/FBA1/FBA2 dG with 95% intervals. No
                          tests where the elementary fit has dof <= 0.

Run: uv run python paper_scripts/park2019_fit/plot_park2019.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cmcrameri import cm
from scipy.stats import chi2, f as f_dist

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_DIR / "paper_scripts" / "common"))
from style import DOUBLE_COL, apply_style  # noqa: E402

apply_style()

RESULTS_DIR = PROJECT_DIR / "results" / "paper_scripts" / "park2019_fit"
FIG_DIR = RESULTS_DIR / "figures"
SI_DG = PROJECT_DIR / "models" / "park2019" / "published" / "dG_si.csv"

CONDITIONS = ["ecoli_nh4", "ecoli_arg", "ecoli_nup", "ecoli_plim", "ecoli_pup", "ecoli_anaer",
              "ecoli_oup", "ibmk_dmso", "ibmk_olig", "cacet", "ccell"]
LABELS = {
    "ecoli_nh4": "E. coli N-replete", "ecoli_arg": "E. coli N-limited",
    "ecoli_nup": "E. coli N-upshift", "ecoli_plim": "E. coli P-limited",
    "ecoli_pup": "E. coli P-upshift", "ecoli_anaer": "E. coli anaerobic",
    "ecoli_oup": "E. coli O2-upshift", "ibmk_dmso": "iBMK DMSO", "ibmk_olig": "iBMK oligomycin",
    "cacet": "C. acetobutylicum", "ccell": "C. cellulolyticum",
}
SYMLOG_LINTHRESH = 1.0   # kJ/mol; the dG axes are linear within +-1 and logarithmic beyond
DG_TICKS = [-100, -30, -10, -3, -1, -0.3, 0, 0.3, 1, 3, 10, 30, 100]
END_MARKERS = {"threshold": "o", "bound": "^", "limit": "x", "solver": "x"}
PRODUCT = {"PGI": "F6P", "PFK": "FBP", "PGI:PFK": "FBP", "FBA": "DHAP + GAP", "TPI": "2 GAP",
           "GAPD:PGK": "3PG", "PGM:ENO": "PEP"}   # the metabolite level after each step
# lumped = the reference model (FBA one reaction); elementary = mechanistic FBA (FBA1 + FBA2).
# Both have the TKT/TAL half reactions
SOURCES = {"paper": ("Park et al.", cm.batlow(0.05)),
           "lumped": ("reference fit (lumped FBA)", cm.batlow(0.45)),
           "elementary": ("mechanistic fit (FBA1 + FBA2)", cm.batlow(0.75))}
MARKERS = {"paper": "o", "lumped": "s", "elementary": "D"}
# fba_split series: (variant, quantity) -> (label, colour, marker). Hues from batlowS, checked
# for colour-blind and normal-vision separation; the lumped FBA, the reference, is neutral ink
FBA_SERIES = {("elementary", "FBA1"): ("FBA1", "#226061", "D"),
              ("elementary", "FBA2"): ("FBA2", "#828231", "v"),
              ("elementary", "FBA"): ("FBA = FBA1 + FBA2", SOURCES["elementary"][1], "s"),
              ("lumped", "FBA"): ("FBA, reference fit", "0.25", "p")}
CONFIDENCE = 0.95
PROFILE_DSSR = chi2.ppf(CONFIDENCE, 1)   # 3.84, the profile threshold of fit_park2019.py

# per-condition figures (conditions/<condition>.png/pdf)
COND_DIR = FIG_DIR / "conditions"
QUANTITY_ORDER = ["PGI", "PFK", "PGI:PFK", "FBA", "FBA1", "FBA2", "TPI", "GAPD:PGK", "PGM:ENO",
                  "PGI:ENO", "X5P_EC2", "F6P_EC2", "S7P_EC2", "F6P_EC3", "S7P_EC3"]
FIRST_HALF_REACTION = "X5P_EC2"
# panel (b): colour is the model, the line style the step
FBA_PROFILES = {("lumped", "FBA"): ("reference: FBA", "-"),
                ("elementary", "FBA"): ("mechanistic: FBA = FBA1 + FBA2", "-"),
                ("elementary", "FBA1"): ("mechanistic: FBA1", "--"),
                ("elementary", "FBA2"): ("mechanistic: FBA2", ":")}
METABOLITES = {"g6p": "G6P", "f6p": "F6P", "fbp": "FBP", "dhap": "DHAP", "bpg23": "2,3-BPG",
               "pg3": "3PG", "pep": "PEP", "pg6": "6PG", "xu5p": "Xu5P", "r5p": "R5P", "s7p": "S7P"}
TRACERS = {"13C": "[1,2-¹³C₂]glucose", "2H": "[5-²H₁]glucose"}


def save(fig, name):
    (FIG_DIR / name).parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote figures/{name}.png/pdf")


def load():
    dg = pd.read_csv(RESULTS_DIR / "dG_summary.csv")
    si = pd.read_csv(SI_DG)
    ssr = pd.read_csv(RESULTS_DIR / "ssr_summary.csv")
    return dg, si, ssr


def steps(si, cond):
    """The glycolytic steps the SI reports for a condition, in pathway order (PGI and PFK
    separately for the Clostridia, PGI:PFK otherwise), without the PGI:ENO total."""
    return [q for q in si[si.condition == cond].quantity if q != "PGI:ENO"]


def interval(row):
    if "lo95" in row and pd.notna(row.get("lo95")):
        return row["lo95"], row["hi95"], row.get("lo_flag", ""), row.get("hi_flag", "")
    return np.nan, np.nan, "", ""


def symlog_axis(ax, ys):
    """Symlog dG axis (linear within +-SYMLOG_LINTHRESH) fitted to ys and 0, with plain ticks."""
    ax.set_yscale("symlog", linthresh=SYMLOG_LINTHRESH)
    ys = [y for y in ys if np.isfinite(y)]
    bottom, top = min(min(ys), 0.0), max(max(ys), 0.0)
    lo = bottom * 1.3 if bottom < -SYMLOG_LINTHRESH else bottom - 0.1
    hi = top * 1.3 if top > SYMLOG_LINTHRESH else top + 0.15
    ax.set_ylim(lo, hi)
    ticks = [t for t in DG_TICKS if lo <= t <= hi]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_locator(plt.NullLocator())


def draw_interval(ax, x, row, color, marker="s", ms=3):
    """Best fit and 95% profile interval of a dG_profiles/dG_summary row; returns the y values
    drawn. An end is filled where the profile crossed the threshold, open (^) where a flux
    bound set it, and a cross where the search stopped."""
    y = row["dG_best"]
    ax.plot(x, y, marker, ms=ms, color=color, zorder=3)
    lo, hi, lo_flag, hi_flag = interval(row)
    if not np.isfinite(lo):
        return [y]
    ax.plot([x, x], [lo, hi], color=color, lw=0.8)
    for end, flag in ((lo, lo_flag), (hi, hi_flag)):
        ax.plot(x, end, END_MARKERS.get(flag, "x"), ms=2.5,
                mfc=color if flag == "threshold" else "white", mec=color, mew=0.6)
    return [y, lo, hi]


def nested_test(L, E):
    """SSR drop from the lumped (reference) to the elementary (mechanistic) fit and its tests,
    from their fit_summary rows. No tests where the elementary fit has dof <= 0."""
    k = int(E.n_params - L.n_params)
    drop = L.SSR - E.SSR
    out = dict(extra_params=k, SSR_drop=drop, p_LRT=np.nan, p_LRT_boundary=np.nan, p_F=np.nan)
    if E.dof > 0 and k > 0:
        out["p_LRT"] = chi2.sf(max(drop, 0.0), k)
        if k == 1:   # null (FBA2 at equilibrium) on the boundary: 1/2 chi2_0 + 1/2 chi2_1
            out["p_LRT_boundary"] = 0.5 * out["p_LRT"]
        F = (max(drop, 0.0) / k) / (E.SSR / E.dof)
        out["p_F"] = f_dist.sf(F, k, E.dof)
    return out


def plot_dG_comparison(dg, si):
    fig, axes = plt.subplots(4, 3, figsize=(DOUBLE_COL, DOUBLE_COL * 1.25), sharey=False)
    width = 0.25
    for ax, cond in zip(axes.flat, CONDITIONS):
        cond_steps = steps(si, cond)
        ys = []
        for k, (src, (label, color)) in enumerate(SOURCES.items()):
            for i, q in enumerate(cond_steps):
                x = i + (k - 1) * width
                if src == "paper":
                    r = si[(si.condition == cond) & (si.quantity == q)]
                    if r.empty:
                        continue
                    y, se = r.dG.iloc[0], r.se.iloc[0]
                    ax.errorbar(x, y, yerr=2 * se, fmt="o", ms=3, color=color, lw=0.8, capsize=1.5)
                    ys += [y - 2 * se, y + 2 * se]
                    continue
                r = dg[(dg.condition == cond) & (dg.variant == src) & (dg.quantity == q)]
                if r.empty:
                    continue
                ys += draw_interval(ax, x, r.iloc[0], color, MARKERS[src])
        ax.axhline(0, color="0.6", lw=0.5)
        symlog_axis(ax, ys)
        ax.set_xticks(range(len(cond_steps)))
        ax.set_xticklabels(cond_steps, rotation=45, ha="right")
        ax.set_title(LABELS[cond], fontsize=8)
        ax.set_ylabel("ΔG (kJ/mol)")
    ax = axes.flat[-1]
    ax.axis("off")
    for src, (label, color) in SOURCES.items():
        ax.plot([], [], MARKERS[src], color=color, label=label)
    ax.plot([], [], "^", mfc="white", mec="0.3", label="interval end set by a flux bound")
    ax.plot([], [], "x", mec="0.3", label="interval end: search stopped (limit or solver)")
    ax.legend(loc="center")
    fig.tight_layout()
    save(fig, "dG_comparison")


def plot_cumulative(dg, si):
    """Cumulative best-fit dG from G6P, a level per metabolite (the paper's waterfall)."""
    fig, axes = plt.subplots(4, 3, figsize=(DOUBLE_COL, DOUBLE_COL * 1.2))
    for ax, cond in zip(axes.flat, CONDITIONS):
        cond_steps = steps(si, cond)
        for src, (label, color) in SOURCES.items():
            if src == "paper":
                vals = [si[(si.condition == cond) & (si.quantity == q)].dG for q in cond_steps]
            else:
                sub = dg[(dg.condition == cond) & (dg.variant == src)]
                vals = [sub[sub.quantity == q].dG_best for q in cond_steps]
            vals = np.array([v.iloc[0] if len(v) else np.nan for v in vals])
            if np.any(np.isnan(vals)):
                continue  # a missing step would make every later sum wrong
            cum = np.concatenate([[0.0], np.cumsum(vals)])
            ax.step(range(len(cum)), cum, where="mid", color=color, lw=1.0, label=label)
        ax.set_title(LABELS[cond], fontsize=8)
        ax.set_xticks(range(len(cond_steps) + 1))
        ax.set_xticklabels(["G6P"] + [PRODUCT[q] for q in cond_steps], rotation=45, ha="right")
        ax.set_ylabel("cumulative ΔG (kJ/mol)")
    ax = axes.flat[-1]
    ax.axis("off")
    for label, color in SOURCES.values():
        ax.plot([], [], color=color, lw=1.0, label=label)
    ax.legend(loc="center")
    fig.tight_layout()
    save(fig, "cumulative_dG")


def plot_parity():
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL, DOUBLE_COL * 0.9))
    colors = {c: cm.batlow(i / (len(CONDITIONS) - 1)) for i, c in enumerate(CONDITIONS)}
    for i, variant in enumerate(("lumped", "elementary")):
        for j, tracer in enumerate(("13C", "2H")):
            ax = axes[i, j]
            for cond in CONDITIONS:
                path = RESULTS_DIR / variant / cond / "mid_fit.csv"
                if not path.exists():
                    continue
                d = pd.read_csv(path)
                d = d[d.tracer == tracer]
                ax.errorbar(d.measured, d.simulated, xerr=d.sd, fmt="o", ms=2, lw=0.4,
                            color=colors[cond], alpha=0.8, label=LABELS[cond])
            ax.plot([0, 1], [0, 1], color="0.5", lw=0.6)
            ax.set_xlabel("measured fraction")
            ax.set_ylabel("simulated fraction")
            ax.set_title(f"{SOURCES[variant][0].split(' (')[0]}, {TRACERS[tracer]}")
    axes[0, 0].legend(fontsize=5, ncol=2, loc="upper left")
    fig.tight_layout()
    save(fig, "mid_parity")


def plot_fba_split(dg):
    if dg[dg.variant == "elementary"].empty:
        return
    fig, ax = plt.subplots(figsize=(DOUBLE_COL, DOUBLE_COL * 0.4))
    ys = []
    n = len(FBA_SERIES)
    for k, ((variant, q), (label, color, marker)) in enumerate(FBA_SERIES.items()):
        sub = dg[dg.variant == variant]
        for i, cond in enumerate(CONDITIONS):
            r = sub[(sub.condition == cond) & (sub.quantity == q)]
            if r.empty:
                continue
            x = i + (k - (n - 1) / 2) * 0.2
            ys += draw_interval(ax, x, r.iloc[0], color, marker, ms=3.5)
        ax.plot([], [], marker, ms=3.5, color=color, label=label)
    ax.axhline(0, color="0.6", lw=0.5)
    symlog_axis(ax, ys)
    ax.set_xticks(range(len(CONDITIONS)))
    ax.set_xticklabels([LABELS[c] for c in CONDITIONS], rotation=45, ha="right")
    ax.set_ylabel("ΔG (kJ/mol)")
    ax.legend(ncol=2)
    fig.tight_layout()
    save(fig, "fba_split")


def bic(variant, cond, summary):
    """BIC = -2 ln L + k ln n at the best fit (the maximum-likelihood point). With Gaussian
    errors of fixed SD, -2 ln L = SSR + sum ln(2 pi sd^2) over the n fitted isotopologues and
    fluxes. That sum is the same for both variants of a condition, so their difference is
    dBIC = dSSR + dk ln n. k = n_params. BIC assumes n >> k, so where k >= n (the E. coli
    P-limited, P-upshift, anaerobic and O2-upshift conditions) the values are formal only."""
    d = RESULTS_DIR / variant / cond
    sd = np.concatenate([pd.read_csv(d / "mid_fit.csv").sd, pd.read_csv(d / "flux_fit.csv").sd])
    assert len(sd) == summary.n_meas, f"{variant}/{cond}: n_meas does not match the fit files"
    return summary.SSR + np.sum(np.log(2 * np.pi * sd ** 2)) + summary.n_params * np.log(len(sd))


def model_comparison(ssr, dg):
    """Lumped (reference) vs elementary (mechanistic FBA) per condition; writes
    model_comparison.csv and returns it."""
    rows = []
    for cond in CONDITIONS:
        pair = {v: ssr[(ssr.condition == cond) & (ssr.variant == v)] for v in ("lumped", "elementary")}
        if any(p.empty for p in pair.values()):
            continue
        L, E = pair["lumped"].iloc[0], pair["elementary"].iloc[0]
        test = nested_test(L, E)
        row = dict(condition=cond, SSR_lumped=L.SSR, SSR_elementary=E.SSR,
                   extra_params=test["extra_params"], dof_lumped=L.dof, dof_elementary=E.dof,
                   SSR_drop=test["SSR_drop"], accepted_lumped=L.accepted,
                   accepted_elementary=E.accepted, p_LRT=test["p_LRT"],
                   p_LRT_boundary=test["p_LRT_boundary"], p_F=test["p_F"],
                   n_meas=L.n_meas, BIC_lumped=bic("lumped", cond, L),
                   BIC_elementary=bic("elementary", cond, E))
        row["dBIC"] = row["BIC_elementary"] - row["BIC_lumped"]   # < 0 favours the elementary
        for (variant, q), (name) in {("lumped", "FBA"): "FBA_lumped", ("elementary", "FBA"): "FBA_elementary",
                                     ("elementary", "FBA1"): "FBA1", ("elementary", "FBA2"): "FBA2"}.items():
            r = dg[(dg.condition == cond) & (dg.variant == variant) & (dg.quantity == q)]
            if r.empty:
                continue
            r = r.iloc[0]
            lo, hi, lo_flag, hi_flag = interval(r)
            row.update({name: r.dG_best, f"{name}_lo95": lo, f"{name}_hi95": hi,
                        f"{name}_flags": f"{lo_flag}/{hi_flag}" if lo_flag else ""})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    print("wrote model_comparison.csv")
    return table


def plot_model_comparison(table):
    if table.empty:
        return
    fig, ax = plt.subplots(figsize=(DOUBLE_COL, DOUBLE_COL * 0.4))
    x = np.arange(len(table))
    ax.bar(x, table.SSR_drop, width=0.6, color=SOURCES["elementary"][1])
    crit = chi2.ppf(CONFIDENCE, 1)
    crit_boundary = chi2.ppf(1 - 2 * (1 - CONFIDENCE), 1)
    ax.axhline(crit, color="0.2", lw=0.8, ls="--",
               label=f"95% critical value, χ²₁ ({crit:.2f})")
    ax.axhline(crit_boundary, color="0.2", lw=0.8, ls=":",
               label=f"95%, FBA2 at equilibrium on the boundary ({crit_boundary:.2f})")
    ax.axhline(0, color="0.6", lw=0.5)
    top = max(table.SSR_drop.max(), crit) * 1.08
    for i, r in enumerate(table.itertuples()):
        if not r.dof_elementary > 0:   # no test: label above the critical lines
            ax.text(i, max(r.SSR_drop, crit) + 0.03 * top, "dof < 0", ha="center", va="bottom",
                    fontsize=5, color="0.35")
    ax.set_ylim(min(0, table.SSR_drop.min() * 1.1), top)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[c] for c in table.condition], rotation=45, ha="right")
    ax.set_ylabel("SSR drop, reference − mechanistic")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "model_comparison")


SUMMARY_TITLES = {"dSSR": r"$\Delta$ SSR (Mech. − Agg.)",
                  "lumped": r"$\Delta_r G$ FBA (Agg.)", "elementary": r"$\Delta_r G$ FBA (Mech.)"}
FBA_COLUMN = {"lumped": "FBA_lumped", "elementary": "FBA_elementary"}   # in model_comparison


def fmt1(x, minus="-"):
    """x to 1 decimal, without a negative zero; minus is the sign character to use."""
    s = f"{x:.1f}"
    s = "0.0" if s == "-0.0" else s
    return s.replace("-", minus)


def summary_rows(table):
    """The model_summary columns: dSSR and dBIC (Mech. - Agg.) and each fit's FBA interval
    (Mech.: FBA = FBA1 + FBA2)."""
    out = pd.DataFrame({"condition": table.condition, "dSSR": -table.SSR_drop,
                        "dBIC": table.dBIC})
    for variant, col in FBA_COLUMN.items():
        out[f"{variant}_lo"], out[f"{variant}_hi"] = table[f"{col}_lo95"], table[f"{col}_hi95"]
    return out


def write_summary_table(table):
    """model_summary.csv and model_summary.tex: the summary columns, 1 decimal."""
    rows = summary_rows(table)
    out = pd.DataFrame({
        "Condition": [LABELS[c] for c in rows.condition],
        "ΔSSR (Mech. - Agg.)": [fmt1(v) for v in rows.dSSR],
        "BIC": [fmt1(v) for v in rows.dBIC],
        **{f"ΔrG FBA ({tag}) (kJ/mol)": [f"[{fmt1(a)}, {fmt1(b)}]" for a, b in
                                          zip(rows[f"{v}_lo"], rows[f"{v}_hi"])]
           for v, tag in (("lumped", "Agg."), ("elementary", "Mech."))}})
    out.to_csv(RESULTS_DIR / "model_summary.csv", index=False)
    lines = [r"\begin{tabular}{lrrcc}", r"\hline",
             r"Condition & $\Delta$ SSR (Mech. $-$ Agg.) & BIC & $\Delta_r G$ FBA (Agg.) & "
             r"$\Delta_r G$ FBA (Mech.) \\", r"\hline"]
    for r in rows.itertuples():
        name = LABELS[r.condition]
        for species in ("E. coli", "C. acetobutylicum", "C. cellulolyticum"):
            name = name.replace(species, rf"\textit{{{species}}}")
        name = name.replace("O2", r"O$_2$")
        lines.append(f"{name} & ${fmt1(r.dSSR)}$ & ${fmt1(r.dBIC)}$ & "
                     f"$[{fmt1(r.lumped_lo)}, {fmt1(r.lumped_hi)}]$ & "
                     f"$[{fmt1(r.elementary_lo)}, {fmt1(r.elementary_hi)}]$ \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    (RESULTS_DIR / "model_summary.tex").write_text("\n".join(lines) + "\n")
    print("wrote model_summary.csv/.tex")


def plot_model_summary(table, ssr):
    """The summary as one figure: dSSR (Mech. - Agg.) and each fit's FBA interval."""
    if table.empty:
        return
    rows = summary_rows(table)
    fig, axes = plt.subplots(3, 1, figsize=(DOUBLE_COL, DOUBLE_COL), sharex=True,
                             layout="constrained")
    axes[2].sharey(axes[1])   # the two FBA panels on one scale
    x = np.arange(len(rows))
    formal = ~(table.dof_elementary > 0).to_numpy()   # more parameters than data
    mech = SOURCES["elementary"][1]
    short_fit = {"lumped": "Agg.", "elementary": "Mech."}

    # (a) Delta SSR, Mech. - Agg. (<= 0: the fits are nested)
    ax = axes[0]
    crit = chi2.ppf(CONFIDENCE, 1)
    for i, v in enumerate(rows.dSSR):
        ax.bar(i, v, width=0.55, color=mech, zorder=2)
        ax.text(i, v - 0.6, fmt1(v, "−") + ("\n(dof < 0)" if formal[i] else ""), ha="center",
                va="top", fontsize=6, color="0.15", zorder=3,
                bbox=dict(fc="white", ec="none", pad=0.3))   # readable over the dashed line
    ax.axhline(0, color="0.4", lw=0.6)
    ax.axhline(-crit, color="0.3", lw=0.7, ls="--", label=f"95% critical value, χ²₁ (−{crit:.2f})")
    ax.set_ylim(rows.dSSR.min() - 4, 3)
    ax.set_title(SUMMARY_TITLES["dSSR"], fontsize=9)
    ax.legend(loc="lower right", fontsize=6)
    # (b, c) Delta_r G FBA of each fit, labelled [lb, ub]
    ys = []
    for ax, variant in zip(axes[1:], ("lumped", "elementary")):
        col, color, tag = FBA_COLUMN[variant], SOURCES[variant][1], short_fit[variant]
        for i, r in enumerate(table.itertuples()):
            flags = getattr(r, f"{col}_flags")
            flags = flags.split("/") if isinstance(flags, str) else ["", ""]
            lo, hi = getattr(r, f"{col}_lo95"), getattr(r, f"{col}_hi95")
            row = pd.Series({"dG_best": getattr(r, col), "lo95": lo, "hi95": hi,
                             "lo_flag": flags[0], "hi_flag": flags[1]})
            ys += draw_interval(ax, i, row, color, MARKERS[variant], ms=3.5)
            ax.annotate(f"[{fmt1(lo, '−')}, {fmt1(hi, '−')}]", (i, hi),
                        xytext=(0, 4 + 9 * (i % 2)), textcoords="offset points",   # staggered
                        ha="center", va="bottom", fontsize=5.5, color="0.15")
        ax.plot([], [], MARKERS[variant], ms=3.5, color=color,
                label=f"{tag} fit: best fit, 95% interval")
        ax.plot([], [], "^", mfc="white", mec="0.3", ms=3, label="end set by a flux bound")
        ax.axhline(0, color="0.6", lw=0.5)
        ax.set_ylabel("kJ/mol")
        ax.set_title(SUMMARY_TITLES[variant], fontsize=9)
        ax.legend(loc="lower left", fontsize=6)
    symlog_axis(axes[1], ys)   # shared by both FBA panels
    ax = axes[2]
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[c] for c in rows.condition], rotation=45, ha="right")
    ax.set_xlim(-0.6, len(rows) - 0.4)
    for a, letter in zip(axes, "abc"):
        a.text(-0.07, 1.0, letter, transform=a.transAxes, fontsize=10, fontweight="bold",
               ha="right", va="top")
    save(fig, "model_summary")


def plot_ssr(ssr):
    fig, ax = plt.subplots(figsize=(DOUBLE_COL, DOUBLE_COL * 0.4))
    for k, variant in enumerate(("lumped", "elementary")):
        color = SOURCES[variant][1]
        for i, cond in enumerate(CONDITIONS):
            r = ssr[(ssr.condition == cond) & (ssr.variant == variant)]
            if r.empty:
                continue
            r = r.iloc[0]
            x = i + (k - 0.5) * 0.3
            ax.bar(x, r.SSR, width=0.3, color=color,
                   label=SOURCES[variant][0] if i == 0 else None)
            if np.isfinite(r.chi2_hi):
                ax.plot([x - 0.15, x + 0.15], [r.chi2_hi] * 2, color="k", lw=0.8)
            elif k == 1:
                ax.text(i, r.SSR * 1.15, "dof < 0", ha="center", va="bottom", fontsize=5)
    ax.plot([], [], color="k", lw=0.8, label="95% χ² upper bound")
    ax.set_yscale("log")
    ax.set_xticks(range(len(CONDITIONS)))
    ax.set_xticklabels([LABELS[c] for c in CONDITIONS], rotation=45, ha="right")
    ax.set_ylabel("best SSR")
    ax.legend()
    fig.tight_layout()
    save(fig, "ssr_models")


def load_fit(variant, cond):
    """One fit's saved outputs, or None if it has not been run. Its profiles (intervals and
    profile points) are used only if they are from the saved fit: written after it and with
    its SSR as reference. Otherwise dg holds the best-fit dG only."""
    d = RESULTS_DIR / variant / cond
    if not (d / "fit_summary.csv").exists():
        return None
    summary = pd.read_csv(d / "fit_summary.csv").iloc[0]
    dg = pd.read_csv(d / "fitted_dG.csv").rename(columns={"dG": "dG_best"}).set_index("quantity")
    points = None
    prof_path = d / "dG_profiles.csv"
    if prof_path.exists():
        prof = pd.read_csv(prof_path).set_index("quantity")
        current = (prof_path.stat().st_mtime >= (d / "fit_summary.csv").stat().st_mtime
                   and np.isclose(prof.ssr_ref.iloc[0], summary.SSR, rtol=1e-9, atol=1e-9))
        if current:
            dg, points = prof, pd.read_csv(d / "profile_points.csv")
        else:
            print(f"  {variant}/{cond}: profiles are not from the saved fit; best fit only")
    return dict(summary=summary, dg=dg, points=points,
                mid=pd.read_csv(d / "mid_fit.csv"), flux=pd.read_csv(d / "flux_fit.csv"))


def short_name(variant):
    return SOURCES[variant][0].split(" ")[0]   # "reference" / "mechanistic"


def condition_header(cond, fits):
    """Title lines: the condition, each fit's SSR against its chi2 bound, and the test of the
    SSR drop."""
    parts = []
    for variant, f in fits.items():
        s = f["summary"]
        bound = (f"95% χ² ≤ {s.chi2_hi:.1f}" if s.dof > 0 and np.isfinite(s.chi2_hi)
                 else "no χ² test")
        parts.append(f"{short_name(variant)} SSR {s.SSR:.2f} (dof {int(s.dof)}, {bound})")
    lines = [LABELS[cond], ";   ".join(parts)]
    if len(fits) == 2:
        t = nested_test(fits["lumped"]["summary"], fits["elementary"]["summary"])
        test = f"SSR drop {t['SSR_drop']:.2f} for {t['extra_params']} extra parameter"
        if np.isfinite(t["p_LRT"]):
            test += (f":  p = {t['p_LRT']:.2g} (likelihood ratio), {t['p_LRT_boundary']:.2g} "
                     f"(FBA2 equilibrium on the boundary), {t['p_F']:.2g} (F-test)")
        else:
            test += ":  more parameters than data, no test"
        lines.append(test)
    return "\n".join(lines)


def panel_dG(ax, cond, fits, si):
    """(a) dG of every reported quantity: the paper (+-2 s.e.) and each fit (95% profile)."""
    qs = [q for q in QUANTITY_ORDER if any(q in f["dg"].index for f in fits.values())]
    paper = si[si.condition == cond].drop_duplicates("quantity").set_index("quantity")
    width = 0.27
    ys = []
    for k, (src, (label, color)) in enumerate(SOURCES.items()):
        for i, q in enumerate(qs):
            x = i + (k - 1) * width
            if src == "paper":
                if q in paper.index:
                    y, se = paper.loc[q, "dG"], paper.loc[q, "se"]
                    ax.errorbar(x, y, yerr=2 * se, fmt=MARKERS[src], ms=3, color=color, lw=0.8,
                                capsize=1.5)
                    ys += [y - 2 * se, y + 2 * se]
            elif src in fits and q in fits[src]["dg"].index:
                ys += draw_interval(ax, x, fits[src]["dg"].loc[q], color, MARKERS[src])
        ax.plot([], [], MARKERS[src], color=color, label=label)
    ax.plot([], [], "^", mfc="white", mec="0.3", ms=3, label="end set by a flux bound")
    ax.plot([], [], "x", mec="0.3", ms=3, label="search stopped")
    ax.axhline(0, color="0.6", lw=0.5)
    symlog_axis(ax, ys)
    ax.set_xticks(range(len(qs)))
    ax.set_xticklabels(qs, rotation=45, ha="right")
    ax.set_xlim(-0.6, len(qs) - 0.4)
    ax.set_ylabel("ΔG (kJ/mol)")
    if FIRST_HALF_REACTION in qs:   # glycolysis | TKT/TAL half reactions
        split = qs.index(FIRST_HALF_REACTION) - 0.5
        ax.axvline(split, color="0.75", lw=0.6)
        top = ax.get_xaxis_transform()
        ax.text((split - 0.6) / 2, 1.0, "glycolysis", transform=top, ha="center", va="bottom",
                fontsize=6, color="0.35")
        ax.text((split + len(qs) - 0.4) / 2, 1.0, "TKT/TAL half reactions", transform=top,
                ha="center", va="bottom", fontsize=6, color="0.35")
    ax.legend(ncol=5, loc="lower left", bbox_to_anchor=(0.0, 1.06), fontsize=6,
              handletextpad=0.3, columnspacing=1.0)


def panel_profiles(ax, fits):
    """(b) Profile likelihood of the FBA quantities on the absolute SSR scale, so the gap
    between the two fits shows, with each fit's 95% threshold (its best SSR + 3.84)."""
    ssrs = [f["summary"].SSR for f in fits.values()]
    top = max(ssrs) + 2 * PROFILE_DSSR
    xs = []
    for (variant, q), (label, ls) in FBA_PROFILES.items():
        f = fits.get(variant)
        if f is None or f["points"] is None or q not in f["dg"].index:
            continue
        pts = f["points"].loc[f["points"].quantity == q, ["dG", "SSR"]]
        best = pd.DataFrame({"dG": [f["dg"].loc[q, "dG_best"]], "SSR": [f["summary"].SSR]})
        curve = pd.concat([pts, best]).sort_values("dG")
        # the reference is drawn wide underneath, so it stays visible where a mechanistic
        # curve lies on it
        ax.plot(curve.dG, curve.SSR, ls=ls, color=SOURCES[variant][1], label=label,
                lw=2.2 if variant == "lumped" else 1.0)
        xs += list(curve.dG[curve.SSR <= top])
    if not xs:
        ax.text(0.5, 0.5, "profiles still running", transform=ax.transAxes, ha="center",
                color="0.4")
        ax.set_axis_off()
        return
    for variant, f in fits.items():
        ax.axhline(f["summary"].SSR + PROFILE_DSSR, color=SOURCES[variant][1], lw=0.6)
    ax.plot([], [], color="0.4", lw=0.6, label=f"95% threshold: best SSR + {PROFILE_DSSR:.2f}")
    pad = 0.05 * (max(xs) - min(xs)) + 0.05
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ssrs) - 0.05 * (top - min(ssrs)), top)
    ax.set_xlabel("ΔG (kJ/mol)")
    ax.set_ylabel("SSR")
    ax.set_title("FBA profile likelihood", fontsize=8)
    ax.legend(fontsize=5.5, loc="best", handlelength=2.5)


def ssr_parts(f):
    """A fit's SSR by (tracer, metabolite), plus ("flux", "fluxes") for the measured fluxes."""
    mid, flux = f["mid"], f["flux"]
    parts = (mid.norm_residual ** 2).groupby([mid.tracer, mid.metabolite]).sum()
    parts[("flux", "fluxes")] = (((flux.fitted - flux.measured) / flux.sd) ** 2).sum()
    assert np.isclose(parts.sum(), f["summary"].SSR, rtol=1e-6), "SSR parts do not add up"
    return parts


def panel_ssr_parts(ax, fits):
    """(c) Each fit's SSR split by tracer and metabolite."""
    parts = {v: ssr_parts(f) for v, f in fits.items()}
    keys, splits = [], []
    for tracer in TRACERS:
        mets = set().union(*(p[tracer].index for p in parts.values()
                             if tracer in p.index.get_level_values(0)))
        order = [m for m in METABOLITES if m in mets] + sorted(mets - set(METABOLITES))
        if keys:
            splits.append(len(keys) - 0.5)
        keys += [(tracer, m) for m in order]
    splits.append(len(keys) - 0.5)
    keys.append(("flux", "fluxes"))
    width = 0.4
    for k, (variant, p) in enumerate(parts.items()):
        x = np.arange(len(keys)) + (k - (len(parts) - 1) / 2) * width
        ax.bar(x, [p.get(key, 0.0) for key in keys], width, color=SOURCES[variant][1],
               edgecolor="white", lw=0.4, label=f"{short_name(variant)}: {p.sum():.1f}")
    for s in splits:
        ax.axvline(s, color="0.75", lw=0.6)
    bounds = [-0.5] + splits + [len(keys) - 0.5]
    names = ["¹³C", "²H", ""]
    top = ax.get_xaxis_transform()
    for a, b, name in zip(bounds[:-1], bounds[1:], names):
        ax.text((a + b) / 2, 1.0, name, transform=top, ha="center", va="bottom", fontsize=7,
                color="0.35")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([METABOLITES.get(m, m) for _, m in keys], rotation=90)
    ax.set_xlim(-0.6, len(keys) - 0.4)
    ax.set_ylabel("SSR contribution")
    ax.set_title("SSR by metabolite", fontsize=8, pad=10)
    ax.legend(title="total SSR", title_fontsize=6, fontsize=6, loc="best")


def panel_residuals(axes, fits):
    """(d) Normalised residual, (simulated - measured)/SD, of every isotopologue, M+0 to M+n
    from left to right within each metabolite; the metabolites alternate grey and white."""
    for ax, tracer in zip(axes, TRACERS):
        base = None
        for k, (variant, f) in enumerate(fits.items()):
            m = f["mid"][f["mid"].tracer == tracer].reset_index(drop=True)
            if base is None:
                base = m
            assert (m.emu.equals(base.emu) and m.isotopologue.equals(base.isotopologue)), \
                "the fits' mid_fit.csv rows differ"
            x = np.arange(len(m)) + (k - (len(fits) - 1) / 2) * 0.3
            ax.plot(x, m.norm_residual, MARKERS[variant], ms=2.5, ls="none",
                    color=SOURCES[variant][1], label=short_name(variant))
        groups = base.groupby("metabolite", sort=False).indices
        for j, idx in enumerate(groups.values()):
            if j % 2 == 0:
                ax.axvspan(idx.min() - 0.5, idx.max() + 0.5, color="0.93", lw=0, zorder=0)
        ax.set_xticks([idx.mean() for idx in groups.values()])
        ax.set_xticklabels([METABOLITES.get(m, m) for m in groups], rotation=90)
        ax.set_xlim(-0.6, len(base) - 0.4)
        ax.axhline(0, color="0.6", lw=0.5)
        for y in (-2, 2):
            ax.axhline(y, color="0.6", lw=0.5, ls=":")
        ax.set_title(TRACERS[tracer], fontsize=8)
    axes[0].set_ylabel("(simulated − measured) / SD")
    axes[1].tick_params(labelleft=False)
    axes[1].legend(fontsize=6, loc="best")


def plot_condition(cond, si):
    """One figure per condition comparing the reference and mechanistic fits."""
    fits = {v: f for v in ("lumped", "elementary") if (f := load_fit(v, cond)) is not None}
    if not fits:
        return
    any_fit = next(iter(fits.values()))["mid"]
    n_iso = [max((any_fit.tracer == t).sum(), 1) for t in TRACERS]
    fig = plt.figure(figsize=(DOUBLE_COL, DOUBLE_COL * 1.25), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 1.0, 0.8])
    ax_a = fig.add_subplot(gs[0, :])
    ax_b, ax_c = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    sub = gs[2, :].subgridspec(1, 2, width_ratios=n_iso)
    ax_d = [fig.add_subplot(sub[0])]
    ax_d.append(fig.add_subplot(sub[1], sharey=ax_d[0]))
    panel_dG(ax_a, cond, fits, si)
    panel_profiles(ax_b, fits)
    panel_ssr_parts(ax_c, fits)
    panel_residuals(ax_d, fits)
    for ax, letter in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d[0], "d")):
        ax.text(-0.02 if ax is ax_a else -0.1, 1.02, letter, transform=ax.transAxes,
                fontsize=10, fontweight="bold", ha="right", va="bottom")
    fig.suptitle(condition_header(cond, fits), fontsize=8)
    save(fig, f"conditions/{cond}")


def main():
    si = pd.read_csv(SI_DG)
    for cond in CONDITIONS:
        plot_condition(cond, si)
    dg, si, ssr = load()
    plot_dG_comparison(dg, si)
    plot_cumulative(dg, si)
    plot_parity()
    plot_fba_split(dg)
    plot_ssr(ssr)
    table = model_comparison(ssr, dg)
    plot_model_comparison(table)
    plot_model_summary(table, ssr)
    write_summary_table(table)


if __name__ == "__main__":
    main()
