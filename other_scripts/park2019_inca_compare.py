#!/usr/bin/env python3
"""
Compare the INCA fits of the Park et al. (2019) models (other_scripts/park2019_inca_fit.m)
with the freeflux fits (paper_scripts/park2019_fit).

For each condition and variant it
  - checks the conversion: INCA's MIDs at the freeflux best fit (sim_check.csv) against
    freeflux's simulation there, over every isotopologue of every measured MID;
  - turns INCA's forward/backward fluxes (fluxes.csv, roles from the model's _fluxes.csv) into
    net and exchange fluxes, dG and leak fractions per reaction of the paper's network, and
    the dG quantities of park_model.REPORTED.

Outputs, in results/other_scripts/park2019_inca/:
  <variant>/<condition>/fitted_fluxes.csv  per reaction: net, xch, v_f, v_b, dG, and the leak
                                           fraction of each direction (PGI, RPI)
  <variant>/<condition>/fitted_dG.csv      dG of each reported quantity
  comparison.csv     per condition and variant: INCA SSR (with and without scaling factors),
                     SSR of the saved freeflux best fit evaluated with the current SDs (it
                     was fitted with max(replicate SD, 0.004), so it is not a minimum),
                     measurements, parameters, dof, the conversion check, and the lumped -
                     elementary SSR drop of the INCA fits
  dG_comparison.csv  per condition, variant and quantity: INCA and freeflux dG
"""

import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR / "paper_scripts" / "park2019_fit"))
import park_model as pm  # noqa: E402

CONDITIONS = [c for c in pm.conditions() if c.startswith("ecoli_")]   # E. coli only
VARIANTS = list(pm.VARIANTS)
FREEFLUX_DIR = PROJECT_DIR / "results" / "paper_scripts" / "park2019_fit"
INCA_DIR = PROJECT_DIR / "results" / "other_scripts" / "park2019_inca"
MODEL_DIR = pm.MODEL_DIR / "inca"
N_WORKERS = 12
EXPERIMENTS = {"C13": "13C", "H2": "2H"}


def conversion_check(condition, variant):
    """Largest |INCA - freeflux| over all simulated isotopologues at the freeflux best fit, and
    that fit's SSR with the current SDs."""
    P = pm.ParkProblem(condition, variant)
    theta = pd.read_csv(FREEFLUX_DIR / variant / condition / "best_theta.csv").value.to_numpy()
    sims = P.simulate(theta)
    ssr = P.ssr(theta)
    P.close()
    s = pd.read_csv(INCA_DIR / variant / condition / "sim_check.csv")
    worst = 0.0
    for (expt, frag), g in s.groupby(["experiment", "fragment"]):
        val = g.sort_values("isotopologue").simulated.to_numpy()
        emu = f"{frag.rsplit('_', 1)[0]}_{''.join(str(i) for i in range(1, len(val)))}"
        ref = sims[EXPERIMENTS[expt]][emu]
        if len(ref) != len(val):
            raise ValueError(f"{condition} {variant} {frag}: MID lengths differ")
        worst = max(worst, float(np.abs(ref - val).max()))
    return worst, ssr


def reaction_fluxes(condition, variant):
    """Per reaction of the paper's network: net, xch, v_f, v_b, dG, leak fractions."""
    roles = pd.read_csv(MODEL_DIR / f"park2019_{condition}_{variant}_fluxes.csv")
    val = pd.read_csv(INCA_DIR / variant / condition / "fluxes.csv").set_index("id").value
    roles["value"] = roles.id.map(val)
    if roles.value.isna().any():
        raise ValueError(f"{condition} {variant}: fluxes missing from fluxes.csv")
    rows = []
    for r, g in roles.groupby("reaction", sort=False):
        v = dict(zip(g.role, g.value))
        if "f" in v:   # reversible (for a leak, f and b are the totals)
            vf, vb = v["f"], v["b"]
            net, xch = vf - vb, min(vf, vb)
            dG = -pm.RT * np.log(vf / vb) if vb > 0 and vf > 0 else (-np.inf if vb <= 0 else np.inf)
            Lf = v["leak_f"] / vf if "leak_f" in v and vf > 0 else np.nan
            Lb = v["leak_b"] / vb if "leak_b" in v and vb > 0 else np.nan
            rows.append(dict(reaction=r, reversible=True, net=net, xch=xch, v_f=vf, v_b=vb, dG=dG,
                             leak_f=Lf, leak_b=Lb))
        else:
            rows.append(dict(reaction=r, reversible=False, net=v["net"], xch=np.nan,
                             v_f=v["net"], v_b=np.nan, dG=np.nan, leak_f=np.nan, leak_b=np.nan))
    return pd.DataFrame(rows)


def quantities(fluxes, variant):
    lnr = dict(zip(fluxes.reaction, np.log(fluxes.v_f / fluxes.v_b)))
    out = []
    for q in pm.REPORTED[variant]:
        terms = pm.QUANTITIES[variant][q]
        if all(r in lnr for r, _ in terms):
            out.append(dict(quantity=q, dG=-pm.RT * sum(s * lnr[r] for r, s in terms)))
    return pd.DataFrame(out)


def run_checks():
    """{(condition, variant): conversion_check} of every fitted pair, in parallel."""
    pairs = [(c, v) for c in CONDITIONS for v in VARIANTS
             if (INCA_DIR / v / c / "fluxes.csv").exists()]
    with ProcessPoolExecutor(N_WORKERS, mp_context=mp.get_context("spawn")) as pool:
        return dict(zip(pairs, pool.map(conversion_check, *zip(*pairs))))


def main():
    checks = run_checks()
    summary = pd.read_csv(INCA_DIR / "summary.csv")
    ff = pd.read_csv(FREEFLUX_DIR / "ssr_summary.csv")
    comp, dgs = [], []
    for condition in CONDITIONS:
        for variant in VARIANTS:
            out = INCA_DIR / variant / condition
            if not (out / "fluxes.csv").exists():
                continue
            fl = reaction_fluxes(condition, variant)
            fl.to_csv(out / "fitted_fluxes.csv", index=False)
            dg = quantities(fl, variant)
            dg.to_csv(out / "fitted_dG.csv", index=False)
            ffdg = pd.read_csv(FREEFLUX_DIR / variant / condition / "fitted_dG.csv")
            d = dg.merge(ffdg, on="quantity", how="outer", suffixes=("_inca", "_freeflux"))
            d.insert(0, "variant", variant)
            d.insert(0, "condition", condition)
            dgs.append(d)
            s = summary[(summary.condition == condition) & (summary.variant == variant)].iloc[0]
            f = ff[(ff.condition == condition) & (ff.variant == variant)].iloc[0]
            leak = fl.set_index("reaction")
            comp.append(dict(
                condition=condition, variant=variant,
                SSR_inca=s.SSR, SSR_inca_unscaled=s.SSR_unscaled,
                SSR_freeflux_current_sd=checks[condition, variant][1],
                n_meas_inca=s.n_meas, n_meas_freeflux=f.n_meas,
                n_params_inca=s.n_params, n_scaling=s.n_scaling, n_params_freeflux=f.n_params,
                dof_inca=s.dof, dof_freeflux=f.dof,
                chi2_hi_inca=s.chi2_hi, chi2_hi_freeflux=f.chi2_hi,
                inca_from_freeflux_fit=s.SSR_from_freeflux_fit, best_origin=s.best_origin,
                n_within_1=s.n_within_1, n_starts=s.n_starts,
                leak_PGI_f=leak.loc["PGI", "leak_f"], leak_PGI_b=leak.loc["PGI", "leak_b"],
                leak_RPI_f=leak.loc["RPI", "leak_f"], leak_RPI_b=leak.loc["RPI", "leak_b"],
                leak_PGI_freeflux=f.leak_PGI, leak_RPI_freeflux=f.leak_RPI,
                max_sim_diff=checks[condition, variant][0]))
    comp = pd.DataFrame(comp)
    for col in ("SSR_inca", "SSR_inca_unscaled"):
        w = comp.pivot(index="condition", columns="variant", values=col)
        drop = (w["lumped"] - w["elementary"]).rename(f"drop_{col}")
        comp = comp.merge(drop, left_on="condition", right_index=True, how="left")
    comp.to_csv(INCA_DIR / "comparison.csv", index=False)
    dgs = pd.concat(dgs, ignore_index=True)
    dgs["diff"] = dgs.dG_inca - dgs.dG_freeflux
    dgs.to_csv(INCA_DIR / "dG_comparison.csv", index=False)

    pd.set_option("display.width", 250)
    cols = ["condition", "variant", "SSR_inca", "SSR_inca_unscaled", "SSR_freeflux_current_sd",
            "drop_SSR_inca", "dof_inca", "dof_freeflux", "max_sim_diff"]
    print(comp[cols].round(4).to_string(index=False))
    print(f"\nlargest |INCA - freeflux| at the freeflux best fit: {comp.max_sim_diff.max():.1e}")


if __name__ == "__main__":
    main()
