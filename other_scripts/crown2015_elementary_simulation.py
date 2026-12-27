#!/usr/bin/env python3
"""
Steady-state effect of the elementary ICDH and malic-enzyme steps on the Crown et al. (2015)
labelling data.

Simulates models/ecoli_crown2015/reactions_elementary.tsv (v23, v31, v32 as two steps each:
chemistry with CO2 release, then release of the keto acid and reduced cofactor) and
reactions.tsv at the COMPLETE-MFA fluxes, for all 14 tracer experiments and Crown's 14 measured
fragments. Predicted measurements use the COMPLETE-MFA G-values, so a difference in a fragment
is G x the difference in its simulated MDV. Every flux not listed below is Crown's. The
network also writes aldolase (v4) as two steps; here its cleavage step v4_1 always carries
Crown's v4 fluxes and DHAP release (v4_2) sits at equilibrium, which is Crown's lumped v4.

Scenarios: one reaction at a time, with overall dG and the fraction of it on the first step.
Each step carries the net flux; dG = -RT ln(v_f / v_b) gives its forward and backward fluxes.
  icdh  v23 at the dG values in ICDH_DG; the malic enzymes as Crown has them (irreversible)
  me    v31 and v32 (same dG) at ME_DG; ICDH as Crown fitted it
A first-step fraction of 1 puts the release step at equilibrium. That is the lumped reversible
reaction, so each scenario is compared with two references:
  crown   Crown's fit (ICDH dG -1.16 kJ/mol, malic enzymes irreversible), simulated with the
          elementary model; it is checked against reactions.tsv (see CHECK_TOL)
  lumped  the same reaction and overall dG with fraction 1 (isolates the effect of the split)

Outputs, in results/other_scripts/crown2015_elementary/:
  summary.csv          per scenario: step dGs and fluxes, and for each reference the chi2
                       distance sum((dMID / MDV_SD)^2) over all experiments, fragments and
                       isotopologues, the largest |dMID| and where it is
  mid_differences.csv  per scenario, experiment, fragment and isotopologue: both differences

Run: uv run python other_scripts/crown2015_elementary_simulation.py
"""

import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import toml

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
MODEL_DIR = PROJECT_DIR / "models" / "ecoli_crown2015"
OUT_DIR = PROJECT_DIR / "results" / "other_scripts" / "crown2015_elementary"

FIT = "complete_mfa"
RT = 8.314e-3 * 310.15  # kJ/mol; Crown grew E. coli at 37 C
MDV_SD = 0.004  # Crown's measurement SD (tracers.toml)
XCH_CAP = 1e4  # cap for exchange fluxes Table S4 gives as 'Inf' (as in the model README)
EQ_XCH = 1e6  # exchange flux of a step at dG = 0
FRACTIONS = [0.0, 0.25, 0.5, 0.75, 1.0]  # share of the overall dG on the first step
ICDH_DG = [-2.61, -1.16, -0.10]  # Crown's COMPLETE-MFA best fit and 95% CI ends
ME_DG = [-10.0, -5.0, -2.0, -1.0, -0.5, -0.25]
ME_REACTIONS = ["v31", "v32"]
N_WORKERS = 12
# freeflux's handling of symmetric metabolites (Fum, LLDAP) depends on set iteration order,
# i.e. on Python's hash seed: the same model and fluxes give Asp_234 MDVs that differ by up to
# ~7e-6 between seeds (none once the symmetric notation is removed). Workers therefore run
# with a fixed seed, and every difference is taken within one prepared simulator, against
# the elementary model at Crown's fit (crown). That model must still match reactions.tsv,
# which is decomposed separately, to within this floor.
HASH_SEED = "0"
CHECK_TOL = 1e-5


def step_fluxes(net, dG):
    """Forward and backward flux of a step carrying net flux net > 0 at dG <= 0."""
    if dG == 0:
        return net + EQ_XCH, EQ_XCH
    backward = net / math.expm1(-dG / RT)
    return net + backward, backward


def crown_fluxes(fluxes):
    v = {}
    for r in fluxes.itertuples():
        if r.reversible:
            v[f"{r.reaction}_f"] = min(r.forward, XCH_CAP + max(r.net, 0))
            v[f"{r.reaction}_b"] = min(r.backward, XCH_CAP + max(-r.net, 0))
        else:
            v[r.reaction] = r.forward
    return v


def crown_icdh_dG(fluxes):
    r = fluxes.set_index("reaction").loc["v23"]
    return -RT * math.log(r.forward / r.backward)


def elementary_fluxes(fluxes, icdh, me):
    """Crown's fluxes with v4, v23, v31, v32 as steps, v4 as Crown's lumped v4.
    icdh = (dG, fraction); me = (dG, fraction), or None for Crown's irreversible malic
    enzymes."""
    v = crown_fluxes(fluxes)
    net = fluxes.set_index("reaction").net
    for r in ["v4", "v23"] + ME_REACTIONS:
        for key in (r, f"{r}_f", f"{r}_b"):
            v.pop(key, None)
    crown_v4 = crown_fluxes(fluxes.query("reaction == 'v4'"))
    v["v4_1_f"], v["v4_1_b"] = crown_v4["v4_f"], crown_v4["v4_b"]
    v["v4_2_f"], v["v4_2_b"] = step_fluxes(net.v4, 0.0)
    dG, frac = icdh
    v["v23_1_f"], v["v23_1_b"] = step_fluxes(net.v23, frac * dG)
    v["v23_2_f"], v["v23_2_b"] = step_fluxes(net.v23, (1 - frac) * dG)
    for r in ME_REACTIONS:
        if me is None:
            v[f"{r}_1_f"], v[f"{r}_1_b"] = net[r], 0.0
            v[f"{r}_2_f"], v[f"{r}_2_b"] = step_fluxes(net[r], 0.0)
        else:
            dG, frac = me
            v[f"{r}_1_f"], v[f"{r}_1_b"] = step_fluxes(net[r], frac * dG)
            v[f"{r}_2_f"], v[f"{r}_2_b"] = step_fluxes(net[r], (1 - frac) * dG)
    return v


def scenarios(fluxes):
    """[(reaction, dG, fraction, flux dict)]; reaction 'crown' is the elementary model at
    Crown's fit, which must reproduce reactions.tsv."""
    base_icdh = (crown_icdh_dG(fluxes), 1.0)
    out = [("crown", math.nan, math.nan, elementary_fluxes(fluxes, base_icdh, None))]
    for dG in ICDH_DG:
        for frac in FRACTIONS:
            out.append(("icdh", dG, frac, elementary_fluxes(fluxes, (dG, frac), None)))
    for dG in ME_DG:
        for frac in FRACTIONS:
            out.append(("me", dG, frac, elementary_fluxes(fluxes, base_icdh, (dG, frac))))
    return out


def simulate_tracer(tracer):
    """Simulated fragment MDVs of one experiment: reactions.tsv at Crown's fit, then the
    elementary model in every scenario."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from freeflux import Model

    fluxes = pd.read_csv(MODEL_DIR / "fluxes.csv").query("fit == @FIT")
    spec = toml.load(MODEL_DIR / "measurements" / "tracers.toml")
    t = spec["tracers"][tracer]
    emus = pd.read_csv(MODEL_DIR / "measurements" / "fragments.csv").emu.tolist()
    targets = {}
    for emu in emus:
        met, atoms = emu.split("_")
        targets.setdefault(met, []).append(atoms)

    def run(path, flux_sets):
        model = Model("crown2015")
        model.read_from_file(str(path))
        results = []
        with model.simulator("ss") as sim:
            sim.set_target_EMUs(targets)
            sim.set_labeling_strategy(spec["substrate"], t["patterns"], t["percentages"],
                                      t["purities"])
            for k, val in flux_sets[0].items():
                sim.set_flux(k, val)
            sim.prepare()
            for flux_set in flux_sets:
                for k, val in flux_set.items():
                    sim.set_flux(k, val)
                res = sim.simulate()
                results.append({e: np.array(res.simulated_MDV(e).value) for e in emus})
        return results

    reference = run(MODEL_DIR / "reactions.tsv", [crown_fluxes(fluxes)])[0]
    cases = scenarios(fluxes)
    sims = run(MODEL_DIR / "reactions_elementary.tsv", [c[3] for c in cases])
    return tracer, reference, [(c[0], c[1], c[2]) for c in cases], sims


def main():
    fluxes = pd.read_csv(MODEL_DIR / "fluxes.csv").query("fit == @FIT")
    tracers = list(toml.load(MODEL_DIR / "measurements" / "tracers.toml")["tracers"])
    fragments = pd.read_csv(MODEL_DIR / "measurements" / "fragments.csv").set_index("emu").fragment
    g = (pd.read_csv(MODEL_DIR / "g_values.csv").query("fit == @FIT")
         .set_index(["dataset", "amino_acid"]).g_value)

    os.environ["PYTHONHASHSEED"] = HASH_SEED  # inherited by the spawned workers
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(N_WORKERS, len(tracers)), mp_context=ctx) as pool:
        outputs = list(pool.map(simulate_tracer, tracers))

    rows, check = [], 0.0
    for tracer, reference, keys, sims in outputs:
        if keys[0][0] != "crown":
            raise ValueError("the first scenario must be Crown's fit")
        crown = sims[0]
        check = max(check, max(np.abs(crown[e] - reference[e]).max() for e in reference))
        lumped = {(rxn, dG): sim for (rxn, dG, frac), sim in zip(keys, sims) if frac == 1.0}
        for (rxn, dG, frac), sim in zip(keys, sims):
            for emu, mdv in sim.items():
                G = g[(tracer, emu.split("_")[0])]
                d_crown = G * (mdv - crown[emu])
                d_lumped = (G * (mdv - lumped[(rxn, dG)][emu]) if (rxn, dG) in lumped
                            else np.full_like(mdv, np.nan))
                for k in range(len(mdv)):
                    rows.append((rxn, dG, frac, tracer, fragments[emu], k,
                                 d_crown[k], d_lumped[k]))
    diffs = pd.DataFrame(rows, columns=["reaction", "dG", "first_step_fraction", "tracer",
                                        "fragment", "isotopologue", "diff_vs_crown",
                                        "diff_vs_lumped"])

    if check > CHECK_TOL:
        raise ValueError(f"elementary model at Crown's fit differs from reactions.tsv by {check:.2e}")
    diffs = diffs.query("reaction != 'crown'")

    net = fluxes.set_index("reaction").net
    summary = []
    for (rxn, dG, frac), grp in diffs.groupby(["reaction", "dG", "first_step_fraction"], sort=False):
        row = {"reaction": rxn, "dG": dG, "first_step_fraction": frac,
               "dG_step1": frac * dG, "dG_step2": (1 - frac) * dG}
        rxn_ids = ["v23"] if rxn == "icdh" else ME_REACTIONS
        for r in rxn_ids:
            for step, dG_step in (("1", frac * dG), ("2", (1 - frac) * dG)):
                row[f"{r}_{step}_backward"] = step_fluxes(net[r], dG_step)[1]
        for ref in ["crown", "lumped"]:
            d = grp[f"diff_vs_{ref}"]
            worst = grp.loc[d.abs().idxmax()]
            row[f"chi2_vs_{ref}"] = float(((d / MDV_SD) ** 2).sum())
            row[f"max_abs_vs_{ref}"] = float(d.abs().max())
            row[f"where_vs_{ref}"] = f"{worst.fragment} M{worst.isotopologue} ({worst.tracer})"
        summary.append(row)
    summary = pd.DataFrame(summary)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_DIR / "summary.csv", index=False)
    diffs.to_csv(OUT_DIR / "mid_differences.csv", index=False)

    print(f"Check: elementary model at Crown's fit vs reactions.tsv, max |dMID| {check:.1e}")
    print(f"chi2 distance = sum((dMID / {MDV_SD})^2) over {len(tracers)} experiments x "
          f"{len(fragments)} fragments; rows: overall dG (kJ/mol), columns: fraction on step 1")
    for rxn in ["icdh", "me"]:
        s = summary.query("reaction == @rxn")
        for ref in ["crown", "lumped"]:
            print(f"\n{rxn}: chi2 distance vs {ref}")
            print(s.pivot(index="dG", columns="first_step_fraction",
                          values=f"chi2_vs_{ref}").to_string(float_format=lambda x: f"{x:9.2f}"))
    print(f"\nWrote {OUT_DIR.relative_to(PROJECT_DIR)}/summary.csv, mid_differences.csv")


if __name__ == "__main__":
    main()
