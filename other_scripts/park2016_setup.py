"""
CODE-MFA problems of the Park et al. 2016 E. coli data (see code_mfa.py).

Network, MIDs (3 tracer experiments, the authors' SDs), drains, uptake and flux bounds:
models/literature/park2016/ecoli.json, the same data as the INCA fits. Energies and their
covariance: thermo/dG0.csv and covariance.csv (multiTFA, data_sources/literature/
park2016_multitfa.py). Concentrations: thermo/concentrations.csv (SI Table 5).

Variants
  aggregated              every enzyme as a single reaction
  mechanistic_lumped_ppp  aldolase, isocitrate dehydrogenase and malic enzyme as two steps through
                          an enzyme-bound pool (fba_1 + fba_2, ...)
  mechanistic             the same, plus transketolase and transaldolase as half reactions
                          (HALF_REACTIONS); TKT1 and TKT2 share the X5P half and the bound C2 unit
The step energies add up to the reaction's dG and all have its sign.
mechanistic_lumped_ppp contains the aggregated model as a limit. The half reactions do not:
through the shared C2 unit (and the bound C3 unit) they also exchange carbon between a sugar and
its own fragment (F6P <-> E4P + C2) and between S7P and F6P, which TKT1, TKT2 and TAL cannot.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
import code_mfa as cm                                                        # noqa: E402

MODEL_DIR = PROJECT_DIR / "models" / "literature" / "park2016"
THERMO_DIR = MODEL_DIR / "thermo"

# name -> (network of ecoli.json, transketolase/transaldolase as half reactions)
VARIANTS = {"aggregated": ("lumped", False), "mechanistic_lumped_ppp": ("mechanistic", False),
            "mechanistic": ("mechanistic", True)}
# written in the direction of the net flux; TKT_C2 and TAL_C3 are bound to the enzyme
HALF_REACTIONS = {
    "tkt_x5p": "X5P (abcde) <-> GAP (cde) + TKT_C2 (ab)",
    "tkt_s7p": "R5P (cdefg) + TKT_C2 (ab) <-> S7P (abcdefg)",
    "tkt_f6p": "E4P (cdef) + TKT_C2 (ab) <-> F6P (abcdef)",
    "tal_s7p": "S7P (abcdefg) <-> E4P (defg) + TAL_C3 (abc)",
    "tal_f6p": "GAP (def) + TAL_C3 (abc) <-> F6P (abcdef)",
}
HALF_STEPS = {"tkt1": ("tkt_x5p", "tkt_s7p"), "tkt2": ("tkt_x5p", "tkt_f6p"),
              "tal": ("tal_s7p", "tal_f6p")}
TEMPERATURE = 310.15               # K, growth at 37 C
CONC_DEFAULT = (1e-7, 1e-1)        # M, bounds of every species without a published range
XCH_RELEASE = 1e4                  # cap of release steps and half reactions: they can reach equilibrium
XCH_DEFAULT = 100.0                # cap of a reversible reaction without one (the authors' largest)
CO2_RELEASE = ({"EX_CO2": 1.0, "IN_CO2": -1.0}, 0.0, 7.5)   # the authors' bounds on net release


def load_problem():
    return json.loads((MODEL_DIR / "ecoli.json").read_text())


def isotopomers(tracers, n):
    """Isotopomer fractions of the substrate mixture; the rest of the glucose is unlabelled."""
    out = np.zeros(2 ** n)
    for t in tracers:
        out[sum(1 << (a - 1) for a in t["atoms"])] += t["frac"]
    out[0] += 1 - out.sum()
    return out


def load_thermo():
    dg0 = pd.read_csv(THERMO_DIR / "dG0.csv")
    cov = pd.read_csv(THERMO_DIR / "covariance.csv", index_col=0).loc[dg0.reaction, dg0.reaction]
    stoich = {}
    for r in dg0.itertuples():
        s = {}
        for side, sign in zip(r.equation.split(" -> "), (-1, 1)):
            for term in side.split(" + "):
                *n, met = term.split()
                if met not in ("h", "h2o"):        # activity 1 (pH is in dG0')
                    s[met] = s.get(met, 0) + sign * (float(n[0]) if n else 1.0)
        stoich[r.reaction] = s
    return dict(reactions=list(dg0.reaction), stoich=stoich, dG0=dg0.dG0.to_numpy(),
                cov=cov.to_numpy())


def load_concentrations():
    t = pd.read_csv(THERMO_DIR / "concentrations.csv")
    m = t[t.kind == "measured"]
    return dict(measured=[(r.species.split(), r.value, r.sd_ln) for r in m.itertuples()],
                bounds={r.species: (r.lb, r.ub) for r in t[t.kind == "range"].itertuples()},
                default=CONC_DEFAULT)


def build(variant, directions, dg0_mode="ellipsoid", fit_m0=False):
    p = load_problem()
    name, halves = VARIANTS[variant]
    network = p["networks"][name]
    steps = {} if name == "lumped" else {
        d["reaction"]: (f"{d['reaction']}_1", f"{d['reaction']}_2") for d in p["decompositions"]}
    lumped = p["bounds"]["lumped"]
    bounds = {k: dict(v) for k, v in lumped.items()}
    for overall, (first, second) in steps.items():
        b = bounds.pop(overall)
        bounds[first] = dict(b)
        bounds[second] = dict(b, xch=XCH_RELEASE)
    if halves:
        for overall in HALF_STEPS:
            assert "net" not in bounds.pop(overall)
        network = [r for r in network if r["id"] not in HALF_STEPS] + [
            dict(id=r, equation=eq, reversible=True) for r, eq in HALF_REACTIONS.items()]
        bounds.update({r: {"xch": XCH_RELEASE} for r in HALF_REACTIONS})
        steps.update(HALF_STEPS)
    for r in network:
        if r["reversible"]:
            bounds.setdefault(r["id"], {}).setdefault("xch", XCH_DEFAULT)
    inputs = {"GLC": np.array([isotopomers(e["tracers"], 6) for e in p["experiments"]]),
              "CO20": np.tile([1.0, 0.0], (len(p["experiments"]), 1))}
    mids = [(e, m["metabolite"], np.array(m["mid"]), np.array(m["sd"]))
            for e, expt in enumerate(p["experiments"]) for m in expt["ms"]]
    measured = [(m["reaction"], m["value"], m["sd"]) for m in p["measured"]]
    return cm.CodeMFA(network, inputs, mids, p["fixed"], measured, bounds, [CO2_RELEASE],
                      load_thermo(), load_concentrations(), steps, directions, TEMPERATURE,
                      dg0_mode, fit_m0=fit_m0)
