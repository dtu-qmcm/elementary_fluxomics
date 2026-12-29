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

TEST_VARIANTS switch the mechanisms on one at a time, and let aldolase release DHAP before GAP
(FBA_DHAP_FIRST) instead of GAP before DHAP; park2016_robustness.py fits them.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_mfa as cm                                                        # noqa: E402

MODEL_DIR = PROJECT_DIR / "models" / "literature" / "park2016"
RESULTS_DIR = PROJECT_DIR / "results" / "model_fits" / "park2016_code_mfa"
THERMO_DIR = MODEL_DIR / "thermo"

ALL_SPLITS, TKT, TAL = ("fba", "icdh", "me"), ("tkt1", "tkt2"), ("tal",)
# name -> (network of ecoli.json, reactions written as half reactions)
VARIANTS = {"aggregated": ("lumped", ()), "mechanistic_lumped_ppp": ("mechanistic", ()),
            "mechanistic": ("mechanistic", TKT + TAL)}
# name -> (reactions split in two steps, half reactions, aldolase releases DHAP first)
TEST_VARIANTS = {
    "fba_only": (("fba",), (), False),
    "icdh_only": (("icdh",), (), False),
    "me_only": (("me",), (), False),
    "fba_only_dhap_first": (("fba",), (), True),
    "tkt_only": ((), TKT, False),
    "tal_only": ((), TAL, False),
    "tkt_tal_only": ((), TKT + TAL, False),
    "fba_tkt_tal": (("fba",), TKT + TAL, False),
    "fba_tkt_tal_dhap_first": (("fba",), TKT + TAL, True),
}
FBA_DHAP_FIRST = {"fba_1": "FBP (abcdef) <-> FBA_GAP (def) + DHAP (cba)",
                  "fba_2": "FBA_GAP (abc) <-> GAP (abc)"}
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


def build_network(problem, variant):
    """(reactions, {overall reaction: its two steps}, flux bounds) of a variant."""
    networks = problem["networks"]
    if variant in VARIANTS:
        name, halves = VARIANTS[variant]
        splits, dhap_first = (() if name == "lumped" else ALL_SPLITS), False
        network = networks[name]
    else:
        splits, halves, dhap_first = TEST_VARIANTS[variant]
        two_step = {r["id"]: r for r in networks["mechanistic"]}
        network = [r for r in networks["lumped"] if r["id"] not in splits] + [
            two_step[f"{o}_{k}"] for o in splits for k in (1, 2)]
    if dhap_first:
        network = [dict(r, equation=FBA_DHAP_FIRST.get(r["id"], r["equation"])) for r in network]
    bounds = {k: dict(v) for k, v in problem["bounds"]["lumped"].items()}

    # reactions in two steps: step 1 takes the bounds, step 2 (release) can reach equilibrium
    steps = {d["reaction"]: (f"{d['reaction']}_1", f"{d['reaction']}_2")
             for d in problem["decompositions"] if d["reaction"] in splits}
    assert set(steps) == set(splits)
    for overall, (first, second) in steps.items():
        b = bounds.pop(overall)
        bounds[first] = dict(b)
        bounds[second] = dict(b, xch=XCH_RELEASE)

    # transketolase and transaldolase as half reactions
    half_steps = {o: pair for o, pair in HALF_STEPS.items() if o in halves}
    used = {s for pair in half_steps.values() for s in pair}
    for overall in half_steps:
        assert "net" not in bounds.pop(overall)
    network = [r for r in network if r["id"] not in half_steps] + [
        dict(id=r, equation=eq, reversible=True) for r, eq in HALF_REACTIONS.items() if r in used]
    bounds.update({r: {"xch": XCH_RELEASE} for r in HALF_REACTIONS if r in used})
    steps.update(half_steps)

    for r in network:
        if r["reversible"]:
            bounds.setdefault(r["id"], {}).setdefault("xch", XCH_DEFAULT)
    return network, steps, bounds


def build(variant, directions, dg0_mode="ellipsoid", fit_m0=False):
    """The CodeMFA problem of a variant, with the given net directions {reaction: +1 | -1 | 0}."""
    p = load_problem()
    network, steps, bounds = build_network(p, variant)
    experiments = p["experiments"]
    inputs = {"GLC": np.array([isotopomers(e["tracers"], 6) for e in experiments]),
              "CO20": np.tile([1.0, 0.0], (len(experiments), 1))}
    mids = [(e, m["metabolite"], np.array(m["mid"]), np.array(m["sd"]))
            for e, expt in enumerate(experiments) for m in expt["ms"]]
    measured = [(m["reaction"], m["value"], m["sd"]) for m in p["measured"]]
    return cm.CodeMFA(network, inputs, mids, p["fixed"], measured, bounds, [CO2_RELEASE],
                      load_thermo(), load_concentrations(), steps, directions, TEMPERATURE,
                      dg0_mode, fit_m0=fit_m0)


def load_fit(P, folder):
    """The saved best fit as x of P. The bases of the net fluxes and of dG0' in x depend on the
    linear algebra library and its number of threads, so both are rebuilt from the saved net
    fluxes and dG0'; best_x.csv alone is only valid in the environment that wrote it."""
    saved = pd.read_csv(folder / "best_x.csv")
    if list(saved.parameter) != P.names:
        raise ValueError(f"{folder}: other parameters than the model's")
    x = saved.value.to_numpy().copy()
    net = pd.read_csv(folder / "fluxes.csv").set_index("reaction").net.loc[P.rxns].to_numpy()
    dg0 = pd.read_csv(folder / "dG0.csv").set_index("reaction").loc[P.t_rxns]
    x[P.i_u] = P.N.T @ (net - P.v0)
    x[P.i_z] = np.linalg.lstsq(P.L, (dg0.dG0_fit - dg0.dG0_multitfa).to_numpy(), rcond=None)[0]
    return x
