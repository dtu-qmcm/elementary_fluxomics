"""Tests of the Park et al. (2019) fitting setup (paper_scripts/park2019_fit/park_model.py).

Run after data_sources/park2019/parse_park2019.py and build_park_models.py:
    uv run pytest tests/test_park2019.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from freeflux.utils.utils import Calculator
from scipy.optimize import linprog

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "paper_scripts" / "park2019_fit"))
import park_model as pm  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)

SWAP_TSV = """#reaction_ID\treactant_IDs(atom)\tproduct_IDs(atom)\treversibility
A_IN\tAext(ab)\tA(ab)\t0
SWAP\tA(ab)+W(c)\tB(cb)+W(a)\t1
W_IN\tWext(a)\tW(a)\t0
W_EX\tW(a)\tWout(a)\t0
B_EX\tB(ab)\tBout(ab)\t0
"""
# Reactions switched off in the analytic case: PPP, ED pathway, glycogen and side inputs,
# and every drain except pyruvate/PEP export
OFF = {"G6PDH", "GND", "EDD", "EDA", "RPI", "RPE", "TKT1", "TKT2", "TAL", "SBA", "SBPASE",
       "X5P_EC2", "F6P_EC2", "S7P_EC2", "F6P_EC3", "S7P_EC3", "GLYCOGEN_IN1", "GLYCOGEN_IN2",
       "PYR_IN", "R5P_IN", "G6P_EX", "F6P_EX", "DHAP_EX", "R5P_EX", "E4P_EX", "PG3_EX",
       "NADPH_IN", "NADPH_EX", "CO2_IN", "CO2_EX"}


def swap_model(tmp_path, xch, label_atom="H", natural_off=True):
    path = tmp_path / "swap.tsv"
    path.write_text(SWAP_TSV)
    model = pm.read_model(path, "swap")
    import contextlib
    ctx = pm.natural_abundance_off() if natural_off else contextlib.nullcontext()
    with ctx, model.fitter("ss") as f:
        f.set_labeling_strategy("Aext", ["10"], [1.0], [1.0], label_atom=label_atom)
        f.set_measured_MDV("B_12", np.array([0.5, 0.5, 0.0]), np.ones(3))
        f.set_measured_MDV("A_1", np.array([0.5, 0.5]), np.ones(2))
        f.set_measured_MDV("W_1", np.array([0.5, 0.5]), np.ones(2))
        f.set_measured_flux("A_IN", 1.0, 1.0)
        f.set_flux_bounds("all", [-100, 100])
        f.prepare()
        model.total_fluxes = pd.Series(0.0, index=list(model.totalfluxids))
        for k, v in {"A_IN": 1, "SWAP_f": 1 + xch, "SWAP_b": xch, "W_IN": 1, "W_EX": 1,
                     "B_EX": 1}.items():
            model.total_fluxes[k] = v
        S = model.get_net_stoichiometric_matrix()
        return S, Calculator(model)._calculate_MDVs()


@pytest.mark.parametrize("xch", [0.0, 0.5, 3.0])
def test_species_on_both_sides(tmp_path, xch):
    """A solvent W exchanged in one reaction: net coefficient 0 and correct labelling.

    Balances (unit fluxes): W = 0.5, and A_1 = (1 + xch * W) / (1 + xch).
    """
    S, mdv = swap_model(tmp_path, xch)
    assert S.loc["W", "SWAP"] == 0.0
    assert mdv["W_1"][1] == pytest.approx(0.5, abs=1e-12)
    assert mdv["A_1"][1] == pytest.approx((1 + xch * 0.5) / (1 + xch), abs=1e-12)
    assert mdv["B_12"][1] == pytest.approx(0.5, abs=1e-12)


SWAP2_TSV = """#reaction_ID\treactant_IDs(atom)\tproduct_IDs(atom)\treversibility
A_IN\tAext(ab)\tA(ab)\t0
B_IN\tBext(ab)\tB(ab)\t0
W_IN\tWext(a)\tW(a)\t0
SWAP\tA(ab)+W(c)\tB(cb)+W(a)\t1
B_EX\tB(ab)\tBout(ab)\t0
W_EX\tW(a)\tWout(a)\t0
"""


@pytest.mark.parametrize("w,y,u", [(1.0, 2.0, 1.0), (4.0, 10.0, 3.0), (100.0, 50.0, 5.0)])
def test_backward_release_of_species_on_both_sides(tmp_path, w, y, u):
    """SWAP run backwards releases B's atom c into W. freeflux 0.3.7 drops that backward
    formation of a species on both sides (park_model patches Model._BFS); here B also comes
    from a labelled input, so the dropped term changes W.

    Fluxes: A_IN 1, B_IN u, W_IN = W_EX = w, SWAP f = 1 + y, b = y, B_EX 1 + u. Balances:
      B atom c: c (1 + y + u) = (1 + y) x + u
      W:        x (w + 1 + 2y) = (1 + y) a_A + y c,  with (1 + y) a_A = 1 + y x
    """
    path = tmp_path / "swap2.tsv"
    path.write_text(SWAP2_TSV)
    model = pm.read_model(path, "swap2")
    with pm.natural_abundance_off(), model.fitter("ss") as f:
        for s in ("Aext", "Bext"):
            f.set_labeling_strategy(s, ["10"], [1.0], [1.0], label_atom="H")
        for emu in ("W_1", "A_1", "B_1"):
            f.set_measured_MDV(emu, np.array([0.5, 0.5]), np.ones(2))
        f.set_measured_flux("A_IN", 1.0, 1.0)
        f.set_flux_bounds("all", [-1000, 1000])
        f.prepare()
        model.total_fluxes = pd.Series(0.0, index=list(model.totalfluxids))
        for k, v in {"A_IN": 1, "B_IN": u, "W_IN": w, "W_EX": w, "SWAP_f": 1 + y,
                     "SWAP_b": y, "B_EX": 1 + u}.items():
            model.total_fluxes[k] = v
        mdv = Calculator(model)._calculate_MDVs()
    x = (1 + y * u / (1 + y + u)) / (w + 1 + y - y * (1 + y) / (1 + y + u))
    assert mdv["W_1"][1] == pytest.approx(x, abs=1e-12)
    assert mdv["A_1"][1] == pytest.approx((1 + y * x) / (1 + y), abs=1e-12)
    assert mdv["B_1"][1] == pytest.approx(((1 + y) * x + u) / (1 + y + u), abs=1e-12)


def test_natural_abundance_switch(tmp_path):
    """Unlabelled atoms are pure light with the switch, natural without it."""
    _, off = swap_model(tmp_path, 0.0, label_atom="C", natural_off=True)
    _, on = swap_model(tmp_path, 0.0, label_atom="C", natural_off=False)
    # W is fed by unlabelled W_IN and by A's labelled atom a, 1:1
    assert off["W_1"] == pytest.approx([0.5, 0.5], abs=1e-12)
    assert on["W_1"][1] > 0.5 + 1e-3


EQUIV_TSV = """#reaction_ID\treactant_IDs(atom)\tproduct_IDs(atom)\treversibility
A_IN\tAext(ab)\tA(ab)\t0
W_IN\tWext(a)\tW(a)\t0
R__eq1\tA(ab)+W(c)\tP(abc)\t1
R__eq2\tA(ab)+W(c)\tP(bca)\t1
R__eq3\tA(ab)+W(c)\tP(cab)\t1
A_EX\tA(ab)\tAout(ab)\t0
W_EX\tW(a)\tWout(a)\t0
P_EX\tP(abc)\tPout(abc)\t0
"""


@pytest.mark.parametrize("xch", [0.0, 0.5, 3.0])
def test_equivalent_atoms(tmp_path, xch):
    """Three rotated copies, a third of the flux each, make P's three atoms equivalent.

    R: A + W -> P, with labelled W and unlabelled A, net 0.5 and exchange xch (unit inputs).
    Each P atom comes from W one time in three, so P is 1/3 labelled at every position, for
    any xch; A gets label back through R's reverse, a = xch / (3 (1 + xch)). Without the
    copies P's third atom would be W's and the other two A's.
    """
    path = tmp_path / "equiv.tsv"
    path.write_text(EQUIV_TSV)
    model = pm.read_model(path, "equiv")
    with pm.natural_abundance_off(), model.fitter("ss") as f:
        f.set_labeling_strategy("Wext", ["1"], [1.0], [1.0], label_atom="H")
        for emu in ("P_1", "P_2", "P_3", "A_1", "A_2"):
            f.set_measured_MDV(emu, np.array([0.5, 0.5]), np.ones(2))
        f.set_measured_flux("A_IN", 1.0, 1.0)
        f.set_flux_bounds("all", [-100, 100])
        f.prepare()
        model.total_fluxes = pd.Series(0.0, index=list(model.totalfluxids))
        fluxes = {"A_IN": 1, "W_IN": 1, "A_EX": 0.5, "W_EX": 0.5, "P_EX": 0.5}
        for k in (1, 2, 3):
            fluxes[f"R__eq{k}_f"] = (0.5 + xch) / 3
            fluxes[f"R__eq{k}_b"] = xch / 3
        for k, v in fluxes.items():
            model.total_fluxes[k] = v
        mdv = Calculator(model)._calculate_MDVs()
    for emu in ("P_1", "P_2", "P_3"):
        assert mdv[emu] == pytest.approx([2 / 3, 1 / 3], abs=1e-12), emu
    a = xch / (3 * (1 + xch))
    for emu in ("A_1", "A_2"):
        assert mdv[emu] == pytest.approx([1 - a, a], abs=1e-12), emu


@pytest.fixture(scope="module")
def problems():
    out = {v: pm.ParkProblem("ecoli_nh4", v) for v in pm.VARIANTS}
    yield out
    for p in out.values():
        p.close()


def glycolysis_only_net(P):
    """A steady state with only glycolysis active, the solvent diluted by H_IN >= 1e4."""
    bounds = []
    for r, rev in zip(P.rxns, P.reversible):
        if r in OFF:
            bounds.append((0.0, 0.0))
        elif r == "GLC_IN":
            bounds.append((1.0, 1.0))
        elif r == "H_IN":
            bounds.append((1e4, 1e4))
        else:
            bounds.append((-100.0, 100.0) if rev else (0.0, 1e5))
    res = linprog(np.zeros(len(P.rxns)), A_eq=P.S.to_numpy(), b_eq=np.zeros(len(P.S)),
                  bounds=bounds, method="highs")
    assert res.status == 0
    return dict(zip(P.rxns, res.x))


def simulate_total(P, net, xch):
    """MDVs of both tracers for net fluxes and exchange fluxes {reaction: xch}."""
    v = {}
    for r, rev in zip(P.rxns, P.reversible):
        if rev:
            x = xch.get(r, 0.0)
            v[f"{r}_f"] = x + max(net[r], 0.0)
            v[f"{r}_b"] = x + max(-net[r], 0.0)
        else:
            v[r] = net[r]
    v = P.E0 @ pd.Series(v)[P.totalfluxids].to_numpy()   # leak fractions 0
    out = {}
    for tracer, model in P.models.items():
        model.total_fluxes[:] = v
        out[tracer] = P.calcs[tracer]._calculate_MDVs()
    return out


def test_copies_share_flux(problems):
    """PYK and EDA (equivalent pyruvate H) and PGI and RPI (solvent leak) are one reaction
    each: each PYK/EDA copy gets a third of the flux, the __retain and __leak copies 1 - L
    and L; every other reaction passes through."""
    for P in problems.values():
        assert {"PYK", "EDA", "PGI", "RPI"} <= set(P.rxns)
        assert not any(pm.COPY_SEP in r for r in P.rxns)
        assert P.leaky == ["PGI", "RPI"] and P.n_theta == P.n_free + P.n_rev + 2
        theta = P.random_start(np.random.default_rng(3))
        L = dict(zip(P.leaky, P.leak_fractions(theta)))
        v = pd.Series(np.arange(1.0, len(P.totalfluxids) + 1), index=P.totalfluxids)
        vm = pd.Series(P.copy_matrix(theta) @ v.to_numpy(), index=P.model_totalfluxids)
        for s in ("_f", "_b"):
            for r in ("PYK", "EDA"):
                for k in (1, 2, 3):
                    assert vm[f"{r}{pm.EQUIV_SEP}{k}{s}"] == pytest.approx(v[r + s] / 3)
            for r in ("PGI", "RPI"):
                assert vm[r + pm.RETAIN + s] == pytest.approx((1 - L[r]) * v[r + s])
                assert vm[r + pm.LEAK + s] == pytest.approx(L[r] * v[r + s])
        others = [f for f in P.model_totalfluxids if pm.COPY_SEP not in f]
        assert np.array_equal(vm[others].to_numpy(), v[others].to_numpy())


LEAK_TSV = """#reaction_ID\treactant_IDs(atom)\tproduct_IDs(atom)\treversibility
A_IN\tAext(ab)\tA(ab)\t0
W_IN\tWext(a)\tW(a)\t0
R__retain\tA(ab)\tB(ba)\t0
R__leak\tA(ab)+W(c)\tB(bc)+W(a)\t0
B_EX\tB(ab)\tBout(ab)\t0
W_EX\tW(a)\tWout(a)\t0
"""


@pytest.mark.parametrize("L,w", [(0.0, 1.0), (0.3, 1.0), (1.0, 4.0)])
def test_leak_copies(tmp_path, L, w):
    """R: A(ab) -> B(ba) with a solvent leak on a: in a fraction L of R, a goes to the solvent
    W and a solvent proton takes its place in B. A's a is 2H, W_IN unlabelled (flux w).
      W: x (w + L) = L          (inflow: A's a through the leak; outflow W_EX and the leak)
      B atom 2: (1 - L) + L x
    """
    path = tmp_path / "leak.tsv"
    path.write_text(LEAK_TSV)
    model = pm.read_model(path, "leak")
    with pm.natural_abundance_off(), model.fitter("ss") as f:
        f.set_labeling_strategy("Aext", ["10"], [1.0], [1.0], label_atom="H")
        for emu in ("W_1", "B_1", "B_2"):
            f.set_measured_MDV(emu, np.array([0.5, 0.5]), np.ones(2))
        f.set_measured_flux("A_IN", 1.0, 1.0)
        f.set_flux_bounds("all", [-100, 100])
        f.prepare()
        model.total_fluxes = pd.Series(0.0, index=list(model.totalfluxids))
        for k, v in {"A_IN": 1, "W_IN": w, "W_EX": w, "R__retain": 1 - L, "R__leak": L,
                     "B_EX": 1}.items():
            model.total_fluxes[k] = v
        mdv = Calculator(model)._calculate_MDVs()
    x = L / (w + L)
    assert mdv["W_1"][1] == pytest.approx(x, abs=1e-12)
    assert mdv["B_2"][1] == pytest.approx((1 - L) + L * x, abs=1e-12)
    assert mdv["B_1"][1] == pytest.approx(0.0, abs=1e-12)


def test_glycolysis_only_analytic(problems):
    """Irreversible glycolysis, no PPP: every MID follows from the atom maps.

    [5-2H1]glucose: G6P and FBP carry the label; DHAP gets solvent H; GAP is half from
    FBA (labelled C2-H) and half from TPI (solvent C2-H), so 3PG is 50% M+1.
    [1,2-13C2]glucose: DHAP holds C1-C3 (M+2); GAP half M+0 (C4-C6), half M+2 via TPI.
    """
    P = problems["lumped"]
    net = glycolysis_only_net(P)
    for r in ("PGI", "PFK", "FBA", "TPI", "GAPD", "PGK", "PGM1", "PGM2", "ENO"):
        assert net[r] > 0.5
    mdv = simulate_total(P, net, {})
    tol = 1e-3  # solvent enrichment <= (released 2H) / H_IN
    assert mdv["2H"]["g6p_1234567"][:2] == pytest.approx([0, 1], abs=tol)
    assert mdv["2H"]["fbp_1234567"][:2] == pytest.approx([0, 1], abs=tol)
    assert mdv["2H"]["dhap_1234"][:2] == pytest.approx([1, 0], abs=tol)
    assert mdv["2H"]["pg3_123"][:2] == pytest.approx([0.5, 0.5], abs=tol)
    assert mdv["13C"]["g6p_123456"] == pytest.approx([0, 0, 1, 0, 0, 0, 0], abs=1e-9)
    assert mdv["13C"]["dhap_123"] == pytest.approx([0, 0, 1, 0], abs=1e-9)
    assert mdv["13C"]["pg3_123"] == pytest.approx([0.5, 0, 0.5, 0], abs=1e-9)


def test_elementary_fast_fba2_equals_lumped(problems):
    """With FBA2 near equilibrium, bound and free DHAP share their labelling, so the
    elementary network reproduces the lumped one (PPP off, reversible FBA and TPI)."""
    Pl, Pe = problems["lumped"], problems["elementary"]
    net = glycolysis_only_net(Pl)
    xch = {"FBA": 0.7, "TPI": 2.0, "PGI": 0.3, "ENO": 0.5}
    lumped = simulate_total(Pl, net, xch)
    net_e = {r: net.get(r, 0.0) for r in Pe.rxns}
    net_e["FBA1"] = net_e["FBA2"] = net["FBA"]
    xch_e = {**xch, "FBA1": xch["FBA"], "FBA2": 1e5}
    elementary = simulate_total(Pe, net_e, xch_e)
    for tracer, emus in lumped.items():
        for emu, mdv in emus.items():
            if emu in elementary[tracer]:
                assert elementary[tracer][emu] == pytest.approx(mdv, abs=1e-4), (tracer, emu)


@pytest.mark.parametrize("variant", pm.VARIANTS)
def test_gradient(problems, variant):
    """Analytic SSR gradient against central differences, away from net = 0 kinks."""
    P = problems[variant]
    for seed in range(20):
        theta = P.random_start(np.random.default_rng(seed))
        if np.min(np.abs(P.net(theta)[P.reversible])) > 1e-3:
            break
    g = P.ssr_grad(theta)
    eps = 1e-4
    fd = np.array([(P.ssr(theta + e) - P.ssr(theta - e)) / (2 * eps)
                   for e in np.eye(len(theta)) * eps])
    # components a million times smaller than the largest are below the differences' noise
    floor = 1e-6 * np.max(np.abs(g))
    assert np.max(np.abs(g - fd) / (np.abs(fd) + np.abs(g) + floor)) < 1e-3


def test_random_start_feasible(problems):
    for P in problems.values():
        theta = P.random_start(np.random.default_rng(5))
        assert P.max_violation(theta) < 1e-8


@pytest.mark.parametrize("variant", pm.VARIANTS)
def test_deuterium_conserved(problems, variant):
    """At random feasible fluxes, the 2H entering with [5-2H1]glucose (one per glucose)
    leaves through the drains: sum of drain flux x mean 2H per molecule."""
    import re
    from freeflux import Model
    P = problems[variant]
    path = pm.reaction_file(P.network, variant, "H")
    text = path.read_text()
    n_h = {m: len(a) for m, a in re.findall(r"([A-Za-z0-9_]+)\(([a-z]+)\)", text)}
    drains = {}
    for line in text.strip().splitlines()[1:]:
        rid, subs, _, _ = line.split("\t")
        met = re.match(r"[A-Za-z0-9_]+", subs).group(0)
        if rid.endswith("_EX") and met in n_h:
            drains[rid] = met
    for seed in range(3):
        theta = P.random_start(np.random.default_rng(seed))
        v, _ = P.total_fluxes(theta)
        v = pd.Series(P.copy_matrix(theta) @ v, index=P.model_totalfluxids)
        model = Model("balance")
        model.read_from_file(str(path))
        with pm.natural_abundance_off(), model.simulator("ss") as sim:
            sim.set_labeling_strategy("GLC_IN", labeling_pattern=["0000100"], percentage=[1.0],
                                      purity=[1.0], label_atom="H")
            sim.set_target_EMUs({m: "".join(str(k + 1) for k in range(n_h[m]))
                                 for m in set(drains.values())})
            for f, x in v.items():
                sim.set_flux(f, float(x))
            sim.prepare(n_jobs=1)
            mdv = sim.simulate()._simulated_MDVs
        out = 0.0
        for rid, met in drains.items():
            mid = np.asarray(mdv[f"{met}_{''.join(str(k + 1) for k in range(n_h[met]))}"])
            out += v[rid] * float(np.arange(len(mid)) @ mid)
        assert out == pytest.approx(v["GLC_IN"], rel=1e-9), seed


def test_variants_differ_only_in_fba(problems):
    """Both variants have the TKT/TAL half reactions; only FBA is split. The steps take the
    exchange bounds of the paper's reaction, except FBA2's upper bound (STEP_XCH_UB), which
    lets FBA2 reach equilibrium, the lumped variant's limit."""
    Pl, Pe = problems["lumped"], problems["elementary"]
    assert set(Pl.rxns) - set(Pe.rxns) == {"FBA"}
    assert set(Pe.rxns) - set(Pl.rxns) == {"FBA1", "FBA2"}

    def xch_bounds(P):
        return {P.rxns[i]: (lb, ub) for i, lb, ub in zip(P.rev_idx, P.xch_lb, P.xch_ub)}

    bl, be = xch_bounds(Pl), xch_bounds(Pe)
    assert be["FBA1"] == bl["FBA"]
    assert be["FBA2"] == (bl["FBA"][0], pm.STEP_XCH_UB["FBA2"])
    assert bl["FBA"][1] < pm.STEP_XCH_UB["FBA2"]
    for r in pm.HALF_REACTIONS:
        assert bl[r] == be[r]
    assert {r: b for r, b in bl.items() if r != "FBA"} == {
        r: b for r, b in be.items() if r not in ("FBA1", "FBA2")}


def test_dG_quantities(problems):
    """Recombined quantities equal the sums of their steps."""
    for P in problems.values():
        theta = P.random_start(np.random.default_rng(7))
        assert P.dG(theta, "TKT1") == pytest.approx(P.dG(theta, "X5P_EC2") - P.dG(theta, "S7P_EC2"))
        assert P.dG(theta, "TKT2") == pytest.approx(P.dG(theta, "X5P_EC2") - P.dG(theta, "F6P_EC2"))
        assert P.dG(theta, "TAL") == pytest.approx(P.dG(theta, "S7P_EC3") - P.dG(theta, "F6P_EC3"))
    P = problems["elementary"]
    theta = P.random_start(np.random.default_rng(7))
    assert P.dG(theta, "FBA") == pytest.approx(P.dG(theta, "FBA1") + P.dG(theta, "FBA2"))


def test_from_lumped(problems):
    """The lumped fit mapped onto the elementary problem (FBA2 at its exchange cap, near
    equilibrium) keeps the net fluxes and reproduces the lumped MIDs up to the finite cap."""
    Pl, Pe = problems["lumped"], problems["elementary"]
    for seed in range(3):
        tl = Pl.random_start(np.random.default_rng(seed))
        te = Pe.from_lumped(Pl, tl)
        assert Pe.max_violation(te) < 1e-8
        nl, ne = dict(zip(Pl.rxns, Pl.net(tl))), dict(zip(Pe.rxns, Pe.net(te)))
        for r in Pe.rxns:
            assert ne[r] == pytest.approx(nl["FBA" if r in ("FBA1", "FBA2") else r], abs=1e-9)
        assert Pe.dG(te, "FBA2") > -1e-2
        sl, se = Pl.simulate(tl), Pe.simulate(te)
        worst = max(np.max(np.abs(np.asarray(se[t][e]) - np.asarray(sl[t][e])))
                    for t in sl for e, _, _, _ in Pl.targets[t])
        assert worst < 1e-3


def test_every_reported_quantity_is_profiled():
    """fit_park2019 profiles a quantity only if problem_has finds its reactions in the
    reaction files; copies (PGI__retain/__leak, PYK__eq1..3) must count as their reaction."""
    sys.path.insert(0, str(PROJECT_DIR / "paper_scripts" / "park2019_fit"))
    import fit_park2019 as f
    for cond in ("ecoli_nh4", "ibmk_dmso", "cacet"):
        for variant in pm.VARIANTS:
            missing = [q for q in pm.REPORTED[variant] if not f.problem_has(cond, variant, q)]
            assert missing == [], (cond, variant, missing)
