"""Checks of the CODE-MFA framework (model_fits/park2016_concentrations/) on the Park 2016 E. coli models."""

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_fits" / "park2016_concentrations"))
import code_mfa as cm                                                        # noqa: E402
import park2016_setup as ps                                                  # noqa: E402
from direction_milp import DirectionMILP                                     # noqa: E402
from emu import parse_equation                                               # noqa: E402

INCA = ROOT / "results" / "model_fits" / "literature_inca" / "park2016" / "ecoli"
FORWARD = {r: 1 for r in ps.load_thermo()["reactions"]}


INCA_VARIANTS = [v for v, (_, halves) in ps.VARIANTS.items() if not halves]


@pytest.fixture(scope="module", params=list(ps.VARIANTS))
def problem(request):
    P = ps.build(request.param, FORWARD)
    P.variant = request.param
    return P


def start(P, seed=0):
    x = P.random_start(np.random.default_rng(seed))
    assert x is not None and P.violation(x) < 1e-6
    return x


def test_emu_matches_inca(problem):
    """Same MIDs as INCA at INCA's fitted fluxes, for every measured isotopologue."""
    if problem.variant not in INCA_VARIANTS:
        pytest.skip("INCA fitted transketolase and transaldolase as single reactions")
    d = INCA / ps.VARIANTS[problem.variant][0]
    v = pd.read_csv(d / "fitted_fluxes.csv").set_index("reaction").loc[problem.rxns]
    sim = problem.emu.simulate(jnp.asarray(np.concatenate([v.v_f, v.v_b])))
    pools = {p: i for i, (p, _) in enumerate(problem.targets)}
    expts = {e["id"]: i for i, e in enumerate(ps.load_problem()["experiments"])}
    fit = pd.read_csv(d / "mid_fit.csv")
    ours = [float(sim[pools[r.fragment]][expts[r.experiment], r.isotopologue])
            for r in fit.itertuples()]
    assert len(fit) > 700
    np.testing.assert_allclose(ours, fit.simulated, atol=1e-7)


def test_jacobian(problem):
    """Exact derivatives against central differences, along random directions."""
    rng = np.random.default_rng(1)
    x = problem.solve(start(problem), max_iter=15)[0]
    J = problem.jacobian(x)
    for _ in range(3):
        d = rng.normal(size=problem.n_x) * 1e-2
        errors = []
        for h in (1e-3, 1e-4, 1e-5):
            fd = (np.asarray(problem.residual(x + h * d)) -
                  np.asarray(problem.residual(x - h * d))) / (2 * h)
            errors.append(np.abs(fd - J @ d).max() / np.abs(J @ d).max())
        assert min(errors) < 1e-5


def test_covariance_is_multitfa(problem):
    """dG0' varies with multiTFA's full covariance, and its correlation file is consistent."""
    cov = pd.read_csv(ps.THERMO_DIR / "covariance.csv", index_col=0)
    np.testing.assert_allclose(problem.L @ problem.L.T, cov.to_numpy(), atol=1e-6)
    corr = pd.read_csv(ps.THERMO_DIR / "correlation.csv", index_col=0).to_numpy()
    sd = np.sqrt(np.diag(cov))
    np.testing.assert_allclose(corr, cov / np.outer(sd, sd), atol=1e-6)


def test_flux_force(problem):
    """v_f/v_b = exp(-dG/RT) for every linked reaction, whichever way it is written."""
    x = start(problem, 3)
    net, vf, vb = problem.fluxes(x)
    for i in problem.linked:
        dG = problem.value(x, f"dG:{problem.rxns[i]}")
        assert dG == pytest.approx(-problem.RT * np.log(vf[i] / vb[i]), rel=1e-5, abs=1e-6)
        assert dG * net[i] < 0


def test_steps_sum_and_are_closer_to_equilibrium():
    """dG(step 1) + dG(step 2) = dG(reaction), and each step lies between 0 and it."""
    P = ps.build("mechanistic", FORWARD)
    assert set(P.steps) == {"fba", "icdh", "me", "tkt1", "tkt2", "tal"}
    for seed in range(20):
        x = start(P, seed)
        net, vf, vb = P.fluxes(x)
        for o, pair in P.steps.items():
            total = P.value(x, f"dG:{o}")
            steps = [P.value(x, f"dG:{s}") for s in pair]
            assert sum(steps) == pytest.approx(total, abs=1e-9)
            assert all(total < s < 0 for s in steps)
            i, j = (P.rix[s] for s in pair)
            if o not in ("tkt1", "tkt2"):
                assert net[i] == pytest.approx(net[j])
        x5p, s7p, f6p = (net[P.rix[f"tkt_{s}"]] for s in ("x5p", "s7p", "f6p"))
        assert x5p == pytest.approx(s7p + f6p)          # TKT1 + TKT2


def test_half_reactions_compose_to_the_overall_reactions():
    """Joined through the bound unit, two halves give the overall reaction's atom map."""
    overall = {r["id"]: r["equation"] for r in ps.load_problem()["networks"]["lumped"]}

    def atom_map(equations):
        """{(product, position): (substrate, position)} through the bound pool."""
        links = {}
        for eq in equations:
            subs, prods = parse_equation(eq)
            where = {a: (p, i) for p, (order,) in subs for i, a in enumerate(order)}
            links.update({(p, i): where[a] for p, (order,) in prods for i, a in enumerate(order)})
        bound = ("TKT_C2", "TAL_C3")
        return {k: links[v] if v[0] in bound else v for k, v in links.items() if k[0] not in bound}

    for o, pair in ps.HALF_STEPS.items():
        assert atom_map([ps.HALF_REACTIONS[s] for s in pair]) == atom_map([overall[o]])


def test_aggregated_is_the_limit_of_the_mechanistic_model():
    """With the release steps at equilibrium, both models give the same MIDs."""
    A, M = (ps.build(v, FORWARD) for v in INCA_VARIANTS)
    xa = start(A, 5)
    net, vf, vb = A.fluxes(xa)
    f, b = np.zeros(len(M.rxns)), np.zeros(len(M.rxns))
    for i, r in enumerate(M.rxns):
        overall = next((o for o, pair in M.steps.items() if r in pair), r)
        k = A.rix[overall]
        f[i], b[i] = vf[k], vb[k]
        if r.endswith("_2") and overall != r:
            f[i], b[i] = 1e8 + net[k], 1e8
    sim_a = A.emu.simulate(jnp.asarray(np.concatenate([vf, vb])))
    sim_m = M.emu.simulate(jnp.asarray(np.concatenate([f, b])))
    for x, y in zip(sim_a, sim_m):
        np.testing.assert_allclose(x, y, atol=1e-6)


def test_direction_milp():
    """Thermodynamics fixes glycolysis forward and leaves the reversible reactions open."""
    P = ps.build("aggregated", {})
    milp = DirectionMILP(P)
    both = {r: (milp.feasible(r, 1, cm.NET_MIN), milp.feasible(r, -1, cm.NET_MIN))
            for r in ("fba", "pfk", "mdh", "rpe")}
    assert both["fba"] == both["pfk"] == (True, False)
    assert both["mdh"] == both["rpe"] == (True, True)
    milp.fix(FORWARD)
    assert milp.enumerate(5) == [FORWARD]


def test_profile_ends_are_not_solver_failures():
    """These lower ends once stopped where the projection failed numerically, 2-5 kJ/mol early."""
    P = ps.build("mechanistic_lumped_ppp", FORWARD)
    out = ps.RESULTS_DIR / "mechanistic_lumped_ppp"
    x = pd.read_csv(out / "best_x.csv").value.to_numpy()
    for name, early in (("dG:akgdh", -61.42), ("dG:icdh_1", -25.39), ("dG:me_2", -36.64)):
        row, c = P.quantity(name)
        assert P.profile_start(x, x, row, early - 1.0 - c) is not None


def test_saved_fit_reloads(problem):
    """ps.load_fit gives the saved SSR whatever basis the linear algebra library returns."""
    folder = ps.RESULTS_DIR
    saved = pd.read_csv(folder / "fit_summary.csv").set_index("variant").SSR[problem.variant]
    x = ps.load_fit(problem, folder / problem.variant)
    assert problem.ssr(x) == pytest.approx(saved, abs=1e-3)


def test_set_data(problem):
    """An SD of inf leaves a value out; the predictions as data give SSR 0."""
    data, sd = problem.data, problem.sd
    x = start(problem)
    r = np.asarray(problem.residual(x))
    try:
        out = sd.copy()
        out[:5] = np.inf
        problem.set_data(data, out)
        assert problem.n_data == len(data) - 5
        assert problem.ssr(x) == pytest.approx(r[5:] @ r[5:])
        assert np.isfinite(problem.jacobian(x)).all()
        problem.set_data(data, sd)
        problem.set_data(problem.predictions(x), sd)
        assert problem.ssr(x) < 1e-12
    finally:
        problem.set_data(data, sd)


def test_aldolase_release_order():
    """With a fast release step the order does not matter: both equal the single reaction."""
    P, Q, A = (ps.build(v, FORWARD) for v in ("fba_only", "fba_only_dhap_first", "aggregated"))
    x = start(P)
    k = P.names.index("split_fba_1")
    overall = -P.value(x, "dG:fba") / P.RT
    mids = {}
    for f in (0.5, 1 - 1e-7):                 # share of the energy in the first step
        x[k] = f * overall
        for name, M in (("gap_first", P), ("dhap_first", Q)):
            assert M.names == P.names
            y = x.copy()
            y[M.i_u] = M.N.T @ (np.array([P.fluxes(x)[0][P.rix[r]] for r in M.rxns]) - M.v0)
            mids[name, f] = np.concatenate([np.ravel(m) for m in M.simulate_mids(y)])
    assert np.abs(mids["gap_first", 0.5] - mids["dhap_first", 0.5]).max() > 1e-4
    vf_vb = np.exp(overall)
    net, vf, vb = P.fluxes(x)
    v = np.zeros(2 * len(A.rxns))
    for i, r in enumerate(A.rxns):
        if r == "fba":
            v[i], v[len(A.rxns) + i] = net[P.rix["fba_1"]] * np.array([vf_vb, 1]) / (vf_vb - 1)
        else:
            v[i], v[len(A.rxns) + i] = vf[P.rix[r]], vb[P.rix[r]]
    single = np.concatenate([np.ravel(m) for m in A.emu.simulate(jnp.asarray(v))])
    np.testing.assert_allclose(mids["gap_first", 1 - 1e-7], single, atol=1e-5)
    np.testing.assert_allclose(mids["dhap_first", 1 - 1e-7], single, atol=1e-5)
