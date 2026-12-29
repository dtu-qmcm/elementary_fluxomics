"""The EMU simulator of emu.py against a brute-force isotopomer balance.

The check shares no code with the simulator: it parses the equations itself and iterates the
balance of every isotopomer of every pool (fractions of all 2^n labelling patterns). It covers
the transketolase and transaldolase half reactions, which INCA did not fit, and the mirror
symmetry of succinate and fumarate.
"""

import itertools
import re
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_fits" / "park2016_concentrations"))
import park2016_setup as ps                                                  # noqa: E402

LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
INPUTS = ("GLC", "CO20")
SKIP = "Trp"                       # 2^11 patterns; only consumed when PEP_Trp has no reverse flux


def parse(side):
    terms = [re.match(r"(\S+)(?: \((.*)\))?$", t.strip()) for t in side.split(" + ")]
    return [(m[1], (m[2] or "").split("|")) for m in terms]


def isotopomers(ways, size, inputs, tol):
    """Steady-state isotopomer fractions, one axis of length 2 per atom."""
    terms = []                                     # (product, weight, einsum string, sources)
    for flux, left, right in ways:
        for pool, own_orders in right:
            if not own_orders[0] or pool == SKIP:
                continue
            orders = [o for _, o in left]
            n = len(own_orders) * int(np.prod([len(o) for o in orders]))
            for own, *src in itertools.product(own_orders, *orders):
                used = [(p, o) for (p, _), o in zip(left, src) if set(o) & set(own)]
                name = {c: LETTERS[i] for i, c in enumerate(sorted({c for _, o in used for c in o}))}
                expr = ",".join("".join(name[c] for c in o) for _, o in used)
                terms.append((pool, flux / n, expr + "->" + "".join(name[c] for c in own),
                              [p for p, _ in used]))
    D = {p: np.eye(1, 2 ** n)[0].reshape((2,) * n) for p, n in size.items() if p != SKIP}
    D.update(inputs)
    for _ in range(20000):
        new = {p: np.zeros_like(D[p]) for p in D if p not in inputs}
        for pool, w, expr, src in terms:
            new[pool] += w * np.einsum(expr, *[D[p] for p in src], optimize=True)
        # normalised: the sum of a pool's fractions is an unstable mode of the iteration
        new = {p: x / x.sum() for p, x in new.items()}
        change = max(np.abs(new[p] - D[p]).max() for p in new)
        D.update(new)
        if change < tol:
            return D
    raise RuntimeError("no steady state")


@pytest.mark.parametrize("variant", ["aggregated", "mechanistic"])
def test_emu_matches_isotopomer_balance(variant):
    P = ps.build(variant, {r: 1 for r in ps.load_thermo()["reactions"]})
    network = ps.load_problem()["networks"][ps.VARIANTS[variant][0]]
    equations = {**{r["id"]: r["equation"] for r in network}, **ps.HALF_REACTIONS}
    rng = np.random.default_rng(4)
    net = P.fluxes(P.random_start(rng))[0]
    xch = np.where(P.reversible, rng.uniform(0.1, 1.0, len(net)), 0.0)
    xch[P.rix["PEP_Trp"]] = 0.0
    vf, vb = np.maximum(net, 0) + xch, np.maximum(-net, 0) + xch

    ways, size = [], {}
    for i, r in enumerate(P.rxns):
        left, right = (parse(s) for s in re.split(r" <?-> ", equations[r]))
        ways.append((vf[i], left, right))
        if vb[i] > 0:
            ways.append((vb[i], right, left))
        size.update({p: len(o[0]) for p, o in left + right if o[0]})
    glucose = np.zeros((2,) * 6)
    glucose[1, 1, 0, 0, 0, 0] = 1.0                                    # [1,2-13C2], experiment 0
    D = isotopomers(ways, size, {"GLC": glucose, "CO20": np.array([1.0, 0.0])}, 1e-9)

    sim = P.emu.simulate(jnp.asarray(np.concatenate([vf, vb])))
    inflow = {}
    for flux, _, right in ways:
        for p, _ in right:
            inflow[p] = inflow.get(p, 0.0) + flux
    compared = 0
    for (pool, n), mid in zip(P.targets, sim):
        if pool == SKIP or inflow[pool] < 1e-6:            # no flux: the labelling is arbitrary
            continue
        labels = np.indices(D[pool].shape).sum(0)
        brute = [D[pool][labels == k].sum() for k in range(n + 1)]
        np.testing.assert_allclose(mid[0], brute, atol=1e-6, err_msg=pool)
        compared += 1
    assert compared >= 42
    for pool in ("Succ", "Fum"):
        np.testing.assert_allclose(D[pool], D[pool].transpose(3, 2, 1, 0), atol=1e-9)
    assert np.abs(D["MAL"] - D["MAL"].transpose(3, 2, 1, 0)).max() > 1e-3       # malate is not
