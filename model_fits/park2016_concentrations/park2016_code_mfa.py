#!/usr/bin/env python3
"""
CODE-MFA of the Park et al. 2016 E. coli data: aggregated vs mechanistic models.

Method: code_mfa.py; data and models: park2016_setup.py. For each variant:
  Step 1  MILP: net directions that the balances, concentrations and dG0' (multiTFA ellipsoid)
          allow. A reaction with one feasible direction is linked to its dG.
  Step 2  fit with the other reactions free of their dG; a direction is set when the labelling
          rejects a net flux of zero (SSR + 3.84). Steps 1 and 2 repeat until nothing changes.
  Step 3  enumeration of the feasible direction vectors of the reactions still open.
  Step 4  fit of every vector with every reaction linked (N_STARTS random starts), then 95%
          profile-likelihood intervals. The best vector is reported; intervals are the union over
          the vectors within the threshold of the best SSR.
Then SENSITIVITY refits every variant with other treatments of dG0' and of M+0.

In the mechanistic models the two steps of a split reaction satisfy, at every fit,
    dG(step 1) + dG(step 2) = dG(reaction),   0 > dG(step) > dG(reaction),
which check_steps() verifies on the saved numbers.

Outputs, in results/model_fits/park2016_code_mfa/:
  fit_summary.csv       per variant: SSR and its parts, data, parameters, dof, chi2 bound
  model_comparison.csv  every pair: SSR drop, AIC/BIC; likelihood-ratio and F tests if nested
  sensitivity.csv       SSR and FBA energies for every treatment in SENSITIVITY
  <variant>/directions.csv, starts.csv, dG.csv (with intervals and Park's values), fluxes.csv,
            concentrations.csv, dG0.csv (prior and fitted), residuals.csv, best_x.csv,
            profile_points.csv

Run: uv run python model_fits/park2016_concentrations/park2016_code_mfa.py
"""

import itertools
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["XLA_FLAGS"] = ("--xla_cpu_multi_thread_eigen=false "
                           "intra_op_parallelism_threads=1")

import numpy as np                                                           # noqa: E402
import pandas as pd                                                          # noqa: E402
from scipy.stats import chi2, f as f_dist                                    # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_mfa as cm                                                        # noqa: E402
import park2016_setup as ps                                                  # noqa: E402
from direction_milp import DirectionMILP                                     # noqa: E402

OUT_DIR = ps.RESULTS_DIR
N_WORKERS = 12
N_STARTS = 100
N_STARTS_SEARCH = 12               # starts of the Step 2 and sensitivity fits
SEED = 2016
CONFIDENCE = 0.95
DELTA = chi2.ppf(CONFIDENCE, 1)    # 3.84
MAX_VECTORS = 200
NESTED = ("aggregated", "mechanistic_lumped_ppp")     # the half reactions are not nested
SENSITIVITY = [("ellipsoid", False), ("gaussian", False), ("box", False), ("ellipsoid", True)]

# Park 2016 SI Table 2, E. coli: dG measured from the flux ratios (lb, dG, ub), kJ/mol
PARK_DG = {
    "pgi": (-2.14, -1.59, -1.34), "pfk": (None, None, -6.64), "fba": (-2.08, -1.93, -1.90),
    "tpi": (-0.84, -0.77, -0.74), "gnd": (None, -11.05, -9.67), "eda": (None, -28.32, -13.56),
    "rpi": (-0.668, -0.004, -0.003), "rpe": (-0.09, -0.08, -0.06), "tkt1": (-0.42, -0.39, -0.39),
    "tal": (-5.91, -5.25, -5.21), "tkt2": (-1.79, -1.58, -1.44), "pdh": (None, -19.81, -13.05),
    "akgdh": (None, None, -5.29), "fum": (-0.02, -0.01, -0.01), "mdh": (-0.63, -0.50, -0.45),
}

_PROBLEMS = {}


def problem(variant, directions, mode="ellipsoid", m0=False):
    key = (variant, tuple(sorted(directions.items())), mode, m0)
    if key not in _PROBLEMS:
        if len(_PROBLEMS) > 4:
            _PROBLEMS.clear()
        _PROBLEMS[key] = ps.build(variant, directions, mode, m0)
    return _PROBLEMS[key]


def task_fit(variant, directions, mode, m0, start):
    P = problem(variant, directions, mode, m0)
    t0 = time.time()
    x = P.random_start(np.random.default_rng([SEED, start]))
    if x is None:
        return dict(start=start, SSR=np.inf, converged=False, seconds=time.time() - t0, x=None)
    x, ssr, ok = P.solve(x)
    return dict(start=start, SSR=ssr, converged=ok, seconds=time.time() - t0, x=x)


def task_zero_flux(variant, directions, reaction, x, ssr):
    """SSR with the net flux of a reaction held at zero (None if infeasible)."""
    P = problem(variant, directions)
    row, c = P.quantity(f"net:{P.net_name(reaction)}")
    start = P.feasible_point(x, eq=(row, -c))
    if start is None:
        return reaction, np.inf
    return reaction, P.solve(start, eq=(row, -c), stop_below=ssr + 1e-9)[1]


def task_profile(variant, directions, x, ssr, name, side):
    P = problem(variant, directions)
    end, flag, points, best = P.profile_side(x, ssr, name, side, DELTA)
    return dict(name=name, side=side, end=end, flag=flag, points=points, best=best)


def fit_all(pool, jobs):
    """{job: starts sorted by SSR} for jobs (variant, directions, mode, m0, n_starts)."""
    futures = [[pool.submit(task_fit, *job[:4], s) for s in range(job[4])] for job in jobs]
    return [sorted((f.result() for f in fs), key=lambda s: s["SSR"]) for fs in futures]


def infer_directions(pool, variant):
    """Steps 1-3: (direction vectors, table)."""
    P0 = problem(variant, {})
    source, directions = {}, {}
    for round_ in range(1, 6):                  # Steps 1 and 2
        milp = DirectionMILP(P0)
        milp.fix(directions)
        before = len(directions)
        for r in P0.t_rxns:
            if r in directions:
                continue
            fwd = milp.feasible(r, 1, cm.NET_MIN)
            back = milp.feasible(r, -1, cm.NET_MIN)
            if fwd != back:
                directions[r], source[r] = (1 if fwd else -1), f"thermodynamics, round {round_}"
            elif not fwd:
                raise ValueError(f"{r}: no feasible net flux")
        undecided = [r for r in P0.t_rxns if r not in directions]
        if undecided:
            best = fit_all(pool, [(variant, directions, "ellipsoid", False, N_STARTS_SEARCH)])[0][0]
            P = problem(variant, directions)
            tests = [pool.submit(task_zero_flux, variant, dict(directions), r, best["x"],
                                 best["SSR"]) for r in undecided]
            for t in tests:
                r, ssr = t.result()
                if ssr > best["SSR"] + DELTA:
                    directions[r] = int(np.sign(P.value(best["x"], f"net:{P.net_name(r)}")))
                    source[r] = f"labelling, round {round_} (SSR +{ssr - best['SSR']:.1f} at 0)"
        print(f"[{variant}] round {round_}: {len(directions)} of {len(P0.t_rxns)} directions set",
              flush=True)
        if len(directions) == len(P0.t_rxns) or len(directions) == before:
            break
    milp = DirectionMILP(P0)
    milp.fix(directions)
    vectors = milp.enumerate(MAX_VECTORS)
    if not vectors:
        raise ValueError("the inferred directions are not feasible together")
    table = pd.DataFrame([dict(reaction=r, direction=directions.get(r, 0),
                               source=source.get(r, "enumerated")) for r in P0.t_rxns])
    print(f"[{variant}] {len(vectors)} feasible direction vector(s)", flush=True)
    return vectors, table


def step_names(P):
    return list(dict.fromkeys(s for pair in P.steps.values() for s in pair))


def reported(P):
    """Quantities with an interval: every dG (and step), net flux and concentration."""
    names = [f"dG:{r}" for r in P.t_rxns]
    names += [f"dG:{s}" for s in step_names(P)]
    names += [f"net:{P.net_name(r)}" for r in P.t_rxns]
    return names + [f"lnC:{s}" for s in P.species]


def profile(pool, variant, directions, x, ssr):
    """Intervals of every reported quantity; refits if a profile finds a lower SSR."""
    P = problem(variant, directions)
    for _ in range(4):
        futures = [pool.submit(task_profile, variant, directions, x, ssr, n, side)
                   for n in reported(P) for side in (-1, 1)]
        results = [f.result() for f in futures]
        low, x_low = min((r["best"] for r in results), key=lambda b: b[0])
        if low > ssr - 1e-3:
            break
        x, ssr, _ = P.solve(x_low)
        print(f"[{variant}] profiles found SSR {ssr:.4f}; profiling again", flush=True)
    table = {}
    for r in results:
        s = "lo" if r["side"] < 0 else "hi"
        table.setdefault(r["name"], {})[s] = (r["end"], r["flag"])
    points = pd.DataFrame([dict(quantity=r["name"], value=q, SSR=f)
                           for r in results for q, f in r["points"]])
    return x, ssr, table, points


def check_steps(P, x):
    """Step energies: sum and range. Raises if a condition of the mechanistic model fails."""
    for o, pair in P.steps.items():
        total = P.value(x, f"dG:{o}")
        parts = [P.value(x, f"dG:{s}") for s in pair]
        net, vf, vb = P.fluxes(x)
        from_flux = [-P.RT * np.log(vf[P.rix[s]] / vb[P.rix[s]]) for s in pair]
        if abs(sum(parts) - total) > 1e-9 or not np.allclose(parts, from_flux, rtol=1e-5, atol=1e-6):
            raise ValueError(f"{o}: steps {parts} (fluxes {from_flux}) do not add up to {total}")
        if not all(0 < abs(p) < abs(total) and np.sign(p) == np.sign(total) for p in parts):
            raise ValueError(f"{o}: a step is not closer to equilibrium: {parts}, {total}")


def write_variant(variant, P, x, ssr, intervals, points, starts, directions_table):
    out = OUT_DIR / variant
    out.mkdir(parents=True, exist_ok=True)
    directions_table.to_csv(out / "directions.csv", index=False)
    pd.DataFrame([{k: v for k, v in s.items() if k != "x"} for s in starts]).sort_values(
        "start").to_csv(out / "starts.csv", index=False)
    points.to_csv(out / "profile_points.csv", index=False)
    pd.DataFrame(dict(parameter=P.names, value=x)).to_csv(out / "best_x.csv", index=False)

    def interval(name):
        lo, hi = intervals[name]["lo"], intervals[name]["hi"]
        return dict(lo95=lo[0], hi95=hi[0], lo_flag=lo[1], hi_flag=hi[1])

    rows = []
    for r in P.t_rxns + step_names(P):
        park = PARK_DG.get(r, (None,) * 3)
        rows.append(dict(reaction=r, dG=P.value(x, f"dG:{r}"), **interval(f"dG:{r}"),
                         park_lo=park[0], park_dG=park[1], park_hi=park[2]))
    dg = pd.DataFrame(rows)
    dg.to_csv(out / "dG.csv", index=False)
    net, vf, vb = P.fluxes(x)
    flux = pd.DataFrame(dict(reaction=P.rxns, reversible=P.reversible, net=net, v_f=vf, v_b=vb))
    ends = {P.net_name(r): interval(f"net:{P.net_name(r)}") for r in P.t_rxns}
    for col in ("lo95", "hi95", "lo_flag", "hi_flag"):
        flux[col] = [ends.get(r, {}).get(col) for r in P.rxns]
    flux.to_csv(out / "fluxes.csv", index=False)
    conc = ps.load_concentrations()
    single = {s[0]: (v, sd) for s, v, sd in conc["measured"] if len(s) == 1}
    rows = []
    for s in P.species:
        i = interval(f"lnC:{s}")
        rows.append(dict(species=s, conc=np.exp(P.value(x, f"lnC:{s}")), lo95=np.exp(i["lo95"]),
                         hi95=np.exp(i["hi95"]), lo_flag=i["lo_flag"], hi_flag=i["hi_flag"],
                         measured=single.get(s, (None,))[0]))
    pd.DataFrame(rows).to_csv(out / "concentrations.csv", index=False)
    z = P.L @ x[P.i_z]
    pd.DataFrame(dict(reaction=P.t_rxns, dG0_multitfa=P.dG0, dG0_fit=P.dG0 + z,
                      shift_in_se=z / np.sqrt((P.L ** 2).sum(1)))).to_csv(
        out / "dG0.csv", index=False)
    r = np.asarray(P.residual(x))
    n = len(P.data)
    lab = pd.DataFrame(P.labels[:n], columns=["kind", "experiment", "name", "isotopologue"])
    lab["measured"], lab["sd"], lab["residual"] = P.data, P.sd, r[:n]
    lab["fitted"] = P.data + r[:n] * P.sd
    lab.to_csv(out / "residuals.csv", index=False)
    return dg


def summary_row(variant, P, x, ssr, starts, n_vectors):
    dof = P.n_data - P.n_params
    ok = [s["SSR"] for s in starts if np.isfinite(s["SSR"])]
    return dict(variant=variant, SSR=ssr, **{f"SSR_{k}": v for k, v in P.ssr_parts(x).items()},
                n_data=P.n_data, n_params=P.n_params, dof=dof,
                chi2_hi=chi2.ppf(0.975, dof), accepted=ssr <= chi2.ppf(0.975, dof),
                z_norm=np.linalg.norm(x[P.i_z]), z_radius=P.z_radius, max_violation=P.violation(x),
                n_vectors=n_vectors, n_starts=len(starts), n_feasible=len(ok),
                n_within_0p1=sum(v <= ssr + 0.1 for v in ok))


def compare(rows):
    out = []
    for small, large in itertools.combinations(rows, 2):
        a, m = rows[small], rows[large]
        drop, extra = a["SSR"] - m["SSR"], m["n_params"] - a["n_params"]
        row = dict(reference=small, model=large, SSR_reference=a["SSR"], SSR_model=m["SSR"],
                   SSR_drop=drop, extra_params=extra, dAIC=2 * extra - drop,
                   dBIC=extra * np.log(m["n_data"]) - drop, nested=(small, large) == NESTED)
        if row["nested"]:
            f_stat = (drop / extra) / (m["SSR"] / m["dof"])
            row.update(p_LRT=chi2.sf(drop, extra), F=f_stat,
                       p_F=f_dist.sf(f_stat, extra, m["dof"]))
        out.append(row)
    return pd.DataFrame(out)


def fit_variant(pool, variant):
    """Steps 1-4 for one variant: writes its tables and returns (directions, summary row)."""
    vectors, table = infer_directions(pool, variant)
    fits = fit_all(pool, [(variant, d, "ellipsoid", False, N_STARTS) for d in vectors])
    best = [f[0] for f in fits]
    order = sorted(range(len(vectors)), key=lambda k: best[k]["SSR"])
    keep = [k for k in order if best[k]["SSR"] <= best[order[0]]["SSR"] + DELTA]

    # profile every direction vector within the threshold; intervals are their union
    intervals, all_points = {}, []
    for rank, k in enumerate(keep):
        x, ssr, ends, points = profile(pool, variant, vectors[k], best[k]["x"], best[k]["SSR"])
        all_points.append(points.assign(vector=rank))
        if rank == 0:
            x_best, ssr_best = x, ssr
        for name, e in ends.items():
            old = intervals.setdefault(name, dict(e))
            old["lo"] = min(old["lo"], e["lo"], key=lambda v: v[0])
            old["hi"] = max(old["hi"], e["hi"], key=lambda v: v[0])

    directions, starts = vectors[keep[0]], fits[keep[0]]
    P = problem(variant, directions)
    check_steps(P, x_best)
    dg = write_variant(variant, P, x_best, ssr_best, intervals, pd.concat(all_points), starts,
                       table)
    print(f"[{variant}] SSR {ssr_best:.2f}\n{dg.round(3).to_string(index=False)}", flush=True)
    return directions, summary_row(variant, P, x_best, ssr_best, starts, len(vectors))


def sensitivity(pool, directions):
    """Refits of every variant with each treatment of dG0' and M+0 in SENSITIVITY."""
    jobs = [(v, directions[v], mode, m0, N_STARTS_SEARCH)
            for mode, m0 in SENSITIVITY for v in ps.VARIANTS]
    rows = []
    for (v, d, mode, m0, _), starts in zip(jobs, fit_all(pool, jobs)):
        P, x = problem(v, d, mode, m0), starts[0]["x"]
        check_steps(P, x)
        energies = ["fba", "tpi", "tkt1", "tkt2", "tal"] + step_names(P)
        rows.append(dict(dG0=mode, fit_m0=m0, variant=v, SSR=starts[0]["SSR"],
                         **{f"dG_{q}": P.value(x, f"dG:{q}") for q in energies}))
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    directions, rows = {}, {}
    with ProcessPoolExecutor(N_WORKERS, mp_context=mp.get_context("spawn")) as pool:
        for variant in ps.VARIANTS:
            directions[variant], rows[variant] = fit_variant(pool, variant)
        pd.DataFrame(rows.values()).to_csv(OUT_DIR / "fit_summary.csv", index=False)
        table = compare(rows)
        table.to_csv(OUT_DIR / "model_comparison.csv", index=False)
        print(table.T.to_string(header=False), flush=True)

        table = sensitivity(pool, directions)
        table.to_csv(OUT_DIR / "sensitivity.csv", index=False)
        print(table.round(3).to_string(index=False))
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
