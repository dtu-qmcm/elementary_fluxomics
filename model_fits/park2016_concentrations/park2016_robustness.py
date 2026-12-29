#!/usr/bin/env python3
"""
Robustness of the Park 2016 CODE-MFA comparison (park2016_code_mfa.py): which mechanism improves
the fit, on which data the improvement rests, whether noise can produce it, and whether the
misfit exceeds the noise.

Parts (each saved when done), in results/model_fits/park2016_code_mfa/robustness/:
  mechanisms.csv     fits of every model of ps.VARIANTS and ps.TEST_VARIANTS: one mechanism at a
                     time, and aldolase releasing DHAP before GAP
  leave_out.csv      refits without one metabolite at a time, and without the WORST worst-fitted
                     metabolites of the mechanistic fit together
  error_models.csv   refits with other SDs: pooled over isotopologues of similar abundance, and
                     that SD / sqrt(replicates); pooled SDs are raised to the authors' floor
  bootstrap.csv      fits of simulated data, N_BOOT per scenario of SCENARIOS
  bootstrap_metabolites.csv, bootstrap_summary.csv
  equal_pools.csv    disagreement between measurements that every model predicts to be equal,
                     against its distribution in the simulated data (needs no flux model)

Simulated data: the truth is a fitted model; every isotopologue gets as many replicates as were
measured, with the pooled SD, and its SD is then estimated from them as the authors did
(replicate SD raised to sqrt(0.1 x mean variance)). With 2 replicates for most values this SD is
itself uncertain, so the SSR does not follow the chi2 distribution. "systematic" scenarios add
an error shared by the replicates, scaled so that the misfit is as large as in the real data.

Directions of the net fluxes are those of the published comparison (all forward).

Run: uv run python model_fits/park2016_concentrations/park2016_robustness.py
"""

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

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(SCRIPT_DIR), str(SCRIPT_DIR.parents[1] / "data_sources" / "literature")]
import literature_common as lc                                               # noqa: E402
import park2016_setup as ps                                                  # noqa: E402

FIT_DIR = ps.RESULTS_DIR
OUT_DIR = FIT_DIR / "robustness"
RAW = ps.PROJECT_DIR / "data_sources" / "literature" / "park2016" / "raw" / "ecoli_mea.xlsx"
SHEETS = ("12_13C", "3_13C", "5050_13C")       # in the order of the experiments of ecoli.json
N_WORKERS = 12
N_STARTS = 12                                  # random starts of the mechanism fits
N_BOOT = 50
SEED = 2016
WORST = 10
POOL_WINDOW = 41                               # isotopologues of similar abundance per pooled SD
LEAVE_OUT_VARIANTS = ("aggregated", "mechanistic_lumped_ppp", "tkt_tal_only", "mechanistic")
# scenario -> (true model, systematic error, fitted models)
SCENARIOS = {
    "aggregated": ("aggregated", False, tuple(ps.VARIANTS)),
    "aggregated_systematic": ("aggregated", True, tuple(ps.VARIANTS)),
    "mechanistic": ("mechanistic", False, ("mechanistic",)),
}
EQUAL_POOLS = [("R5P", "PRPP"), ("PYR", "Ala"), ("PGA", "PSer"), ("AKV", "Val"), ("Asp", "Asn"),
               ("OGA", "Glu", "Gln", "Pro", "ORN")]
ENERGIES = ("fba", "tkt1", "tkt2", "tal")
_PROBLEMS = {}


def problem(variant):
    """(model, its data, its SDs), built once per process."""
    if variant not in _PROBLEMS:
        P = ps.build(variant, {r: 1 for r in ps.load_thermo()["reactions"]})
        _PROBLEMS[variant] = P, P.data.copy(), P.sd.copy()
    return _PROBLEMS[variant]


def start_x(variant):
    P = problem(variant)[0]
    return ps.load_fit(P, FIT_DIR / variant) if variant in ps.VARIANTS else None


def replicates():
    """Per measured isotopologue: experiment, metabolite, isotopologue, mean, replicate count,
    replicate variance, pooled SD."""
    rows = []
    for e, (sheet, expt) in enumerate(zip(SHEETS, ps.load_problem()["experiments"], strict=True)):
        raw = [[float(v) for v in r[1:] if isinstance(v, (int, float))]
               for r in lc.sheet_rows(RAW, sheet)]
        want = [(m["metabolite"], k, v) for m in expt["ms"] for k, v in enumerate(m["mid"])]
        for (met, k, mid), v in zip(want, raw, strict=True):
            if abs(np.mean(v) - mid) > 1e-9:
                raise ValueError(f"{sheet} {met} M+{k}: replicates do not average to the MID")
            rows.append(dict(experiment=e, name=met, isotopologue=k, mean=mid, n=len(v),
                             var=np.var(v, ddof=1)))
    t = pd.DataFrame(rows)
    order = t["mean"].sort_values(kind="stable").index
    t.loc[order, "pooled_sd"] = np.sqrt(t["var"].loc[order].rolling(
        POOL_WINDOW, center=True, min_periods=POOL_WINDOW // 2).mean())
    return t


def rows_of(P, table):
    """Row of the replicate table of every MID value of P.data."""
    at = {k: i for i, k in enumerate(zip(table.experiment, table.name, table.isotopologue))}
    return np.array([at[e, m, k] for kind, e, m, k in P.labels if kind == "mid"])


def equal_pool_ssr(table, mean, sd):
    """SSR of each group of EQUAL_POOLS about its weighted mean, without M+0."""
    out = {}
    for group in EQUAL_POOLS:
        ssr = 0.0
        for _, g in table[table.name.isin(group) & (table.isotopologue > 0)].groupby(
                ["experiment", "isotopologue"]):
            y, w = mean[g.index], sd[g.index] ** -2.0
            ssr += float((w * (y - (w * y).sum() / w.sum()) ** 2).sum())
        out["=".join(group)] = ssr
    return out


def task_fit(variant, tag, start, data=None, sd=None):
    """One fit; start 0 is the saved fit of the model (if any), the others are random."""
    P, data0, sd0 = problem(variant)
    P.set_data(data0 if data is None else data, sd0 if sd is None else sd)
    x = start_x(variant) if start == 0 else None
    if x is None:
        x = P.random_start(np.random.default_rng([SEED, start]))
    if x is None:
        return variant, tag, None
    x, ssr, _ = P.solve(x)
    row = dict(SSR=ssr, n_data=P.n_data, n_params=P.n_params,
               **{f"dG_{q}": P.value(x, f"dG:{q}") for q in ENERGIES},
               **{f"dG_{s}": P.value(x, f"dG:{s}") for pair in P.steps.values() for s in pair})
    r2 = np.asarray(P.residual(x)) ** 2
    mets = {}
    for lab, v in zip(P.labels, r2):
        if lab[0] == "mid":
            mets[lab[2]] = mets.get(lab[2], 0.0) + float(v)
    return variant, tag, dict(row, metabolites=mets)


def best_fits(pool, jobs):
    """{(tag, variant): best fit} of jobs (variant, tag, start, data, sd)."""
    futures = [pool.submit(task_fit, *job) for job in sorted(jobs, key=lambda j: j[0])]
    best = {}
    for f in futures:
        variant, tag, fit = f.result()
        if fit and fit["SSR"] < best.get((tag, variant), {"SSR": np.inf})["SSR"]:
            best[tag, variant] = fit
    return best


def table_of(best, tag_names):
    return pd.DataFrame([{**dict(zip(tag_names, tag)), "variant": v,
                          **{k: x for k, x in fit.items() if k != "metabolites"}}
                         for (tag, v), fit in best.items()]).sort_values([*tag_names, "variant"])


def simulate(scenario, i, truth, table, extra):
    """One simulated data set: (mean, sd) of every isotopologue, factors of the other data."""
    rng = np.random.default_rng([SEED, list(SCENARIOS).index(scenario), i])
    noise = table.pooled_sd.to_numpy()
    shift = extra * noise * rng.normal(size=len(table))
    reps = [t + s + rng.normal(0, sd, n)
            for t, s, sd, n in zip(truth, shift, noise, table.n)]
    var = np.array([np.var(r, ddof=1) for r in reps])
    return np.array([r.mean() for r in reps]), np.sqrt(np.maximum(var, 0.1 * var.mean()))


def mechanisms(pool):
    """Fits of every model; returns {model: best fit}."""
    models = [*ps.VARIANTS, *ps.TEST_VARIANTS]
    best = best_fits(pool, [(v, (), s) for v in models for s in range(N_STARTS + 1)])
    t = table_of(best, ()).set_index("variant").loc[models]
    t.insert(1, "SSR_drop", t.SSR["aggregated"] - t.SSR)
    t.insert(2, "dBIC", (t.n_params - t.n_params["aggregated"]) * np.log(t.n_data) - t.SSR_drop)
    t.to_csv(OUT_DIR / "mechanisms.csv")
    print("mechanisms", t.round(2).to_string(), sep="\n", flush=True)
    return {v: best[(), v] for v in models}


def leave_out(pool, real):
    """Refits without one metabolite at a time, and without the worst-fitted ones together."""
    P, _, sd0 = problem("mechanistic")
    names = np.array([lab[2] if lab[0] == "mid" else "" for lab in P.labels])
    contributions = real["mechanistic"]["metabolites"]
    worst = sorted(contributions, key=lambda m: -contributions[m])[:WORST]
    groups = {m: [m] for m in sorted(set(names) - {""})}
    all_worst = f"{WORST} worst: " + " ".join(worst)
    groups[all_worst] = worst
    jobs = []
    for tag, mets in groups.items():
        sd = np.where(np.isin(names, mets), np.inf, sd0)
        jobs += [(v, (tag,), s, None, sd) for v in LEAVE_OUT_VARIANTS for s in (0, 1)]
    t = table_of(best_fits(pool, jobs), ("left_out",))
    t.to_csv(OUT_DIR / "leave_out.csv", index=False)

    w = t.pivot(index="left_out", columns="variant", values="SSR")
    drops = pd.DataFrame({
        "FBA split": w["aggregated"] - w["mechanistic_lumped_ppp"],
        "FBA split, with half reactions": w["tkt_tal_only"] - w["mechanistic"],
        "half reactions": w["mechanistic_lumped_ppp"] - w["mechanistic"],
        "SSR mechanistic": w["mechanistic"]})
    print("leave_out", drops.describe().round(1).to_string(),
          w.loc[["FBP", all_worst]].round(1).to_string(), sep="\n", flush=True)


def error_models(pool, table, mid_rows):
    """Refits with pooled SDs, and with pooled SDs of the mean."""
    sd0, n_mid = problem("mechanistic")[2], len(mid_rows)
    pooled = sd0.copy()
    pooled[:n_mid] = np.maximum(table.pooled_sd.to_numpy()[mid_rows], sd0[:n_mid].min())
    of_mean = pooled.copy()
    of_mean[:n_mid] /= np.sqrt(table.n.to_numpy()[mid_rows])
    jobs = [(v, (tag,), s, None, sd)
            for tag, sd in (("pooled SD", pooled), ("pooled SD / sqrt(n)", of_mean))
            for v in LEAVE_OUT_VARIANTS for s in range(3)]
    t = table_of(best_fits(pool, jobs), ("sds",))
    t.to_csv(OUT_DIR / "error_models.csv", index=False)
    print("error_models", t.round(2).to_string(index=False), sep="\n", flush=True)


def bootstrap(pool, table, mid_rows, real):
    """Fits of the simulated data of every scenario. Returns them and the disagreement of the
    pools that should be equal in each data set."""
    P, _, sd0 = problem("mechanistic")
    n_mid, dof = len(mid_rows), P.n_data - P.n_params
    weight = table.pooled_sd.to_numpy()[mid_rows] / sd0[:n_mid]
    jobs, pool_ssrs = [], []
    for scenario, (model, systematic, fitted) in SCENARIOS.items():
        Q = problem(model)[0]
        x = ps.load_fit(Q, FIT_DIR / model)
        mids = Q.simulate_mids(x)
        at = {m: k for k, (m, _) in enumerate(Q.targets)}
        truth = np.array([float(mids[at[m]][e, k]) for e, m, k in
                          zip(table.experiment, table.name, table.isotopologue)])
        others = Q.predictions(x)[n_mid:]                    # fluxes and concentrations
        # excess SSR of the real fit, as an error in units of the pooled SD
        excess = max(real[model]["SSR"] - dof, 0) if systematic else 0.0
        extra = np.sqrt(excess / (weight ** 2).sum())
        for i in range(N_BOOT):
            mean, sd = simulate(scenario, i, truth, table, extra)
            pool_ssrs.append(dict(scenario=scenario, i=i, **equal_pool_ssr(table, mean, sd)))
            rng = np.random.default_rng([SEED, 77, i])
            noisy = others + sd0[n_mid:] * rng.normal(size=len(others))
            data = np.concatenate([mean[mid_rows], noisy])
            sds = np.concatenate([sd[mid_rows], sd0[n_mid:]])
            jobs += [(v, (scenario, i), s, data, sds) for v in fitted for s in (0, 1)]
    best = best_fits(pool, jobs)
    table_of(best, ("scenario", "i")).to_csv(OUT_DIR / "bootstrap.csv", index=False)
    return best, pd.DataFrame(pool_ssrs)


def summarise_bootstrap(best, real):
    """SSRs, SSR drops and FBA energies of the simulated data against the real ones."""
    rows = []
    for scenario, (_, _, fitted) in SCENARIOS.items():
        def simulated(v, key):
            return np.array([best[(scenario, i), v][key] for i in range(N_BOOT)])

        items = {f"SSR {v}": (simulated(v, "SSR"), real[v]["SSR"]) for v in fitted}
        for a, b in (("aggregated", "mechanistic_lumped_ppp"),
                     ("mechanistic_lumped_ppp", "mechanistic")):
            if a in fitted and b in fitted:
                items[f"SSR drop {a} -> {b}"] = (simulated(a, "SSR") - simulated(b, "SSR"),
                                                 real[a]["SSR"] - real[b]["SSR"])
        items.update({f"dG_fba {v}": (simulated(v, "dG_fba"), real[v]["dG_fba"]) for v in fitted})
        for name, (s, r) in items.items():
            rows.append(dict(scenario=scenario, quantity=name, real=r, median=np.median(s),
                             lo95=np.quantile(s, 0.025), hi95=np.quantile(s, 0.975), max=s.max(),
                             p_at_least_real=(1 + (s >= r).sum()) / (1 + N_BOOT)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT_DIR / "bootstrap_summary.csv", index=False)
    print("bootstrap", t.round(3).to_string(index=False), sep="\n", flush=True)


def real_against_simulated(sim, real, file_name):
    """Per column of sim (one row per simulated data set): its distribution and the real value."""
    t = pd.DataFrame({"real": pd.Series(real), "median_simulated": sim.median(),
                      "q95_simulated": sim.quantile(0.95), "max_simulated": sim.max()})
    t["p"] = [(1 + (sim[k] >= t.real[k]).sum()) / (1 + len(sim)) for k in t.index]
    t["excess"] = t.real - t.median_simulated
    t = t.sort_values("excess", ascending=False)
    t.to_csv(OUT_DIR / file_name, index_label="name")
    print(file_name, t.head(20).round(3).to_string(), sep="\n", flush=True)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = replicates()
    P, data0, _ = problem("mechanistic")
    mid_rows = rows_of(P, table)
    if not np.allclose(table["mean"].to_numpy()[mid_rows], data0[:len(mid_rows)]):
        raise ValueError("data and replicates are not in the same order")

    with ProcessPoolExecutor(N_WORKERS, mp_context=mp.get_context("spawn")) as pool:
        real = mechanisms(pool)
        leave_out(pool, real)
        error_models(pool, table, mid_rows)
        best, pool_ssrs = bootstrap(pool, table, mid_rows, real)

    summarise_bootstrap(best, real)
    sim = pd.DataFrame([best[("mechanistic", i), "mechanistic"]["metabolites"]
                        for i in range(N_BOOT)])
    real_against_simulated(sim, real["mechanistic"]["metabolites"], "bootstrap_metabolites.csv")
    sim = pool_ssrs.query("scenario == 'mechanistic'").drop(columns=["scenario", "i"])
    sd = np.sqrt(np.maximum(table["var"], 0.1 * table["var"].mean())).to_numpy()
    real_against_simulated(sim, equal_pool_ssr(table, table["mean"].to_numpy(), sd),
                           "equal_pools.csv")
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
