#!/usr/bin/env python3
"""Fit the Park et al. (2019) 13C + 2H labelling data, lumped and elementary networks.

Park, Tanner, Wei et al., Nat Chem Biol 15:1001 (2019), doi:10.1038/s41589-019-0364-9.
Data and networks come from data_sources/park2019/ (parse_park2019.py and
build_park_models.py write models/park2019/).

For each of the 11 conditions (E. coli NH4, Arg, N-upshift, P-limited, P-upshift,
anaerobic, O2-upshift; iBMK DMSO and oligomycin; C. acetobutylicum and C. cellulolyticum)
and each network variant:
  lumped      the paper's network (glycolysis, PPP, ED pathway in E. coli) with
              TKT1/TKT2/TAL as five half reactions through the enzyme-bound carriers EC2
              and EC3; FBA is one reaction
  elementary  as lumped, with FBA -> FBA1 + FBA2 (enzyme-bound DHAP carbanion)
The variants differ only in FBA. The run with the paper's own network (TKT/TAL lumped) as
the reference is kept in results/paper_scripts/park2019_fit_paper_network/.
The saved results predate the switch to the paper's SDs (2026-12-28): they were fitted with
sd = max(replicate SD, 0.004).
the script
  1. fits net and exchange fluxes to both tracer experiments at once ([1,2-13C2]- and
     [5-2H1]glucose MIDs plus the measured fluxes), from N_STARTS random feasible starts.
     MIDs are weighted by the paper's SDs, its percentile-clipped replicate variances (see
     parse_park2019.py). Each elementary fit gets one more start, from
     the lumped best fit (FBA2 at equilibrium), so it is never worse than the lumped one
     (the lumped model is its FBA2 -> equilibrium limit). Each start runs SLSQP on the SSR scaled by its
     starting value, restarted from its own solution until the SSR stops improving
     (unscaled SLSQP stalls on SSRs of ~1e5).
  2. profiles the 95% likelihood-ratio interval (delta SSR = chi2(0.95, 1) = 3.84, the
     paper's cutoff) of every reported dG quantity: the SSR is minimised with the
     quantity held at a value, stepping outwards from the best fit and bisecting the
     crossing. Each solve starts on the constraint (one exchange flux moved there), and a
     solve that ends slightly outside the net-flux bounds is projected back. A side whose
     end is set by the exchange-flux bounds is flagged 'bound'. dG = -RT ln(v_f / v_b) at
     T = 310.15 K, summed over a quantity's reactions.

Everything is set by the constants below (there are no command-line arguments). The fits
and profiles of all (condition, variant) pairs share one pool of worker processes, which
runs tasks in submission order: every fit runs first, then each pair's report and profiles.

Outputs, in results/paper_scripts/park2019_fit/:
  <variant>/<condition>/
    fit_summary.csv       SSR, measurements, parameters, dof, 95% chi2 range, accepted
                          (empty when dof <= 0: no test), best start, starts within 1 of
                          the best SSR, solvent 2H enrichment, leak_PGI and leak_RPI (the
                          fitted solvent-leak fractions)
    fitted_fluxes.csv     per reaction: net, xch, v_f, v_b, dG at the best fit
    fitted_dG.csv         every dG quantity at the best fit
    mid_fit.csv           per isotopologue: measured, sd, simulated, (sim - meas)/sd
    flux_fit.csv          measured vs fitted fluxes
    start_objectives.csv  SSR, iterations and time of every start; origin random, lumped best
                          fit (start NESTED_START, elementary only) or profile (refits)
    best_theta.csv        the best parameter vector (net / x_scale of the free reactions, ln xch)
    dG_profiles.csv       per quantity: best dG, 95% interval, pseudo-s.e. (interval/4, as
                          the paper's SI), how each side ended: threshold (SSR crossed
                          the cutoff), bound (at the end, the exchange flux of every
                          reaction of the quantity sits at the bound that stops it moving
                          the quantity further, so the bound, not the labelling, sets the
                          end), solver (a constrained fit failed: before the crossing, or
                          while bisecting it, in which case the end is the outer bracket
                          point), limit (PROFILE_LIMIT kJ/mol from the best fit); ssr_ref,
                          the SSR the intervals are relative to, and ssr_best_seen, the
                          lowest SSR of any profile point (lower only if the last allowed
                          round still improved the optimum; the log warns)
    profile_points.csv    every profile point (dG, SSR)
  ssr_summary.csv         fit_summary rows of every pair on disk (this run's and earlier ones)
  dG_summary.csv          dG intervals of every pair on disk next to the SI values (dG +- s.e.)

Run: uv run python paper_scripts/park2019_fit/fit_park2019.py
"""

import multiprocessing as mp
import os
import sys
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# One BLAS thread per process: the workers already use every CPU
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import brentq, linprog, minimize  # noqa: E402
from scipy.stats import chi2  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))
import park_model as pm  # noqa: E402

# ============================================================================
# Settings
# ============================================================================

CONDITIONS = ["ecoli_nh4", "ecoli_arg", "ecoli_nup", "ecoli_plim", "ecoli_pup", "ecoli_anaer",
              "ecoli_oup", "ibmk_dmso", "ibmk_olig", "cacet", "ccell"]
MODELS = ["lumped", "elementary"]
N_STARTS = 100                    # random starts per (condition, variant), as the paper
NESTED_START = -100               # start id of each elementary fit's start from the lumped
                                  # best fit (task_nested); profile refits are -1, -2, ...
STARTS_PER_TASK = 2
N_WORKERS = 12
RUN_PROFILES = True
RNG_SEED = 2019

SLSQP_FTOL = 1e-12                # on the SSR scaled by its value at the start of a round
SLSQP_MAXITER = 1000
MAX_ROUNDS = 6                    # SLSQP restarts from its own solution
ROUND_RTOL = 1e-6                 # stop restarting when the SSR improves less than this
FEASIBILITY_TOL = 1e-7

CONFIDENCE = 0.95
PROFILE_DCHI2 = float(chi2.ppf(CONFIDENCE, 1))   # 3.84
PROFILE_FIRST_STEP = 0.05         # kJ/mol
PROFILE_MAX_STEP = 4.0            # kJ/mol
PROFILE_TOL = 0.01                # kJ/mol, bisection tolerance of an interval end
PROFILE_LIMIT = 60.0              # kJ/mol from the best fit: stop stepping
CONSTRAINT_TOL = 1e-4             # on ln(v_f/v_b) of a held quantity (RT x 1e-4 = 0.0003 kJ/mol)
IMPROVEMENT_TOL = 1e-3            # a profile point this far below the best SSR replaces it
MAX_PROFILE_ROUNDS = 3            # profiling rounds per pair: the first, plus re-profiles from
                                  # an optimum the previous round improved

RESULTS_DIR = PROJECT_DIR / "results" / "paper_scripts" / "park2019_fit"
SI_DG = PROJECT_DIR / "models" / "park2019" / "published" / "dG_si.csv"

warnings.filterwarnings("ignore", category=DeprecationWarning)

# ============================================================================
# Optimisation (worker processes)
# ============================================================================

_PROBLEMS = {}


def problem(condition, variant):
    """The (cached) ParkProblem of this worker process."""
    key = (condition, variant)
    if key not in _PROBLEMS:
        _PROBLEMS[key] = pm.ParkProblem(condition, variant)
    return _PROBLEMS[key]


def repair(P, theta):
    """The point nearest theta (L1, in the free net fluxes) that meets the net-flux bounds.

    SLSQP can stop a little outside the linear inequalities (1e-7 to 1e-5 in our runs) when
    its line search fails; the exchange coordinates are only box-bounded and are clipped.
    """
    n = P.n_free
    lo = [b if b is not None else -np.inf for b, _ in P.theta_bounds[:n]]
    hi = [b if b is not None else np.inf for _, b in P.theta_bounds[:n]]
    x0 = np.clip(theta[:n], lo, hi)
    A = P.A_ineq[:, :n]
    eye = np.eye(n)
    # variables [x, t]: minimise sum(t) with |x - x0| <= t and A x >= c
    res = linprog(np.concatenate([np.zeros(n), np.ones(n)]),
                  A_ub=np.block([[eye, -eye], [-eye, -eye], [-A, np.zeros_like(A)]]),
                  b_ub=np.concatenate([x0, -x0, -P.c_ineq]),
                  bounds=list(zip(lo, hi)) + [(0, None)] * n, method="highs",
                  options=dict(primal_feasibility_tolerance=1e-10))
    if res.status != 0:
        return theta
    out = np.array(theta, float)
    out[:n] = res.x[:n]
    return out


def optimize(P, theta, eq=None, restore=None):
    """Minimise the SSR from theta with SLSQP rounds; eq = (fun, jac, scale) holds a quantity.

    A round that ends outside the bounds is repaired (repair, then restore(theta), which puts
    the held quantity back on target) before it is judged. Returns (theta, SSR, iterations,
    feasible).
    """
    cons = [{"type": "ineq", "fun": lambda t: P.A_ineq @ t - P.c_ineq, "jac": lambda t: P.A_ineq}]
    if eq is not None:
        cons.append({"type": "eq", "fun": eq[0], "jac": eq[1]})
    theta = np.asarray(theta, float)
    ssr = P.ssr(theta)
    nit, best = 0, None
    prev_feasible = eq is None
    lo = [b if b is not None else -np.inf for b, _ in P.theta_bounds]
    hi = [b if b is not None else np.inf for _, b in P.theta_bounds]
    for _ in range(MAX_ROUNDS):
        scale = 1.0 / max(ssr, 1.0)
        try:
            res = minimize(lambda t: P.ssr(t) * scale, theta, jac=lambda t: P.ssr_grad(t) * scale,
                           method="SLSQP", bounds=P.theta_bounds, constraints=cons,
                           options=dict(maxiter=SLSQP_MAXITER, ftol=SLSQP_FTOL))
        except (ValueError, np.linalg.LinAlgError):
            break
        nit += res.nit
        x = np.clip(res.x, lo, hi)
        if P.max_violation(x) >= FEASIBILITY_TOL:
            x = repair(P, x)
            if restore is not None:
                x = restore(x)
        new = P.ssr(x)
        if not np.isfinite(new):
            break
        feasible = P.max_violation(x) < FEASIBILITY_TOL and (
            eq is None or abs(eq[0](x)) * eq[2] < CONSTRAINT_TOL)
        if feasible and (best is None or new < best[1]):
            best = (x, new)
        # a round that ends infeasible is continued from where it stopped
        if feasible and prev_feasible and ssr - new < ROUND_RTOL * max(new, 1.0):
            break
        theta, ssr, prev_feasible = x, new, feasible
    if best is None:
        return theta, np.inf, nit, False
    return best[0], best[1], nit, True


def task_fit(condition, variant, start_ids):
    P = problem(condition, variant)
    out = []
    for start in start_ids:
        rng = np.random.default_rng([RNG_SEED, start])
        t0 = time.time()
        theta0 = P.random_start(rng)
        ssr0 = P.ssr(theta0)
        theta, ssr, nit, feasible = optimize(P, theta0)
        out.append(dict(start=start, origin="random", SSR_start=ssr0, SSR=ssr, iterations=nit,
                        feasible=feasible, seconds=time.time() - t0, theta=theta))
        print(f"  [{condition}/{variant}] start {start}: SSR {ssr0:.4g} -> {ssr:.4f} "
              f"({nit} it, {time.time() - t0:.0f} s)", flush=True)
    return out


def task_nested(condition, theta_lumped):
    """One elementary start from the lumped best fit (ParkProblem.from_lumped): the
    elementary model contains the lumped one as FBA2 -> equilibrium, so this start keeps the
    elementary SSR at or below the lumped one when the random starts miss that region."""
    P_l, P_e = problem(condition, "lumped"), problem(condition, "elementary")
    t0 = time.time()
    theta0 = P_e.from_lumped(P_l, np.asarray(theta_lumped, float))
    ssr0 = P_e.ssr(theta0)
    theta, ssr, nit, feasible = optimize(P_e, theta0)
    print(f"  [{condition}/elementary] start from the lumped best fit: SSR {ssr0:.4f} -> "
          f"{ssr:.4f} ({nit} it, {time.time() - t0:.0f} s)", flush=True)
    return [dict(start=NESTED_START, origin="lumped best fit", SSR_start=ssr0, SSR=ssr,
                 iterations=nit, feasible=feasible, seconds=time.time() - t0, theta=theta)]


def held(P, terms, target_q, theta_ref):
    """Equality constraint q(theta) = target_q and its Jacobian.

    The constraint is divided by the norm of dq/dtheta at theta_ref: near a small exchange
    flux that norm reaches ~1e6, and SLSQP's line search then fails from warm starts.
    """
    scale = max(1.0, float(np.linalg.norm(P.log_ratio(theta_ref, terms)[1])))
    return (lambda t: (P.log_ratio(t, terms)[0] - target_q) / scale,
            lambda t: P.log_ratio(t, terms)[1][None, :] / scale,
            scale)


def on_target(P, terms, theta, target_q):
    """theta moved onto q = target_q by changing one ln(xch) of the quantity's reactions.

    Starting SLSQP on the constraint avoids its first restoration step, which goes mostly
    along the net fluxes (the largest components of dq/dtheta) and fails on their steep
    SSR. q is monotonic in each exchange flux, so a bracketed root is unique. Returns theta
    unchanged if no single exchange flux reaches the target within its bounds.
    """
    names = P.theta_names()
    q0, dq = P.log_ratio(theta, terms)
    cols = sorted((names.index(f"ln_xch:{rxn}") for rxn, _ in terms), key=lambda j: -abs(dq[j]))
    for j in cols:
        lo, hi = P.theta_bounds[j]

        def f(phi):
            t = theta.copy()
            t[j] = phi
            return P.log_ratio(t, terms)[0] - target_q

        for end in (lo, hi):
            if np.sign(f(end)) != np.sign(q0 - target_q):
                phi = brentq(f, min(theta[j], end), max(theta[j], end), xtol=1e-12)
                t = theta.copy()
                t[j] = phi
                return t
    return theta


def at_bound(P, theta, terms, side, rtol=1e-3):
    """Whether exchange-flux bounds stop every reaction of the quantity moving it towards side.

    Moving dG towards side (-1 more negative, +1 less negative) needs q = -dG/RT to change by
    -side. Reaction k does that by changing ln(xch_k) in the direction of -side * dq/dln(xch_k),
    unless xch_k sits at its bound in that direction. Reactions with net = 0 (dq/dln xch = 0)
    cannot move q and are skipped.
    """
    names = P.theta_names()
    _, dq = P.log_ratio(theta, terms)
    _, xch = P.split(theta)
    blocked = False
    for rxn, _ in terms:
        j = names.index(f"ln_xch:{rxn}")
        k = j - P.n_free
        direction = -side * dq[j]
        if abs(dq[j]) < 1e-9:
            continue
        if direction > 0 and xch[k] < P.xch_ub[k] * (1 - rtol):
            return False
        if direction < 0 and xch[k] > P.xch_lo[k] * (1 + rtol):
            return False
        blocked = True
    return blocked


def task_profile(condition, variant, theta_opt, ssr_opt, quantity, side):
    """One side (-1: more negative dG, +1: less negative) of a quantity's profile."""
    P = problem(condition, variant)
    terms = pm.QUANTITIES[variant][quantity]
    dg_best = -pm.RT * P.log_ratio(theta_opt, terms)[0]
    threshold = ssr_opt + PROFILE_DCHI2
    points, best_seen = [], (ssr_opt, theta_opt)

    def solve(dg, start):
        target_q = -dg / pm.RT

        def restore(t):
            return on_target(P, terms, t, target_q)

        start = restore(start)
        theta, ssr, _, ok = optimize(P, start, eq=held(P, terms, target_q, start), restore=restore)
        if not ok:
            # retry from the best fit, which is often better conditioned
            t0 = restore(theta_opt)
            theta, ssr, _, ok = optimize(P, t0, eq=held(P, terms, target_q, t0), restore=restore)
        if ok:
            points.append(dict(quantity=quantity, side=side, dG=dg, SSR=ssr))
        return theta, ssr, ok

    last = (dg_best, ssr_opt, theta_opt)
    step, end, flag = PROFILE_FIRST_STEP, None, "limit"
    while True:
        target = last[0] + side * step
        if abs(target - dg_best) > PROFILE_LIMIT:
            end, flag = last[0], "limit"
            break
        theta, ssr, ok = solve(target, last[2])
        if not ok:
            if step <= PROFILE_TOL:
                end, flag = last[0], ("bound" if at_bound(P, last[2], terms, side) else "solver")
                break
            step /= 2
            continue
        if ssr < best_seen[0]:
            best_seen = (ssr, theta)
        if ssr > threshold:
            lo, hi = last, (target, ssr, theta)
            refined = True
            while abs(hi[0] - lo[0]) > PROFILE_TOL:
                mid = 0.5 * (lo[0] + hi[0])
                theta, ssr, ok = solve(mid, lo[2])
                if not ok:
                    refined = False
                    break
                if ssr < best_seen[0]:
                    best_seen = (ssr, theta)
                if ssr > threshold:
                    hi = (mid, ssr, theta)
                else:
                    lo = (mid, ssr, theta)
            if not refined:
                # a failed solve left a bracket wider than PROFILE_TOL: report its outer end
                # (the interval can only be narrower) and flag it
                end, flag = hi[0], "solver"
                break
            # linear interpolation of the crossing between the bracketing points
            w = (threshold - lo[1]) / (hi[1] - lo[1]) if hi[1] > lo[1] else 0.5
            end = lo[0] + w * (hi[0] - lo[0])
            # past an exchange bound the profile moves only through net fluxes, so the
            # crossing is set by the bound rather than by the labelling
            flag = "bound" if at_bound(P, lo[2], terms, side) else "threshold"
            break
        grew = ssr - last[1]
        last = (target, ssr, theta)
        if grew < 0.25 * PROFILE_DCHI2:
            step = min(2 * step, PROFILE_MAX_STEP)
    print(f"  [{condition}/{variant}] {quantity} side {side:+d}: {dg_best:.3f} -> {end:.3f} "
          f"({flag}, {len(points)} points)", flush=True)
    return dict(quantity=quantity, side=side, dG_best=dg_best, end=end, flag=flag,
                points=points, best_seen=best_seen)


def task_report(condition, variant, theta, starts):
    """Write the best fit's tables; returns the fit_summary row."""
    P = problem(condition, variant)
    out = RESULTS_DIR / variant / condition
    out.mkdir(parents=True, exist_ok=True)
    ssr = P.ssr(theta)
    dof = P.n_meas - P.n_theta
    lo, hi = chi2.ppf([(1 - CONFIDENCE) / 2, (1 + CONFIDENCE) / 2], dof)
    ok = [s for s in starts if s["feasible"] and np.isfinite(s["SSR"])]
    best_start = min(ok, key=lambda s: s["SSR"])["start"]
    summary = dict(condition=condition, variant=variant, SSR=ssr, n_meas=P.n_meas,
                   n_mid=P.n_meas - len(P.flux_idx), n_flux=len(P.flux_idx), n_params=P.n_theta,
                   dof=dof, chi2_lo=lo, chi2_hi=hi,
                   accepted=bool(ssr <= hi) if dof > 0 else None,   # empty: no test (dof <= 0)
                   best_start=best_start, n_starts=len(starts), n_feasible=len(ok),
                   n_within_1=sum(s["SSR"] <= ssr + 1.0 for s in ok),
                   n_floored_sd=int(P.mid.sd_floored.sum()),
                   solvent_2H=P.solvent_enrichment(theta), max_violation=P.max_violation(theta),
                   **{f"leak_{r}": L for r, L in zip(P.leaky, P.leak_fractions(theta))})
    pd.DataFrame([summary]).to_csv(out / "fit_summary.csv", index=False)

    net, xch, vf, vb = P.forward_backward(theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        dg = np.where(P.reversible, -pm.RT * np.log(vf / vb), np.nan)
    pd.DataFrame(dict(reaction=P.rxns, reversible=P.reversible, net=net, xch=xch, v_f=vf, v_b=vb,
                      dG=dg)).to_csv(out / "fitted_fluxes.csv", index=False)
    pd.DataFrame([dict(quantity=q, dG=P.dG(theta, q))
                  for q in pm.QUANTITIES[variant] if P.has_quantity(q)]).to_csv(
        out / "fitted_dG.csv", index=False)

    sims = P.simulate(theta)
    mid = P.mid.set_index(["tracer", "emu", "isotopologue"])
    rows = []
    for tracer, targets in P.targets.items():
        for emu, iso, mean, sd in targets:
            for k, m, s, f in zip(iso, mean, sd, sims[tracer][emu][iso]):
                rows.append(dict(tracer=tracer, emu=emu, metabolite=emu.rsplit("_", 1)[0],
                                 isotopologue=int(k), measured=m, sd=s,
                                 sd_floored=bool(mid.loc[(tracer, emu, k), "sd_floored"]),
                                 simulated=f, norm_residual=(f - m) / s))
    pd.DataFrame(rows).to_csv(out / "mid_fit.csv", index=False)
    pd.DataFrame(dict(reaction=[P.rxns[i] for i in P.flux_idx], measured=P.flux_mean,
                      sd=P.flux_sd, fitted=net[P.flux_idx])).to_csv(out / "flux_fit.csv", index=False)
    pd.DataFrame([{k: v for k, v in s.items() if k != "theta"} for s in starts]).sort_values(
        "start").to_csv(out / "start_objectives.csv", index=False)
    pd.DataFrame(dict(parameter=P.theta_names(), value=theta)).to_csv(
        out / "best_theta.csv", index=False)
    print(f"[{condition}/{variant}] SSR {ssr:.3f}, dof {dof}, 95% upper {hi:.1f}, "
          f"{summary['n_within_1']}/{len(ok)} starts within 1", flush=True)
    return summary


# ============================================================================
# Orchestration
# ============================================================================

def profile_table(results):
    rows = []
    for q in dict.fromkeys(r["quantity"] for r in results):
        sides = {r["side"]: r for r in results if r["quantity"] == q}
        lo, hi = sides[-1], sides[1]
        rows.append(dict(quantity=q, dG_best=lo["dG_best"], lo95=lo["end"], hi95=hi["end"],
                         se_pseudo=(hi["end"] - lo["end"]) / 4, lo_flag=lo["flag"],
                         hi_flag=hi["flag"]))
    return pd.DataFrame(rows)


def run():
    pairs = [(c, v) for c in CONDITIONS for v in MODELS]
    fit_jobs = [(c, v, list(range(i, min(i + STARTS_PER_TASK, N_STARTS))))
                for c, v in pairs for i in range(0, N_STARTS, STARTS_PER_TASK)]
    print(f"{len(pairs)} (condition, variant) pairs, {N_STARTS} starts each, "
          f"{len(fit_jobs)} fit tasks on {N_WORKERS} workers", flush=True)

    remaining_fits = defaultdict(int)
    for c, v, _ in fit_jobs:
        remaining_fits[c, v] += 1
    # each elementary fit also gets one start from the lumped best fit (task_nested): it is
    # reserved here and submitted when that best fit is known (this run's, or a saved one)
    nested = {c for c, v in pairs if v == "elementary"}
    for c in nested:
        remaining_fits[c, "elementary"] += 1
    starts = defaultdict(list)
    best = {}                       # (c, v) -> (theta, SSR)
    summaries = {}
    profiles = defaultdict(list)
    remaining_profiles = defaultdict(int)
    profile_rounds = defaultdict(int)

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx) as pool:
        futures = {}

        def submit(kind, key, fn, *args):
            futures[pool.submit(fn, *args)] = (kind, key)

        def submit_profiles(key):
            c, v = key
            theta, ssr = best[key]
            profiles[key] = []
            profile_rounds[key] += 1
            quantities = [q for q in pm.REPORTED[v] if problem_has(c, v, q)]
            for q in quantities:
                for side in (-1, 1):
                    remaining_profiles[key] += 1
                    submit("profile", key, task_profile, c, v, theta, ssr, q, side)

        def fits_done(key):
            ok = [s for s in starts[key] if s["feasible"] and np.isfinite(s["SSR"])]
            if not ok:
                print(f"[{key[0]}/{key[1]}] every start failed", flush=True)
                if key[1] == "lumped" and key[0] in nested:
                    drop_nested(key[0])
                return
            b = min(ok, key=lambda s: s["SSR"])
            best[key] = (b["theta"], b["SSR"])
            submit("report", key, task_report, *key, b["theta"], starts[key])
            if key[1] == "lumped" and key[0] in nested:
                submit("fit", (key[0], "elementary"), task_nested, key[0], b["theta"])

        def drop_nested(c):
            print(f"[{c}/elementary] no lumped best fit: no start from it", flush=True)
            remaining_fits[c, "elementary"] -= 1
            if remaining_fits[c, "elementary"] == 0:
                fits_done((c, "elementary"))

        for c, v, ids in fit_jobs:
            submit("fit", (c, v), task_fit, c, v, ids)
        for c in nested:
            if (c, "lumped") in pairs:
                continue
            saved = RESULTS_DIR / "lumped" / c / "best_theta.csv"   # lumped not refitted here
            if saved.exists():
                submit("fit", (c, "elementary"), task_nested, c,
                       pd.read_csv(saved).value.to_numpy())
            else:
                drop_nested(c)

        while futures:
            for fut in as_completed(list(futures)):
                kind, key = futures.pop(fut)
                result = fut.result()
                if kind == "fit":
                    starts[key] += result
                    remaining_fits[key] -= 1
                    if remaining_fits[key] == 0:
                        fits_done(key)
                elif kind == "report":
                    summaries[key] = result
                    if RUN_PROFILES and key not in profiles:
                        submit_profiles(key)
                elif kind == "profile":
                    profiles[key].append(result)
                    remaining_profiles[key] -= 1
                    if remaining_profiles[key] == 0:
                        seen = min((r["best_seen"] for r in profiles[key]), key=lambda s: s[0])
                        improved = seen[0] < best[key][1] - IMPROVEMENT_TOL
                        if improved and profile_rounds[key] < MAX_PROFILE_ROUNDS:
                            print(f"[{key[0]}/{key[1]}] profiles found SSR {seen[0]:.4f} < "
                                  f"{best[key][1]:.4f}; refitting and profiling again", flush=True)
                            theta, ssr, _, ok = optimize_main(key, seen[1])
                            if not ok or not np.isfinite(ssr) or ssr > seen[0]:
                                theta, ssr = seen[1], seen[0]   # keep the profile point itself
                            best[key] = (theta, ssr)
                            starts[key].append(dict(start=-profile_rounds[key], origin="profile",
                                                    SSR_start=seen[0], SSR=ssr, iterations=0,
                                                    feasible=True, seconds=0.0, theta=theta))
                            submit("report", key, task_report, *key, theta, starts[key])
                            profiles.pop(key)
                            continue
                        if improved:
                            print(f"[{key[0]}/{key[1]}] WARNING: after {MAX_PROFILE_ROUNDS} rounds "
                                  f"the profiles still found SSR {seen[0]:.4f} < {best[key][1]:.4f};"
                                  f" the intervals are relative to {best[key][1]:.4f}", flush=True)
                        save_profiles(key, profiles[key], best[key][1], seen[0])
                break  # re-enter as_completed with the futures submitted meanwhile

    write_summaries()


_HAS = {}


def problem_has(condition, variant, quantity):
    """Whether the network has every reaction of a quantity (read from the TSV, cheap)."""
    key = (condition, variant)
    if key not in _HAS:
        net = pm.conditions()[condition]["network"]
        rxns = pd.read_csv(pm.reaction_file(net, variant, "C"), sep="\t").iloc[:, 0].tolist()
        _HAS[key] = {pm.base_reaction(r) for r in rxns}   # copies (__eq, __retain, __leak)
    return all(r in _HAS[key] for r, _ in pm.QUANTITIES[variant][quantity])


def optimize_main(key, theta):
    """Polish an improved optimum found by a profile (main process)."""
    return optimize(problem(*key), theta)


def save_profiles(key, results, ssr_ref, ssr_best_seen):
    """dG_profiles.csv with the SSR the intervals are relative to (ssr_ref) and the lowest
    SSR any profile point reached (ssr_best_seen; below ssr_ref only if the last round still
    improved the optimum, which the log warns about)."""
    c, v = key
    out = RESULTS_DIR / v / c
    table = profile_table(results)
    table["ssr_ref"] = ssr_ref
    table["ssr_best_seen"] = min(ssr_best_seen, ssr_ref)
    table.to_csv(out / "dG_profiles.csv", index=False)
    pd.DataFrame([p for r in results for p in r["points"]]).to_csv(
        out / "profile_points.csv", index=False)
    print(f"[{c}/{v}] profiles saved", flush=True)


def write_summaries():
    """ssr_summary.csv and dG_summary.csv from every (variant, condition) folder on disk, so
    a run of a subset of pairs updates them without dropping the others. Warns when a pair's
    saved profiles were computed from another optimum than its saved fit."""
    conditions = list(pm.conditions())
    fits = [pd.read_csv(RESULTS_DIR / v / c / "fit_summary.csv") for v in pm.VARIANTS
            for c in conditions if (RESULTS_DIR / v / c / "fit_summary.csv").exists()]
    if fits:
        pd.concat(fits, ignore_index=True).to_csv(RESULTS_DIR / "ssr_summary.csv", index=False)
    si = pd.read_csv(SI_DG)
    rows = []
    for v in pm.VARIANTS:
        for c in conditions:
            d = RESULTS_DIR / v / c
            if (d / "dG_profiles.csv").exists():
                prof = pd.read_csv(d / "dG_profiles.csv")
                ssr_fit = pd.read_csv(d / "fit_summary.csv").SSR.iloc[0]
                if "ssr_ref" not in prof or abs(prof.ssr_ref.iloc[0] - ssr_fit) > IMPROVEMENT_TOL:
                    print(f"[{c}/{v}] WARNING: dG_profiles.csv is not from the saved fit "
                          f"(SSR {ssr_fit:.4f})", flush=True)
            elif (d / "fitted_dG.csv").exists():
                prof = pd.read_csv(d / "fitted_dG.csv").rename(columns={"dG": "dG_best"})
            else:
                continue
            prof.insert(0, "variant", v)
            prof.insert(0, "condition", c)
            rows.append(prof)
    if not rows:
        return
    table = pd.concat(rows, ignore_index=True)
    table = table.merge(si[["condition", "quantity", "dG", "se"]].rename(
        columns={"dG": "dG_paper", "se": "se_paper"}), on=["condition", "quantity"], how="left")
    table.to_csv(RESULTS_DIR / "dG_summary.csv", index=False)


if __name__ == "__main__":
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run()
    print(f"Done in {(time.time() - t0) / 3600:.2f} h")
