#!/usr/bin/env python3
"""
Fit the 14 parallel labelling experiments of Crown et al. (2015) with the lumped and the
elementary (mechanistic) network, and compare the best fits.

Crown, Long & Antoniewicz, Metab Eng 28:151 (2015), doi:10.1016/j.ymben.2015.01.001.
Networks and data: models/ecoli_crown2015/ (build_crown_model.py, parse_crown_mdvs.py).

  lumped      reactions.tsv, Crown's network (Table S1)
  elementary  reactions_elementary.tsv: fructose-bisphosphate aldolase (v4), isocitrate
              dehydrogenase (v23) and both malic enzymes (v31, v32) as two steps through an
              enzyme-bound pool, all reversible (Crown's v31/v32 are irreversible)

The lumped network is a limit of the elementary one: the release steps (v4_2, v23_2, v3x_2)
at equilibrium and no reverse decarboxylation of malate (v3x_1). The elementary fit therefore
gets one extra start at the lumped best fit, so it can only do as well or better.

Set-up as Crown's COMPLETE-MFA:
  - one flux vector for all 14 experiments;
  - glucose uptake (v1) fixed at 100, acetate secretion (v65) measured at 70 +- 5;
  - MIDs weighted with sd 0.004 (tracers.toml);
  - one G-value per amino acid and experiment: pred = G sim + (1 - G) natural MDV.
Differences from Crown:
  - every isotopologue of measurements/mdv_corrected.csv is fitted (910; Crown fitted the 811
    that are non-zero after correction);
  - for each flux vector, the G-values are solved in closed form (linear least squares,
    bounded to [0, 1]); they still count as parameters in the dof;
  - natural 13C and tracer purities as in tracers.toml (see the model README: this puts the
    SSR at Crown's fluxes ~45 above Crown's 690).

Parameters (as the Park 2019 fits): theta = [x / X_SCALE, ln(xch)].
  x     net fluxes of a set of free reactions; the steady-state net fluxes with v1 = 100
        are net = c + K x
  xch   one exchange flux per reversible reaction; v_f = xch + max(net, 0),
        v_b = xch + max(-net, 0); bounded to [XCH_FLOOR, XCH_CAP]
The succinate halves (v25a/b, v26a/b, v29a/b, v48a/b, v51a/b) are one reaction each, with
half its flux in each half. Gradients are exact: freeflux's dMDV/du times N^T dv/dtheta.

Each start runs SLSQP on the SSR scaled by its starting value and restarts from its own
solution until the SSR stops improving. Starts: N_STARTS random feasible points per model,
plus Crown's COMPLETE-MFA fluxes (lumped) and the lumped best fit (elementary).
No confidence intervals are computed.

freeflux adjustment: Model._BFS (EMU decomposition) iterates over a set of reactions, whose
order follows the reactions' memory addresses. With the symmetric fumarate and LL-DAP, the
decomposition then depends on that order, and the same model and fluxes gave Asp MDVs that
differed by up to 7e-6 between processes. The replacement visits the reactions sorted by ID.

Outputs, in results/other_scripts/crown2015_fit/:
  <model>/fit_summary.csv       SSR, measurements, parameters, dof, 95% chi2 range, accepted,
                                best start, starts within 1 of the best SSR
  <model>/fitted_fluxes.csv     per reaction: net, xch, v_f, v_b, dG (kJ/mol) at the best fit
  <model>/g_values.csv          the fitted G-value of each experiment and amino acid
  <model>/mid_fit.csv           per isotopologue: measured, predicted, (pred - meas) / sd
  <model>/start_objectives.csv  start SSR, final SSR, iterations, seconds of every start
  <model>/best_theta.csv        the best parameter vector
  comparison.csv                SSR, parameters, dof, chi2 test, AIC, BIC per model, and the
                                likelihood-ratio test of elementary against lumped
  dG_comparison.csv             aldolase, ICDH and malic-enzyme dG (overall and per step)
                                per model
  flux_comparison.csv           net fluxes of Crown's reactions: Crown's COMPLETE-MFA fit and
                                both best fits

Run: uv run python other_scripts/crown2015_fit.py
"""

import contextlib
import multiprocessing as mp
import os
import time
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import chain
from pathlib import Path

# One BLAS thread per process: the workers already use the CPUs
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import toml  # noqa: E402
from scipy.linalg import null_space, qr  # noqa: E402
from scipy.optimize import linprog, minimize  # noqa: E402
from scipy.stats import chi2  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
MODEL_DIR = PROJECT_DIR / "models" / "ecoli_crown2015"
RESULTS_DIR = PROJECT_DIR / "results" / "other_scripts" / "crown2015_fit"

# ============================================================================
# Settings
# ============================================================================

MODELS = {"lumped": "reactions.tsv", "elementary": "reactions_elementary.tsv"}
CROWN_FIT = "complete_mfa"
N_STARTS = 50                     # random starts per model
N_WORKERS = 12
RNG_SEED = 2015
CROWN_START = -1                  # start id of the start at Crown's COMPLETE-MFA fluxes
NESTED_START = -2                 # start id of the elementary start at the lumped best fit

GLUCOSE = ("v1", 100.0)           # fixed, as Crown
MEASURED_FLUXES = [("v65", 70.0, 5.0)]   # acetate yield, mol per 100 mol glucose (Crown 3.2)
NET_BOUND = 1000.0                # |net| of every reaction (v64, ATP maintenance, is 450)
START_NET_BOUND = 500.0           # box of the random starts' net fluxes
X_SCALE = 100.0                   # free net fluxes are fitted as x / X_SCALE
XCH_FLOOR = 1e-6                  # exchange-flux bounds (glucose uptake = 100)
XCH_CAP = 1e4
XCH_START = (1e-2, 1e3)           # log-uniform range of the random starts' exchange fluxes
RT = 8.314e-3 * 310.15            # kJ/mol, 37 C

SLSQP_FTOL = 1e-12                # on the SSR scaled by its value at the start of a round
SLSQP_MAXITER = 1000
MAX_ROUNDS = 6                    # SLSQP restarts from its own solution
ROUND_RTOL = 1e-6                 # stop restarting when the SSR improves less than this
FEASIBILITY_TOL = 1e-7
CONFIDENCE = 0.95

# dG quantities: name -> [(reaction, sign)], dG = sum(sign * dG_reaction)
QUANTITIES = {
    "lumped": {"FBA": [("v4", 1)], "ICDH": [("v23", 1)]},
    "elementary": {"FBA": [("v4_1", 1), ("v4_2", 1)],
                   "FBA_1": [("v4_1", 1)], "FBA_2": [("v4_2", 1)],
                   "ICDH": [("v23_1", 1), ("v23_2", 1)],
                   "ICDH_1": [("v23_1", 1)], "ICDH_2": [("v23_2", 1)],
                   "MaeB": [("v31_1", 1), ("v31_2", 1)],
                   "MaeB_1": [("v31_1", 1)], "MaeB_2": [("v31_2", 1)],
                   "MaeA": [("v32_1", 1), ("v32_2", 1)],
                   "MaeA_1": [("v32_1", 1)], "MaeA_2": [("v32_2", 1)]},
}
STEP_OF = {"v4_1": "v4", "v4_2": "v4", "v23_1": "v23", "v23_2": "v23",
           "v31_1": "v31", "v31_2": "v31", "v32_1": "v32", "v32_2": "v32"}   # step -> Table S1

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# freeflux adjustment
# ============================================================================

from freeflux import Model  # noqa: E402
from freeflux.core.emu import EMU  # noqa: E402
from freeflux.core.mdv import get_natural_MDV  # noqa: E402
from freeflux.core.model import Model as FFModel  # noqa: E402
from freeflux.utils.utils import Calculator  # noqa: E402


def _bfs_sorted(self, iniEMU):
    """Model._BFS (freeflux 0.3.7) visiting the forming reactions sorted by ID."""
    MAM = self.metabolite_adjacency_matrix
    EAMsInfo = {}
    searched = []
    toSearch = deque()
    toSearch.appendleft(iniEMU)
    while toSearch:
        currentEMU = toSearch.pop()
        searched.append(currentEMU)
        formingRxns = sorted(set(chain(*[cell for cell in MAM[currentEMU.metabolite_id] if cell])),
                             key=lambda r: r.id)
        for formingRxn in formingRxns:
            if formingRxn.reversible:
                if currentEMU.metabolite_id in formingRxn.products_with_atoms:
                    asProMetabs = formingRxn.products_info['metab'][currentEMU.metabolite_id]
                    direction = 'forward'
                    flux = formingRxn.fflux
                else:
                    asProMetabs = formingRxn.substrates_info['metab'][currentEMU.metabolite_id]
                    direction = 'backward'
                    flux = formingRxn.bflux
            else:
                asProMetabs = formingRxn.products_info['metab'][currentEMU.metabolite_id]
                direction = 'forward'
                flux = formingRxn.flux
            if isinstance(asProMetabs, pd.Series):
                offset = 1 / asProMetabs.size
                asProMetabs = list(asProMetabs)
            else:
                offset = 1.0
                asProMetabs = [asProMetabs]
            for asProMetab in asProMetabs:
                currentEMU = EMU(currentEMU.id, asProMetab, currentEMU.atom_nos)
                preEMUsInfo = formingRxn._find_precursor_EMUs(currentEMU, direction=direction)
                for preEMUs, coe in preEMUsInfo:
                    for preEMU in preEMUs:
                        if preEMU not in searched and preEMU not in toSearch:
                            toSearch.appendleft(preEMU)
                    EAMsInfo.setdefault(currentEMU.size, []).append(
                        [currentEMU, preEMUs, offset * coe * flux])
    return EAMsInfo


FFModel._BFS = _bfs_sorted

# ============================================================================
# Problem
# ============================================================================


class CrownProblem:
    """One network: the 14 tracer models, bounds and the objective. The freeflux fitter
    contexts stay open for the life of the object (closing one undoes the preparation)."""

    def __init__(self, model):
        self.model = model
        spec = toml.load(MODEL_DIR / "measurements" / "tracers.toml")
        self.mdv_sd = float(spec["mdv_sd"])
        self.tracers = list(spec["tracers"])
        frags = pd.read_csv(MODEL_DIR / "measurements" / "fragments.csv")
        self.fragment_of = dict(zip(frags.emu, frags.fragment))
        mdv = pd.read_csv(MODEL_DIR / "measurements" / "mdv_corrected.csv")
        self.crown = pd.read_csv(MODEL_DIR / "fluxes.csv").query("fit == @CROWN_FIT")
        self.base_of = dict(zip(self.crown.reaction, self.crown.table_s1_reaction))

        self._stack = contextlib.ExitStack()
        self.models, self.calcs, self.groups = {}, {}, {}
        for tracer in self.tracers:
            self._prepare(tracer, spec["substrate"], spec["tracers"][tracer],
                          mdv[mdv.tracer == tracer])
        self._setup_fluxes()
        self._setup_bounds()
        self._cache_key, self._cache = None, None

    def close(self):
        self._stack.close()

    # -------------------------------------------------------------- freeflux models
    def _prepare(self, tracer, substrate, t, data):
        model = Model(f"crown2015_{self.model}_{tracer}")
        model.read_from_file(str(MODEL_DIR / MODELS[self.model]))
        fitter = self._stack.enter_context(model.fitter("ss"))
        fitter.set_labeling_strategy(substrate, t["patterns"], t["percentages"], t["purities"])
        groups = {}
        for emu, rows in data.groupby("emu", sort=False):
            rows = rows.sort_values("isotopologue")
            mean = rows.abundance.to_numpy()
            fitter.set_measured_MDV(emu, mean=mean, sd=np.ones(len(mean)))
            natural = np.asarray(get_natural_MDV(len(mean) - 1).value)
            groups.setdefault(emu.split("_")[0], []).append((emu, mean, natural))
        # freeflux needs a measured flux to prepare; it is not used in our objective
        fitter.set_measured_flux(GLUCOSE[0], GLUCOSE[1], 1.0)
        fitter.set_flux_bounds("all", [-1e5, 1e5])
        fitter.prepare(n_jobs=1)
        model.total_fluxes = pd.Series(0.0, index=list(model.totalfluxids))
        self.models[tracer] = model
        self.calcs[tracer] = Calculator(model)
        self.groups[tracer] = groups

    def _setup_fluxes(self):
        m0 = next(iter(self.models.values()))
        model_rxns = list(m0.netfluxids)
        self.model_totalfluxids = list(m0.totalfluxids)
        # the succinate halves of a Table S1 reaction are one reaction here
        copies = {}
        for r in model_rxns:
            copies.setdefault(self.base_of.get(r, r), []).append(r)
        self.rxns = list(copies)
        first = [c[0] for c in copies.values()]
        S_full = m0.get_net_stoichiometric_matrix()
        for c in copies.values():
            if any(not S_full[r].equals(S_full[c[0]]) for r in c[1:]):
                raise ValueError(f"copies {c} differ in stoichiometry")
        S = S_full.loc[:, first].set_axis(self.rxns, axis=1).to_numpy(float)
        self.reversible = np.array([f"{r}_f" in self.model_totalfluxids for r in first])
        self.totalfluxids = [f for r, rev in zip(self.rxns, self.reversible)
                             for f in ((f"{r}_f", f"{r}_b") if rev else (r,))]
        row = {f: i for i, f in enumerate(self.model_totalfluxids)}
        col = {f: j for j, f in enumerate(self.totalfluxids)}
        self.E = np.zeros((len(row), len(col)))
        for r, rev in zip(self.rxns, self.reversible):
            for copy in copies[r]:
                for s in (("_f", "_b") if rev else ("",)):
                    self.E[row[copy + s], col[r + s]] = 1.0 / len(copies[r])
        self.N = {t: np.asarray(m.null_space) for t, m in self.models.items()}

        # steady states with v1 fixed: net = c + K x, x = net[free]; free reactions by
        # pivoted QR on the null-space basis rows
        n = len(self.rxns)
        self.glc = self.rxns.index(GLUCOSE[0])
        Sg = np.vstack([S, np.eye(n)[self.glc]])
        bg = np.zeros(len(Sg))
        bg[-1] = GLUCOSE[1]
        particular = np.linalg.lstsq(Sg, bg, rcond=None)[0]
        K0 = null_space(Sg)
        _, _, piv = qr(K0.T, pivoting=True)
        free = np.sort(piv[: K0.shape[1]])
        self.free = free
        self.K = K0 @ np.linalg.inv(K0[free])
        self.c = particular - self.K @ particular[free]
        self.n_free = len(free)
        if np.abs(S @ self.c).max() > 1e-9 or abs(self.c[self.glc] - GLUCOSE[1]) > 1e-9:
            raise ValueError("steady-state parameterisation failed")

    def _setup_bounds(self):
        n = len(self.rxns)
        self.net_lb = np.where(self.reversible, -NET_BOUND, 0.0)
        self.net_ub = np.full(n, NET_BOUND)
        self.rev_idx = np.flatnonzero(self.reversible)
        self.n_rev = len(self.rev_idx)
        self.n_theta = self.n_free + self.n_rev
        self.n_g = sum(len(g) for g in self.groups.values())
        lo = np.concatenate([self.net_lb[self.free] / X_SCALE, np.full(self.n_rev, np.log(XCH_FLOOR))])
        hi = np.concatenate([self.net_ub[self.free] / X_SCALE, np.full(self.n_rev, np.log(XCH_CAP))])
        self.theta_bounds = list(zip(lo, hi))
        # dependent net fluxes: lb <= c + K X_SCALE theta_x <= ub, as A theta >= b
        Kt = self.K * X_SCALE
        dep = np.setdiff1d(np.arange(n), self.free)
        A = np.vstack([Kt[dep], -Kt[dep]])
        b = np.concatenate([self.net_lb[dep] - self.c[dep], self.c[dep] - self.net_ub[dep]])
        self.A_ineq = np.hstack([A, np.zeros((len(A), self.n_rev))])
        self.b_ineq = b
        idx = {r: i for i, r in enumerate(self.rxns)}
        self.flux_idx = np.array([idx[r] for r, _, _ in MEASURED_FLUXES])
        self.flux_mean = np.array([m for _, m, _ in MEASURED_FLUXES])
        self.flux_sd = np.array([s for _, _, s in MEASURED_FLUXES])
        self.n_mid = sum(len(mean) for g in self.groups.values()
                         for frags in g.values() for _, mean, _ in frags)
        self.n_meas = self.n_mid + len(self.flux_idx)

    # -------------------------------------------------------------- fluxes
    def net(self, theta):
        return self.c + self.K @ (np.asarray(theta[: self.n_free]) * X_SCALE)

    def forward_backward(self, theta):
        """(net, xch, v_f, v_b) per reaction; xch and v_b are NaN for irreversible ones."""
        net = self.net(theta)
        xch = np.full(len(self.rxns), np.nan)
        xch[self.rev_idx] = np.exp(theta[self.n_free:])
        vf = np.where(self.reversible, xch + np.maximum(net, 0.0), net)
        vb = np.where(self.reversible, xch + np.maximum(-net, 0.0), np.nan)
        return net, xch, vf, vb

    def total_fluxes(self, theta):
        """Total fluxes (self.totalfluxids) and their Jacobian."""
        net = self.net(theta)
        dnet = self.K * X_SCALE
        xch = np.exp(theta[self.n_free:])
        pos, neg = (net >= 0).astype(float), (net < 0).astype(float)
        idx = {f: i for i, f in enumerate(self.totalfluxids)}
        v = np.empty(len(self.totalfluxids))
        J = np.zeros((len(self.totalfluxids), self.n_theta))
        k = 0
        for i, r in enumerate(self.rxns):
            if self.reversible[i]:
                jf, jb = idx[f"{r}_f"], idx[f"{r}_b"]
                v[jf] = xch[k] + max(net[i], 0.0)
                v[jb] = xch[k] + max(-net[i], 0.0)
                J[jf, : self.n_free] = pos[i] * dnet[i]
                J[jb, : self.n_free] = -neg[i] * dnet[i]
                J[jf, self.n_free + k] = xch[k]
                J[jb, self.n_free + k] = xch[k]
                k += 1
            else:
                v[idx[r]] = net[i]
                J[idx[r], : self.n_free] = dnet[i]
        return v, J

    # -------------------------------------------------------------- objective
    def simulate(self, theta, derivatives=False):
        v0, J0 = self.total_fluxes(theta)
        v, Jv = self.E @ v0, self.E @ J0
        sims, ders = {}, {}
        for tracer, model in self.models.items():
            model.total_fluxes[:] = v
            if derivatives:
                mdvs, dmdu = self.calcs[tracer]._calculate_MDVs_and_derivatives_p()
                du = self.N[tracer].T @ Jv
                ders[tracer] = {e: dmdu[e] @ du for e in dmdu}
            else:
                mdvs = self.calcs[tracer]._calculate_MDVs()
            sims[tracer] = mdvs
        return sims, ders

    @staticmethod
    def g_value(sim, natural, mean):
        """Least-squares G in [0, 1] for pred = G sim + (1 - G) natural."""
        d, e = sim - natural, mean - natural
        dd = float(d @ d)
        return 1.0 if dd == 0 else float(np.clip((d @ e) / dd, 0.0, 1.0))

    def residuals(self, theta, jacobian=True):
        """Weighted residuals (MIDs at the optimal G-values, then measured fluxes), their
        Jacobian at fixed G (the SSR gradient, as G is optimal) and the G-values."""
        theta = np.asarray(theta, float)
        key = (theta.tobytes(), jacobian)
        if self._cache_key == key:
            return self._cache
        sims, ders = self.simulate(theta, derivatives=jacobian)
        r, J, G = [], [], {}
        for tracer, groups in self.groups.items():
            for aa, frags in groups.items():
                sim = np.concatenate([sims[tracer][e] for e, _, _ in frags])
                nat = np.concatenate([n for _, _, n in frags])
                mean = np.concatenate([m for _, m, _ in frags])
                g = self.g_value(sim, nat, mean)
                G[tracer, aa] = g
                r.append((g * sim + (1 - g) * nat - mean) / self.mdv_sd)
                if jacobian:
                    J.append(g * np.vstack([ders[tracer][e] for e, _, _ in frags]) / self.mdv_sd)
        net = self.net(theta)
        r.append((net[self.flux_idx] - self.flux_mean) / self.flux_sd)
        if jacobian:
            Jx = (self.K * X_SCALE)[self.flux_idx] / self.flux_sd[:, None]
            J.append(np.hstack([Jx, np.zeros((len(self.flux_idx), self.n_rev))]))
        out = (np.concatenate(r), np.vstack(J) if jacobian else None, G)
        self._cache_key, self._cache = key, out
        return out

    def ssr(self, theta):
        r = self.residuals(theta)[0]
        return float(r @ r)

    def ssr_grad(self, theta):
        r, J, _ = self.residuals(theta)
        return 2.0 * J.T @ r

    def max_violation(self, theta):
        theta = np.asarray(theta, float)
        lo, hi = np.array(self.theta_bounds).T
        return float(max(0.0, np.max(self.b_ineq - self.A_ineq @ theta),
                         np.max(lo - theta), np.max(theta - hi)))

    def theta_names(self):
        return ([f"net:{self.rxns[i]}" for i in self.free]
                + [f"ln_xch:{self.rxns[i]}" for i in self.rev_idx])

    # -------------------------------------------------------------- starting points
    def theta_from(self, net, xch):
        """theta from net fluxes (all reactions) and exchange fluxes (dict by reaction)."""
        x = np.asarray(net, float)[self.free] / X_SCALE
        lx = np.log(np.clip([xch[self.rxns[i]] for i in self.rev_idx], XCH_FLOOR, XCH_CAP))
        return np.concatenate([x, lx])

    def crown_start(self):
        """Crown's COMPLETE-MFA fluxes (lumped network only)."""
        f = self.crown.groupby("table_s1_reaction")[["net", "exch"]].sum(min_count=1)
        net = f.net.reindex(self.rxns).to_numpy()
        xch = f.exch.reindex(self.rxns).fillna(XCH_FLOOR).to_dict()
        return self.theta_from(net, xch)

    def from_lumped(self, P_lumped, theta_lumped):
        """The lumped best fit on the elementary network: each step carries its reaction's
        net flux; v4_1 and v23_1 take their reaction's exchange flux, the release steps sit
        at the cap and the malate decarboxylations at the floor."""
        net_l, xch_l, _, _ = P_lumped.forward_backward(theta_lumped)
        net_l, xch_l = dict(zip(P_lumped.rxns, net_l)), dict(zip(P_lumped.rxns, xch_l))
        net = np.array([net_l[STEP_OF.get(r, r)] for r in self.rxns])
        if np.abs(self.c + self.K @ net[self.free] - net).max() > 1e-8:
            raise ValueError("the lumped net fluxes are not an elementary steady state")
        xch = {r: xch_l.get(r) for r in self.rxns}
        xch.update({"v4_1": xch_l["v4"], "v4_2": XCH_CAP * (1 - 1e-9),
                    "v23_1": xch_l["v23"], "v23_2": XCH_CAP * (1 - 1e-9),
                    "v31_1": XCH_FLOOR, "v31_2": XCH_CAP * (1 - 1e-9),
                    "v32_1": XCH_FLOOR, "v32_2": XCH_CAP * (1 - 1e-9)})
        return self.theta_from(net, xch)

    def random_start(self, rng, n_vertices=6):
        """Net fluxes from a random convex combination of LP vertices of the net-flux
        polytope (box START_NET_BOUND); exchange fluxes log-uniform in XCH_START."""
        lo = np.maximum(self.net_lb, -START_NET_BOUND)
        hi = np.minimum(self.net_ub, START_NET_BOUND)
        A = np.vstack([self.K, -self.K])
        b = np.concatenate([hi - self.c, self.c - lo])
        verts = []
        for _ in range(n_vertices):
            res = linprog(rng.normal(size=self.n_free), A_ub=A, b_ub=b, bounds=(None, None),
                          method="highs")
            if res.status != 0:
                raise RuntimeError(f"net-flux polytope LP failed: {res.message}")
            verts.append(res.x)
        x = np.array(verts).T @ rng.dirichlet(np.ones(n_vertices))
        lx = rng.uniform(np.log(XCH_START[0]), np.log(XCH_START[1]), self.n_rev)
        return np.concatenate([x / X_SCALE, lx])


# ============================================================================
# Optimisation (worker processes)
# ============================================================================

_PROBLEMS = {}


def problem(model):
    if model not in _PROBLEMS:
        _PROBLEMS[model] = CrownProblem(model)
    return _PROBLEMS[model]


def repair(P, theta):
    """The point nearest theta (L1, in the free net fluxes) that meets the net-flux bounds."""
    n = P.n_free
    lo, hi = np.array(P.theta_bounds[:n]).T
    x0 = np.clip(theta[:n], lo, hi)
    A = P.A_ineq[:, :n]
    eye = np.eye(n)
    res = linprog(np.concatenate([np.zeros(n), np.ones(n)]),
                  A_ub=np.block([[eye, -eye], [-eye, -eye], [-A, np.zeros_like(A)]]),
                  b_ub=np.concatenate([x0, -x0, -P.b_ineq]),
                  bounds=list(zip(lo, hi)) + [(0, None)] * n, method="highs",
                  options=dict(primal_feasibility_tolerance=1e-10))
    if res.status != 0:
        return theta
    out = np.array(theta, float)
    out[:n] = res.x[:n]
    return out


def optimize(P, theta):
    """Minimise the SSR from theta with SLSQP rounds. Returns (theta, SSR, iterations,
    feasible)."""
    cons = [{"type": "ineq", "fun": lambda t: P.A_ineq @ t - P.b_ineq, "jac": lambda t: P.A_ineq}]
    lo, hi = np.array(P.theta_bounds).T
    theta = np.clip(np.asarray(theta, float), lo, hi)
    if P.max_violation(theta) >= FEASIBILITY_TOL:
        theta = repair(P, theta)
    ssr = P.ssr(theta)
    nit, best = 0, None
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
        new = P.ssr(x)
        if not np.isfinite(new):
            break
        feasible = P.max_violation(x) < FEASIBILITY_TOL
        if feasible and (best is None or new < best[1]):
            best = (x, new)
        if feasible and ssr - new < ROUND_RTOL * max(new, 1.0):
            break
        theta, ssr = x, new
    if best is None:
        return theta, np.inf, nit, False
    return best[0], best[1], nit, True


def run_start(P, model, start, origin, theta0):
    t0 = time.time()
    ssr0 = P.ssr(theta0)
    theta, ssr, nit, feasible = optimize(P, theta0)
    print(f"  [{model}] start {start} ({origin}): SSR {ssr0:.4g} -> {ssr:.3f} "
          f"({nit} it, {time.time() - t0:.0f} s)", flush=True)
    return dict(start=start, origin=origin, SSR_start=ssr0, SSR=ssr, iterations=nit,
                feasible=feasible, seconds=time.time() - t0, theta=theta)


def task_random(model, start):
    P = problem(model)
    return run_start(P, model, start, "random", P.random_start(np.random.default_rng([RNG_SEED, start])))


def task_crown(model):
    P = problem(model)
    return run_start(P, model, CROWN_START, "Crown COMPLETE-MFA", P.crown_start())


def task_nested(theta_lumped):
    P = problem("elementary")
    return run_start(P, "elementary", NESTED_START, "lumped best fit",
                     P.from_lumped(problem("lumped"), np.asarray(theta_lumped, float)))


# ============================================================================
# Reports (main process)
# ============================================================================

def dG_of(P, theta, terms):
    _, _, vf, vb = P.forward_backward(theta)
    idx = {r: i for i, r in enumerate(P.rxns)}
    with np.errstate(divide="ignore"):
        return float(sum(-sign * RT * np.log(vf[idx[r]] / vb[idx[r]]) for r, sign in terms))


def report(model, starts):
    P = problem(model)
    out = RESULTS_DIR / model
    out.mkdir(parents=True, exist_ok=True)
    ok = [s for s in starts if s["feasible"] and np.isfinite(s["SSR"])]
    best = min(ok, key=lambda s: s["SSR"])
    theta = best["theta"]
    r, _, G = P.residuals(theta, jacobian=False)
    ssr = float(r @ r)
    n_params = P.n_theta + P.n_g
    dof = P.n_meas - n_params
    lo, hi = chi2.ppf([(1 - CONFIDENCE) / 2, (1 + CONFIDENCE) / 2], dof)
    summary = dict(model=model, SSR=ssr, n_meas=P.n_meas, n_mid=P.n_mid,
                   n_flux=len(P.flux_idx), n_free_net=P.n_free, n_xch=P.n_rev, n_g=P.n_g,
                   n_params=n_params, dof=dof, chi2_lo=lo, chi2_hi=hi, accepted=bool(ssr <= hi),
                   best_start=best["start"], best_origin=best["origin"], n_starts=len(starts),
                   n_feasible=len(ok), n_within_1=sum(s["SSR"] <= ssr + 1.0 for s in ok),
                   max_violation=P.max_violation(theta))
    pd.DataFrame([summary]).to_csv(out / "fit_summary.csv", index=False)

    net, xch, vf, vb = P.forward_backward(theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        dg = np.where(P.reversible, -RT * np.log(vf / vb), np.nan)
    pd.DataFrame(dict(reaction=P.rxns, reversible=P.reversible, net=net, xch=xch, v_f=vf, v_b=vb,
                      dG=dg)).to_csv(out / "fitted_fluxes.csv", index=False)
    pd.DataFrame([dict(tracer=t, amino_acid=aa, g_value=g) for (t, aa), g in G.items()]).to_csv(
        out / "g_values.csv", index=False)

    sims, _ = P.simulate(theta)
    rows = []
    for tracer, groups in P.groups.items():
        for aa, frags in groups.items():
            g = G[tracer, aa]
            for emu, mean, nat in frags:
                pred = g * sims[tracer][emu] + (1 - g) * nat
                for k, (m, p) in enumerate(zip(mean, pred)):
                    rows.append(dict(tracer=tracer, fragment=P.fragment_of[emu], emu=emu,
                                     isotopologue=k, measured=m, predicted=p,
                                     norm_residual=(p - m) / P.mdv_sd))
    pd.DataFrame(rows).to_csv(out / "mid_fit.csv", index=False)
    pd.DataFrame([{k: v for k, v in s.items() if k != "theta"} for s in starts]).sort_values(
        "start").to_csv(out / "start_objectives.csv", index=False)
    pd.DataFrame(dict(parameter=P.theta_names(), value=theta)).to_csv(out / "best_theta.csv",
                                                                      index=False)
    dgs = {q: dG_of(P, theta, terms) for q, terms in QUANTITIES[model].items()}
    print(f"[{model}] SSR {ssr:.2f}, dof {dof}, 95% upper {hi:.0f}, best start {best['start']}, "
          f"{summary['n_within_1']}/{len(ok)} starts within 1", flush=True)
    return summary, theta, dict(zip(P.rxns, net)), dgs


def compare(results):
    rows = []
    for model, (summary, _, _, _) in results.items():
        n, k, ssr = summary["n_meas"], summary["n_params"], summary["SSR"]
        rows.append(dict(summary, AIC=ssr + 2 * k, BIC=ssr + k * np.log(n)))
    table = pd.DataFrame(rows)
    if {"lumped", "elementary"} <= set(results):
        l, e = results["lumped"][0], results["elementary"][0]
        d_ssr, d_k = l["SSR"] - e["SSR"], e["n_params"] - l["n_params"]
        table["dSSR_vs_lumped"] = table.SSR.rsub(l["SSR"])
        table["LRT_df"] = np.where(table.model == "elementary", d_k, np.nan)
        table["LRT_p"] = np.where(table.model == "elementary", chi2.sf(max(d_ssr, 0.0), d_k), np.nan)
    table.to_csv(RESULTS_DIR / "comparison.csv", index=False)

    dg_rows = [dict(model=m, quantity=q, dG=v) for m, (_, _, _, dgs) in results.items()
               for q, v in dgs.items()]
    pd.DataFrame(dg_rows).to_csv(RESULTS_DIR / "dG_comparison.csv", index=False)

    crown = problem("lumped").crown.groupby("table_s1_reaction").net.sum()
    flux = pd.DataFrame({"crown_complete_mfa": crown})
    for m, (_, _, net, _) in results.items():
        merged = {}
        for r, v in net.items():
            merged.setdefault(STEP_OF.get(r, r), v)   # steps carry their reaction's net flux
        flux[m] = pd.Series(merged)
    flux.index.name = "reaction"
    order = sorted(flux.index, key=lambda r: (int("".join(c for c in r if c.isdigit()) or 0), r))
    flux.loc[order].to_csv(RESULTS_DIR / "flux_comparison.csv")

    pd.set_option("display.width", 200)
    cols = ["model", "SSR", "n_params", "dof", "chi2_hi", "accepted", "AIC", "BIC"]
    cols += [c for c in ("dSSR_vs_lumped", "LRT_df", "LRT_p") if c in table]
    print("\n" + table[cols].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\n" + pd.DataFrame(dg_rows).pivot(index="quantity", columns="model", values="dG")
          .to_string(float_format=lambda x: f"{x:.3f}"))


# ============================================================================
# Orchestration
# ============================================================================

def run():
    print(f"{len(MODELS)} models, {N_STARTS} random starts each, {N_WORKERS} workers", flush=True)
    starts = {m: [] for m in MODELS}
    remaining = {m: N_STARTS + (1 if m in ("lumped", "elementary") else 0) for m in MODELS}
    if "elementary" in MODELS and "lumped" not in MODELS:
        remaining["elementary"] -= 1   # no lumped best fit to start from
    results = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx) as pool:
        futures = {}
        if "lumped" in MODELS:
            futures[pool.submit(task_crown, "lumped")] = "lumped"
        for start in range(N_STARTS):
            for m in MODELS:
                futures[pool.submit(task_random, m, start)] = m
        while futures:
            for fut in as_completed(list(futures)):
                m = futures.pop(fut)
                starts[m].append(fut.result())
                remaining[m] -= 1
                if remaining[m] == 0:
                    results[m] = report(m, starts[m])
                    if m == "lumped" and "elementary" in MODELS:
                        futures[pool.submit(task_nested, results[m][1])] = "elementary"
                break   # re-enter as_completed with any future submitted meanwhile
    compare(results)


if __name__ == "__main__":
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run()
    print(f"Done in {(time.time() - t0) / 60:.1f} min")
