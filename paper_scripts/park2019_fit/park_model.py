"""
Shared model setup for fitting the Park et al. (2019) 13C/2H data with freeflux.

Park et al. ran two parallel tracer experiments per condition: [1,2-13C2]glucose and
[5-2H1]glucose. freeflux fits one labelling experiment per model, so every condition gets
two freeflux models built from the same network: one with the carbon atom map
(reactions_<variant>_C.tsv, label_atom 'C') and one with the hydrogen map
(reactions_<variant>_H.tsv, label_atom 'H'). Both share one flux vector, and the objective
sums their weighted MID residuals plus the measured-flux residuals.

Parameterisation (the paper's MATLAB model, with exchange fluxes on a log scale):
  theta = [x / x_scale, ln(xch), ln(L)], x_scale = the largest finite bound of each free
  net flux, L = the solvent-leak fraction of each leaking reaction (see below)
  x     net fluxes of a set of free reactions; net = K x spans the steady-state space
  xch   one exchange flux per reversible reaction; v_f = xch + max(net, 0),
        v_b = xch + max(-net, 0)
Net-flux bounds are linear inequalities in x, exchange-flux bounds are box bounds.
Exchange fluxes are optimised as ln(xch): the labelling responds to them on a log scale, and
with xch itself as the coordinate the SSR curvature reaches ~1e9 at small exchange fluxes,
which stalls SLSQP in the profile-likelihood solves. A lower bound of 0 becomes XCH_FLOOR.

Gradients are exact: freeflux gives dMDV/du for its own free fluxes u (v = N u, with N an
orthonormal null-space basis), so dMDV/dtheta = dMDV/du N^T dv/dtheta.

Four freeflux adjustments, all applied by this module:
  - freeflux builds a reaction's net stoichiometric column by assignment, so a species on
    both sides (solvent H in TPI, RPE and EDD) ends up +1 instead of 0
    (freeflux/core/model.py, Model._full_net_stoichiometric_matrix). The replacement
    accumulates; build_park_models.py checks the result against the paper's own S.
  - freeflux's EMU decomposition (Model._BFS) takes a reversible reaction as forming a
    metabolite in the forward direction if the metabolite is a product, and backward only
    otherwise. For a species on both sides it therefore drops the backward formation: TPI
    running backward releases GAP's C2-H into the solvent, and freeflux left that atom out,
    so the solvent 2H enrichment came out ~4x too low and its 2H was not conserved. The
    replacement adds both directions; tests/test_park2019.py checks it analytically.
  - The data are corrected for natural abundance and tracer impurity, so simulations use
    pure tracers and no natural abundance (natural_abundance_off()).
  - Pyruvate's three methyl hydrogens are equivalent (FluxML `equiv` on PYK and EDA), and
    freeflux handles only two-fold equivalents. The reaction files therefore hold each such
    reaction as three copies, <id>__eq1..3, one per rotation of pyruvate's H map. Here the
    copies are one reaction with one net and one exchange flux, and each copy carries a
    third of its forward and backward flux (the paper's f/3 terms).

Solvent leaks (FluxML `leak` on PGI and RPI): in a fraction L of the reaction's forward and
backward flux, one hydrogen goes to the solvent and a solvent proton takes its place (the
paper's f(PGI)*f(PGI_leak) and f(PGI)*(1 - f(PGI_leak)) terms). The reaction files hold such
a reaction as <id>__retain (normal map) and <id>__leak (exchanging map); here they are one
reaction carrying 1 - L and L of its fluxes, and ln(L) is a parameter after the exchange
fluxes, bounded by the paper's <id>_leak exchange bounds (L <= 1).
"""

import contextlib
from collections import deque
from functools import lru_cache
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import toml
from freeflux import Model
from freeflux.core import mdv as ff_mdv
from freeflux.core.emu import EMU
from freeflux.core.model import Model as FFModel
from freeflux.utils.utils import Calculator
from scipy.linalg import null_space, qr
from scipy.optimize import linprog

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
MODEL_DIR = PROJECT_DIR / "models" / "park2019"

R = 8.314e-3     # kJ/(mol K)
T = 310.15       # K; the paper's -8.314*310.15/1000*log(...)
RT = R * T

# Both variants write TKT1/TKT2/TAL as five half reactions through EC2/EC3 and differ only
# in FBA: one reaction (lumped) or FBA1 + FBA2 through the enzyme-bound FBA_dhap (elementary)
VARIANTS = ("lumped", "elementary")

# Exchange fluxes are fitted as ln(xch), so a lower bound of 0 becomes this (flux units,
# glucose uptake = 1). A reverse flux of 1e-9 x uptake has no visible effect on the labelling;
# it caps |dG| at RT ln(net / XCH_FLOOR), ~53 kJ/mol at net = 1.
XCH_FLOOR = 1e-9
SOLVENT, SOLVENT_EMU = "H", "H_1"   # solvent proton pool of the H model
# Copies of one reaction in the reaction files: <id>__eq<k> for equivalent atoms (each 1/n of
# the flux) and <id>__retain / <id>__leak for a FluxML leak (fractions 1 - L and L of the flux)
COPY_SEP = "__"
EQUIV_SEP = "__eq"
RETAIN, LEAK = "__retain", "__leak"


def base_reaction(rid):
    """The reaction a copy belongs to (rid itself if it is not a copy)."""
    return rid.split(COPY_SEP)[0]


# Labelled substrates per tracer experiment (inputs of the *_script.m files). Atom order:
# glucose C1..C6 and H1, H2, H3, H4, H5, H6a, H6b. Glycogen made from labelled glucose
# (GLYCOGEN_IN1) is 13C-labelled but carries no 2H in the paper's inputs.
TRACERS = {
    "13C": dict(label_atom="C", substrates={"GLC_IN": "110000", "GLYCOGEN_IN1": "110000"}),
    "2H": dict(label_atom="H", substrates={"GLC_IN": "0000100"}),
}

# Steps whose exchange-flux bounds come from a reaction of the paper's network (bounds.csv)
STEP_BOUNDS_FROM = {
    "FBA1": "FBA", "FBA2": "FBA",
    "X5P_EC2": "TKT1", "S7P_EC2": "TKT1", "F6P_EC2": "TKT2",
    "S7P_EC3": "TAL", "F6P_EC3": "TAL",
}
# Exchange-flux upper bounds that replace the inherited one. FBA2 (release and protonation of
# the bound DHAP) has no bound in the paper; with FBA's (10 in E. coli, 50 in the Clostridia)
# it could not come closer to equilibrium than ~-0.2 kJ/mol, so the lumped variant (FBA2 at
# equilibrium) would not be a limit of the elementary one. At xch = 1e4 and net 1, dG_FBA2 is
# -0.0003 kJ/mol.
STEP_XCH_UB = {"FBA2": 1e4}
# Net fluxes of the paper's reactions in terms of the steps (CLAUDE.md sign convention)
STEP_NET = {
    "FBA": {"FBA1": 1.0},
    "TKT1": {"S7P_EC2": -1.0},
    "TKT2": {"F6P_EC2": -1.0},
    "TAL": {"S7P_EC3": 1.0},
}

# dG quantities on the paper's network: name -> [(reaction, sign)], dG = sum(sign * dG_reaction)
GLYCOLYSIS_PAPER = {
    "PGI": [("PGI", 1)], "PFK": [("PFK", 1)], "PGI:PFK": [("PGI", 1), ("PFK", 1)],
    "FBA": [("FBA", 1)], "TPI": [("TPI", 1)],
    "GAPD:PGK": [("GAPD", 1), ("PGK", 1)],
    "PGM:ENO": [("PGM1", 1), ("PGM2", 1), ("ENO", 1)],
    "PGI:ENO": [(r, 1) for r in ("PGI", "PFK", "FBA", "TPI", "GAPD", "PGK", "PGM1", "PGM2", "ENO")],
    "TKT1": [("TKT1", 1)], "TKT2": [("TKT2", 1)], "TAL": [("TAL", 1)],
}


# Each paper reaction a variant splits, as its steps (reaction, sign)
STEPS = {"FBA": [("FBA1", 1), ("FBA2", 1)],
         "TKT1": [("X5P_EC2", 1), ("S7P_EC2", -1)],
         "TKT2": [("X5P_EC2", 1), ("F6P_EC2", -1)],
         "TAL": [("S7P_EC3", 1), ("F6P_EC3", -1)]}
HALF_REACTIONS = ["X5P_EC2", "F6P_EC2", "S7P_EC2", "F6P_EC3", "S7P_EC3"]
SPLITS = {"lumped": ["TKT1", "TKT2", "TAL"], "elementary": ["FBA", "TKT1", "TKT2", "TAL"]}


def _split(quantities, split):
    """The quantities with each reaction in split written as its steps, plus every step."""
    out = {}
    for name, terms in quantities.items():
        new = []
        for rxn, sign in terms:
            new += [(r, sign * s) for r, s in (STEPS[rxn] if rxn in split else [(rxn, 1)])]
        out[name] = new
    for rxn in split:
        for step, _ in STEPS[rxn]:
            out[step] = [(step, 1)]
    return out


QUANTITIES = {v: _split(GLYCOLYSIS_PAPER, SPLITS[v]) for v in VARIANTS}
# Quantities reported (and profiled) for every condition; the paper's SI tables use the
# first eight (PGI and PFK separately only for the Clostridia)
_OVERALL = ["PGI", "PFK", "PGI:PFK", "FBA", "TPI", "GAPD:PGK", "PGM:ENO", "PGI:ENO"]
REPORTED = {"lumped": _OVERALL + HALF_REACTIONS,
            "elementary": _OVERALL + ["FBA1", "FBA2"] + HALF_REACTIONS}


# ------------------------------------------------------------------ freeflux adjustments

def _accumulating_net_stoichiometric_matrix(self, metabolites, reactions):
    """Model._full_net_stoichiometric_matrix that adds substrate and product terms."""
    netS = pd.DataFrame(0.0, index=metabolites, columns=reactions)
    for rxnid, rxn in self.reactions_info.items():
        for sub in rxn.substrates:
            netS.loc[sub, rxnid] -= np.sum(rxn.substrates_info.loc[sub, "stoy"])
        for pro in rxn.products:
            netS.loc[pro, rxnid] += np.sum(rxn.products_info.loc[pro, "stoy"])
    return netS


FFModel._full_net_stoichiometric_matrix = lru_cache()(_accumulating_net_stoichiometric_matrix)


def _bfs_both_directions(self, iniEMU):
    """Model._BFS (freeflux 0.3.7) with one change: a reversible reaction that has the
    EMU's metabolite on both sides forms it in both directions (freeflux took only the
    forward one). Returns size => list of [EMU, [precursor EMUs], symbolic flux]."""
    MAM = self.metabolite_adjacency_matrix
    EAMsInfo = {}
    searched = []
    toSearch = deque()
    toSearch.appendleft(iniEMU)
    while toSearch:
        currentEMU = toSearch.pop()
        searched.append(currentEMU)
        metab = currentEMU.metabolite_id
        formingRxns = list(set(chain(*[cell for cell in MAM[metab] if cell])))
        for formingRxn in formingRxns:
            ways = []
            if metab in formingRxn.products_with_atoms:
                ways.append((formingRxn.products_info['metab'][metab], 'forward',
                             formingRxn.fflux if formingRxn.reversible else formingRxn.flux))
            if formingRxn.reversible and metab in formingRxn.substrates_with_atoms:
                ways.append((formingRxn.substrates_info['metab'][metab], 'backward',
                             formingRxn.bflux))
            for asProMetabs, direction, flux in ways:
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


FFModel._BFS = _bfs_both_directions


@contextlib.contextmanager
def natural_abundance_off():
    """Unlabelled substrate atoms are 100% light (the data are corrected)."""
    saved = {k: list(v) for k, v in ff_mdv.natAbuns.items()}
    try:
        for k, v in ff_mdv.natAbuns.items():
            ff_mdv.natAbuns[k] = [1.0] + [0.0] * (len(v) - 1)
        yield
    finally:
        for k, v in saved.items():
            ff_mdv.natAbuns[k] = v


# ------------------------------------------------------------------ data

def conditions():
    return toml.loads((MODEL_DIR / "conditions.toml").read_text())


def reaction_file(network, variant, element):
    return MODEL_DIR / network / f"reactions_{variant}_{element}.tsv"


def load_measurements(condition):
    d = MODEL_DIR / "measurements" / condition
    return (pd.read_csv(d / "mid.csv"), pd.read_csv(d / "fluxes.csv"),
            pd.read_csv(d / "bounds.csv"))


def read_model(path, name):
    model = Model(name)
    model.read_from_file(str(path))
    return model


# ------------------------------------------------------------------ problem

class ParkProblem:
    """One condition and network variant: both tracer models, bounds and the objective.

    The freeflux fitter contexts stay open for the life of the object (closing one undoes
    the preparation).
    """

    def __init__(self, condition, variant):
        self.condition = condition
        self.variant = variant
        info = conditions()[condition]
        self.network = info["network"]
        self.mid, self.fluxes, self.bounds_table = load_measurements(condition)
        self._stack = contextlib.ExitStack()
        self.models, self.calcs, self.targets = {}, {}, {}
        with natural_abundance_off():
            for tracer, spec in TRACERS.items():
                self._prepare(tracer, spec)
        self._setup_fluxes()
        self._setup_bounds()
        self._cache_key, self._cache = None, None

    def close(self):
        self._stack.close()

    # -------------------------------------------------------------- freeflux models
    def _prepare(self, tracer, spec):
        element = spec["label_atom"]
        model = read_model(reaction_file(self.network, self.variant, element),
                           f"{self.condition}_{self.variant}_{tracer}")
        fitter = self._stack.enter_context(model.fitter("ss"))
        for sub, pattern in spec["substrates"].items():
            if sub in model.metabolites:
                fitter.set_labeling_strategy(sub, labeling_pattern=[pattern], percentage=[1.0],
                                             purity=[1.0], label_atom=element)
        data = self.mid[self.mid.tracer == tracer]
        targets = []
        for emu, rows in data.groupby("emu", sort=False):
            n = int(rows.n_atoms.iloc[0]) + 1
            mean = np.zeros(n)
            mean[rows.isotopologue.to_numpy()] = rows["mean"].to_numpy()
            fitter.set_measured_MDV(emu, mean=mean, sd=np.ones(n))
            targets.append((emu, rows.isotopologue.to_numpy(), rows["mean"].to_numpy(),
                            rows["sd"].to_numpy()))
        if element == "H" and SOLVENT in model.metabolites:
            # simulated for the report only (solvent enrichment), never fitted
            fitter.set_measured_MDV(SOLVENT_EMU, mean=np.array([1.0, 0.0]), sd=np.ones(2))
        # freeflux needs a measured flux to prepare; it is not used in our objective
        fitter.set_measured_flux("GLC_IN", 1.0, 1.0)
        fitter.set_flux_bounds("all", [-1e5, 1e5])
        fitter.prepare(n_jobs=1)
        # freeflux creates this Series in solve(); the calculator reads it by flux ID
        model.total_fluxes = pd.Series(0.0, index=list(model.totalfluxids))
        self.models[tracer] = model
        self.calcs[tracer] = Calculator(model)
        self.targets[tracer] = targets

    def _setup_fluxes(self):
        mods = list(self.models.values())
        m0 = mods[0]
        model_rxns = list(m0.netfluxids)
        self.model_totalfluxids = list(m0.totalfluxids)
        for m in mods[1:]:
            if list(m.netfluxids) != model_rxns or list(m.totalfluxids) != self.model_totalfluxids:
                raise ValueError("C and H models differ in reactions")
        # the copies of a reaction (equivalent atoms, solvent leak) are one reaction here
        copies = {}
        for r in model_rxns:
            copies.setdefault(base_reaction(r), []).append(r)
        self.rxns = list(copies)
        first = [c[0] for c in copies.values()]
        S_full = m0.get_net_stoichiometric_matrix()
        for c in copies.values():
            if any(not S_full[r].equals(S_full[c[0]]) for r in c[1:]):
                raise ValueError(f"copies {c} differ in stoichiometry")
        S = S_full.loc[:, first].set_axis(self.rxns, axis=1)
        S_H = mods[1].get_net_stoichiometric_matrix().loc[S.index, first]
        if not np.array_equal(S.to_numpy(), S_H.to_numpy()):
            raise ValueError("C and H models differ in stoichiometry")
        self.S = S
        self.reversible = np.array([f"{r}_f" in self.model_totalfluxids for r in first])
        self.totalfluxids = [f for r, rev in zip(self.rxns, self.reversible)
                             for f in ((f"{r}_f", f"{r}_b") if rev else (r,))]
        # freeflux total fluxes = copy_matrix(theta) @ total fluxes = (E0 + sum_k L_k D_k) @ v:
        # equivalence copies carry 1/n of their reaction each (E0); a leaking reaction's
        # __retain copy carries 1 - L_k and its __leak copy L_k (E0 = 1 on __retain, D_k = -1
        # on __retain and +1 on __leak)
        row = {f: i for i, f in enumerate(self.model_totalfluxids)}
        col = {f: j for j, f in enumerate(self.totalfluxids)}
        self.E0 = np.zeros((len(row), len(col)))
        self.leaky, self.leak_D = [], []
        for r, rev in zip(self.rxns, self.reversible):
            suffixes = ("_f", "_b") if rev else ("",)
            cs = copies[r]
            if any(c.endswith(LEAK) for c in cs):
                if sorted(cs) != sorted([r + RETAIN, r + LEAK]):
                    raise ValueError(f"leak copies of {r} must be exactly {r}{RETAIN}, {r}{LEAK}")
                D = np.zeros_like(self.E0)
                for s in suffixes:
                    self.E0[row[r + RETAIN + s], col[r + s]] = 1.0
                    D[row[r + RETAIN + s], col[r + s]] = -1.0
                    D[row[r + LEAK + s], col[r + s]] = 1.0
                self.leaky.append(r)
                self.leak_D.append(D)
                continue
            for copy in cs:
                for s in suffixes:
                    self.E0[row[copy + s], col[r + s]] = 1.0 / len(cs)
        self.n_leak = len(self.leaky)
        self.N = {t: np.asarray(m.null_space) for t, m in self.models.items()}

        # free reactions: pivoted QR on the null-space basis rows, preferring boundary
        # reactions (their bounds and measurements then act on single variables)
        K = null_space(S.to_numpy())
        prefer = np.array([0.0 if r.endswith(("_IN", "_EX")) or r.startswith("GLYCOGEN") else 1.0
                           for r in self.rxns])
        order = np.argsort(prefer, kind="stable")
        _, _, piv = qr(K[order].T, pivoting=True)
        free = np.sort(order[piv[: K.shape[1]]])
        self.free = free
        self.K = K @ np.linalg.inv(K[free])   # net = K x, x = net[free]
        self.n_free = len(free)

    def _setup_bounds(self):
        rxn_index = {r: i for i, r in enumerate(self.rxns)}
        b = self.bounds_table
        net_lb = np.where(self.reversible, -np.inf, 0.0)
        net_ub = np.full(len(self.rxns), np.inf)
        xch_lb = np.zeros(len(self.rxns))
        xch_ub = np.full(len(self.rxns), np.inf)
        for _, row in b.iterrows():
            names = [row.reaction]
            if row.reaction in STEP_NET and row.reaction not in rxn_index:   # split here
                if row.kind == "net":
                    raise ValueError(f"net bound on {row.reaction}, which {self.variant} splits")
                names = [s for s, l in STEP_BOUNDS_FROM.items() if l == row.reaction]
            for name in names:
                if name not in rxn_index:
                    continue  # <id>_leak rows (below) and reactions this network lacks
                i = rxn_index[name]
                if row.kind == "net":
                    net_lb[i] = max(net_lb[i], row.lb)
                    net_ub[i] = min(net_ub[i], row.ub)
                elif self.reversible[i]:
                    xch_lb[i] = max(xch_lb[i], row.lb)
                    xch_ub[i] = min(xch_ub[i], row.ub)
        for name, ub in STEP_XCH_UB.items():
            if name in rxn_index:
                xch_ub[rxn_index[name]] = ub
        self.net_lb, self.net_ub = net_lb, net_ub
        self.rev_idx = np.flatnonzero(self.reversible)
        self.xch_lb, self.xch_ub = xch_lb[self.rev_idx], xch_ub[self.rev_idx]
        self.xch_lo = np.maximum(self.xch_lb, XCH_FLOOR)   # lower bound actually used
        if not np.all(np.isfinite(self.xch_ub)):
            missing = [self.rxns[i] for i in self.rev_idx[~np.isfinite(self.xch_ub)]]
            raise ValueError(f"exchange fluxes without an upper bound: {missing}")

        # free net fluxes are scaled by their largest finite bound (1 if unbounded), so a
        # drain bounded to [0, 0.001] spans [0, 1] like the others
        fb = np.abs(np.stack([net_lb[self.free], net_ub[self.free]]))
        fb[~np.isfinite(fb)] = 0.0
        fb = fb.max(axis=0)
        self.x_scale = np.where(fb > 0, fb, 1.0)
        self.n_rev = len(self.rev_idx)

        # leak fractions: the paper bounds them as the exchange flux of <id>_leak (L <= 1)
        leak_lb, leak_ub = np.zeros(self.n_leak), np.ones(self.n_leak)
        for k, r in enumerate(self.leaky):
            rows = b[(b.reaction == f"{r}_leak") & (b.kind == "xch")]
            for _, row in rows.iterrows():
                leak_lb[k] = max(leak_lb[k], row.lb)
                leak_ub[k] = min(leak_ub[k], row.ub)
        self.leak_lo, self.leak_ub = np.maximum(leak_lb, XCH_FLOOR), leak_ub
        self.n_theta = self.n_free + self.n_rev + self.n_leak

        # theta box bounds and linear inequalities A theta >= c on the dependent net fluxes
        lo = np.concatenate([net_lb[self.free] / self.x_scale, np.log(self.xch_lo),
                             np.log(self.leak_lo)])
        hi = np.concatenate([net_ub[self.free] / self.x_scale, np.log(self.xch_ub),
                             np.log(self.leak_ub)])
        self.theta_bounds = list(zip(np.where(np.isfinite(lo), lo, None),
                                     np.where(np.isfinite(hi), hi, None)))
        Kt = self.K * self.x_scale  # net = Kt theta_x
        dep = np.setdiff1d(np.arange(len(self.rxns)), self.free)
        A, c = [], []
        for i in dep:
            if np.isfinite(net_lb[i]):
                A.append(Kt[i]); c.append(net_lb[i])
            if np.isfinite(net_ub[i]):
                A.append(-Kt[i]); c.append(-net_ub[i])
        A = np.array(A)
        self.A_ineq = np.hstack([A, np.zeros((len(A), self.n_theta - self.n_free))])
        self.c_ineq = np.array(c)

        # measured fluxes (net fluxes of single reactions)
        meas = self.fluxes[self.fluxes.reaction.isin(self.rxns)]
        self.flux_idx = np.array([rxn_index[r] for r in meas.reaction])
        self.flux_mean = meas["mean"].to_numpy()
        self.flux_sd = meas["sd"].to_numpy()
        self.n_meas = sum(len(t[1]) for ts in self.targets.values() for t in ts) + len(self.flux_idx)

    # -------------------------------------------------------------- fluxes
    def split(self, theta):
        """(free net fluxes, exchange fluxes of the reversible reactions)."""
        theta = np.asarray(theta, float)
        return (theta[: self.n_free] * self.x_scale,
                np.exp(theta[self.n_free: self.n_free + self.n_rev]))

    def leak_fractions(self, theta):
        """L of each reaction in self.leaky."""
        return np.exp(np.asarray(theta, float)[self.n_free + self.n_rev:])

    def join(self, x, xch, leak=None):
        """theta from free net fluxes, exchange fluxes and leak fractions (needed if any)."""
        if leak is None and self.n_leak:
            raise ValueError(f"leak fractions needed for {self.leaky}")
        leak = np.zeros(0) if leak is None else np.asarray(leak, float)
        return np.concatenate([np.asarray(x) / self.x_scale, np.log(np.asarray(xch, float)),
                               np.log(leak)])

    def copy_matrix(self, theta):
        """Map from total fluxes (self.totalfluxids) onto freeflux's, copies included."""
        E = self.E0.copy()
        for L, D in zip(self.leak_fractions(theta), self.leak_D):
            E += L * D
        return E

    def net(self, theta):
        x, _ = self.split(theta)
        return self.K @ x

    def forward_backward(self, theta):
        """(net, xch, v_f, v_b) per reaction; xch, v_f, v_b are NaN for irreversible ones."""
        x, xch_rev = self.split(theta)
        net = self.K @ x
        xch = np.full(len(self.rxns), np.nan)
        xch[self.rev_idx] = xch_rev
        vf = np.where(self.reversible, xch + np.maximum(net, 0.0), net)
        vb = np.where(self.reversible, xch + np.maximum(-net, 0.0), np.nan)
        return net, xch, vf, vb

    def total_fluxes(self, theta):
        """Total fluxes in self.totalfluxids order (copies merged; copy_matrix maps them onto
        freeflux's) and their Jacobian (zero in the leak coordinates)."""
        x, xch_rev = self.split(theta)
        net = self.K @ x
        dnet = self.K * self.x_scale          # d net / d theta_x
        # at net = 0 the kink of max(net, 0) takes the slope of net >= 0, the feasible
        # side of the usual bound net >= 0
        pos = (net >= 0).astype(float)
        neg = (net < 0).astype(float)
        idx = {f: i for i, f in enumerate(self.totalfluxids)}
        v = np.empty(len(self.totalfluxids))
        J = np.zeros((len(self.totalfluxids), self.n_theta))
        rev_pos = {r: k for k, r in enumerate(self.rev_idx)}
        for i, r in enumerate(self.rxns):
            if self.reversible[i]:
                k = rev_pos[i]
                xc = xch_rev[k]
                jf, jb = idx[f"{r}_f"], idx[f"{r}_b"]
                v[jf] = xc + max(net[i], 0.0)
                v[jb] = xc + max(-net[i], 0.0)
                J[jf, : self.n_free] = pos[i] * dnet[i]
                J[jb, : self.n_free] = -neg[i] * dnet[i]
                J[jf, self.n_free + k] = xc   # d xch / d ln(xch)
                J[jb, self.n_free + k] = xc
            else:
                j = idx[r]
                v[j] = net[i]
                J[j, : self.n_free] = dnet[i]
        return v, J

    # -------------------------------------------------------------- objective
    def simulate(self, theta, derivatives=False):
        """{tracer: {emu: MDV}} (and dMDV/dtheta) at theta."""
        v0, Jv0 = self.total_fluxes(theta)
        E = self.copy_matrix(theta)            # onto freeflux's reactions (copies included)
        v, Jv = E @ v0, E @ Jv0
        first_leak = self.n_free + self.n_rev
        for k, (L, D) in enumerate(zip(self.leak_fractions(theta), self.leak_D)):
            Jv[:, first_leak + k] += L * (D @ v0)   # d v / d ln(L_k)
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
        return (sims, ders) if derivatives else sims

    def residuals(self, theta, jacobian=True):
        """Weighted residuals (MIDs of both tracers, then measured fluxes) and Jacobian."""
        key = (np.asarray(theta, float).tobytes(), jacobian)
        if self._cache_key == key:
            return self._cache
        out = self.simulate(theta, derivatives=jacobian)
        sims, ders = out if jacobian else (out, None)
        r, J = [], []
        for tracer, targets in self.targets.items():
            for emu, iso, mean, sd in targets:
                r.append((sims[tracer][emu][iso] - mean) / sd)
                if jacobian:
                    J.append(ders[tracer][emu][iso] / sd[:, None])
        net = self.net(theta)
        r.append((net[self.flux_idx] - self.flux_mean) / self.flux_sd)
        if jacobian:
            J.append((self.K * self.x_scale)[self.flux_idx] / self.flux_sd[:, None]
                     @ np.hstack([np.eye(self.n_free),
                                  np.zeros((self.n_free, self.n_theta - self.n_free))]))
        res = (np.concatenate(r), np.vstack(J) if jacobian else None)
        self._cache_key, self._cache = key, res
        return res

    def ssr(self, theta):
        r, _ = self.residuals(theta)
        return float(r @ r)

    def ssr_grad(self, theta):
        r, J = self.residuals(theta)
        return 2.0 * J.T @ r

    def solvent_enrichment(self, theta):
        """2H fraction of the solvent proton pool at theta."""
        sims = self.simulate(theta)
        return float(sims["2H"][SOLVENT_EMU][1])

    def theta_names(self):
        return ([f"net:{self.rxns[i]}" for i in self.free]
                + [f"ln_xch:{self.rxns[i]}" for i in self.rev_idx]
                + [f"ln_leak:{r}" for r in self.leaky])

    def max_violation(self, theta):
        """Largest violation of the linear inequalities and box bounds."""
        theta = np.asarray(theta, float)
        viol = [0.0, float(np.max(self.c_ineq - self.A_ineq @ theta, initial=0.0))]
        for t, (lo, hi) in zip(theta, self.theta_bounds):
            if lo is not None:
                viol.append(lo - t)
            if hi is not None:
                viol.append(t - hi)
        return max(viol)

    # -------------------------------------------------------------- thermodynamics
    def log_ratio(self, theta, terms):
        """q = sum(sign * ln(v_f / v_b)) and dq/dtheta; dG = -RT q."""
        v, Jv = self.total_fluxes(theta)
        idx = {f: i for i, f in enumerate(self.totalfluxids)}
        q, dq = 0.0, np.zeros(self.n_theta)
        for rxn, sign in terms:
            jf, jb = idx[f"{rxn}_f"], idx[f"{rxn}_b"]
            q += sign * (np.log(v[jf]) - np.log(v[jb]))
            dq += sign * (Jv[jf] / v[jf] - Jv[jb] / v[jb])
        return q, dq

    def dG(self, theta, quantity):
        q, _ = self.log_ratio(theta, QUANTITIES[self.variant][quantity])
        return -RT * q

    def has_quantity(self, quantity):
        terms = QUANTITIES[self.variant].get(quantity)
        return terms is not None and all(r in self.rxns for r, _ in terms)

    # -------------------------------------------------------------- starting points
    def from_lumped(self, P_lumped, theta_lumped):
        """theta of this elementary problem at the lumped best fit: FBA1 and FBA2 carry FBA's
        net flux, FBA1 its exchange flux, FBA2 sits at its exchange cap (near equilibrium,
        the lumped limit); everything else is unchanged. Its SSR equals the lumped SSR up to
        the finite cap, so starting here gives an elementary fit at least as good."""
        if self.variant != "elementary" or P_lumped.variant != "lumped":
            raise ValueError("maps a lumped best fit onto the elementary problem")
        net_l, xch_l, _, _ = P_lumped.forward_backward(theta_lumped)
        net_l, xch_l = dict(zip(P_lumped.rxns, net_l)), dict(zip(P_lumped.rxns, xch_l))
        net = np.array([net_l["FBA"] if r in ("FBA1", "FBA2") else net_l[r] for r in self.rxns])
        x = net[self.free]
        if np.abs(self.K @ x - net).max() > 1e-8:
            raise ValueError("the lumped net fluxes do not map onto an elementary steady state")
        xch = np.array([xch_l["FBA"] if self.rxns[i] == "FBA1" else np.nan
                        if self.rxns[i] == "FBA2" else xch_l[self.rxns[i]] for i in self.rev_idx])
        k2 = [self.rxns[i] for i in self.rev_idx].index("FBA2")
        xch[k2] = self.xch_ub[k2] * (1 - 1e-9)
        leak = dict(zip(P_lumped.leaky, P_lumped.leak_fractions(theta_lumped)))
        return self.join(x, np.clip(xch, self.xch_lo, self.xch_ub),
                         np.clip([leak[r] for r in self.leaky], self.leak_lo, self.leak_ub))

    def random_start(self, rng, n_vertices=6):
        """A random feasible theta: net fluxes from a random convex combination of LP
        vertices of the net-flux polytope, exchange fluxes and leak fractions log-uniform
        within bounds (from 1e-4 at the lowest)."""
        lo, hi = self.net_lb.copy(), self.net_ub.copy()
        lo[~np.isfinite(lo)] = -1e4
        hi[~np.isfinite(hi)] = 1e4
        A = np.vstack([self.K, -self.K])
        b = np.concatenate([hi, -lo])
        verts = []
        for _ in range(n_vertices):
            res = linprog(rng.normal(size=self.n_free), A_ub=A, b_ub=b, bounds=(None, None),
                          method="highs")
            if res.status != 0:
                raise RuntimeError(f"net-flux polytope LP failed: {res.message}")
            verts.append(res.x)
        w = rng.dirichlet(np.ones(n_vertices))
        x = np.array(verts).T @ w
        lo_x = np.maximum(self.xch_lo, 1e-4)
        xch = np.exp(rng.uniform(np.log(lo_x), np.log(self.xch_ub)))
        leak = np.exp(rng.uniform(np.log(np.maximum(self.leak_lo, 1e-4)), np.log(self.leak_ub)))
        return self.join(x, xch, leak)
