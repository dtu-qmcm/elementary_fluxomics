"""
CODE-MFA (Stern et al. 2023, doi:10.1038/s41467-023-42824-z) in Python, for one compartment.

CODE-MFA fits net fluxes, metabolite concentrations C and standard reaction energies dG0'
together (its Eq. 11): it minimises the variance-weighted residuals of the MIDs and of the
concentrations, subject to the mass balance, flux and concentration bounds, bounds on dG0' and
the second law. The labelling sees forward and backward fluxes, which follow from the flux-force
relationship (Eqs. 13-15):

    dG = dG0' + RT ln Q(C),   v_b = v_net / (exp(-dG/RT) - 1),   v_f = v_net + v_b.

Differences from the published method:
  - E. coli has one compartment, so there is no cytosol/mitochondria deconvolution (alpha = beta =
    1). Pools measured as a sum of isomers are deconvoluted in the same way (sum of model species
    against the measured total).
  - dG0' uses multiTFA's covariance (Mahamkali et al. 2021) instead of independent bounds
    (Eq. 11d): dG0' = mean + L z with L L^T = cov(dG0'), and z inside the 95% ellipsoid,
    |z|^2 <= chi2(0.95, rank). DG0_MODES has the alternatives.
  - Elementary steps. A reaction split through an enzyme-bound pool has two steps whose energies
    add up to the overall dG. The energy of the bound pool is free, but both steps must run in the
    direction of the net flux (second law, Eq. 11e), so each step's dG lies between 0 and the
    overall dG: each step is closer to equilibrium than the overall reaction. Reactions may
    share their first step: transketolase's X5P half reaction loads the C2 unit that both the S7P
    (TKT1) and the F6P (TKT2) half reaction take over, so the three halves have one free energy.
  - Exchange-flux caps: v_b <= cap, which also keeps dG away from 0.
  - Residuals use the study's own SDs. The M+0 residual is left out, as in the authors' code
    (the MID sums to 1).

Solver: Gauss-Newton SQP with a Levenberg-Marquardt term. Every subproblem is a convex cone
programme (Clarabel), with the ellipsoid as a second-order cone. The only nonlinear constraint,
a >= ln(1 + v_net/cap) with a = -dG/RT, has a convex left minus right side, so a point feasible
for its linearisation is feasible, and the iterates stay feasible.

Reactions whose net direction is not known yet (direction 0) get a free net and exchange flux
(xch = sqrt(v_f v_b), at most the cap) without the flux-force link, as in Step 2 of the method; reactions without dG0' always do.
"""

import itertools
import re

import clarabel
import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg, sparse
from scipy.stats import chi2

jax.config.update("jax_enable_x64", True)

R_GAS = 8.314462618e-3             # kJ/mol/K
XCH_MIN = 1e-6                     # smallest exchange flux of a reaction without flux-force
NET_MIN = 1e-5                     # smallest net flux of a reaction with a set direction: at 0
                                   # both v_net and dG vanish and v_b = 0/0
EPS_FLOW = 1e-15                   # keeps pools without any inflow solvable
DG0_MODES = ("ellipsoid", "gaussian", "box")


# ============================================================================
# Network and EMU simulation
# ============================================================================

def parse_side(text):
    """[(pool, [atom string, ...])] of one side; '|' separates equivalent atom orders."""
    out = []
    for term in text.split(" + "):
        m = re.fullmatch(r"\s*(\S+)(?:\s*\(([^)]*)\))?\s*", term)
        out.append((m.group(1), m.group(2).split("|") if m.group(2) else [""]))
    return out


def parse_equation(eq):
    left, right = re.split(r"\s*<?->\s*", eq)
    return parse_side(left), parse_side(right)


def is_external(pool, inputs):
    return pool in inputs or pool.endswith(".out")


class EMUModel:
    """MIDs of the measured pools from the one-way fluxes v = [v_f, v_b] (one per reaction).

    inputs: {pool: array (experiments, isotopomers)} with isotopomers indexed by the binary number
    whose bit k is the label of atom k + 1. targets: [(pool, n_atoms)], whole molecules.
    """

    def __init__(self, reactions, inputs, targets):
        self.n_rxn = len(reactions)
        self.inputs = inputs
        n_expt = next(iter(inputs.values())).shape[0]

        # producers[pool]: (one-way flux index, weight, own atom order, [(pool, atom order)])
        producers, inflow = {}, {}
        for i, r in enumerate(reactions):
            subs, prods = parse_equation(r["equation"])
            ways = [(i, subs, prods)]
            if r["reversible"]:
                ways.append((self.n_rxn + i, prods, subs))
            for k, src, dst in ways:
                for pool, _ in dst:
                    inflow.setdefault(pool, []).append(k)
                orders = [o for _, o in src + dst]
                combos = list(itertools.product(*orders))
                for combo in combos:
                    s = [(p, o) for (p, _), o in zip(src, combo[:len(src)])]
                    for (pool, _), own in zip(dst, combo[len(src):]):
                        if own:
                            producers.setdefault(pool, []).append((k, 1 / len(combos), own, s))

        # trace the EMUs back from the targets
        self.targets = [(p, tuple(range(n))) for p, n in targets]
        emus, todo, rows = {}, list(dict.fromkeys(self.targets)), []
        seen = set(todo)
        while todo:
            emu = todo.pop()
            pool, atoms = emu
            emus.setdefault(len(atoms), []).append(emu)
            for k, w, own, src in producers[pool]:
                wanted = {own[a] for a in atoms}
                parts = []
                for p, order in src:
                    pos = tuple(j for j, c in enumerate(order) if c in wanted)
                    if pos:
                        parts.append((p, pos))
                if sum(len(a) for _, a in parts) != len(atoms):
                    raise ValueError(f"atoms of {emu} are not all mapped in reaction {k}")
                rows.append((emu, k, w, tuple(sorted(parts))))
                for q in parts:
                    if q[0] not in inputs and q not in seen:
                        seen.add(q)
                        todo.append(q)

        # one linear system per EMU size, smallest first
        self.blocks = []
        for size in sorted(emus):
            index = {e: j for j, e in enumerate(emus[size])}
            a, b, sources = [], [], {}
            for emu, k, w, parts in rows:
                if len(emu[1]) != size:
                    continue
                if len(parts) == 1 and parts[0][0] not in inputs:
                    a.append((index[emu], index[parts[0]], k, w))
                else:
                    b.append((index[emu], sources.setdefault(parts, len(sources)), k, w))
            d = [(j, k) for e, j in index.items() for k in inflow[e[0]]]
            self.blocks.append(dict(
                size=size, index=index, n=len(index), sources=list(sources),
                a=[np.array(c) for c in zip(*a)] if a else None,
                b=[np.array(c) for c in zip(*b)] if b else None,
                d=[np.array(c) for c in zip(*d)]))
        self.input_mids = {q: self._input_mid(q) for blk in self.blocks for s in blk["sources"]
                           for q in s if q[0] in inputs}
        self.n_expt = n_expt

    def _input_mid(self, emu):
        pool, atoms = emu
        iso = self.inputs[pool]
        out = np.zeros((iso.shape[0], len(atoms) + 1))
        for code in range(iso.shape[1]):
            out[:, sum((code >> a) & 1 for a in atoms)] += iso[:, code]
        return out

    def simulate(self, v):
        """[MIDs (experiments, n_atoms + 1)] of the targets."""
        mids = dict(self.input_mids)
        for blk in self.blocks:
            n, size = blk["n"], blk["size"]
            j, k = blk["d"]
            A = jnp.zeros((n, n)).at[j, j].add(v[k])
            A = A + EPS_FLOW * jnp.eye(n)
            if blk["a"] is not None:
                i, jj, k, w = blk["a"]
                A = A.at[i, jj].add(-v[k] * w)
            rhs = jnp.zeros((n, self.n_expt * (size + 1)))
            if blk["b"] is not None:
                Y = jnp.stack([self._convolve([mids[q] for q in s]).ravel()
                               for s in blk["sources"]])
                i, s, k, w = blk["b"]
                rhs = jnp.zeros((n, Y.shape[0])).at[i, s].add(v[k] * w) @ Y
            X = jnp.linalg.solve(A, rhs).reshape(n, self.n_expt, size + 1)
            for emu, r in blk["index"].items():
                mids[emu] = X[r]
        return [mids[t] for t in self.targets]

    @staticmethod
    def _convolve(parts):
        out = parts[0]
        for p in parts[1:]:
            n = out.shape[1] + p.shape[1] - 1
            i, j = np.meshgrid(np.arange(out.shape[1]), np.arange(p.shape[1]), indexing="ij")
            outer = out[:, :, None] * p[:, None, :]
            out = jnp.zeros((out.shape[0], n)).at[:, i + j].add(outer)
        return out


# ============================================================================
# The CODE-MFA problem
# ============================================================================

class CodeMFA:
    """One fit problem.

    reactions   [{id, equation, reversible}] of the labelling network
    inputs      see EMUModel
    mids        [(experiment index, pool, mean, sd)], whole-molecule MIDs
    fixed       {reaction: net flux}
    measured    [(reaction, value, sd)] measured net fluxes
    bounds      {reaction: {"net": [lb, ub], "xch": cap}}
    combos      [({reaction: coefficient}, lb, ub)] bounds on net-flux combinations
    thermo      dict: reactions (ids), stoich {id: {species: coefficient}}, dG0 (n,), cov (n, n)
    conc        dict: measured [(species list, value, sd_ln)], bounds {species: (lb, ub)},
                default (lb, ub)
    steps       {overall reaction: (step 1, step 2)} split reactions of this network, both steps
                written in the overall direction. Step 1 may be shared; step 2 carries the
                overall reaction's net flux
    directions  {thermo reaction: +1 | -1 | 0}
    """

    def __init__(self, reactions, inputs, mids, fixed, measured, bounds, combos, thermo, conc,
                 steps, directions, temperature, dg0_mode="ellipsoid", dg0_level=0.95,
                 fit_m0=False):
        if dg0_mode not in DG0_MODES:
            raise ValueError(dg0_mode)
        self.RT = R_GAS * temperature
        self.rxns = [r["id"] for r in reactions]
        self.rix = {r: i for i, r in enumerate(self.rxns)}
        self.reversible = np.array([r["reversible"] for r in reactions])
        self.steps, self.thermo, self.dg0_mode = steps, thermo, dg0_mode
        self.directions = directions
        self.bounds = bounds
        self.fit_m0 = fit_m0
        n = len(reactions)

        # net fluxes: v_net = v0 + N u
        pools = {}
        S = np.zeros((4 * n, n))
        for j, r in enumerate(reactions):
            for sign, side in zip((-1, 1), parse_equation(r["equation"])):
                for pool, _ in side:
                    if not is_external(pool, inputs):
                        S[pools.setdefault(pool, len(pools)), j] += sign
        self.pools = list(pools)
        Aeq = np.vstack([S[:len(pools)]] + [np.eye(n)[[self.rix[r]]] for r in fixed])
        beq = np.concatenate([np.zeros(len(pools)), list(fixed.values())])
        self.v0 = np.linalg.lstsq(Aeq, beq, rcond=None)[0]
        if np.abs(Aeq @ self.v0 - beq).max() > 1e-9:
            raise ValueError("the fixed fluxes do not balance")
        self.N = linalg.null_space(Aeq, rcond=1e-10)

        # thermodynamics: dG(reaction) = dG0 + L z + RT S^T lnC
        self.t_rxns = list(thermo["reactions"])
        self.species = sorted({s for r in self.t_rxns for s in thermo["stoich"][r]})
        self.St = np.array([[thermo["stoich"][r].get(s, 0.0) for s in self.species]
                            for r in self.t_rxns])
        self.dG0 = np.asarray(thermo["dG0"], float)
        cov = np.asarray(thermo["cov"], float)
        if dg0_mode == "box":                  # CODE-MFA's independent 95% bounds (Eq. 11d)
            self.L = np.diag(np.sqrt(np.diag(cov)))
        else:
            w, Q = np.linalg.eigh(cov)
            keep = w > 1e-9 * w.max()
            self.L = Q[:, keep] * np.sqrt(w[keep])
        self.n_z = self.L.shape[1]
        self.z_radius = np.sqrt(chi2.ppf(dg0_level, self.n_z))
        self.z_box = np.sqrt(chi2.ppf(dg0_level, 1))

        # linked: flux-force applies; free: own exchange flux
        # the steps are linked once the directions of all reactions sharing step 1 are known
        sharing = {o: [q for q in steps if steps[q][0] == steps[o][0]] for o in steps}
        ready = {}
        for o, group in sharing.items():
            ds = {directions.get(q, 0) for q in group}
            if ds == {1, -1}:
                raise ValueError(f"{group}: opposite directions through a shared step")
            ready[o] = ds.pop() if len(ds) == 1 else 0
        steps_of = {s: (o, k) for o, pair in steps.items() for k, s in enumerate(pair)}
        self.linked, self.free, self.one_way = [], [], []     # reaction indices
        self.link_rows = []                    # per linked: (thermo index, direction, step)
        for i, r in enumerate(self.rxns):
            overall, step = steps_of.get(r, (r, None))
            d = ready.get(overall, directions.get(overall, 0)) if overall in self.t_rxns else 0
            if d and self.reversible[i]:
                self.linked.append(i)
                self.link_rows.append((self.t_rxns.index(overall), d, step))
            elif self.reversible[i]:
                self.free.append(i)
            else:
                self.one_way.append(i)
        self.split = list(dict.fromkeys(steps[o][0] for o in steps if ready[o]))

        # x = [u, lnC, z, split (RT units: -d dG of step 1), ln xch of the free reactions]
        sizes = [self.N.shape[1], len(self.species), self.n_z, len(self.split), len(self.free)]
        ends = np.cumsum([0] + sizes)
        self.i_u, self.i_c, self.i_z, self.i_s, self.i_x = (
            slice(a, b) for a, b in zip(ends[:-1], ends[1:]))
        self.n_x = int(ends[-1])
        self.names = ([f"u{k}" for k in range(sizes[0])] + [f"lnC_{s}" for s in self.species]
                      + [f"z{k}" for k in range(self.n_z)] + [f"split_{o}" for o in self.split]
                      + [f"lnxch_{self.rxns[i]}" for i in self.free])

        # affine maps: dG of the thermo reactions / RT, and a = -d dG/RT of the linked reactions
        self.G = np.zeros((len(self.t_rxns), self.n_x))
        self.G[:, self.i_c] = self.St
        self.G[:, self.i_z] = self.L / self.RT
        self.g0 = self.dG0 / self.RT
        self.A = np.zeros((len(self.linked), self.n_x))
        self.a0 = np.zeros(len(self.linked))
        for row, (t, d, step) in enumerate(self.link_rows):
            if step == 0:
                self.A[row, self.i_s.start + self.split.index(self.rxns[self.linked[row]])] = 1.0
                continue
            self.A[row], self.a0[row] = -d * self.G[t], -d * self.g0[t]
            if step == 1:
                self.A[row, self.i_s.start + self.split.index(steps[self.t_rxns[t]][0])] -= 1.0
        self.link_dir = np.array([d for _, d, _ in self.link_rows], float)
        self.link_cap = np.array([bounds[self.rxns[i]]["xch"] for i in self.linked], float)
        self.V = np.zeros((n, self.n_x))
        self.V[:, self.i_u] = self.N

        self._linear_constraints(bounds, combos, conc)
        self._residuals(inputs, reactions, mids, measured, conc)

    def net_name(self, reaction):
        """The network reaction that carries the net flux of a thermo reaction."""
        return self.steps[reaction][1] if reaction in self.steps else reaction

    # ---- constraints -------------------------------------------------------
    def _linear_constraints(self, bounds, combos, conc):
        """C x <= h."""
        rows, rhs = [], []

        def add(row, h):
            rows.append(row)
            rhs.append(h)

        def net(coefs):
            row = sum(c * self.V[self.rix[r]] for r, c in coefs.items())
            return row, sum(c * self.v0[self.rix[r]] for r, c in coefs.items())

        for r in self.rxns:
            lb, ub = bounds.get(r, {}).get("net", [None, None])
            if not self.reversible[self.rix[r]]:
                lb = max(lb or 0.0, 0.0)
            row, c0 = net({r: 1.0})
            if np.abs(row).max() < 1e-12:
                continue                                  # fixed by the balances
            if ub is not None:
                add(row, ub - c0)
            if lb is not None:
                add(-row, c0 - lb)
        for coefs, lb, ub in combos:
            row, c0 = net(coefs)
            if ub is not None:
                add(row, ub - c0)
            if lb is not None:
                add(-row, c0 - lb)
        eye = np.eye(self.n_x)
        for s, name in enumerate(self.species):
            lb, ub = conc["bounds"].get(name, conc["default"])
            add(eye[self.i_c.start + s], np.log(ub))
            add(-eye[self.i_c.start + s], -np.log(lb))
        for k, i in enumerate(self.free):
            add(eye[self.i_x.start + k], np.log(bounds[self.rxns[i]]["xch"]))
            add(-eye[self.i_x.start + k], -np.log(XCH_MIN))
        if self.dg0_mode == "box":
            for k in range(self.i_z.start, self.i_z.stop):
                add(eye[k], self.z_box)
                add(-eye[k], self.z_box)
        # direction of the net flux, and the second law of the irreversible linked reactions
        for t, r in enumerate(self.t_rxns):
            d = self.directions.get(r, 0)
            if not d:
                continue
            carrier = self.net_name(r)
            row, c0 = net({carrier: d})
            add(-row, c0 - NET_MIN)
            if carrier not in {self.rxns[i] for i in self.linked}:
                add(d * self.G[t], -d * self.g0[t])
        self.C, self.h = np.array(rows), np.array(rhs)

    def cap_constraint(self, x):
        """c(x) >= 0 and its Jacobian: a - ln(1 + d v_net/cap) of the linked reactions."""
        J = self.link_dir[:, None] * self.V[self.linked]
        flow = np.maximum(self.link_dir * (self.v0 + self.V @ x)[self.linked], -0.5 * self.link_cap)
        c = self.a0 + self.A @ x - np.log1p(flow / self.link_cap)
        return c, self.A - J / (self.link_cap + flow)[:, None]

    def violation(self, x):
        z = np.linalg.norm(x[self.i_z]) - self.z_radius if self.dg0_mode != "box" else 0.0
        c = self.cap_constraint(x)[0]
        return max((self.C @ x - self.h).max(), z, -c.min() if len(c) else 0.0, 0.0)

    # ---- fluxes and residuals ----------------------------------------------
    def fluxes(self, x, xp=np):
        """Net, forward and backward fluxes."""
        net = self.v0 + self.V @ x
        vb = xp.zeros(len(self.rxns))
        linked, free = np.array(self.linked, int), np.array(self.free, int)
        a = self.a0 + self.A @ x
        link_b = xp.maximum(self.link_dir * net[linked], 0.0) / xp.expm1(xp.maximum(a, 1e-9))
        # reaction written against the net flux: its forward flux is the small one
        back = xp.where(self.link_dir > 0, link_b, link_b - net[linked])
        # v_f v_b = xch^2: smooth where the net flux changes sign, unlike xch + max(-net, 0).
        # Written without cancellation for either sign.
        xch, half = xp.exp(x[self.i_x]), 0.5 * net[free]
        root = xp.sqrt(half ** 2 + xch ** 2)
        free_b = xp.where(half > 0, xch ** 2 / (root + xp.abs(half)), root - half)
        if xp is np:
            vb[linked], vb[free] = back, free_b
        else:
            vb = vb.at[linked].set(back).at[free].set(free_b)
        return net, net + vb, vb

    def _residuals(self, inputs, reactions, mids, measured, conc):
        targets = list(dict.fromkeys((p, len(mean) - 1) for _, p, mean, _ in mids))
        self.emu = EMUModel(reactions, inputs, targets)
        self.targets = targets
        self.mids = mids
        flat, offset = {}, 0
        for t, (p, n) in enumerate(targets):
            flat[p, n] = offset
            offset += self.emu.n_expt * (n + 1)
        idx, y, sd, label = [], [], [], []
        for e, p, mean, s in mids:
            n = len(mean) - 1
            for k in range(0 if self.fit_m0 else 1, n + 1):
                idx.append(flat[p, n] + e * (n + 1) + k)
                y.append(mean[k])
                sd.append(s[k])
                label.append(("mid", e, p, k))
        idx, y, sd = np.array(idx), np.array(y), np.array(sd)
        m_idx = np.array([self.rix[r] for r, _, _ in measured], int)
        m_val = np.array([v for _, v, _ in measured])
        m_sd = np.array([s for _, _, s in measured])
        pools = [np.array([self.i_c.start + self.species.index(s) for s in sp])
                 for sp, _, _ in conc["measured"]]
        c_val = np.log([v for _, v, _ in conc["measured"]])
        c_sd = np.array([s for _, _, s in conc["measured"]])
        label += [("flux", None, r, None) for r, _, _ in measured]
        label += [("conc", None, "+".join(sp), None) for sp, _, _ in conc["measured"]]
        gaussian = self.dg0_mode == "gaussian"
        if gaussian:
            label += [("dG0", None, f"z{k}", None) for k in range(self.n_z)]
        self.labels = label
        self.data = np.concatenate([y, m_val, c_val])
        self.sd = np.concatenate([sd, m_sd, c_sd])

        def residual(x, data, w):
            net, vf, vb = self.fluxes(x, jnp)
            sim = jnp.concatenate([m.ravel() for m in
                                   self.emu.simulate(jnp.concatenate([vf, vb]))])
            lnc = jnp.stack([jax.scipy.special.logsumexp(x[p]) for p in pools])
            parts = [(jnp.concatenate([sim[idx], net[m_idx], lnc]) - data) * w]
            if gaussian:
                parts.append(x[self.i_z])
            return jnp.concatenate(parts)

        res, jac = jax.jit(residual), jax.jit(jax.jacfwd(residual))
        self.residual = lambda x: res(x, self.data, 1.0 / self.sd)
        self.jacobian = lambda x: np.asarray(jac(x, self.data, 1.0 / self.sd))
        self.simulate_mids = jax.jit(lambda x: self.emu.simulate(
            jnp.concatenate(self.fluxes(x, jnp)[1:])))

    def predictions(self, x):
        """Fitted value of every entry of self.data (ln for the concentrations)."""
        r = np.asarray(self.residual(x))[:len(self.data)]
        if not np.isfinite(self.sd).all():
            raise ValueError("predictions need finite SDs")
        return self.data + r * self.sd

    def set_data(self, data, sd):
        """Replace the data without compiling again; an SD of inf leaves a value out."""
        data, sd = np.asarray(data, float), np.asarray(sd, float)
        if data.shape != self.data.shape or sd.shape != self.sd.shape or not (sd > 0).all():
            raise ValueError("data and SDs must match self.labels, with positive SDs")
        self.data, self.sd = data, sd

    def ssr(self, x):
        r = np.asarray(self.residual(x))
        return float(r @ r)

    def ssr_parts(self, x):
        r2 = np.asarray(self.residual(x)) ** 2
        kinds = np.array([lab[0] for lab in self.labels])
        return {k: float(r2[kinds == k].sum()) for k in dict.fromkeys(kinds)}

    @property
    def n_data(self):
        return int(np.isfinite(self.sd).sum())

    @property
    def n_params(self):
        """Fitted parameters: with the bounds on dG0' (not data), z does not count; the same as
        CODE-MFA, which counts free fluxes and concentrations."""
        return self.n_x - self.n_z

    # ---- energies ----------------------------------------------------------
    def quantity(self, name):
        """(row, constant) of a linear function of x: 'dG:fba', 'dG:fba_1', 'net:pgi',
        'lnC:g3p', 'dG0:fba'."""
        kind, key = name.split(":")
        if kind == "net":
            return self.V[self.rix[key]], self.v0[self.rix[key]]
        if kind == "lnC":
            return np.eye(self.n_x)[self.i_c.start + self.species.index(key)], 0.0
        if kind == "dG0":
            row = np.zeros(self.n_x)
            t = self.t_rxns.index(key)
            row[self.i_z] = self.L[t]
            return row, self.dG0[t]
        if key in self.t_rxns:
            t = self.t_rxns.index(key)
            return self.RT * self.G[t], self.RT * self.g0[t]
        row = self.linked.index(self.rix[key])
        d = self.link_dir[row]
        return -d * self.RT * self.A[row], -d * self.RT * self.a0[row]

    def value(self, x, name):
        row, c = self.quantity(name)
        return float(row @ x + c)

    # ---- solver ------------------------------------------------------------
    def _cone_step(self, P, q, x, eq=None, caps=True):
        """min 1/2 d'Pd + q'd over steps d from x that satisfy the linearised constraints.
        Without caps, only the second law (a >= 0) is kept of the exchange-flux caps."""
        n = self.n_x
        D = 1 / np.sqrt(np.diag(P))               # the subproblem is solved in scaled variables
        c, Jc = self.cap_constraint(x) if caps else (self.a0 + self.A @ x, self.A)
        blocks, rhs, cones = [], [], []
        if eq is not None:
            row, target = eq
            scale = np.linalg.norm(row)
            blocks.append(row[None] / scale)
            rhs.append([(target - row @ x) / scale])
            cones.append(clarabel.ZeroConeT(1))
        blocks += [self.C, -Jc]
        rhs += [self.h - self.C @ x, c]
        cones.append(clarabel.NonnegativeConeT(len(self.h) + len(c)))
        if self.dg0_mode != "box":
            soc = np.zeros((self.n_z + 1, n))
            soc[1:, self.i_z] = -np.eye(self.n_z)
            blocks.append(soc)
            rhs.append(np.concatenate([[self.z_radius], x[self.i_z]]))
            cones.append(clarabel.SecondOrderConeT(self.n_z + 1))
        A = np.vstack(blocks) * D
        size = max(np.abs(q * D).max(), 1.0)
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        sol = clarabel.DefaultSolver(sparse.csc_matrix(np.triu(P * D * D[:, None] / size)),
                                     q * D / size, sparse.csc_matrix(A),
                                     np.concatenate(rhs), cones, settings).solve()
        ok = str(sol.status) in ("Solved", "AlmostSolved")
        self.infeasible = "PrimalInfeasible" in str(sol.status)     # proven, not a solver failure
        return D * np.array(sol.x) if ok else None

    def feasible_point(self, x, eq=None, iterations=30, tol=1e-7):
        """A point near x that satisfies every constraint (None if none is found). The caps are
        linearised only at net fluxes that satisfy the other constraints: far below them, the
        linearised cap demands energies no reaction has."""
        P, q = np.eye(self.n_x), np.zeros(self.n_x)
        d = self._cone_step(P, q, x, eq, caps=False)
        if d is None:
            return None
        x = x + d
        for _ in range(iterations):
            if self.violation(x) < tol:
                return x
            d = self._cone_step(P, q, x, eq)
            if d is None:
                return None
            x = x + d
        return x if self.violation(x) < tol else None

    def solve(self, x, eq=None, max_iter=300, rtol=1e-8, stop_below=None):
        """Local minimum from a feasible x. eq: (row, target), a linear equality on x. Returns
        (x, SSR, converged)."""
        r = np.asarray(self.residual(x))
        f = float(r @ r)
        mu, small = 1e-3, 0
        for _ in range(max_iter):
            J = self.jacobian(x)
            H = J.T @ J
            scale = np.diag(H) + 1e-3
            g = J.T @ r
            accepted = False
            while mu < 1e12:
                d = self._cone_step(H + mu * np.diag(scale), g, x, eq)
                if d is not None:
                    new = x + d
                    r_new = np.asarray(self.residual(new))
                    f_new = float(r_new @ r_new)
                    if np.isfinite(f_new) and f_new < f and self.violation(new) < 1e-6:
                        accepted = True
                        break
                mu = max(mu, 1e-9) * 5
            if not accepted:
                return x, f, True
            gain = f - f_new
            x, r, f = new, r_new, f_new
            mu = max(mu / 5, 1e-10)
            small = small + 1 if gain < rtol * max(f, 1.0) else 0
            if small >= 3:
                return x, f, True
            if stop_below is not None and f < stop_below:
                return x, f, False
        return x, f, False

    def random_start(self, rng, center=None, spread=1.0):
        """A random point projected onto the constraints. Concentrations are uniform in their log
        bounds, exchange fluxes log-uniform, z in the ellipsoid, splits anywhere."""
        x = np.zeros(self.n_x)
        x[self.i_u] = self.N.T @ (rng.normal(0, 1.0, len(self.rxns)))
        lo, hi = np.full(self.n_x, -np.inf), np.full(self.n_x, np.inf)
        for row, h in zip(self.C, self.h):
            j = np.flatnonzero(row)
            if len(j) == 1 and j[0] >= self.i_c.start:
                if row[j[0]] > 0:
                    hi[j[0]] = min(hi[j[0]], h)
                else:
                    lo[j[0]] = max(lo[j[0]], -h)
        for s in (self.i_c, self.i_x):
            x[s] = rng.uniform(lo[s], hi[s])
        x[self.i_z] = rng.normal(0, 1, self.n_z)
        x[self.i_s] = rng.exponential(1.0, len(self.split))
        if center is not None:
            x = center + spread * (x - center)
        return self.feasible_point(x)

    def profile_start(self, x_in, x_opt, row, target):
        """A feasible point with row @ x = target. The projection can fail numerically from one
        point and work from another, so a failure is only accepted if infeasibility is proven or
        every start fails (self.infeasible tells which)."""
        rng = np.random.default_rng(0)
        starts = [x_in, x_opt, 0.5 * (x_in + x_opt)]
        starts += [x_in + rng.normal(0, 0.03, self.n_x) for _ in range(5)]
        for start in starts:
            x = self.feasible_point(start, eq=(row, target))
            if x is not None or self.infeasible:
                return x
        return None

    def profile_side(self, x_opt, ssr_opt, name, side, delta, first=None, max_points=40,
                     rtol=0.02, limit=1e4):
        """One end of the profile-likelihood interval of a linear quantity: steps away from the
        optimum, refitting everything else, until the SSR exceeds ssr_opt + delta, then
        bisects. Returns (end, flag, points, best x seen, best SSR seen); flag 'threshold' (the
        SSR sets the end), 'bound' (a constraint does), 'solver' (no feasible point found, without
        a proof that none exists) or 'open' (never reached within limit)."""
        row, c = self.quantity(name)
        q0 = float(row @ x_opt + c)
        level = ssr_opt + delta
        points = [(q0, ssr_opt)]
        best = (ssr_opt, x_opt)
        inside, x_in = q0, x_opt
        outside = None
        flag = "threshold"
        step = first if first is not None else max(0.05 * abs(q0), 0.02)
        while len(points) < max_points:
            if outside is None:
                q = inside + side * step
            else:
                q = 0.5 * (inside + outside)
            x = self.profile_start(x_in, x_opt, row, q - c)
            if x is None:
                outside, f = q, np.inf
                flag = "bound" if self.infeasible else "solver"
            else:
                x, f, _ = self.solve(x, eq=(row, q - c), rtol=1e-6)
                points.append((q, f))
                if f < best[0]:
                    best = (f, x)
                if f <= level:
                    inside, x_in = q, x
                    step *= 2
                    if abs(inside - q0) > limit:
                        return inside, "open", points, best
                else:
                    outside, flag = q, "threshold"
            if outside is not None and abs(outside - inside) <= rtol * max(abs(inside - q0), 1e-3):
                break
        return inside, flag, points, best


# ============================================================================
# Step 1 and 3: thermodynamically feasible net directions
# ============================================================================

class DirectionMILP:
    """Which net directions of the thermo reactions are feasible (Eq. 16): net fluxes within
    their bounds, log concentrations, dG0' inside the ellipsoid, and net flux only down the
    energy gradient. Binary y = 1: forward. GLPK minimises the distance t of dG0' from its mean
    (in the metric of the covariance), with |z| <= t built up as cutting planes: a point inside
    the ellipsoid proves feasibility, a lower bound t above its radius infeasibility.

    P: a CodeMFA problem without set directions, not in box mode."""

    BIG = 400.0                    # bound on |dG|/RT

    def __init__(self, P):
        import pyomo.environ as pyo
        self.pyo, self.P = pyo, P
        m = self.m = pyo.ConcreteModel()
        cont = range(P.i_z.stop)                                   # u, lnC, z
        m.x = pyo.Var(cont)
        m.y = pyo.Var(range(len(P.t_rxns)), domain=pyo.Binary)
        m.c = pyo.ConstraintList()
        m.cuts = pyo.ConstraintList()

        def linear(row):
            return sum(float(row[j]) * m.x[j] for j in cont if abs(row[j]) > 1e-12)

        for row, h in zip(P.C, P.h):
            if np.abs(row[:P.i_z.stop]).max() > 1e-12:
                m.c.add(linear(row) <= float(h))
        for k in range(P.i_z.start, P.i_z.stop):
            m.x[k].setlb(-P.z_radius)
            m.x[k].setub(P.z_radius)
        self.flow = []
        for t, r in enumerate(P.t_rxns):
            i = P.rix[P.net_name(r)]
            net = linear(P.V[i]) + float(P.v0[i])
            dg = linear(P.G[t]) + float(P.g0[t])
            m.c.add(net <= 100 * m.y[t])
            m.c.add(net >= -100 * (1 - m.y[t]))
            m.c.add(dg <= self.BIG * (1 - m.y[t]))
            m.c.add(dg >= -self.BIG * m.y[t])
            self.flow.append(net)
        m.t = pyo.Var(bounds=(0, None))
        for k in range(P.i_z.start, P.i_z.stop):
            m.cuts.add(m.x[k] <= m.t)
            m.cuts.add(-m.x[k] <= m.t)
        m.obj = pyo.Objective(expr=m.t, sense=pyo.minimize)
        self.solver = pyo.SolverFactory("glpk")

    def _solve(self):
        """The binaries of a feasible point, or None."""
        P, m = self.P, self.m
        for _ in range(500):
            res = self.solver.solve(m, load_solutions=False)
            if str(res.solver.termination_condition) != "optimal":
                return None
            m.solutions.load_from(res)
            if m.t.value > P.z_radius * (1 + 1e-6):
                return None
            z = np.array([m.x[k].value for k in range(P.i_z.start, P.i_z.stop)])
            norm = np.linalg.norm(z)
            if norm <= P.z_radius * (1 + 1e-6):
                return tuple(1 if m.y[t].value > 0.5 else -1 for t in range(len(P.t_rxns)))
            m.cuts.add(sum(float(z[k] / norm) * m.x[P.i_z.start + k] for k in range(len(z)))
                       <= m.t)
        raise RuntimeError("the ellipsoid cuts did not converge")

    def fix(self, directions):
        for t, r in enumerate(self.P.t_rxns):
            if directions.get(r, 0):
                self.m.y[t].fix(1 if directions[r] > 0 else 0)

    def feasible(self, reaction, direction, flow):
        """Whether the reaction can carry a net flux of at least flow in this direction."""
        t = self.P.t_rxns.index(reaction)
        extra = self.m.c.add(direction * self.flow[t] >= flow)
        ok = self._solve() is not None
        extra.deactivate()
        return ok

    def enumerate(self, limit):
        """Every feasible direction vector, found with integer cuts (Eq. 20)."""
        found = []
        while len(found) < limit:
            y = self._solve()
            if y is None:
                return found
            found.append(dict(zip(self.P.t_rxns, y)))
            if all(self.m.y[t].fixed for t in range(len(y))):
                return found
            self.m.c.add(sum((1 - self.m.y[t]) if d > 0 else self.m.y[t]
                             for t, d in enumerate(y) if not self.m.y[t].fixed) >= 1)
        raise RuntimeError(f"more than {limit} direction vectors")
