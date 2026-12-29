"""Which net directions of the reactions are thermodynamically feasible (Steps 1 and 3 of CODE-MFA,
see code_mfa.py)."""

import numpy as np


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
