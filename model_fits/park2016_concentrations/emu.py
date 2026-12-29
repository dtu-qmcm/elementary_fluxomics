"""Simulation of steady-state MIDs with elementary metabolite units (EMUs), in JAX.

Equations: "FBP (abcdef) <-> GAP (def) + DHAP (cba)". '|' separates equivalent atom orders of a
symmetric pool, "Suc (abcd|dcba)".
"""

import itertools
import re

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

EPS_FLOW = 1e-15                   # keeps pools without any inflow solvable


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
