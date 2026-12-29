#!/usr/bin/env python3
"""
Write the Park et al. (2019) models of paper_scripts/park2019_fit as INCA 2.5 model
functions, one per condition and variant:

  models/park2019/inca/park2019_<condition>_<variant>.m          m = the INCA model
  models/park2019/inca/park2019_<condition>_<variant>_fluxes.csv  every INCA flux: reaction,
      role, bounds and its value at the freeflux best fit
  models/park2019/inca/park2019_<condition>_<variant>_starts.csv  N_STARTS starting flux vectors

park2019_inca_fit.m fits them and model_comparison/park2019_inca_compare.py compares the fits with
the freeflux ones. The set-up is read from park_model.ParkProblem, so the data, SDs, measured
fluxes and bounds are those of the freeflux fits:
  - two experiments, C13 ([1,2-13C2]glucose, and glycogen from labelled glucose) and H2
    ([5-2H1]glucose), each with its MIDs (mid.csv: mean, sd = the paper's);
  - the measured net fluxes (fluxes.csv) in experiment C13 only, so they are counted once;
  - no natural abundance and pure tracers (the data are corrected).

How the freeflux files become one INCA network:
  - one atom map per species: its carbons (upper-case letters, from reactions_*_C.tsv), then
    its hydrogens (lower-case, from _H.tsv). An MS measurement takes the carbon positions in
    C13 and the hydrogen positions in H2; with pure tracers and no natural abundance, only one
    element is ever labelled per experiment;
  - the <id>__eq1..3 copies (PYK, EDA) are one reaction, and pyruvate's methyl hydrogens are
    an INCA equivalent-atom group (the positions the copies permute);
  - a solvent leak (<id>__retain, <id>__leak: PGI, RPI) becomes four irreversible reactions:
    <id>_retain_f/_b and <id>_leak_f/_b. Their forward and backward totals are each given by a
    sink, <id>_fwd_out and <id>_bwd_out, through a dummy species, so the reaction's exchange
    bounds apply to the totals. One difference from freeflux: the leak fraction is fitted
    separately for each direction (freeflux has one L for both), a relaxation by one
    parameter per leak. The fit reports both fractions.

Bounds. INCA bounds forward and backward fluxes; the paper bounds net and exchange fluxes,
with xch = min(v_f, v_b).
  - Lower exchange bounds hold on both directions, as both are >= xch.
  - The upper exchange bound needs the direction of the net flux. It is put on the backward
    flux where the freeflux best fit of that condition and variant has net >= 0, otherwise on
    the forward flux. Within that sign, INCA's bounds equal the paper's. Across it, they are
    tighter (the bounded flux also carries |net|), so the INCA feasible set is part of the
    paper's and holds the freeflux best fit.
  - A net bound on a reversible reaction (PFK, EDD, GND, SBPASE) uses a dummy species <id>_net:
    the reaction makes it, and the sink <id>_net_out, bounded to the net bounds, removes it.
    With a negative lower bound, a source <id>_net_in fixed at -lb feeds it as well.
  - Irreversible reactions keep their net bounds.

Starts. Each random start is ParkProblem.random_start (as the freeflux fits use), restricted to
the orientation above: net fluxes from a random combination of vertices of the net-flux
polytope, exchange fluxes and leak fractions log-uniform within their bounds. Each start's leak
fraction is the same for both directions.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR / "paper_scripts" / "park2019_fit"))
import park_model as pm  # noqa: E402

CONDITIONS = [c for c in pm.conditions() if c.startswith("ecoli_")]   # E. coli only
VARIANTS = list(pm.VARIANTS)
FREEFLUX_DIR = PROJECT_DIR / "results" / "paper_scripts" / "park2019_fit"
OUT_DIR = pm.MODEL_DIR / "inca"
N_STARTS = 100
RNG_SEED = 2019
EXPERIMENTS = {"13C": "C13", "2H": "H2"}      # tracer -> INCA experiment id
TOL = 1e-9                                    # feasibility tolerance of the written fluxes
SIGN_TOL = 1e-9  # a net flux above -SIGN_TOL counts as forward (the fits have zeros of ~1e-10)
FF_TOL = 1e-6    # the saved freeflux fits meet their bounds to 7e-8 (ssr_summary max_violation)

TERM = re.compile(r"^([A-Za-z0-9_]+)(?:\(([a-z]+)\))?$")


# ------------------------------------------------------------------ reaction files

def parse_side(text):
    """[(species, atoms)] of one side of a freeflux reaction ('' = no atoms)."""
    out = []
    for term in text.split("+"):
        m = TERM.match(term.strip())
        if not m:
            raise ValueError(f"cannot parse {term!r}")
        out.append((m.group(1), m.group(2) or ""))
    return out


def read_reactions(path):
    rxns = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        rid, subs, pros, rev = line.split("\t")
        rxns[rid] = (parse_side(subs), parse_side(pros), rev.strip() == "1")
    return rxns


def merged_reactions(network, variant):
    """{rid: (substrates, products, reversible)} with each term (species, C atoms, H atoms),
    and {species: (nC, nH)}."""
    rC = read_reactions(pm.reaction_file(network, variant, "C"))
    rH = read_reactions(pm.reaction_file(network, variant, "H"))
    if list(rC) != list(rH):
        raise ValueError(f"{network} {variant}: C and H files differ in reactions")
    out, size = {}, {}
    for rid, (sC, pC, rev) in rC.items():
        sH, pH, revH = rH[rid]
        if rev != revH:
            raise ValueError(f"{rid}: reversibility differs")
        sides = []
        for tc, th in ((sC, sH), (pC, pH)):
            if [s for s, _ in tc] != [s for s, _ in th]:
                raise ValueError(f"{rid}: species differ between the C and H files")
            side = []
            for (sp, ca), (_, ha) in zip(tc, th):
                n = (len(ca), len(ha))
                if size.setdefault(sp, n) != n:
                    raise ValueError(f"{sp}: atom counts {n} and {size[sp]}")
                side.append((sp, ca.upper(), ha))
            sides.append(side)
        out[rid] = (sides[0], sides[1], rev)
    return out, size


def term_text(sp, ca, ha):
    return f"{sp} ({ca}{ha})" if ca or ha else sp


def equation(subs, pros, rev, extra_products=()):
    left = " + ".join(term_text(*t) for t in subs)
    right = " + ".join([term_text(*t) for t in pros] + list(extra_products))
    return f"{left} {'<->' if rev else '->'} {right}"


def equivalent_groups(copies, rxns, size):
    """{species: [H positions (1-based within the species' H atoms)]} that the __eq copies
    permute; the copies must agree everywhere else."""
    groups = {}
    first = rxns[copies[0]]
    for c in copies[1:]:
        other = rxns[c]
        for side in (0, 1):
            for (sp, ca, ha), (sp2, ca2, ha2) in zip(first[side], other[side]):
                if sp != sp2 or ca != ca2 or sorted(ha) != sorted(ha2):
                    raise ValueError(f"{copies}: copies differ beyond a permutation of H")
                pos = [i + 1 for i, (a, b) in enumerate(zip(ha, ha2)) if a != b]
                if pos:
                    groups.setdefault(sp, set()).update(pos)
    return {sp: sorted(p) for sp, p in groups.items()}


# ------------------------------------------------------------------ fluxes

def best_theta(P, variant, condition):
    t = pd.read_csv(FREEFLUX_DIR / variant / condition / "best_theta.csv")
    if list(t.parameter) != P.theta_names():
        raise ValueError(f"{condition} {variant}: best_theta.csv does not match ParkProblem")
    return t.value.to_numpy()


class IncaNetwork:
    """The INCA reactions of one condition and variant, and a table with the reaction, role and
    bounds of every INCA flux. The module docstring explains the bounds and the leaks."""

    def __init__(self, P, rxns, size, theta):
        self.reactions, self.flux_rows, self.equivalent = [], [], {}
        net = P.forward_backward(theta)[0]
        self.sign = {r: (1 if v >= -SIGN_TOL else -1)
                     for r, v, reversible in zip(P.rxns, net, P.reversible) if reversible}
        reversible = [P.rxns[i] for i in P.rev_idx]
        self.xch_bounds = dict(zip(reversible, zip(P.xch_lb, P.xch_ub)))
        copies = {}
        for rid in rxns:
            copies.setdefault(pm.base_reaction(rid), []).append(rid)
        if list(copies) != P.rxns:
            raise ValueError("reaction files and ParkProblem differ in reactions")

        for i, r in enumerate(P.rxns):
            bounds = P.net_lb[i], P.net_ub[i]
            if any(c.endswith(pm.LEAK) for c in copies[r]):
                self.add_leaking(r, rxns, bounds)
                continue
            if len(copies[r]) > 1:
                self.add_equivalents(copies[r], rxns, size)
            subs, prods, rev = rxns[copies[r][0]]
            if rev != P.reversible[i]:
                raise ValueError(f"{r}: reversibility differs from ParkProblem")
            if rev:
                self.add_reversible(r, subs, prods, bounds)
            else:
                self.reactions.append((r, equation(subs, prods, False)))
                self.add_flux(f"{r}.f", r, "net", max(bounds[0], 0.0), bounds[1])
        self.table = pd.DataFrame(self.flux_rows)

    def add_flux(self, flux_id, reaction, role, lb, ub, fix=False):
        self.flux_rows.append(dict(id=flux_id, reaction=reaction, role=role, lb=lb, ub=ub, fix=fix))

    def add_exchange_fluxes(self, r, forward_id, backward_id):
        """Forward and backward flux; the upper exchange bound goes on the smaller one."""
        lb, ub = self.xch_bounds[r]
        self.add_flux(forward_id, r, "f", lb, ub if self.sign[r] < 0 else np.inf)
        self.add_flux(backward_id, r, "b", lb, ub if self.sign[r] > 0 else np.inf)

    def add_leaking(self, r, rxns, bounds):
        """Four irreversible reactions, and a sink for the total of each direction."""
        if np.isfinite(bounds).any():
            raise ValueError(f"net bound on the leaking reaction {r}")
        for part, suffix in (("retain", pm.RETAIN), ("leak", pm.LEAK)):
            subs, prods, _ = rxns[r + suffix]
            self.reactions += [
                (f"{r}_{part}_f", equation(subs, prods, False, [f"{r}_fwd"])),
                (f"{r}_{part}_b", equation(prods, subs, False, [f"{r}_bwd"]))]
            self.add_flux(f"{r}_{part}_f.f", r, f"{part}_f", 0.0, np.inf)
            self.add_flux(f"{r}_{part}_b.f", r, f"{part}_b", 0.0, np.inf)
        self.reactions += [(f"{r}_fwd_out", f"{r}_fwd -> {r}_fwd_sink"),
                           (f"{r}_bwd_out", f"{r}_bwd -> {r}_bwd_sink")]
        self.add_exchange_fluxes(r, f"{r}_fwd_out.f", f"{r}_bwd_out.f")

    def add_equivalents(self, copies, rxns, size):
        """The copies become one reaction with a group of equivalent hydrogens."""
        if not all(pm.EQUIV_SEP in c for c in copies):
            raise ValueError(f"unknown copies {copies}")
        for sp, positions in equivalent_groups(copies, rxns, size).items():
            if self.equivalent.setdefault(sp, positions) != positions:
                raise ValueError(f"{sp}: equivalent groups differ between reactions")

    def add_reversible(self, r, subs, prods, bounds):
        """A reversible reaction; net bounds act on a dummy species that it makes."""
        lo, hi = bounds
        bounded = np.isfinite(lo) or np.isfinite(hi)
        self.reactions.append((r, equation(subs, prods, True, [f"{r}_net"] if bounded else [])))
        self.add_exchange_fluxes(r, f"{r}.f", f"{r}.b")
        if not bounded:
            return
        if lo < 0:
            if not (np.isfinite(lo) and np.isfinite(hi)):
                raise ValueError(f"{r}: net bounds [{lo}, {hi}] not handled")
            self.reactions.append((f"{r}_net_in", f"{r}_net_src -> {r}_net"))
            self.add_flux(f"{r}_net_in.f", r, "net_offset", -lo, -lo, fix=True)
        self.reactions.append((f"{r}_net_out", f"{r}_net -> {r}_net_sink"))
        if lo < 0:
            self.add_flux(f"{r}_net_out.f", r, "net+offset", 0.0, hi - lo)
        else:
            self.add_flux(f"{r}_net_out.f", r, "net", lo, hi)


def inca_values(P, table, theta):
    """INCA flux values (table order) at a freeflux theta."""
    net, xch, vf, vb = P.forward_backward(theta)
    i = {r: k for k, r in enumerate(P.rxns)}
    leak = dict(zip(P.leaky, P.leak_fractions(theta)))
    offset = dict(zip(table.reaction[table.role == "net_offset"], table.lb[table.role == "net_offset"]))
    out = []
    for row in table.itertuples():
        k = i[row.reaction]
        L = leak.get(row.reaction)
        val = {"f": vf[k], "b": vb[k], "net": net[k], "net_offset": offset.get(row.reaction),
               "net+offset": net[k] + offset.get(row.reaction, 0.0)}.get(row.role)
        if val is None:      # leak pairs
            part, d = row.role.split("_")
            total = vf[k] if d == "f" else vb[k]
            val = total * (L if part == "leak" else 1 - L)
        out.append(val)
    return np.array(out)


def check_feasible(table, v, what, tol=TOL):
    bad = table[(v < table.lb - tol) | (v > table.ub + tol)]
    if len(bad):
        raise ValueError(f"{what} violates INCA bounds:\n{bad.assign(val=v[bad.index]).to_string()}")


def random_starts(P, table, sign, rng, n):
    """n ParkProblem.random_start points within the orientation of the bounds."""
    saved = P.net_lb.copy(), P.net_ub.copy()
    try:
        for r, s in sign.items():
            k = P.rxns.index(r)
            if s > 0:
                P.net_lb[k] = max(P.net_lb[k], 0.0)
            else:
                P.net_ub[k] = min(P.net_ub[k], 0.0)
        starts = []
        for _ in range(n):
            v = inca_values(P, table, P.random_start(rng))
            check_feasible(table, v, "random start")
            starts.append(v)
    finally:
        P.net_lb[:], P.net_ub[:] = saved
    return np.array(starts)


# ------------------------------------------------------------------ MATLAB

def mvec(v):
    return "[" + " ".join("Inf" if x == np.inf else "-Inf" if x == -np.inf else
                          "NaN" if np.isnan(x) else repr(float(x)) for x in v) + "]"


def mcell(items, per_line=1):
    return "{...\n    " + ";...\n    ".join(f"'{s}'" for s in items) + ";...\n    }"


def measurements(P, size):
    """{tracer: [(id, species, positions, values, sds)]}."""
    out = {}
    for tracer in EXPERIMENTS:
        rows = []
        for emu, g in P.mid[P.mid.tracer == tracer].groupby("emu", sort=False):
            sp = g.metabolite.iloc[0]
            nC, nH = size[sp]
            n = int(g.n_atoms.iloc[0])
            if n != (nC if tracer == "13C" else nH) or emu != f"{sp}_{''.join(map(str, range(1, n + 1)))}":
                raise ValueError(f"{tracer} {emu}: not all {sp} atoms of the element")
            pos = list(range(1, nC + 1)) if tracer == "13C" else list(range(nC + 1, nC + nH + 1))
            iso = g.isotopologue.to_numpy()
            if not np.array_equal(iso, np.arange(len(iso))):
                raise ValueError(f"{tracer} {emu}: isotopologues are not M+0..M+k")
            rows.append((f"{sp}_{EXPERIMENTS[tracer]}", sp, pos, g["mean"].to_numpy(),
                         g["sd"].to_numpy()))
        out[tracer] = rows
    return out


def tracers(size, species):
    out = {}
    for tracer, spec in pm.TRACERS.items():
        items = []
        for sub, pattern in spec["substrates"].items():
            if sub not in species:
                continue
            nC, _ = size[sub]
            off = 0 if spec["label_atom"] == "C" else nC
            items.append((sub, [off + i + 1 for i, c in enumerate(pattern) if c == "1"]))
        out[tracer] = items
    return out


def experiment_lines(tracer_atoms, mids, fluxes):
    """MATLAB code of the two experiments; the measured fluxes are in the first one only."""
    lines = ["x = cell(1, 2);"]
    for k, (tracer, expt) in enumerate(EXPERIMENTS.items(), start=1):
        lines.append(f"% experiment {expt}")
        labelled = [f"{sub}: {sub} @ {' '.join(map(str, pos))}" for sub, pos in tracer_atoms[tracer]]
        lines.append("t = tracer(" + mcell(labelled) + ");")
        for j in range(1, len(labelled) + 1):
            lines += [f"t({j}).frac = 1;", f"t({j}).atoms.it = [0; 1];"]
        measured = [f"{i}: {sp} @ {' '.join(map(str, pos))}" for i, sp, pos, _, _ in mids[tracer]]
        lines.append("d = msdata(" + mcell(measured) + ");")
        lines += [f"d({j}).idvs = idv({mvec(val)}', 'std', {mvec(sd)}');"
                  for j, (*_, val, sd) in enumerate(mids[tracer], start=1)]
        lines += [f"x{{{k}}} = experiment(t, 'data_ms', d);", f"x{{{k}}}.id = '{expt}';"]
    return lines + ["f = data('" + " ".join(fluxes.reaction) + "');",
                    f"f.val = {mvec(fluxes['mean'])};", f"f.std = {mvec(fluxes['sd'])};",
                    "x{1}.data_flx = f;", "x = [x{:}];", ""]


def write_model(condition, variant, rng):
    P = pm.ParkProblem(condition, variant)
    rxns, size = merged_reactions(P.network, variant)
    theta = best_theta(P, variant, condition)
    network = IncaNetwork(P, rxns, size, theta)
    table = network.table
    freeflux = inca_values(P, table, theta)
    check_feasible(table, freeflux, "freeflux best fit", FF_TOL)
    freeflux = np.clip(freeflux, table.lb.to_numpy(), table.ub.to_numpy())
    starts = random_starts(P, table, network.sign, rng, N_STARTS)
    mids = measurements(P, size)
    fluxes = P.fluxes[P.fluxes.reaction.isin(P.rxns)]
    for r in fluxes.reaction:
        if table[table.reaction == r].role.tolist() != ["net"]:
            raise ValueError(f"measured flux {r} is not a single irreversible INCA reaction")
    n_meas = sum(len(val) for rows in mids.values() for *_, val, _ in rows) + len(fluxes)
    if n_meas != P.n_meas:
        raise ValueError(f"{n_meas} measurements, ParkProblem has {P.n_meas}")

    name = f"park2019_{condition}_{variant}"
    ids, equations = zip(*network.reactions)
    lines = [
        f"function m = {name}()",
        f"% {name.upper()} Park et al. (2019), {condition}, {variant} network, as an INCA 2.5 model.",
        "% Written by model_fits/fluxomics/park2019_to_inca.py; see its docstring. Fluxes are set to the",
        "% freeflux best fit (results/paper_scripts/park2019_fit); bounds and roles of every flux",
        f"% are in {name}_fluxes.csv.",
        "",
        "% reactions: carbon atoms upper case, then hydrogen atoms lower case",
        "r = reaction(" + mcell(equations) + ");",
        "ids = " + mcell(ids) + ";",
        "for k = 1:length(r), r(k).id = ids{k}; end",
        "",
        *experiment_lines(tracers(size, size), mids, fluxes),
        "m = model(r, 'expts', x);",
        *(f"m.mets{{'{sp}'}}.eqv = list('methyl', '{' '.join(str(size[sp][0] + p) for p in pos)}');"
          for sp, pos in network.equivalent.items()),
        "m.options.sim_ss = true;",
        "m.options.sim_na = false;     % data corrected for natural abundance",
        "m.options.sim_more = false;",
        "m.options.ms_correct = false;",
        "",
        "% fluxes: freeflux best fit, bounds",
        "fid = " + mcell(table.id) + ";",
        f"val = {mvec(freeflux)};",
        f"lb = {mvec(table.lb)};",
        f"ub = {mvec(table.ub)};",
        f"fix = logical({mvec(table.fix.astype(float))});",
        "[found, idx] = ismember(fid, m.rates.flx.id);",
        "if ~all(found) || numel(fid) ~= numel(m.rates.flx.id), error('flux ids do not match the model'); end",
        *(f"p = m.rates.flx.{prop}; p(idx) = {prop}; m.rates.flx.{prop} = p;"
          for prop in ("val", "lb", "ub", "fix")),
        "end"]
    (OUT_DIR / f"{name}.m").write_text("\n".join(lines) + "\n")
    table.assign(freeflux=freeflux).to_csv(OUT_DIR / f"{name}_fluxes.csv", index=False)
    pd.DataFrame(starts, columns=table.id).to_csv(OUT_DIR / f"{name}_starts.csv", index=False)
    P.close()
    print(f"{name}: {len(ids)} reactions, {len(table)} fluxes, {n_meas} measurements, equivalent "
          f"{' '.join(network.equivalent) or '-'}, leaks {' '.join(P.leaky) or '-'}", flush=True)
    return network.sign


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    for condition in CONDITIONS:
        signs = [write_model(condition, variant, rng) for variant in VARIANTS]
        differ = [r for r in signs[0] if signs[1].get(r, signs[0][r]) != signs[0][r]]
        if differ:       # the upper exchange bounds then act on different directions
            print(f"{condition}: net-flux sign differs between variants for {', '.join(differ)}")


if __name__ == "__main__":
    main()
