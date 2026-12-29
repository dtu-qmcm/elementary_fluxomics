#!/usr/bin/env python3
"""
Write the Crown et al. (2015) model as INCA 2.5 model functions, in the style of INCA's
demo/ecoli/ecoli.m.

  models/ecoli_crown2015/reactions.tsv            -> models/ecoli_crown2015/inca/crown2015_lumped.m
  models/ecoli_crown2015/reactions_elementary.tsv -> models/ecoli_crown2015/inca/crown2015_elementary.m
  models/ecoli_crown2015/reactions_reversible_me.tsv, reactions_maea_steps.tsv: the lumped network
  with both malic enzymes as reversible single reactions, or with only MaeA (v32) in two steps

Each file defines a function m = crown2015_<model>() that returns an INCA model with the
set-up of other_scripts/crown2015_fit.py (Crown's COMPLETE-MFA):
  - the 14 tracer experiments of tracers.toml (patterns, fractions and purities; the rest of
    the glucose is naturally labelled);
  - every isotopologue of measurements/mdv_corrected.csv, sd = mdv_sd (0.004). The data are
    corrected for the derivatisation atoms only, so INCA simulates natural abundance of the
    labelled atoms (sim_na) but not of unlabelled ones (sim_more);
  - glucose uptake v1 fixed at 100 and acetate secretion v65 measured at 70 +- 5 (in the
    first experiment only, so it is counted once);
  - one G-value per amino acid and experiment, as INCA's manual (Appendix D) writes them:
        0 Ala (abc) -> Ala.gK (abc)      g<K>_Ala_lab   (flux G)
        Ala.u (abc) -> Ala.gK (abc)      g<K>_Ala_unl   (flux 1 - G, Ala.u naturally labelled)
        Ala.gK -> G.sink                 g<K>_Ala_out   (fixed at 1)
    and experiment K measures Ala.gK, so its prediction is G sim + (1 - G) natural MDV;
  - bounds: forward and backward fluxes in [0, NET_BOUND] for irreversible reactions and
    [0, NET_BOUND + XCH_CAP] for reversible ones;
  - initial fluxes: Crown's COMPLETE-MFA fluxes (fluxes.csv), exchange fluxes capped at
    XCH_CAP, and Crown's COMPLETE-MFA G-values (g_values.csv). The elementary steps start
    from their Table S1 reaction's fluxes.

Differences from the freeflux files, which INCA does not need:
  - succinate's half reactions (v25a/b, v26a/b, v29a/b, v48a/b, v51a/b) are one reaction
    again, and succinate and fumarate get INCA's metabolite symmetry (sym);
  - LL-DAP is formed as both orientations at half the flux each (v48: ... -> 0.5 LLDAP
    (abcdgfe) + 0.5 LLDAP (efgdcba) + ...), as Table S1 writes it, and consumed in one
    orientation (v49), which is the same because no reaction forms it asymmetrically.
    INCA 2.5 silently ignores a metabolite symmetry whose map has a fixed atom (an odd
    number of atoms, here LL-DAP's C4): with sym declared, LL-DAP C7 kept pyruvate C1's
    labelling instead of the mean of pyruvate C1 and aspartate C1;
  - v71 is written as in Table S1, CO2.unlabeled (a) + CO2 (b) -> CO2 (a) + CO2.out (b).
    INCA handles a species on both sides, but ignores the labelling of a product with
    coefficient 0, so freeflux's rewrite (CO2.unlabeled(a) -> 0CO2(a)) would drop the
    dilution.

INCA always fits one scaling factor per measured MID (it has no option to turn them off),
so its SSR at given fluxes is at most the freeflux fit's.

Run: uv run python other_scripts/crown2015_to_inca.py
"""

import re
from pathlib import Path

import pandas as pd
import toml

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
MODEL_DIR = PROJECT_DIR / "models" / "ecoli_crown2015"
OUT_DIR = MODEL_DIR / "inca"

MODELS = {"lumped": "reactions.tsv", "elementary": "reactions_elementary.tsv",
          "reversible_me": "reactions_reversible_me.tsv", "maea_steps": "reactions_maea_steps.tsv"}
CROWN_FIT = "complete_mfa"
GLUCOSE = ("v1", 100.0)                  # fixed, as Crown
MEASURED_FLUXES = [("v65", 70.0, 5.0)]   # acetate, mol per 100 mol glucose
NET_BOUND = 1000.0                       # as crown2015_fit.py
XCH_CAP = 1e4
STEP_XCH_START = 10.0                    # start exchange of the elementary malic-enzyme steps
CO2_DILUTION = ("v71", "CO2.unlabeled (a) + CO2 (b) -> CO2 (a) + CO2.out (b)")
G_SINK = "G.sink"

TERM = re.compile(r"^(\d*\.?\d*)([A-Za-z][\w.]*)(?:\((.*)\))?$")


# ============================================================================
# Reactions
# ============================================================================


def parse_side(text):
    """[(coefficient, metabolite, [atom forms])] of one side of a freeflux reaction."""
    terms = []
    for raw in text.split("+"):
        match = TERM.match(raw.strip())
        if not match:
            raise ValueError(f"cannot parse {raw!r}")
        coef, name, atoms = match.groups()
        terms.append((float(coef) if coef else 1.0, name, atoms.split(",") if atoms else []))
    return terms


def read_reactions(path):
    """[(id, reversible, substrates, products)] in file order."""
    reactions = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        rid, subs, pros, rev = line.split("\t")[:4]
        reactions.append((rid, rev.strip() == "1", parse_side(subs), parse_side(pros)))
    return reactions


def symmetry_map(form0, form1):
    """INCA atom map ('1:4 2:3 ...') taking each atom of form0 to its position in form1."""
    return " ".join(f"{i + 1}:{form1.index(c) + 1}" for i, c in enumerate(form0))


def merge_halves(reactions):
    """Join <id>a/<id>b half reactions and return (reactions, {metabolite: symmetry map})."""
    ids = {r[0] for r in reactions}
    sym, merged = {}, []
    by_id = {r[0]: r for r in reactions}
    for rid, rev, subs, pros in reactions:
        base = rid[:-1]
        if rid.endswith("b") and base + "a" in ids:
            continue
        if rid.endswith("a") and base + "b" in ids:
            _, _, subs_b, pros_b = by_id[base + "b"]
            for side_a, side_b in ((subs, subs_b), (pros, pros_b)):
                for (_, name, fa), (_, name_b, fb) in zip(side_a, side_b):
                    if name != name_b:
                        raise ValueError(f"{rid}: halves differ in {name} / {name_b}")
                    if fa != fb:
                        m = symmetry_map(fa[0], fb[0])
                        if sym.setdefault(name, m) != m:
                            raise ValueError(f"{name}: two symmetries {sym[name]} and {m}")
            rid = base
        merged.append((rid, rev, subs, pros))
    for _, _, subs, pros in merged:
        for _, name, forms in subs + pros:
            if len(forms) == 2:
                m = symmetry_map(*forms)
                if sym.setdefault(name, m) != m:
                    raise ValueError(f"{name}: two symmetries {sym[name]} and {m}")
            elif len(forms) > 2:
                raise ValueError(f"{name}: more than two forms")
    return merged, sym


def has_fixed_atom(mapping):
    """True if the symmetry map leaves an atom in place (INCA then ignores it)."""
    return any(a == b for a, b in (pair.split(":") for pair in mapping.split()))


def inca_side(terms, explicit=(), product=False):
    """One side of an INCA equation. A product in `explicit` written with both forms is
    written as both orientations at half the coefficient; elsewhere the first form."""
    out = []
    for coef, name, forms in terms:
        if product and name in explicit and len(forms) == 2:
            out += [f"{coef / 2:g} {name} ({f})" for f in forms]
            continue
        c = "" if coef == 1 else f"{coef:g} "
        a = f" ({forms[0]})" if forms else ""
        out.append(f"{c}{name}{a}")
    return " + ".join(out)


def inca_equation(rid, rev, subs, pros, explicit=()):
    if rid == CO2_DILUTION[0]:
        return CO2_DILUTION[1]
    return (f"{inca_side(subs, explicit)} {'<->' if rev else '->'} "
            f"{inca_side(pros, explicit, product=True)}")


def check_explicit(reactions, explicit):
    """Explicit orientations are only exact if every reaction that forms the metabolite
    writes both forms and none forms it backwards."""
    for rid, rev, subs, pros in reactions:
        for _, name, forms in subs + pros:
            if name not in explicit:
                continue
            if any(n == name for _, n, _ in pros) and len(forms) != 2:
                raise ValueError(f"{rid} forms {name} in one orientation")
            if rev:
                raise ValueError(f"{rid} is reversible and involves {name}")


def atom_counts(reactions):
    sizes = {}
    for _, _, subs, pros in reactions:
        for _, name, forms in subs + pros:
            if forms:
                if sizes.setdefault(name, len(forms[0])) != len(forms[0]):
                    raise ValueError(f"{name}: atom counts differ")
    return sizes


# ============================================================================
# Initial fluxes
# ============================================================================


def initial_fluxes(reactions):
    """{INCA flux id: value} from Crown's COMPLETE-MFA fit (Table S1 reactions)."""
    table = pd.read_csv(MODEL_DIR / "fluxes.csv")
    table = table[table.fit == CROWN_FIT]
    s1 = table.groupby("table_s1_reaction").agg(
        reversible=("reversible", "first"), net=("net", "sum"),
        forward=("forward", "sum"), backward=("backward", "sum"))
    values = {}

    def put(rid, rev, net, fwd, bwd):
        if rev:
            values[f"{rid}.f"] = min(fwd, XCH_CAP + max(net, 0.0))
            values[f"{rid}.b"] = min(bwd, XCH_CAP + max(-net, 0.0))
        else:
            values[f"{rid}.f"] = fwd

    for rid, rev, _, _ in reactions:
        base = rid.split("_")[0] if rid.startswith(("v4_", "v23_", "v31_", "v32_")) else rid
        row = s1.loc[base]
        if base == rid and rev and not row.reversible:     # made reversible (reversible_me)
            put(rid, rev, row.net, row.net + 1.0, 1.0)
        elif base == rid or row.reversible:
            put(rid, rev, row.net, row.forward, row.backward)
        elif rid.endswith("_1"):   # malic enzyme: Crown's irreversible reaction as two steps
            put(rid, rev, row.net, row.net + 0.1, 0.1)
        else:
            put(rid, rev, row.net, row.net + STEP_XCH_START, STEP_XCH_START)
    return values


# ============================================================================
# MATLAB output
# ============================================================================


def matlab_cell(lines, indent="    "):
    return "{...\n" + "".join(f"{indent}'{line}';...\n" for line in lines) + indent + "}"


def matlab_vec(values, fmt="{:.10g}"):
    return "[" + " ".join(fmt.format(v) for v in values) + "]"


def write_model(name, rxn_file):
    reactions, sym = merge_halves(read_reactions(MODEL_DIR / rxn_file))
    explicit = {met for met, mapping in sym.items() if has_fixed_atom(mapping)}
    check_explicit(reactions, explicit)
    sym = {met: mapping for met, mapping in sym.items() if met not in explicit}
    sizes = atom_counts(reactions)
    spec = toml.load(MODEL_DIR / "measurements" / "tracers.toml")
    tracers = list(spec["tracers"])
    mdv = pd.read_csv(MODEL_DIR / "measurements" / "mdv_corrected.csv")
    fragments = pd.read_csv(MODEL_DIR / "measurements" / "fragments.csv")
    gvals = pd.read_csv(MODEL_DIR / "g_values.csv")
    gvals = gvals[gvals.fit == CROWN_FIT].set_index(["dataset", "amino_acid"]).g_value
    amino_acids = list(dict.fromkeys(e.split("_")[0] for e in fragments.emu))

    ids = [r[0] for r in reactions]
    eqns = [inca_equation(*r, explicit=explicit) for r in reactions]
    rev = {r[0]: r[1] for r in reactions}
    start = initial_fluxes(reactions)
    ub = {}
    for rid in ids:
        bound = NET_BOUND + XCH_CAP if rev[rid] else NET_BOUND
        ub[f"{rid}.f"] = bound
        if rev[rid]:
            ub[f"{rid}.b"] = bound

    # G-value pseudo-reactions
    for k, tracer in enumerate(tracers, start=1):
        for aa in amino_acids:
            letters = "abcdefghijklmnopqrstuvwxyz"[: sizes[aa]]
            pool = f"{aa}.g{k:02d}"
            g = float(gvals.loc[(tracer, aa)])
            for suffix, eqn, val in (("lab", f"0 {aa} ({letters}) -> {pool} ({letters})", g),
                                     ("unl", f"{aa}.u ({letters}) -> {pool} ({letters})", 1 - g),
                                     ("out", f"{pool} -> {G_SINK}", 1.0)):
                rid = f"g{k:02d}_{aa}_{suffix}"
                ids.append(rid)
                eqns.append(eqn)
                rev[rid] = False
                start[f"{rid}.f"] = val
                ub[f"{rid}.f"] = NET_BOUND
    fixed = {f"{GLUCOSE[0]}.f": GLUCOSE[1]}
    fixed.update({f"g{k:02d}_{aa}_out.f": 1.0
                  for k in range(1, len(tracers) + 1) for aa in amino_acids})
    start.update(fixed)

    lines = []
    w = lines.append
    w(f"function m = crown2015_{name}()")
    w(f"% CROWN2015_{name.upper()} INCA 2.5 model of Crown, Long & Antoniewicz (2015) Metab Eng")
    w(f"% 28:151, {name} network ({rxn_file}), with the 14 parallel glucose tracer experiments.")
    w("% Written by other_scripts/crown2015_to_inca.py; do not edit by hand.")
    w("")
    w("% reactions (Table S1; g<K>_<aa>_* are the G-value pseudo-reactions of experiment K)")
    w("r = reaction(" + matlab_cell(eqns) + ");")
    w("ids = " + matlab_cell(ids) + ";")
    w("for k = 1:numel(ids), r(k).id = ids{k}; end")
    w("")
    w("% experiments")
    w("x = cell(1, %d);" % len(tracers))
    for k, tracer in enumerate(tracers, start=1):
        t = spec["tracers"][tracer]
        w(f"% {k:02d} {tracer}: {t['label']}")
        tlines = []
        for j, pattern in enumerate(t["patterns"], start=1):
            atoms = " ".join(str(i + 1) for i, c in enumerate(pattern) if c == "1")
            tlines.append(f"{tracer}_{j}: {spec['substrate']} @ {atoms}")
        w("t = tracer(" + matlab_cell(tlines) + ");")
        for j, (frac, purity) in enumerate(zip(t["percentages"], t["purities"]), start=1):
            w(f"t({j}).frac = {frac:g};")
            w(f"t({j}).atoms.it = [{1 - purity:.10g}; {purity:.10g}];")
        data = mdv[mdv.tracer == tracer]
        dlines, dvals = [], []
        for frag, emu in zip(fragments.fragment, fragments.emu):
            aa, atoms = emu.split("_")
            rows = data[data.emu == emu].sort_values("isotopologue")
            if rows.empty:
                continue
            dlines.append(f"{frag}: {aa}.g{k:02d} @ {' '.join(atoms)}")
            dvals.append(rows.abundance.to_numpy())
        w("d = msdata(" + matlab_cell(dlines) + ");")
        for j, vals in enumerate(dvals, start=1):
            w(f"d({j}).idvs = idv({matlab_vec(vals)}', 'std', {spec['mdv_sd']:g}*ones({len(vals)},1));")
        w(f"x{{{k}}} = experiment(t, 'data_ms', d);")
        w(f"x{{{k}}}.id = '{tracer}';")
    flux_ids = " ".join(f for f, _, _ in MEASURED_FLUXES)
    w(f"f = data('{flux_ids}');")
    w(f"f.val = {matlab_vec([v for _, v, _ in MEASURED_FLUXES])};")
    w(f"f.std = {matlab_vec([s for _, _, s in MEASURED_FLUXES])};")
    w("x{1}.data_flx = f;")
    w("x = [x{:}];")
    w("")
    w("% model")
    w("m = model(r, 'expts', x);")
    for met, mapping in sym.items():
        w(f"m.mets{{'{met}'}}.sym = list('rotate180', atommap('{mapping}'));")
    w("m.options.sim_ss = true;")
    w("m.options.sim_na = true;      % natural 13C of the carbon backbone (data keep it)")
    w("m.options.sim_more = false;   % derivatisation atoms are corrected in the data")
    w("m.options.ms_correct = false;")
    w("")
    w("% flux bounds, fixed fluxes and initial values (Crown's COMPLETE-MFA fit)")
    keys = list(start)
    w("init_ids = " + matlab_cell(keys) + ";")
    w("init_val = " + matlab_vec([start[k] for k in keys]) + ";")
    w("ub_val = " + matlab_vec([ub[k] for k in keys]) + ";")
    w("fix_ids = " + matlab_cell(list(fixed)) + ";")
    w("fid = m.rates.flx.id;")
    w("[found, idx] = ismember(init_ids, fid);")
    w("if ~all(found), error('unknown flux ids: %s', strjoin(init_ids(~found), ' ')); end")
    w("if numel(fid) ~= numel(init_ids), error('fluxes without initial values'); end")
    w("val = zeros(1, numel(fid)); val(idx) = init_val;")
    w("ub = zeros(1, numel(fid)); ub(idx) = ub_val;")
    w("fix = ismember(fid, fix_ids);")
    w("m.rates.flx.val = val;")
    w("m.rates.flx.lb = zeros(1, numel(fid));")
    w("m.rates.flx.ub = ub;")
    w("m.rates.flx.fix = fix;")
    w("m.rates.flx.val = mod2stoich(m)';   % nearest feasible fluxes")
    w("end")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"crown2015_{name}.m"
    path.write_text("\n".join(lines) + "\n")
    n_mid = len(mdv)
    print(f"{path.relative_to(PROJECT_DIR)}: {len(reactions)} reactions + "
          f"{3 * len(tracers) * len(amino_acids)} G pseudo-reactions, {len(tracers)} "
          f"experiments, {n_mid} isotopologues, symmetric: {', '.join(sym)}; "
          f"explicit orientations: {', '.join(sorted(explicit))}")


def main():
    for name, rxn_file in MODELS.items():
        write_model(name, rxn_file)


if __name__ == "__main__":
    main()
