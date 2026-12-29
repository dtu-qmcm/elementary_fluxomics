#!/usr/bin/env python3
"""
Write the Crown et al. (2015) model as INCA 2.5 models, models/ecoli_crown2015/inca/crown2015_<name>.m:

  lumped          reactions.tsv, Crown's network
  elementary      reactions_elementary.tsv: aldolase, isocitrate dehydrogenase and both malic
                  enzymes in two steps
  reversible_me   reactions_reversible_me.tsv: lumped, with reversible malic enzymes
  maea_steps      reactions_maea_steps.tsv: lumped, with only malic enzyme MaeA (v32) in two steps

What each model contains (the set-up of Crown's COMPLETE-MFA):
  - the 14 tracer experiments of tracers.toml;
  - every isotopologue of mdv_corrected.csv, sd mdv_sd (0.004). The data are corrected for the
    derivatisation atoms only, so INCA simulates natural 13C of the labelled atoms (sim_na) but not
    of the others (sim_more);
  - glucose uptake v1 fixed at 100; acetate secretion v65 measured, in the first experiment only;
  - one G-value per amino acid and experiment (inca_writer.g_value_reactions);
  - Crown's fluxes and G-values as initial values, exchange fluxes at most XCH_CAP.

Differences from the freeflux reaction files:
  - the half reactions of succinate (<id>a, <id>b) are one reaction, with INCA's metabolite symmetry;
  - v71 is written as in Crown's Table S1. INCA ignores the labelling of a product with coefficient
    0, so freeflux's form of it would lose the dilution of CO2.

Run: uv run python model_fits/fluxomics/crown2015_to_inca.py
"""

import re
import sys
from pathlib import Path

import pandas as pd
import toml

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR / "model_fits" / "common"))
import inca_writer as iw                                                     # noqa: E402

MODEL_DIR = PROJECT_DIR / "models" / "ecoli_crown2015"
DATA_DIR = MODEL_DIR / "measurements"
OUT_DIR = MODEL_DIR / "inca"

MODELS = {"lumped": "reactions.tsv", "elementary": "reactions_elementary.tsv",
          "reversible_me": "reactions_reversible_me.tsv", "maea_steps": "reactions_maea_steps.tsv"}
CROWN_FIT = "complete_mfa"
GLUCOSE = ("v1", 100.0)
MEASURED_FLUXES = [("v65", 70.0, 5.0)]   # acetate, mol per 100 mol glucose
NET_BOUND = 1000.0
XCH_CAP = 1e4
STEP_XCH_START = 10.0                    # initial exchange flux of the release steps
CO2_DILUTION = ("v71", "CO2.unlabeled (a) + CO2 (b) -> CO2 (a) + CO2.out (b)")

TERM = re.compile(r"^(\d*\.?\d*)([A-Za-z][\w.]*)(?:\((.*)\))?$")


# ---------------------------------------------------------------- reactions

def parse_side(text):
    """[(coefficient, metabolite, [atom order, ...])] of one side of a freeflux reaction."""
    terms = []
    for raw in text.split("+"):
        match = TERM.match(raw.strip())
        if not match:
            raise ValueError(f"cannot parse {raw!r}")
        coef, name, atoms = match.groups()
        terms.append((float(coef) if coef else 1.0, name, atoms.split(",") if atoms else []))
    return terms


def read_reactions(path):
    """[(id, reversible, substrates, products)]"""
    reactions = []
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            rid, subs, prods, rev = line.split("\t")[:4]
            reactions.append((rid, rev.strip() == "1", parse_side(subs), parse_side(prods)))
    return merge_halves(reactions)


def merge_halves(reactions):
    """Join the half reactions <id>a and <id>b, which differ in the atom order of a symmetric
    metabolite, into <id> with both atom orders."""
    by_id = {r[0]: r for r in reactions}

    def both_orders(side_a, side_b):
        out = []
        for (coef, name, a), (_, name_b, b) in zip(side_a, side_b):
            if name != name_b:
                raise ValueError(f"halves differ in {name} / {name_b}")
            out.append((coef, name, a if a == b else [a[0], b[0]]))
        return out

    merged = []
    for rid, rev, subs, prods in reactions:
        base, half = rid[:-1], rid[-1]
        if half in "ab" and {base + "a", base + "b"} <= set(by_id):
            if half == "b":
                continue
            _, _, subs_b, prods_b = by_id[base + "b"]
            rid, subs, prods = base, both_orders(subs, subs_b), both_orders(prods, prods_b)
        merged.append((rid, rev, subs, prods))
    return merged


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
        base = rid.split("_")[0]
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


# ---------------------------------------------------------------- the model function

def experiment_lines(spec, mdv, fragments):
    """MATLAB code of the experiments: tracers, MIDs and, in the first one, the acetate flux."""
    lines = ["% experiments", f"x = cell(1, {len(spec['tracers'])});"]
    for k, (tracer, t) in enumerate(spec["tracers"].items(), start=1):
        lines.append(f"% {k:02d} {tracer}: {t['label']}")
        patterns = [[i + 1 for i, c in enumerate(p) if c == "1"] for p in t["patterns"]]
        lines += iw.tracer_lines([
            (f"{tracer}_{j}", spec["substrate"], atoms, fraction, purity) for j, (atoms, fraction, purity)
            in enumerate(zip(patterns, t["percentages"], t["purities"]), start=1)])
        names, values = [], []
        for fragment, emu in zip(fragments.fragment, fragments.emu):
            rows = mdv[(mdv.tracer == tracer) & (mdv.emu == emu)].sort_values("isotopologue")
            if len(rows):
                aa, atoms = emu.split("_")
                names.append(f"{fragment}: {iw.g_pool(aa, k)} @ {' '.join(atoms)}")
                values.append(rows.abundance.to_list())
        lines.append(f"d = msdata({iw.matlab_cell(names)});")
        lines += [f"d({j}).idvs = idv({iw.matlab_vec(v)}', 'std', {spec['mdv_sd']:g}*ones({len(v)},1));"
                  for j, v in enumerate(values, start=1)]
        lines += [f"x{{{k}}} = experiment(t, 'data_ms', d);", f"x{{{k}}}.id = '{tracer}';"]
    return lines + iw.flux_data_lines(MEASURED_FLUXES) + ["x = [x{:}];", ""]


def write_model(name, reaction_file):
    reactions = read_reactions(MODEL_DIR / reaction_file)
    sym, explicit = iw.split_symmetries(reactions)
    sizes = iw.atom_counts(reactions)
    spec = toml.load(DATA_DIR / "tracers.toml")
    mdv = pd.read_csv(DATA_DIR / "mdv_corrected.csv")
    fragments = pd.read_csv(DATA_DIR / "fragments.csv")
    g_values = pd.read_csv(MODEL_DIR / "g_values.csv")
    g_values = g_values[g_values.fit == CROWN_FIT].set_index(["dataset", "amino_acid"]).g_value

    ids = [r[0] for r in reactions]
    equations = [CO2_DILUTION[1] if r[0] == CO2_DILUTION[0] else iw.inca_equation(r, explicit)
                 for r in reactions]
    start = initial_fluxes(reactions)
    reversible = {r[0] for r in reactions if r[1]}
    fixed = {f"{GLUCOSE[0]}.f": GLUCOSE[1]}
    for k, tracer in enumerate(spec["tracers"], start=1):
        for aa in dict.fromkeys(emu.split("_")[0] for emu in fragments.emu):
            pseudo = iw.g_value_reactions(aa, sizes[aa], k, float(g_values.loc[(tracer, aa)]))
            for rid, equation, value in pseudo:
                ids.append(rid)
                equations.append(equation)
                start[f"{rid}.f"] = value
            fixed[f"{pseudo[-1][0]}.f"] = 1.0
    start.update(fixed)
    upper = [NET_BOUND + (XCH_CAP if key.rsplit(".", 1)[0] in reversible else 0.0) for key in start]

    iw.write_if_changed(OUT_DIR / f"crown2015_{name}.m", [
        f"function m = crown2015_{name}()",
        f"% CROWN2015_{name.upper()} INCA 2.5 model of Crown, Long & Antoniewicz (2015) Metab Eng",
        f"% 28:151, {name} network ({reaction_file}), with the 14 parallel glucose tracer experiments.",
        "% Written by model_fits/fluxomics/crown2015_to_inca.py; do not edit by hand.",
        "",
        "% reactions (Table S1; g<K>_<aa>_* are the G-value pseudo-reactions of experiment K)",
        *iw.reaction_lines(ids, equations), "",
        *experiment_lines(spec, mdv, fragments),
        "% model", "m = model(r, 'expts', x);",
        *iw.symmetry_lines(sym),
        "m.options.sim_ss = true;",
        "m.options.sim_na = true;      % natural 13C of the carbon backbone (data keep it)",
        "m.options.sim_more = false;   % derivatisation atoms are corrected in the data",
        "m.options.ms_correct = false;", "",
        "% flux bounds, fixed fluxes and initial values (Crown's COMPLETE-MFA fit)",
        f"init_ids = {iw.matlab_cell(list(start))};",
        f"init_val = {iw.matlab_vec(start.values())};",
        f"ub_val = {iw.matlab_vec(upper)};",
        f"fix_ids = {iw.matlab_cell(list(fixed))};",
        "fid = m.rates.flx.id;",
        "[found, idx] = ismember(init_ids, fid);",
        "if ~all(found), error('unknown flux ids: %s', strjoin(init_ids(~found), ' ')); end",
        "if numel(fid) ~= numel(init_ids), error('fluxes without initial values'); end",
        "val = zeros(1, numel(fid)); val(idx) = init_val;",
        "ub = zeros(1, numel(fid)); ub(idx) = ub_val;",
        "fix = ismember(fid, fix_ids);",
        "m.rates.flx.val = val;",
        "m.rates.flx.lb = zeros(1, numel(fid));",
        "m.rates.flx.ub = ub;",
        "m.rates.flx.fix = fix;",
        "m.rates.flx.val = mod2stoich(m)';   % nearest feasible fluxes",
        "end"])
    print(f"crown2015_{name}: {len(reactions)} reactions, {len(spec['tracers'])} experiments, "
          f"{len(mdv)} isotopologues; symmetric {', '.join(sym)}; explicit {', '.join(sorted(explicit))}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, reaction_file in MODELS.items():
        write_model(name, reaction_file)


if __name__ == "__main__":
    main()
