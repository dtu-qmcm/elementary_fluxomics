#!/usr/bin/env python3
"""
Write the literature 13C-MFA problems (models/literature/<study>/<fit>.json, from
data_sources/literature/build_literature_models.py) as INCA 2.5 models:

  models/literature/<study>/inca/<study>_<fit>_lumped.m        published network
  models/literature/<study>/inca/<study>_<fit>_mechanistic.m   aldolase, isocitrate dehydrogenase
                                                               and malic enzyme in two steps
  models/literature/<study>/inca/<study>_<fit>_mechanistic_nested.m
        m = f(m, lumped, xch): the mechanistic model at the fluxes of a lumped model, each release
        step at exchange flux xch
  models/literature/inca_problems.csv                          index read by literature_inca_fit.m

What each model contains:
  - every tracer experiment of the problem, and every published isotopologue with the study's error;
  - natural isotopes: raw MIDs are simulated with those of the labelled atoms (sim_na) and of the
    derivatisation atoms (sim_more); corrected MIDs (Toya, Park) without any;
  - one G-value per metabolite and experiment (inca_writer.g_value_reactions), unless the problem
    has g_values false (free intracellular metabolites);
  - fixed fluxes, and measured fluxes in the first experiment only, so each counts once;
  - bounds [0, NET_BOUND + xch_cap] on every forward and backward flux, or the problem's own
    (Park 2016, see flux_bounds);
  - the published best fit as initial fluxes, release steps at exchange flux STEP_XCH_START.

Run: uv run python model_fits/fluxomics/literature_to_inca.py
"""

import csv
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT_DIR / "model_fits" / "common"),
                str(PROJECT_DIR / "data_sources" / "literature")]
import inca_writer as iw                                                     # noqa: E402
import literature_common as lc                                               # noqa: E402

MODEL_ROOT = PROJECT_DIR / "models" / "literature"
VARIANTS = ("lumped", "mechanistic")
NET_BOUND = 1000.0
STEP_XCH_START = 10.0      # initial exchange flux of the release steps
DEFAULT_NET = 1.0          # initial fluxes of reactions without a published value
DEFAULT_XCH = 10.0
DEFAULT_G = 0.97
GENERATED = "% Written by model_fits/fluxomics/literature_to_inca.py"


def read_network(network):
    """[(id, reversible, substrates, products)]"""
    out = []
    for r in network:
        subs, prods, reversible = lc.parse_equation(r["equation"])
        out.append((r["id"], reversible, subs, prods))
    return out


# ---------------------------------------------------------------- bounds and initial fluxes

def net_xch_bounds(spec, variant, rid):
    """(net lb, net ub, exchange cap) of a reaction: the problem's bounds where it has them
    (a missing net lb is 0: the reaction runs as written), else (-NET_BOUND, NET_BOUND,
    xch_cap)."""
    b = spec.get("bounds", {}).get(variant, {}).get(rid)
    if b is None:
        return -NET_BOUND, NET_BOUND, spec["xch_cap"]
    lo, hi = b.get("net", [None, None])
    return (0.0 if lo is None else lo, NET_BOUND if hi is None else hi,
            b.get("xch", spec["xch_cap"]))


def flux_bounds(spec, variant, reactions):
    """{flux id: (lb, ub)} of the reactions with problem bounds. INCA bounds forward and
    backward fluxes: a reversible reaction with net bounds [lo, hi] and exchange cap x gets
    v_f <= x + max(hi, 0) and v_b <= x + max(-lo, 0)."""
    out = {}
    for rid, rev, _, _ in reactions:
        if spec.get("bounds", {}).get(variant, {}).get(rid) is None:
            continue
        lo, hi, x = net_xch_bounds(spec, variant, rid)
        if rev:
            out[f"{rid}.f"] = (0.0, x + max(hi, 0.0))
            out[f"{rid}.b"] = (0.0, x + max(-lo, 0.0))
        else:
            out[f"{rid}.f"] = (max(lo, 0.0), hi)
    return out


def lumped_start(spec):
    """{flux id: value} from the published fluxes (net, exchange), inside the bounds."""
    xch_cap = spec["xch_cap"]
    start = {}
    for r in spec["networks"]["lumped"]:
        pub = spec["initial"].get(r["id"], {})
        net, cap = pub.get("net", DEFAULT_NET), xch_cap
        if r["id"] in spec.get("bounds", {}).get("lumped", {}):
            lo, hi, cap = net_xch_bounds(spec, "lumped", r["id"])
            net = min(max(net, lo if r["reversible"] else max(lo, 0.0)), hi)
        if r["reversible"]:
            xch = min(pub.get("xch", DEFAULT_XCH), xch_cap, cap)
            start[f"{r['id']}.f"] = xch + max(net, 0.0)
            start[f"{r['id']}.b"] = xch + max(-net, 0.0)
        else:
            start[f"{r['id']}.f"] = max(net, 0.0)
    return start


def apply_nested(rules, lumped, xch):
    """Mechanistic flux values from lumped ones, by the problem's nested rules."""
    out = {}
    for key, rule in rules.items():
        if "copy" in rule:
            out[key] = lumped.get(rule["copy"], 0.0)
        elif "zero" in rule:
            out[key] = 0.0
        else:
            net = sum(c * (lumped.get(f"{r}.f", 0.0) - lumped.get(f"{r}.b", 0.0))
                      for r, c in rule["net"])
            out[key] = xch + max(net if rule["release"] == "f" else -net, 0.0)
    return out


# ---------------------------------------------------------------- the model function

def experiment_lines(spec):
    """MATLAB code of the experiments: tracers, MIDs and, in the first one, measured fluxes."""
    experiments = spec["experiments"]
    lines = ["% experiments"]
    if spec.get("mid_sd_source"):
        lines.append(f"% MID measurement error: {spec['mid_sd_source']}")
    lines.append(f"x = cell(1, {len(experiments)});")
    for k, e in enumerate(experiments, start=1):
        lines.append(f"% {k:02d} {e['id']}: {e['label']}")
        lines += iw.tracer_lines([(t["id"], t["metabolite"], t["atoms"], t["frac"], t["purity"])
                                  for t in e["tracers"]])
        pools = [iw.g_pool(d["metabolite"], k) if spec.get("g_values", True) else d["metabolite"]
                 for d in e["ms"]]
        mids = [f"{d['id']}: {pool} @ {' '.join(map(str, d['atoms']))}"
                for d, pool in zip(e["ms"], pools)]
        lines.append(f"d = msdata({iw.matlab_cell(mids)});")
        for j, d in enumerate(e["ms"], start=1):
            if d.get("more"):
                lines.append(f"d({j}).more = '{d['more']}';")
            sd = (f"{iw.matlab_vec(d['sd'])}'" if d.get("sd")
                  else f"{spec['mid_sd']:g}*ones({len(d['mid'])},1)")
            lines.append(f"d({j}).idvs = idv({iw.matlab_vec(d['mid'])}', 'std', {sd});")
        lines += [f"x{{{k}}} = experiment(t, 'data_ms', d);", f"x{{{k}}}.id = '{e['id']}';"]
    if spec["measured"]:
        lines += iw.flux_data_lines([(m["reaction"], m["value"], m["sd"])
                                     for m in spec["measured"]])
    return lines + ["x = [x{:}];", ""]


def option_lines(spec):
    lines = ["m.options.sim_ss = true;"]
    if spec.get("natural_abundance_corrected", False):
        lines += ["m.options.sim_na = false;     % the MIDs are corrected for natural isotopes",
                  "m.options.sim_more = false;"]
    else:
        lines += ["m.options.sim_na = true;      % natural isotopes of the carbon backbone",
                  "m.options.sim_more = true;    % and of the derivatisation atoms (raw MIDs)"]
    return lines + ["m.options.ms_correct = false;", ""]


def flux_lines(name, start, fixed, bounds, upper):
    """Initial values, fixed fluxes and bounds. bounds: {flux id: (lb, ub)}; the other fluxes are
    in [0, upper]."""
    lines = ["% flux bounds, fixed fluxes and initial values (published best fit)",
             f"init_ids = {iw.matlab_cell(list(start))};",
             f"init_val = {iw.matlab_vec(start.values())};",
             f"fix_ids = {iw.matlab_cell(list(fixed))};",
             "fid = m.rates.flx.id;",
             "[found, idx] = ismember(init_ids, fid);",
             "if ~all(found), error('unknown flux ids: %s', strjoin(init_ids(~found), ' ')); end",
             "if numel(fid) ~= numel(init_ids), error('fluxes without initial values'); end",
             "val = zeros(1, numel(fid)); val(idx) = init_val;",
             "m.rates.flx.val = val;"]
    if bounds:
        for key, value in start.items():
            lb, ub = bounds.get(key, (0.0, upper))
            if key not in fixed and not lb - 1e-12 <= value <= ub + 1e-12:
                raise ValueError(f"{name}: start {key} = {value} outside [{lb}, {ub}]")
        lines += [
            "% the problem's flux bounds (net bounds and exchange caps as forward/backward bounds)",
            f"bnd_ids = {iw.matlab_cell(list(bounds))};",
            f"bnd_lb = {iw.matlab_vec(lb for lb, _ in bounds.values())};",
            f"bnd_ub = {iw.matlab_vec(ub for _, ub in bounds.values())};",
            "[found, bidx] = ismember(bnd_ids, fid);",
            "if ~all(found), error('unknown bounded fluxes: %s', strjoin(bnd_ids(~found), ' ')); end",
            "lb = zeros(1, numel(fid)); lb(bidx) = bnd_lb;",
            f"ub = {upper:.10g} * ones(1, numel(fid)); ub(bidx) = bnd_ub;",
            "m.rates.flx.lb = lb;",
            "m.rates.flx.ub = ub;"]
    else:
        lines += ["m.rates.flx.lb = zeros(1, numel(fid));",
                  f"m.rates.flx.ub = {upper:.10g} * ones(1, numel(fid));"]
    return lines + ["m.rates.flx.fix = ismember(fid, fix_ids);",
                    "m.rates.flx.val = mod2stoich(m)';   % nearest feasible fluxes"]


def write_model(spec, variant, out_dir):
    name = f"{spec['study']}_{spec['fit']}_{variant}"
    reactions = read_network(spec["networks"][variant])
    sym, explicit = iw.split_symmetries(reactions)
    ids = [r[0] for r in reactions]
    equations = [iw.inca_equation(r, explicit) for r in reactions]

    start = lumped_start(spec)
    if variant == "mechanistic":
        start = apply_nested(spec["nested"], start, STEP_XCH_START)
    for rid, reversible, _, _ in reactions:
        if f"{rid}.f" not in start or (reversible and f"{rid}.b" not in start):
            raise ValueError(f"{name}: no initial value for {rid}")
    fixed = {f"{rid}.f": v for rid, v in spec["fixed"].items()}

    if spec.get("g_values", True):
        sizes = iw.atom_counts(reactions)
        for k, e in enumerate(spec["experiments"], start=1):
            for met in dict.fromkeys(d["metabolite"] for d in e["ms"]):
                pseudo = iw.g_value_reactions(met, sizes[met], k, DEFAULT_G)
                for rid, equation, value in pseudo:
                    ids.append(rid)
                    equations.append(equation)
                    start[f"{rid}.f"] = value
                fixed[f"{pseudo[-1][0]}.f"] = 1.0
    start.update(fixed)

    iw.write_if_changed(out_dir / f"{name}.m", [
        f"function m = {name}()",
        f"% {name.upper()} INCA 2.5 model: {spec['title']}, {variant} network.",
        f"{GENERATED} from models/literature/{spec['study']}/{spec['fit']}.json; do not edit by hand.",
        "",
        "% reactions (g<K>_<met>_* are the G-value pseudo-reactions of experiment K)",
        *iw.reaction_lines(ids, equations), "",
        *experiment_lines(spec),
        "% model", "m = model(r, 'expts', x);",
        *iw.symmetry_lines(sym),
        *option_lines(spec),
        *flux_lines(name, start, fixed, flux_bounds(spec, variant, reactions),
                    NET_BOUND + spec["xch_cap"]),
        "end"])
    print(f"{name}: {len(reactions)} reactions, {len(spec['experiments'])} experiments, "
          f"{n_isotopologues(spec)} isotopologues; symmetric {', '.join(sym) or '-'}; "
          f"explicit {', '.join(sorted(explicit)) or '-'}")
    return name


def n_isotopologues(spec):
    return sum(len(d["mid"]) for e in spec["experiments"] for d in e["ms"])


def write_nested(spec, out_dir):
    """m = <name>_nested(m, lumped, xch): shared fluxes copied from the lumped fit,
    elementary steps by the problem's nested rules."""
    name = f"{spec['study']}_{spec['fit']}_mechanistic_nested"
    steps = {k: r for k, r in spec["nested"].items()
             if not ("copy" in r and r["copy"] == k)}
    lines = []
    w = lines.append
    w(f"function m = {name}(m, lumped, xch)")
    w(f"% {name.upper()} The mechanistic model at the lumped model's fluxes: every shared")
    w("% flux (G-value pseudo-reactions included) is copied, each elementary step takes its")
    w("% reaction's flux, and each release step sits at exchange flux XCH.")
    w("% Written by model_fits/fluxomics/literature_to_inca.py; do not edit by hand.")
    w("src = containers.Map(lumped.rates.flx.id, num2cell(lumped.rates.flx.val));")
    w("L = @(k) lookup(src, k);")
    w("ids = m.rates.flx.id;")
    w("val = m.rates.flx.val;")
    w("done = false(size(ids));")
    w("for k = 1:numel(ids)")
    w("    if isKey(src, ids{k}), val(k) = src(ids{k}); done(k) = true; end")
    w("end")
    w("v = containers.Map();")
    for key, rule in steps.items():
        if "copy" in rule:
            w(f"v('{key}') = L('{rule['copy']}');")
        elif "zero" in rule:
            w(f"v('{key}') = 0;")
        else:
            net = " + ".join(f"{c:g} * (L('{r}.f') - L('{r}.b'))" for r, c in rule["net"])
            sign = "" if rule["release"] == "f" else "-"
            w(f"net = {net};")
            w(f"v('{key}') = xch + max({sign}net, 0);")
    w("for k = 1:numel(ids)")
    w("    if isKey(v, ids{k}), val(k) = v(ids{k}); done(k) = true; end")
    w("end")
    w("if ~all(done), error('no nested value for %s', strjoin(ids(~done), ' ')); end")
    w("% The values balance by construction. mod2stoich is not called: at exchange fluxes of")
    w("% 1e4 its LSQLIN projection can stop early and move the start away from the lumped fit.")
    w("m.rates.flx.val = val;")
    w("end")
    w("")
    w("function x = lookup(src, k)")
    w("% Lumped flux value, 0 for a backward flux the lumped model does not have.")
    w("if isKey(src, k), x = src(k); else, x = 0; end")
    w("end")
    iw.write_if_changed(out_dir / f"{name}.m", lines)
    return name


def main():
    index = []
    for path in sorted(MODEL_ROOT.glob("*/*.json")):
        spec = json.loads(path.read_text())
        out_dir = MODEL_ROOT / spec["study"] / "inca"
        out_dir.mkdir(parents=True, exist_ok=True)
        index.append({"study": spec["study"], "fit": spec["fit"],
                      **{variant: write_model(spec, variant, out_dir) for variant in VARIANTS},
                      "nested": write_nested(spec, out_dir), "xch_cap": spec["xch_cap"],
                      "n_flux_meas": len(spec["measured"]),
                      "n_isotopologues": n_isotopologues(spec),
                      "published_ssr": spec["published"].get("ssr")})
    with open(MODEL_ROOT / "inca_problems.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(index[0]))
        writer.writeheader()
        writer.writerows(index)
    print(f"inca_problems.csv: {len(index)} problems")


if __name__ == "__main__":
    main()
