#!/usr/bin/env python3
"""
Write the literature ¹³C-MFA problems (models/literature/<study>/<fit>.json, built by
data_sources/literature/build_literature_models.py) as INCA 2.5 model functions, in the
style of other_scripts/crown2015_to_inca.py:

  models/literature/<study>/inca/<study>_<fit>_lumped.m         published network
  models/literature/<study>/inca/<study>_<fit>_mechanistic.m    elementary FBA/ICDH/ME steps
  models/literature/<study>/inca/<study>_<fit>_mechanistic_nested.m
        m = f(m, lumped, xch): the mechanistic model at a lumped flux vector, each release
        step at exchange flux xch (so the fits are nested)
  models/literature/inca_problems.csv                            index read by the fit script

Each model has:
  - the problem's tracer experiments (fractions and purities; the rest of each substrate is
    naturally labelled), every published isotopologue with the study's measurement error
    (mid_sd, or each isotopologue's published sd);
  - raw (uncorrected) MIDs: INCA simulates natural isotopes of the labelled atoms (sim_na)
    and of the derivatisation atoms given by each fragment's formula (sim_more);
  - one G-value per measured metabolite and experiment, as pseudo-reactions (INCA manual
    Appendix D; see crown2015_to_inca.py), unless the problem has g_values false (Toya's
    free intracellular metabolites); natural-abundance corrected MIDs (Toya) are fitted
    without natural isotopes;
  - fixed fluxes and measured fluxes (the latter in the first experiment only, so each is
    counted once);
  - bounds [0, NET_BOUND + xch_cap] on every forward and backward flux, or the problem's
    own bounds where it has them (Park 2016: net bounds and exchange caps, see flux_bounds);
  - initial fluxes: the published best fit (exchange fluxes capped), elementary steps from
    their reaction's fluxes with release steps at exchange STEP_XCH_START.
Symmetric metabolites (both orientations written with ½) get INCA's sym, except those with
a fixed atom (LL-DAP), which INCA ignores: their producing reactions write both
orientations at half the coefficient (see crown2015_to_inca.py).

Run: uv run python other_scripts/literature_to_inca.py
"""

import csv
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR / "data_sources" / "literature"))
import literature_common as lc  # noqa: E402

MODEL_ROOT = PROJECT_DIR / "models" / "literature"
VARIANTS = ("lumped", "mechanistic")
NET_BOUND = 1000.0
STEP_XCH_START = 10.0      # initial exchange of release steps (random starts perturb it)
DEFAULT_NET = 1.0          # initial net flux of reactions without a published value
DEFAULT_XCH = 10.0
DEFAULT_G = 0.97
G_SINK = "G.sink"


# ============================================================================
# Reactions
# ============================================================================

def read_network(network):
    """[(id, reversible, substrates, products)] with substrates/products as
    [(coefficient, name, [forms])]."""
    out = []
    for r in network:
        subs, prods, rev = lc.parse_equation(r["equation"])
        out.append((r["id"], rev, subs, prods))
    return out


def symmetry_map(form0, form1):
    return " ".join(f"{i + 1}:{form1.index(c) + 1}" for i, c in enumerate(form0))


def symmetries(reactions):
    sym = {}
    for rid, _, subs, prods in reactions:
        for _, name, forms in subs + prods:
            if len(forms) == 2:
                m = symmetry_map(*forms)
                if sym.setdefault(name, m) != m:
                    raise ValueError(f"{name}: two symmetries {sym[name]} and {m}")
    return sym


def has_fixed_atom(mapping):
    return any(a == b for a, b in (pair.split(":") for pair in mapping.split()))


def check_explicit(reactions, explicit):
    for rid, rev, subs, prods in reactions:
        for _, name, forms in subs + prods:
            if name not in explicit:
                continue
            if any(n == name for _, n, _ in prods) and len(forms) != 2:
                raise ValueError(f"{rid} forms {name} in one orientation")
            if rev:
                raise ValueError(f"{rid} is reversible and involves {name}")


def inca_side(terms, explicit=(), product=False):
    out = []
    for coef, name, forms in terms:
        if product and name in explicit and len(forms) == 2:
            out += [f"{coef / 2:g} {name} ({f})" for f in forms]
            continue
        c = "" if coef == 1 else f"{coef:g} "
        a = f" ({forms[0]})" if forms else ""
        out.append(f"{c}{name}{a}")
    return " + ".join(out)


def inca_equation(rev, subs, prods, explicit):
    return (f"{inca_side(subs, explicit)} {'<->' if rev else '->'} "
            f"{inca_side(prods, explicit, product=True)}")


def atom_counts(reactions):
    sizes = {}
    for _, _, subs, prods in reactions:
        for _, name, forms in subs + prods:
            if forms:
                sizes.setdefault(name, len(forms[0]))
    return sizes


# ============================================================================
# Initial values
# ============================================================================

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


# ============================================================================
# MATLAB output
# ============================================================================

LINE_CHUNK = 2000           # longer cell entries are split into concatenated pieces


def matlab_string(line, indent):
    if len(line) <= LINE_CHUNK:
        return f"'{line}'"
    pieces = [line[k:k + LINE_CHUNK] for k in range(0, len(line), LINE_CHUNK)]
    return "[" + f" ...\n{indent}  ".join(f"'{p}'" for p in pieces) + "]"


def matlab_cell(lines, indent="    "):
    return ("{...\n" + "".join(f"{indent}{matlab_string(line, indent)};...\n" for line in lines)
            + indent + "}")


def matlab_vec(values, fmt="{:.10g}"):
    """Row vector; None (an isotopologue that is not fitted) is NaN."""
    return "[" + " ".join("NaN" if v is None else fmt.format(v) for v in values) + "]"


def write_if_changed(path, text):
    """Write by an atomic rename, and only if the text changed, so a MATLAB run that is
    reading the models meanwhile never sees a partly written file."""
    if path.exists() and path.read_text() == text:
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def write_model(spec, variant, out_dir):
    name = f"{spec['study']}_{spec['fit']}_{variant}"
    reactions = read_network(spec["networks"][variant])
    sym = symmetries(reactions)
    explicit = {met for met, m in sym.items() if has_fixed_atom(m)}
    check_explicit(reactions, explicit)
    sym = {met: m for met, m in sym.items() if met not in explicit}
    sizes = atom_counts(reactions)
    eqns = [inca_equation(rev, subs, prods, explicit) for _, rev, subs, prods in reactions]
    xch_cap = spec["xch_cap"]
    ub_all = NET_BOUND + xch_cap

    ids = [r[0] for r in reactions]
    start = lumped_start(spec)
    if variant == "mechanistic":
        start = apply_nested(spec["nested"], start, STEP_XCH_START)
    for rid, rev, _, _ in reactions:
        if f"{rid}.f" not in start or (rev and f"{rid}.b" not in start):
            raise ValueError(f"{name}: no initial value for {rid}")

    # G-value pseudo-reactions, one per measured metabolite and experiment
    fixed = {f"{rid}.f": v for rid, v in spec["fixed"].items()}
    g_values = spec.get("g_values", True)
    for k, e in enumerate(spec["experiments"] if g_values else [], start=1):
        for met in dict.fromkeys(d["metabolite"] for d in e["ms"]):
            letters = "abcdefghijklmnopqrstuvwxyz"[: sizes[met]]
            pool = f"{met}.g{k:02d}"
            for suffix, eqn, val in (("lab", f"0 {met} ({letters}) -> {pool} ({letters})", DEFAULT_G),
                                     ("unl", f"{met}.u ({letters}) -> {pool} ({letters})", 1 - DEFAULT_G),
                                     ("out", f"{pool} -> {G_SINK}", 1.0)):
                rid = f"g{k:02d}_{met.replace('.', '_')}_{suffix}"
                ids.append(rid)
                eqns.append(eqn)
                start[f"{rid}.f"] = val
            fixed[f"g{k:02d}_{met.replace('.', '_')}_out.f"] = 1.0
    start.update(fixed)

    lines = []
    w = lines.append
    w(f"function m = {name}()")
    w(f"% {name.upper()} INCA 2.5 model: {spec['title']}, {variant} network.")
    w("% Written by other_scripts/literature_to_inca.py from "
      f"models/literature/{spec['study']}/{spec['fit']}.json; do not edit by hand.")
    w("")
    w("% reactions (g<K>_<met>_* are the G-value pseudo-reactions of experiment K)")
    w("r = reaction(" + matlab_cell(eqns) + ");")
    w("ids = " + matlab_cell(ids) + ";")
    w("for k = 1:numel(ids), r(k).id = ids{k}; end")
    w("")
    w("% experiments")
    if spec.get("mid_sd_source"):
        w(f"% MID measurement error: {spec['mid_sd_source']}")
    n_exp = len(spec["experiments"])
    w(f"x = cell(1, {n_exp});")
    for k, e in enumerate(spec["experiments"], start=1):
        w(f"% {k:02d} {e['id']}: {e['label']}")
        tl = [f"{t['id']}: {t['metabolite']} @ {' '.join(map(str, t['atoms']))}"
              for t in e["tracers"]]
        w("t = tracer(" + matlab_cell(tl) + ");")
        for j, t in enumerate(e["tracers"], start=1):
            w(f"t({j}).frac = {t['frac']:.10g};")
            w(f"t({j}).atoms.it = [{1 - t['purity']:.10g}; {t['purity']:.10g}];")
        pool = (lambda met: f"{met}.g{k:02d}") if g_values else (lambda met: met)
        dl = [f"{d['id']}: {pool(d['metabolite'])} @ {' '.join(map(str, d['atoms']))}"
              for d in e["ms"]]
        w("d = msdata(" + matlab_cell(dl) + ");")
        for j, d in enumerate(e["ms"], start=1):
            n = len(d["mid"])
            if d.get("more"):
                w(f"d({j}).more = '{d['more']}';")
            sd = (f"{matlab_vec(d['sd'])}'" if d.get("sd")
                  else f"{spec['mid_sd']:g}*ones({n},1)")
            w(f"d({j}).idvs = idv({matlab_vec(d['mid'])}', 'std', {sd});")
        w(f"x{{{k}}} = experiment(t, 'data_ms', d);")
        w(f"x{{{k}}}.id = '{e['id']}';")
    if spec["measured"]:
        w(f"f = data('{' '.join(m['reaction'] for m in spec['measured'])}');")
        w(f"f.val = {matlab_vec([m['value'] for m in spec['measured']])};")
        w(f"f.std = {matlab_vec([m['sd'] for m in spec['measured']])};")
        w("x{1}.data_flx = f;")
    w("x = [x{:}];")
    w("")
    w("% model")
    w("m = model(r, 'expts', x);")
    for met, mapping in sym.items():
        w(f"m.mets{{'{met}'}}.sym = list('rotate180', atommap('{mapping}'));")
    w("m.options.sim_ss = true;")
    if spec.get("natural_abundance_corrected", False):
        w("m.options.sim_na = false;     % the MIDs are corrected for natural isotopes")
        w("m.options.sim_more = false;")
    else:
        w("m.options.sim_na = true;      % natural isotopes of the carbon backbone")
        w("m.options.sim_more = true;    % and of the derivatisation atoms (raw MIDs)")
    w("m.options.ms_correct = false;")
    w("")
    w("% flux bounds, fixed fluxes and initial values (published best fit)")
    keys = list(start)
    w("init_ids = " + matlab_cell(keys) + ";")
    w("init_val = " + matlab_vec([start[k] for k in keys]) + ";")
    w("fix_ids = " + matlab_cell(list(fixed)) + ";")
    w("fid = m.rates.flx.id;")
    w("[found, idx] = ismember(init_ids, fid);")
    w("if ~all(found), error('unknown flux ids: %s', strjoin(init_ids(~found), ' ')); end")
    w("if numel(fid) ~= numel(init_ids), error('fluxes without initial values'); end")
    w("val = zeros(1, numel(fid)); val(idx) = init_val;")
    w("m.rates.flx.val = val;")
    bnd = flux_bounds(spec, variant, reactions)
    if bnd:
        w("% the problem's flux bounds (net bounds and exchange caps as forward/backward bounds)")
        w("bnd_ids = " + matlab_cell(list(bnd)) + ";")
        w("bnd_lb = " + matlab_vec([v[0] for v in bnd.values()]) + ";")
        w("bnd_ub = " + matlab_vec([v[1] for v in bnd.values()]) + ";")
        w("[found, bidx] = ismember(bnd_ids, fid);")
        w("if ~all(found), error('unknown bounded fluxes: %s', strjoin(bnd_ids(~found), ' ')); end")
        w("lb = zeros(1, numel(fid)); lb(bidx) = bnd_lb;")
        w(f"ub = {ub_all:.10g} * ones(1, numel(fid)); ub(bidx) = bnd_ub;")
        w("m.rates.flx.lb = lb;")
        w("m.rates.flx.ub = ub;")
        for k, v in start.items():
            lb, ub = bnd.get(k, (0.0, ub_all))
            if not lb - 1e-12 <= v <= ub + 1e-12 and k not in fixed:
                raise ValueError(f"{name}: start {k} = {v} outside [{lb}, {ub}]")
    else:
        w("m.rates.flx.lb = zeros(1, numel(fid));")
        w(f"m.rates.flx.ub = {ub_all:.10g} * ones(1, numel(fid));")
    w("m.rates.flx.fix = ismember(fid, fix_ids);")
    w("m.rates.flx.val = mod2stoich(m)';   % nearest feasible fluxes")
    w("end")
    write_if_changed(out_dir / f"{name}.m", "\n".join(lines) + "\n")
    n_mid = sum(len(d["mid"]) for e in spec["experiments"] for d in e["ms"])
    return name, len(reactions), n_mid, sym, explicit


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
    w("% Written by other_scripts/literature_to_inca.py; do not edit by hand.")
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
    write_if_changed(out_dir / f"{name}.m", "\n".join(lines) + "\n")
    return name


def main():
    index = []
    for path in sorted(MODEL_ROOT.glob("*/*.json")):
        spec = json.loads(path.read_text())
        out_dir = MODEL_ROOT / spec["study"] / "inca"
        out_dir.mkdir(parents=True, exist_ok=True)
        names = {}
        for variant in VARIANTS:
            name, n_rxn, n_mid, sym, explicit = write_model(spec, variant, out_dir)
            names[variant] = name
            print(f"{(out_dir / name).relative_to(PROJECT_DIR)}.m: {n_rxn} reactions, "
                  f"{len(spec['experiments'])} experiments, {n_mid} isotopologues; "
                  f"sym {', '.join(sym) or '-'}; explicit {', '.join(sorted(explicit)) or '-'}")
        nested = write_nested(spec, out_dir)
        index.append({"study": spec["study"], "fit": spec["fit"],
                      "lumped": names["lumped"], "mechanistic": names["mechanistic"],
                      "nested": nested, "xch_cap": spec["xch_cap"],
                      "n_flux_meas": len(spec["measured"]),
                      "n_isotopologues": sum(len(d["mid"]) for e in spec["experiments"]
                                             for d in e["ms"]),
                      "published_ssr": spec["published"].get("ssr")})
    with open(MODEL_ROOT / "inca_problems.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(index[0]))
        wr.writeheader()
        wr.writerows(index)
    print(f"{(MODEL_ROOT / 'inca_problems.csv').relative_to(PROJECT_DIR)}: {len(index)} problems")


if __name__ == "__main__":
    main()
