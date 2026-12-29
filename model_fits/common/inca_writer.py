"""Shared parts of the scripts that write INCA 2.5 models (literature_to_inca.py,
crown2015_to_inca.py): reactions, metabolite symmetry, G-values and MATLAB syntax.

A reaction is (id, reversible, substrates, products). Each side is a list of terms
(coefficient, metabolite, [atom order, ...]); a symmetric metabolite has two atom orders.

INCA 2.5 ignores a metabolite symmetry that leaves an atom in place (an odd number of atoms: C4 of
LL-diaminopimelate). Such a metabolite is "explicit": its producing reactions write both atom
orders at half the coefficient. That is exact as long as no reaction forms it in one order only,
which check_explicit() verifies.
"""

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
G_SINK = "G.sink"
LINE_CHUNK = 2000           # longer MATLAB strings are split into concatenated pieces


# ---------------------------------------------------------------- reactions

def symmetries(reactions):
    """{metabolite: INCA atom map ('1:4 2:3 ...')} of the metabolites with two atom orders."""
    sym = {}
    for rid, _, subs, prods in reactions:
        for _, name, orders in subs + prods:
            if len(orders) > 2:
                raise ValueError(f"{rid}: {name} has more than two atom orders")
            if len(orders) == 2:
                first, second = orders
                m = " ".join(f"{i + 1}:{second.index(c) + 1}" for i, c in enumerate(first))
                if sym.setdefault(name, m) != m:
                    raise ValueError(f"{name}: two symmetries {sym[name]} and {m}")
    return sym


def split_symmetries(reactions):
    """(symmetries that INCA handles, explicit metabolites)."""
    sym = symmetries(reactions)
    explicit = {met for met, m in sym.items()
                if any(a == b for a, b in (pair.split(":") for pair in m.split()))}
    check_explicit(reactions, explicit)
    return {met: m for met, m in sym.items() if met not in explicit}, explicit


def check_explicit(reactions, explicit):
    for rid, reversible, subs, prods in reactions:
        for name in explicit & {n for _, n, _ in subs + prods}:
            if reversible:
                raise ValueError(f"{rid} is reversible and involves {name}")
            if any(n == name and len(orders) != 2 for _, n, orders in prods):
                raise ValueError(f"{rid} forms {name} in one orientation")


def inca_side(terms, explicit=()):
    """One side of an INCA equation; `explicit` metabolites are written in both atom orders."""
    out = []
    for coef, name, orders in terms:
        if name in explicit and len(orders) == 2:
            out += [f"{coef / 2:g} {name} ({order})" for order in orders]
            continue
        factor = "" if coef == 1 else f"{coef:g} "
        out.append(f"{factor}{name}" + (f" ({orders[0]})" if orders else ""))
    return " + ".join(out)


def inca_equation(reaction, explicit):
    _, reversible, subs, prods = reaction
    return f"{inca_side(subs)} {'<->' if reversible else '->'} {inca_side(prods, explicit)}"


def atom_counts(reactions):
    """{metabolite: number of mapped atoms}."""
    sizes = {}
    for _, _, subs, prods in reactions:
        for _, name, orders in subs + prods:
            if orders and sizes.setdefault(name, len(orders[0])) != len(orders[0]):
                raise ValueError(f"{name}: atom counts differ")
    return sizes


# ---------------------------------------------------------------- G-values

def g_pool(metabolite, experiment):
    """The pool that experiment number `experiment` measures."""
    return f"{metabolite}.g{experiment:02d}"


def g_value_reactions(metabolite, n_atoms, experiment, g):
    """[(id, equation, flux)] of the pseudo-reactions of one G-value (INCA manual, Appendix D):
    a fraction G of the measured pool is newly made, the rest is naturally labelled. The last one,
    the outflow, must be fixed at 1."""
    atoms, pool = ALPHABET[:n_atoms], g_pool(metabolite, experiment)
    prefix = f"g{experiment:02d}_{metabolite.replace('.', '_')}"
    return [(f"{prefix}_lab", f"0 {metabolite} ({atoms}) -> {pool} ({atoms})", g),
            (f"{prefix}_unl", f"{metabolite}.u ({atoms}) -> {pool} ({atoms})", 1 - g),
            (f"{prefix}_out", f"{pool} -> {G_SINK}", 1.0)]


# ---------------------------------------------------------------- MATLAB

def matlab_string(text, indent=""):
    if len(text) <= LINE_CHUNK:
        return f"'{text}'"
    pieces = [text[k:k + LINE_CHUNK] for k in range(0, len(text), LINE_CHUNK)]
    return "[" + f" ...\n{indent}  ".join(f"'{p}'" for p in pieces) + "]"


def matlab_cell(items, indent="    "):
    return ("{...\n" + "".join(f"{indent}{matlab_string(item, indent)};...\n" for item in items)
            + indent + "}")


def matlab_vec(values):
    """Row vector; None (an isotopologue that is not fitted) is NaN."""
    return "[" + " ".join("NaN" if v is None else f"{v:.10g}" for v in values) + "]"


def reaction_lines(ids, equations):
    return [f"r = reaction({matlab_cell(equations)});",
            f"ids = {matlab_cell(ids)};",
            "for k = 1:numel(ids), r(k).id = ids{k}; end"]


def tracer_lines(tracers):
    """tracers: [(id, metabolite, labelled atoms, fraction, purity)]."""
    names = [f"{i}: {met} @ {' '.join(map(str, atoms))}" for i, met, atoms, *_ in tracers]
    lines = [f"t = tracer({matlab_cell(names)});"]
    for j, (*_, fraction, purity) in enumerate(tracers, start=1):
        lines += [f"t({j}).frac = {fraction:.10g};",
                  f"t({j}).atoms.it = [{1 - purity:.10g}; {purity:.10g}];"]
    return lines


def flux_data_lines(measured):
    """measured: [(reaction, value, sd)]. Stored in the first experiment, so counted once."""
    ids, values, sds = zip(*measured)
    return [f"f = data('{' '.join(ids)}');", f"f.val = {matlab_vec(values)};",
            f"f.std = {matlab_vec(sds)};", "x{1}.data_flx = f;"]


def symmetry_lines(sym):
    return [f"m.mets{{'{met}'}}.sym = list('rotate180', atommap('{m}'));"
            for met, m in sym.items()]


def write_if_changed(path, lines):
    """Write through a rename, and only if the text changed: a MATLAB run that is reading the
    models never sees half a file."""
    text = "\n".join(lines) + "\n"
    if path.exists() and path.read_text() == text:
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)
