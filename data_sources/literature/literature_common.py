"""
Shared pieces of build_literature_models.py: reading the supplementary files, parsing the
Antoniewicz-lab reaction notation, GC-MS fragments, and the problem specification that
model_fits/fluxomics/literature_to_inca.py turns into INCA models.

Reaction notation (Metran/INCA style, as printed in the supplements):
    Gluc.ext (abcdef) + PEP (ghi) -> G6P (abcdef) + Pyr (ghi)
    Suc (½ abcd + ½ dcba) <=> Fum (½ abcd + ½ dcba) + FADH2
A symmetric molecule is written with both orientations, each at half weight. The PDF
tables of Leighty & Antoniewicz lose the arrow glyph (Symbol font); there the arrow sits
where two terms meet without a '+', which is the only place that can happen.
"""

import re
import subprocess
import zipfile
from pathlib import Path

import openpyxl

LIT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = LIT_DIR.parent.parent
MODEL_ROOT = PROJECT_DIR / "models" / "literature"

# Metabolite names INCA cannot read (leading digit, '-' or ':') and spelling variants.
RENAME = {"3PG": "PG3", "6PG": "PG6", "TK-C2": "TK_C2", "TA-C3": "TA_C3", "E-C2": "TK_C2",
          "E-C3": "TA_C3", "LL-DAP": "LLDAP", "ATP:ext": "ATP.ext", "Gluc.Ext": "Gluc.ext"}

# GC-MS fragments: full fragment formula and the carbon positions of the measured molecule.
# TBDMS amino acids (Antoniewicz et al. 2007; formulas as in Leighty & Antoniewicz 2013
# Table S4), TBDMS succinate, and aldonitrile propionate glucose (glycogen) and ribose (RNA)
# (Antoniewicz et al. 2011; Long et al. 2016: m/z 173 = last two carbons, m/z 370 = glucose
# C1-C5, m/z 284 = ribose C1-C4).
FRAGMENTS = {
    "Ala232": ("C10H26ONSi2", [2, 3]), "Ala260": ("C11H26O2NSi2", [1, 2, 3]),
    "Gly218": ("C9H24ONSi2", [2]), "Gly246": ("C10H24O2NSi2", [1, 2]),
    "Val260": ("C12H30ONSi2", [2, 3, 4, 5]), "Val288": ("C13H30O2NSi2", [1, 2, 3, 4, 5]),
    "Leu274": ("C13H32ONSi2", [2, 3, 4, 5, 6]), "Ile274": ("C13H32ONSi2", [2, 3, 4, 5, 6]),
    "Pro258": ("C12H28ONSi2", [2, 3, 4, 5]),
    "Ser362": ("C16H40O2NSi3", [2, 3]), "Ser390": ("C17H40O3NSi3", [1, 2, 3]),
    "Ile200": ("C11H26NSi", [2, 3, 4, 5, 6]),
    "Met218": ("C10H24NSSi", [2, 3, 4, 5]), "Met320": ("C13H30O2NSSi2", [1, 2, 3, 4, 5]),
    "Lys431": ("C20H47O2N2Si3", [1, 2, 3, 4, 5, 6]),
    "Thr376": ("C17H42O2NSi3", [2, 3, 4]), "Thr404": ("C18H42O3NSi3", [1, 2, 3, 4]),
    "Phe302": ("C14H32O2NSi2", [1, 2]), "Phe308": ("C16H30ONSi2", [2, 3, 4, 5, 6, 7, 8, 9]),
    "Phe336": ("C17H30O2NSi2", [1, 2, 3, 4, 5, 6, 7, 8, 9]),
    "Asp302": ("C14H32O2NSi2", [1, 2]), "Asp390": ("C17H40O3NSi3", [2, 3, 4]),
    "Asp418": ("C18H40O4NSi3", [1, 2, 3, 4]),
    "Glu330": ("C16H36O2NSi2", [2, 3, 4, 5]), "Glu432": ("C19H42O4NSi3", [1, 2, 3, 4, 5]),
    "Tyr302": ("C14H32O2NSi2", [1, 2]),
    "Suc289": ("C12H25O4Si2", [1, 2, 3, 4]),
    "Glc173": ("C8H13O4", [5, 6]), "Glc370": ("C17H24O8N", [1, 2, 3, 4, 5]),
    "Rib173": ("C8H13O4", [4, 5]), "Rib284": ("C13H18O6N", [1, 2, 3, 4]),
}
NOMINAL_MASS = {"C": 12, "H": 1, "N": 14, "O": 16, "Si": 28, "S": 32}


def parse_formula(formula):
    return {el: int(n or 1) for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula)}


def check_fragments():
    """Each formula's nominal mass must equal the fragment's m/z."""
    for frag, (formula, _) in FRAGMENTS.items():
        mz = int(re.search(r"(\d+)$", frag).group(1))
        mass = sum(NOMINAL_MASS[el] * n for el, n in parse_formula(formula).items())
        if mass != mz:
            raise ValueError(f"{frag}: {formula} has nominal mass {mass}")


def fragment_more(frag):
    """Elemental composition of the fragment without its labelled carbons (INCA's 'more')."""
    formula, atoms = FRAGMENTS[frag]
    comp = parse_formula(formula)
    comp["C"] -= len(atoms)
    return "".join(f"{el}{n if n > 1 else ''}" for el, n in comp.items() if n)


# ============================================================================
# Reading supplementary files
# ============================================================================

SYMBOL_GLYPHS = {"F0AE": " -> ", "F0AB": " §REV§ ", "F0DB": " §REV§ ", "F0DE": " -> "}


def docx_text(path):
    """Plain text of a .docx with table cells separated by tabs and Symbol-font arrows kept."""
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf8")
    xml = re.sub(r'<w:sym [^>]*w:char="([0-9A-Fa-f]+)"[^>]*/>',
                 lambda m: SYMBOL_GLYPHS.get(m.group(1).upper(), ""), xml)
    xml = re.sub(r"</w:p>", "\n", xml)
    xml = re.sub(r"</w:tc>", "\t", xml)
    text = re.sub(r"<[^>]+>", "", xml)
    for a, b in (("§REV§", "<->"), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">")):
        text = text.replace(a, b)
    return text


def pdf_text(path):
    """Text of a PDF with its layout kept (poppler's pdftotext)."""
    out = subprocess.run(["pdftotext", "-layout", str(path), "-"], check=True,
                         capture_output=True, text=True)
    text = out.stdout.replace("\u2010", "-").replace("\u2011", "-")
    for glyph, arrow in (("\uf0ae", " -> "), ("\uf0ab", " <-> "), ("\uf0db", " <-> "),
                         ("\uf0de", " -> ")):
        text = text.replace(glyph, arrow)
    return text


def sheet_rows(path, sheet=0):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb.worksheets[sheet] if isinstance(sheet, int) else wb[sheet]
    return [list(r) for r in ws.iter_rows(values_only=True)]


# ============================================================================
# Reaction equations
# ============================================================================

# A coefficient is followed by a space or '*' (3PG is a name, 3 PG would be a coefficient);
# a name may hold '-' (LL-DAP) but not the '-' of an arrow.
TERM = re.compile(r"(?:(\d*\.?\d+|½)(?:\s*\*\s*|\s+))?([A-Za-z0-9](?:[\w.:]|-(?!>))*)\s*"
                  r"(?:\(([^()]*)\))?")
SYM_GROUP = re.compile(r"\(\s*½\s*([a-z]+)\s*\+\s*½\s*([a-z]+)\s*\)")


def _terms(text):
    """[(coefficient, name, [atom forms])] and the separators between them."""
    text = SYM_GROUP.sub(lambda m: f"({m.group(1)}|{m.group(2)})", text)
    items, seps, pos = [], [], 0
    text = text.strip()
    while pos < len(text):
        m = TERM.match(text, pos)
        if not m or m.end() == pos:
            raise ValueError(f"cannot parse {text[pos:]!r} in {text!r}")
        coef, name, atoms = m.groups()
        coef = 0.5 if coef == "½" else float(coef) if coef else 1.0
        name = RENAME.get(name, name)
        items.append((coef, name, atoms.split("|") if atoms else []))
        pos = m.end()
        rest = text[pos:]
        sep = re.match(r"\s*(\+|<=>|<->|->|=>)?\s*", rest)
        seps.append(sep.group(1))
        pos += sep.end()
    return items, seps[:-1]


def parse_equation(text, reversible=None):
    """(substrates, products, reversible) of one reaction. Without an arrow, the arrow is
    put where two terms meet without '+', and `reversible` must be given."""
    text = text.replace("\u2192", "->").replace("\u2194", "<->").replace("\u21cc", "<->")
    text = re.sub(r"\s+", " ", text).strip()
    items, seps = _terms(text)
    arrows = [i for i, s in enumerate(seps) if s in ("->", "<->", "<=>", "=>")]
    if arrows:
        if len(arrows) != 1:
            raise ValueError(f"more than one arrow in {text!r}")
        k = arrows[0]
        rev = seps[k] in ("<->", "<=>")
        if reversible is not None and reversible != rev:
            raise ValueError(f"reversibility of {text!r} disagrees with the flux table")
    else:
        gaps = [i for i, s in enumerate(seps) if s is None]
        if len(gaps) != 1:
            raise ValueError(f"cannot place the arrow in {text!r}")
        k = gaps[0]
        if reversible is None:
            raise ValueError(f"no arrow and no reversibility for {text!r}")
        rev = reversible
    for i, s in enumerate(seps):
        if i != k and s != "+":
            raise ValueError(f"unexpected separator {s!r} in {text!r}")
    return items[: k + 1], items[k + 1:], rev


def term_text(coef, name, forms):
    c = "" if coef == 1 else f"{coef:g} "
    if not forms:
        return f"{c}{name}"
    if len(forms) == 1:
        return f"{c}{name} ({forms[0]})"
    return f"{c}{name} ({forms[0]}|{forms[1]})"   # symmetric, resolved by the INCA writer


def equation_text(subs, prods, rev):
    """Canonical text of a reaction: INCA arrows, renamed metabolites, symmetric forms
    joined by '|'."""
    arrow = "<->" if rev else "->"
    return (" + ".join(term_text(*t) for t in subs) + f" {arrow} "
            + " + ".join(term_text(*t) for t in prods))


def normalise(text):
    """Equation text for comparing two printings of a reaction (no spaces, no arrows)."""
    t = re.sub(r"\s+", "", text)
    return re.sub(r"<->|<=>|->|=>", "=", t)


def reaction(rid, text, reversible=None):
    subs, prods, rev = parse_equation(text, reversible)
    return {"id": rid, "equation": equation_text(subs, prods, rev), "reversible": rev}


# ============================================================================
# Problem specification
# ============================================================================

def ms_entry(frag, metabolite, mid, label=None):
    """One measured fragment: label is the published fragment name, frag the FRAGMENTS key."""
    formula, atoms = FRAGMENTS[frag]
    total = sum(mid)
    if abs(total - 1) > 0.02:
        raise ValueError(f"{label or frag}: MID sums to {total}")
    return {"id": label or frag, "fragment": frag, "metabolite": metabolite, "atoms": atoms,
            "formula": formula, "more": fragment_more(frag), "mid": [float(v) for v in mid]}


def tracer(tid, metabolite, labelled, frac, purity):
    """A tracer: `labelled` carbon positions of `metabolite` (1-based), mole fraction `frac`
    of that substrate, isotopic purity `purity`. The rest of the substrate is natural."""
    return {"id": tid, "metabolite": metabolite, "atoms": list(labelled), "frac": frac,
            "purity": purity}


def check_network(network):
    """Unique ids, one atom count per species, and atoms conserved in every reaction."""
    ids = [r["id"] for r in network]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate reaction ids: {sorted(i for i in ids if ids.count(i) > 1)}")
    sizes = {}
    for r in network:
        subs, prods, _ = parse_equation(r["equation"])
        for _, name, forms in subs + prods:
            for f in forms:
                if sizes.setdefault(name, len(f)) != len(f):
                    raise ValueError(f"{r['id']}: {name} has {len(f)} atoms, elsewhere {sizes[name]}")
        side = lambda terms: sorted("".join(fs[0] for _, _, fs in terms if fs))
        if side(subs) != side(prods):
            raise ValueError(f"{r['id']}: atoms not conserved in {r['equation']}")
    return sizes


# ============================================================================
# Metran flux tables (xlsx) and published values
# ============================================================================

def num(x):
    """Float of a table cell; inf for 'Inf'/'>1000'; None for empty or text."""
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace("\u2010", "-").replace("\u2212", "-")
    if s.lower() in ("inf", ">1000"):
        return float("inf")
    try:
        return float(s.rstrip("%")) / (100 if s.endswith("%") else 1)
    except ValueError:
        return None


def metran_flux_table(rows, label_row="Data set"):
    """Parse a Metran flux-result sheet: {dataset label: {"ssr", "net", "xch", "eq"}}.
    Data rows are [number, equation, best, lb, ub, '', best, lb, ub, ...]; the first row
    whose cells start with `label_row` names the data sets."""
    labels, out, section = None, None, None
    for r in rows:
        cells = list(r) + [None] * 200
        text = [str(c).strip() if c is not None else "" for c in cells]
        first = next((t for t in text if t), "")
        if labels is None:
            if first.startswith(label_row):
                k = next(i for i, t in enumerate(text) if t.startswith(label_row))
                labels = [t for t in text[k + 1:] if t]
                out = {lab: {"ssr": None, "net": {}, "xch": {}, "eq": {}} for lab in labels}
            continue
        if first.startswith("SSR") and all(o["ssr"] is None for o in out.values()):
            vals = [num(t) for t in text if num(t) is not None]
            for lab, v in zip(labels, vals):
                out[lab]["ssr"] = v
            continue
        if not text[0].isdigit():
            head = first.split("(")[0].strip()
            up = head.upper()
            if head == up and re.match(r"[A-Z]", head):     # an upper-case section header
                if up.startswith(("INTRACELLULAR FLUXES", "FLUXES NORMALIZED")):
                    section = "net"
                elif up.startswith("EXCHANGE FLUXES"):
                    section = "xch"
                else:
                    section = None
            continue
        if section is None:
            continue
        n = int(text[0])
        for j, lab in enumerate(labels):
            vals = [num(c) for c in cells[2 + 4 * j: 5 + 4 * j]]
            if vals[0] is None:
                continue
            out[lab][section].setdefault(n, tuple(vals))   # first block: normalised fluxes
            out[lab]["eq"].setdefault(n, text[1])
    return out
