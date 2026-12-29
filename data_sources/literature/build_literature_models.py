#!/usr/bin/env python3
"""
Build the ¹³C-MFA problems of five Antoniewicz-lab E. coli studies from their supplements
(downloaded by download_supplements.py into <study>/raw/):

  leighty2013   COMPLETE-MFA: six single-position glucose tracers fitted together
  leighty2012   20, 40, 60 and 80% [U-13C]glucose fitted together (model with CO2 exchange)
  gonzalez2017  aerobic/anaerobic x glucose/xylose, two tracers each
  long2016      [1,6]Glc full model; [1/2/3]+[4,5,6]Glc and ptsG glucose + xylose, upper metabolism
  long2019      wild type and 20 knockouts, [1,2]Glc + [1,6]Glc each

and of Toya et al. 2010, whose data two later open-access papers republish:

  toya2010      pyk and pgi batch cultures, 3 time points each, fitted one at a time

Each problem is written to models/literature/<study>/<fit>.json with two networks:
  lumped       the published network
  mechanistic  the same network with fructose-bisphosphate aldolase, isocitrate
               dehydrogenase and the malic enzymes written as two elementary steps through an
               enzyme-bound carbon pool, as the repository's Park 2019 (FBA1/FBA2) and Crown
               2015 (ICDH, malic enzymes) elementary models
and the nested-start rules that put the mechanistic network at a lumped flux vector (each
release step near equilibrium). model_fits/fluxomics/literature_to_inca.py writes the INCA models.

Every Antoniewicz-lab MID is the raw (not natural-abundance corrected) GC-MS measurement as
published; INCA simulates the natural isotopes of both the carbon backbone and the
derivatisation atoms. The Toya MIDs (CE-TOF-MS of free intracellular metabolites) are
corrected, and are fitted without natural isotopes or G-values.

Run: uv run python data_sources/literature/build_literature_models.py
"""

import io
import json
import math
import re
import statistics
import sys
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import literature_common as lc  # noqa: E402

LIT = lc.LIT_DIR
OUT = lc.MODEL_ROOT

# MID measurement error (sd, fraction) of each study, as the authors fitted it, with no
# floor (user decision). No replicate SDs are published except Toya's, used as published.
STUDY_MID_SD = {
    "leighty2013": (0.004, "0.4 mol%: the methods are closed access; the same lab's Crown et al. "
                           "2015 refitted these six data sets with 0.4 mol%"),
    "leighty2012": (0.004, "0.4 mol%: the methods are closed access; the lab's convention "
                           "(Crown 2015, Gonzalez 2017, citing Antoniewicz et al. 2007)"),
    "gonzalez2017": (0.004, "0.4 mol% for all GC-MS measurements, as the paper (section 3.6)"),
    "long2016": (0.003, "0.3 mol% for all GC-MS measurements, as the paper (sections 3.2-3.4)"),
    "long2019": (0.004, "0.4 mol%: the methods are closed access; the lab's convention "
                        "(Crown 2015, Gonzalez 2017, citing Antoniewicz et al. 2007)"),
    "toya2010": (None, "published SD of each isotopologue (Garcia Martin et al. 2015 GCMSerr.txt)"),
    "park2016": (None, "the authors' SD of each isotopologue: replicate SD raised to sqrt(0.1 x "
                       "mean replicate variance), as ecoli_script.m and Supplementary Data Set 1"),
}

XCH_CAP = 1e4             # largest exchange flux in the INCA models
CO2_INT = "CO2.int"
COFACTORS = {"ATP", "ADP", "Pi", "NAD", "NADH", "NADP", "NADPH", "FAD", "FADH2", "THF", "NH3",
             "SO4", "O2", "H2", "H2O", "CoA", "NetGlc"}
BIOMASS_DROP = {"ADP", "Pi", "NAD", "NADP", "THF"}   # cofactor counterparts only in biomass

# Elementary decompositions: release product and bound carbon pool.
FBA = {"release": "DHAP", "bound": "FBA_DHAP"}
ICDH = {"release": "AKG", "bound": "ICDH_AKG"}
MAEB = {"release": "Pyr", "bound": "MaeB_Pyr"}       # NADP malic enzyme
MAEA = {"release": "Pyr", "bound": "MaeA_Pyr"}       # NAD malic enzyme


# ============================================================================
# Generic helpers
# ============================================================================

def docx_reactions(path):
    """[(id, equation)] of a reaction table in a .docx (cells 'vN' followed by the equation)."""
    cells = [c.strip() for c in lc.docx_text(path).split("\t")]
    out = []
    for i, c in enumerate(cells):
        if re.fullmatch(r"v\d+", c):
            lines = [ln.strip() for ln in cells[i + 1].split("\n")]
            out.append((c, " ".join(ln for ln in lines if ln and not ln.startswith("*"))))
    return out


def pdf_reactions(text):
    """[(id, equation)] of a reaction table in pdftotext -layout output; wrapped lines are
    indented, section headers start at column 0."""
    out, cur = [], None
    for line in text.splitlines():
        m = re.match(r"^(v\d+)\s+(\S.*\S)\s*$", line)
        if m:
            cur = [m.group(1), m.group(2)]
            out.append(cur)
        elif cur and re.match(r"^\s{4,}\S", line):
            cur[1] += " " + line.strip()
        elif line.strip():
            cur = None
    return [tuple(r) for r in out]


def carbon_species(text):
    """Counter of the non-cofactor species of each side of a printed equation."""
    t = re.sub(r"\((net|exch)\)", "", text.replace("\u2010", "-").replace("‐", "-"))
    t = re.sub(r"\([a-z ½+|]*\)", "", t)
    sides = re.split(r"<=>|<->|->|=>", t)
    if len(sides) != 2:
        return None
    out = []
    for side in sides[:2]:
        c = Counter()
        for term in side.split("+"):
            m = re.match(r"\s*(?:(\d*\.?\d+)\s+)?([A-Za-z0-9][\w.:\-]*)", term)
            if not m or not m.group(2):
                continue
            name = lc.RENAME.get(m.group(2), m.group(2)).lower()
            if name in {c.lower() for c in COFACTORS}:
                continue
            k = float(m.group(1)) if m.group(1) else 1.0
            c[name] += int(round(k)) if k >= 1 else 1
        out.append(c)
    return out


def published_fluxes(table, mapping=None, scale=None, flip=()):
    """{reaction id: {"net", "net_lb", "net_ub", "xch"}} from a parsed flux table of one data
    set; net_lb/net_ub are the published 95% interval of the net flux, where given.
    mapping renames table numbers to reaction ids (default v<n>), scale divides a net flux,
    flip reverses the sign of a net flux written in the other direction."""
    mapping = mapping or {}
    scale = scale or {}
    out = {}
    for n, (best, lb, ub) in table["net"].items():
        rid = mapping.get(n, f"v{n}")
        if rid is None or best is None:
            continue
        c = scale.get(rid, 1.0)
        sign = -1.0 if rid in flip else 1.0
        e = out.setdefault(rid, {})
        e["net"] = sign * best / c
        if lb is not None and ub is not None:
            lo, hi = sorted((sign * lb / c, sign * ub / c))
            if not lo - 1e-6 <= e["net"] <= hi + 1e-6:     # e.g. Gonzalez 2017 v50 (aerobic glucose)
                print(f"warning: {rid}: published net {e['net']:g} outside its published "
                      f"interval [{lo:g}, {hi:g}]")
            e["net_lb"], e["net_ub"] = lo, hi
    for n, (best, lb, ub) in table["xch"].items():
        rid = mapping.get(n, f"v{n}")
        if rid is None or best is None:
            continue
        out.setdefault(rid, {})["xch"] = min(best, XCH_CAP)
    return out


def check_published_equations(network, printed, skip=()):
    """Every reaction's non-cofactor species must match the published flux table's text."""
    eqs = {r["id"]: r["equation"] for r in network}
    bad = []
    for n, text in printed.items():
        rid = f"v{n}"
        if rid in skip or rid not in eqs or "Biomass" in eqs[rid]:
            continue
        a, b = carbon_species(eqs[rid]), carbon_species(text)
        if b is None:
            raise ValueError(f"{rid}: cannot read the printed equation {text!r}")
        # printed tables cut long equations off: the products must then be a prefix
        printed = b[1] - Counter({k: v for k, v in b[1].items() if k not in a[1]
                                  and k == list(b[1])[-1]})
        if a[0] != b[0] or printed - a[1]:
            bad.append((rid, eqs[rid], text))
    if bad:
        raise ValueError("network differs from the flux table:\n" +
                         "\n".join(f"  {r}: {e}  |  {t}" for r, e, t in bad))


def fragment_key(label):
    """Repository fragment name of a published fragment label."""
    label = label.strip()
    for pat, rep in ((r"^(RNA_Rib|RNA|R5P_)(\d+)$", r"Rib\2"),
                     (r"^(Glycogen_Gluc|Glg|G6P_)(\d+)$", r"Glc\2"),
                     (r"^Suc(\d+)\.ext$", r"Suc\1")):
        label = re.sub(pat, rep, label)
    return label


FRAGMENT_METABOLITE = {"Glc": "G6P", "Rib": "R5P", "Suc": "Suc"}


def ms_entries(table, columns, labels):
    """MS entries of one experiment from {(fragment label, k): {column: value}} rows.
    `columns` picks the column, values in percent or fraction are both accepted."""
    out = []
    for label in labels:
        key = fragment_key(label)
        if key not in lc.FRAGMENTS:
            continue
        k = 0
        while (label, k) in table:
            k += 1
        mid = [table[(label, i)].get(columns) for i in range(k)]
        if all(v is None for v in mid):
            continue
        if any(v is None for v in mid):
            raise ValueError(f"{label} {columns}: incomplete MID {mid}")
        total = sum(mid)
        if total > 50:                                    # percent
            mid = [v / 100 for v in mid]
        met = FRAGMENT_METABOLITE.get(re.match(r"[A-Za-z]+", key).group(0),
                                      re.match(r"[A-Za-z]+", key).group(0))
        out.append(lc.ms_entry(key, met, mid, label=key))
    return out


def mid_rows(rows, col_names):
    """{(label, k): {col name: value}} from sheet rows 'Label (Mk)', values in columns."""
    table, labels = {}, []
    for r in rows:
        if not r or r[0] is None:
            continue
        m = re.match(r"^(.+?) \(M(\d+)\)$", str(r[0]).strip())
        if not m:
            continue
        label, k = m.group(1), int(m.group(2))
        if (label, k) in table:        # a repeated fragment (other section): keep the first
            continue
        if k == 0:
            labels.append(label)
        table[(label, k)] = {name: lc.num(r[j]) for j, name in col_names.items()
                             if j < len(r)}
    return table, labels


def with_co2_int(network, reactions, experiments):
    """Replace CO2 as a substrate of `reactions` by CO2.int and add its sources: one per
    experiment (13C-labelled in that experiment only) and one unlabelled. The labelling of
    CO2.int in experiment K is then the free fraction co2_<K> / (sum of the sources), as
    Metran's 'labeling of CO2' parameter."""
    out = []
    for r in network:
        if r["id"] in reactions:
            subs, prods, rev = lc.parse_equation(r["equation"])
            subs = [(c, CO2_INT if n == "CO2" else n, f) for c, n, f in subs]
            r = dict(r, equation=lc.equation_text(subs, prods, rev))
        out.append(r)
    for e in experiments:
        out.append({"id": f"co2_{e}", "equation": f"CO2.{e} (a) -> {CO2_INT} (a)",
                    "reversible": False})
    out.append({"id": "co2_unl", "equation": f"CO2.unlabeled (a) -> {CO2_INT} (a)",
                "reversible": False})
    return out


def co2_tracer(exp_id):
    return lc.tracer(f"CO2_{exp_id}", f"CO2.{exp_id}", [1], 1.0, 1.0)


# ============================================================================
# Elementary decomposition
# ============================================================================

def decompose(network, specs, co2_int=False):
    """Mechanistic network and nested-start rules. Each spec is {reaction, release, bound,
    backward?}: the release product leaves in a second step from an enzyme-bound pool
    with the reduced cofactor; CO2 and the other products leave in the first step. With
    co2_int the first step is split into a forward decarboxylation and a backward
    carboxylation that takes CO2.int (as the published networks write carboxylations)."""
    by_id = {r["id"]: r for r in network}
    replace, nested = {}, {}
    removed = set()
    for s in specs:
        rid, X, B = s["reaction"], s["release"], s["bound"]
        back = s.get("backward")
        lump = by_id[rid]
        subs, prods, rev = lc.parse_equation(lump["equation"])
        rel = [t for t in prods if t[1] == X]
        if len(rel) != 1:
            raise ValueError(f"{rid}: release product {X} not found once")
        cof = [t for t in prods if t[1] in ("NADH", "NADPH")]
        step1_p = [(c, B if n == X else n, f) for c, n, f in prods if n not in ("NADH", "NADPH")]
        forms = rel[0][2]
        letters = "abcdefghijklmnopqrstuvwxyz"[: len(forms[0])]
        step2 = lc.equation_text([(1.0, B, [letters])], [(1.0, X, [letters])] + cof, True)
        has_co2 = any(n == "CO2" for _, n, _ in step1_p)
        steps = []
        if co2_int and has_co2:
            fwd = lc.equation_text(subs, step1_p, False)
            bsubs = [(c, CO2_INT if n == "CO2" else n, f) for c, n, f in step1_p]
            bwd = lc.equation_text(bsubs, subs, False)
            steps += [{"id": f"{rid}_1", "equation": fwd, "reversible": False},
                      {"id": f"{rid}_1b", "equation": bwd, "reversible": False}]
            nested[f"{rid}_1.f"] = {"copy": f"{rid}.f"}
            nested[f"{rid}_1b.f"] = {"copy": f"{back}.f"} if back else {"zero": True}
        else:
            steps.append({"id": f"{rid}_1", "equation": lc.equation_text(subs, step1_p, True),
                          "reversible": True})
            nested[f"{rid}_1.f"] = {"copy": f"{rid}.f"}
            nested[f"{rid}_1.b"] = {"copy": f"{rid}.b"} if rev else {"zero": True}
            if back:
                raise ValueError(f"{rid}: a backward reaction needs co2_int")
        steps.append({"id": f"{rid}_2", "equation": step2, "reversible": True})
        net = [[rid, 1.0]] + ([[back, -1.0]] if back else [])
        nested[f"{rid}_2.f"] = {"release": "f", "net": net}
        nested[f"{rid}_2.b"] = {"release": "b", "net": net}
        check_composition(lump["equation"], steps[0]["equation"], step2, B)
        replace[rid] = steps
        if back:
            removed.add(back)
    out = []
    for r in network:
        if r["id"] in replace:
            out += replace[r["id"]]
        elif r["id"] not in removed:
            out.append(r)
    for r in out:   # every other flux keeps its lumped value
        if r["id"] not in {st["id"] for v in replace.values() for st in v}:
            nested[f"{r['id']}.f"] = {"copy": f"{r['id']}.f"}
            if r["reversible"]:
                nested[f"{r['id']}.b"] = {"copy": f"{r['id']}.b"}
    return out, nested


def check_composition(lumped, step1, step2, bound):
    """Step 1 followed by step 2 must give the lumped reaction's species and atom maps."""
    s1, p1, _ = lc.parse_equation(step1)
    s2, p2, _ = lc.parse_equation(step2)
    sl, pl, _ = lc.parse_equation(lumped)
    bform = next(f[0] for _, n, f in p1 if n == bound)
    rename = dict(zip(s2[0][2][0], bform))
    p2 = [(c, n, [("".join(rename[a] for a in f)) for f in fs]) for c, n, fs in p2]
    comp = [t for t in p1 if t[1] != bound] + p2
    key = lambda side: sorted(f"{c:g} {n} {'|'.join(fs)}" for c, n, fs in side)
    if key(s1) != key(sl) or key(comp) != key(pl):
        raise ValueError(f"steps {step1} / {step2} do not compose to {lumped}")


def step_bounds(bounds, specs, xch_cap):
    """Flux bounds of the mechanistic network: step 1 takes its reaction's bounds, the
    release step its net bounds with exchange up to xch_cap (so it can reach equilibrium
    and the lumped network is its limit), as the Park 2019 elementary models."""
    out = dict(bounds)
    for s in specs:
        b = out.pop(s["reaction"], None)
        if b is None:
            continue
        if s.get("backward"):
            raise ValueError(f"{s['reaction']}: bounds with a backward reaction")
        out[f"{s['reaction']}_1"] = b
        out[f"{s['reaction']}_2"] = {**({"net": b["net"]} if "net" in b else {}), "xch": xch_cap}
    return out


def problem(study, fit, title, network, specs, experiments, fixed, measured, initial,
            published, notes, co2_int=False, xch_cap=XCH_CAP, g_values=True,
            na_corrected=False, bounds=None):
    """Write one problem. bounds: {reaction: {"net": [lb, ub], "xch": cap}} of the lumped
    network (None entries unbounded); without it every flux gets the INCA writer's default."""
    lc.check_network(network)
    mech, nested = decompose(network, specs, co2_int)
    lc.check_network(mech)
    names = {n for r in network for _, n, _ in sum(lc.parse_equation(r["equation"])[:2], [])}
    for e in experiments:
        for t in e["tracers"]:
            if t["metabolite"] not in names:
                raise ValueError(f"{fit}: tracer {t['metabolite']} not in the network")
        for d in e["ms"]:
            if d["metabolite"] not in names:
                raise ValueError(f"{fit}: measured {d['metabolite']} not in the network")
    ids = {r["id"] for r in network}
    for rid in list(fixed) + [m["reaction"] for m in measured]:
        if rid not in ids:
            raise ValueError(f"{fit}: unknown flux {rid}")
    unknown = sorted(set(initial) - ids)
    if unknown:
        raise ValueError(f"{fit}: initial values for unknown reactions {unknown}")
    mid_sd, mid_sd_source = STUDY_MID_SD[study]
    spec = {"study": study, "fit": fit, "title": title, "mid_sd": mid_sd,
            "mid_sd_source": mid_sd_source, "xch_cap": xch_cap,
            "networks": {"lumped": network, "mechanistic": mech}, "nested": nested,
            "decompositions": specs, "experiments": experiments, "fixed": fixed,
            "measured": measured, "initial": initial, "published": published, "notes": notes,
            "g_values": g_values, "natural_abundance_corrected": na_corrected}
    if bounds:
        rev = {r["id"]: r["reversible"] for r in network}
        for rid, b in bounds.items():
            if rid not in rev or ("xch" in b and not rev[rid]):
                raise ValueError(f"{fit}: bounds on {rid}: {b}")
        spec["bounds"] = {"lumped": bounds, "mechanistic": step_bounds(bounds, specs, xch_cap)}
    path = OUT / study / f"{fit}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=1) + "\n")
    n_mid = sum(len(d["mid"]) for e in experiments for d in e["ms"])
    print(f"  {path.relative_to(lc.PROJECT_DIR)}: {len(network)} reactions "
          f"({len(mech)} mechanistic), {len(experiments)} experiments, {n_mid} isotopologues, "
          f"published SSR {published.get('ssr')}")
    return spec


# ============================================================================
# Leighty & Antoniewicz 2013 (COMPLETE-MFA)
# ============================================================================

def pdf_flux_rows(text):
    """{"net"|"xch": {n: [numbers]}, "eq": {n: text}, "rev": set} of a Leighty flux table."""
    out = {"net": {}, "xch": {}, "eq": {}, "rev": set()}
    section = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("INTRACELLULAR FLUXES"):
            section = "net"
            continue
        if s.startswith("EXCHANGE FLUXES"):
            section = "xch"
            continue
        if s.startswith("FRACTIONAL") or s.startswith("Table S6") or s.startswith("Supplementary"):
            section = None
            continue
        m = re.match(r"^\s*(\d+)\s+(.*)$", line)
        if not section or not m:
            continue
        toks = m.group(2).split()
        vals = []
        while toks and lc.num(toks[-1]) is not None:
            vals.insert(0, lc.num(toks.pop()))
        n = int(m.group(1))
        out[section][n] = vals
        if section == "net":
            eq = " ".join(toks)
            out["eq"][n] = eq
            if "(net)" in eq:
                out["rev"].add(n)
    return out


def leighty2013():
    print("leighty2013")
    text = lc.pdf_text(LIT / "leighty2013" / "raw" / "mmc1.pdf")
    s1, s2 = text.rfind("Table S1."), text.rfind("Table S2.")
    s3, s4, s5 = text.rfind("Table S3."), text.rfind("Table S4."), text.rfind("Table S5.")
    s6 = text.rfind("Table S6.")
    flux = pdf_flux_rows(text[s5:s6])
    network = []
    for rid, eq in pdf_reactions(text[s1:s2]):
        n = int(rid[1:])
        network.append(lc.reaction(rid, eq, reversible=n in flux["rev"]))
    if len(network) != 71:
        raise ValueError(f"leighty2013: {len(network)} reactions")
    check_published_equations(network, flux["eq"])

    tracers = ["[1]Glc", "[2]Glc", "[3]Glc", "[4]Glc", "[5]Glc", "[6]Glc"]
    purity = [lc.num(p) for p in re.search(r"Isotopic Purity\s+(.*)", text[s3:s4]).group(1).split()]
    if len(purity) != 6:
        raise ValueError(purity)
    table, labels = {}, []
    for line in text[s4:s5].splitlines():
        m = re.match(r"^(\w+\d+) \(M(\d+)\)\s+(.*)$", line)
        if not m:
            continue
        vals = [lc.num(t) for t in m.group(3).split()[:6]]
        key = (m.group(1), int(m.group(2)))
        if key in table:
            continue
        if key[1] == 0:
            labels.append(key[0])
        table[key] = dict(enumerate(vals))
    experiments = []
    for k, (name, p) in enumerate(zip(tracers, purity)):
        pos = int(name[1])
        experiments.append({"id": f"glc{pos}", "label": f"[{pos}-13C]glucose",
                            "tracers": [lc.tracer(f"glc{pos}", "Gluc.ext", [pos], 1.0, p)],
                            "ms": ms_entries(table, k, labels)})
    pub = {n: v[-3:] for n, v in flux["net"].items() if len(v) >= 3}
    pubx = {n: v[-3:] for n, v in flux["xch"].items() if len(v) >= 3}
    initial = published_fluxes({"net": pub, "xch": pubx})
    return problem(
        "leighty2013", "complete_mfa", "Leighty & Antoniewicz 2013, COMPLETE-MFA",
        network, [dict(reaction="v4", **FBA), dict(reaction="v23", **ICDH),
                  dict(reaction="v31", **MAEB), dict(reaction="v32", **MAEA)],
        experiments, {"v1": 100.0}, [{"reaction": "v65", "value": 70.0, "sd": 5.0}],
        initial, {"ssr": 257.0, "n_meas": 378, "source": "Table S5 (COMPLETE-MFA)"},
        ["Network Table S1, reversibility from the (net)/(exch) rows of Table S5.",
         "MIDs: Table S4 measured (uncorrected) MIDs, mol% to fraction. The paper fitted "
         "only non-zero isotopologues (378 measurements); all are fitted here.",
         "Tracer purities from Table S3. Glucose uptake fixed at 100.",
         "Acetate secretion 70 +- 5 (as Crown et al. 2015, whose six single tracers are these "
         "experiments; Table S5 gives Ac.ext 70.0 [60.2, 79.8] in every single-tracer fit)."])


# ============================================================================
# Leighty & Antoniewicz 2012 ([U-13C]glucose mixtures)
# ============================================================================

LEIGHTY2012_U_PURITY = 0.99   # not reported


def leighty2012(l13_network):
    print("leighty2012")
    ftext = lc.pdf_text(LIT / "leighty2012" / "raw" / "mmc2.pdf")
    b = ftext.find("Table 2B")
    flux = pdf_flux_rows(ftext[b:])
    network = []
    for r in l13_network:
        n = int(r["id"][1:])
        if r["id"] == "v1":
            r = lc.reaction("v1", "Gluc.ext (abcdef) + ATP -> G6P (abcdef)", reversible=False)
        else:
            subs, prods, _ = lc.parse_equation(r["equation"])
            r = {"id": r["id"], "equation": lc.equation_text(subs, prods, n in flux["rev"]),
                 "reversible": n in flux["rev"]}
        network.append(r)
    check_published_equations(network, flux["eq"])
    mtext = lc.pdf_text(LIT / "leighty2012" / "raw" / "mmc1.pdf")
    table, labels = {}, []
    for line in mtext.splitlines():
        m = re.match(r"^(\w+\d+) \(M(\d+)\)\s+(.*)$", line)
        if not m:
            continue
        vals = [lc.num(t) for t in m.group(3).split()[:6]]
        key = (m.group(1), int(m.group(2)))
        if key[1] == 0:
            labels.append(key[0])
        table[key] = dict(enumerate(vals))
    experiments = []
    for col, pct in ((1, 20), (2, 40), (3, 60), (4, 80)):
        experiments.append({"id": f"u{pct}", "label": f"{pct}% [U-13C]glucose",
                            "tracers": [lc.tracer(f"u{pct}", "Gluc.ext", [1, 2, 3, 4, 5, 6],
                                                  pct / 100, LEIGHTY2012_U_PURITY)],
                            "ms": ms_entries(table, col, labels)})
    pub = {n: v[-3:] for n, v in flux["net"].items() if len(v) >= 15}
    pubx = {n: v[-3:] for n, v in flux["xch"].items() if len(v) >= 15}
    initial = published_fluxes({"net": pub, "xch": pubx})
    return problem(
        "leighty2012", "combined_u13c", "Leighty & Antoniewicz 2012, combined 20-80% [U-13C]glucose",
        network, [dict(reaction="v4", **FBA), dict(reaction="v23", **ICDH),
                  dict(reaction="v31", **MAEB), dict(reaction="v32", **MAEA)],
        experiments, {"v1": 100.0}, [{"reaction": "v65", "value": 33.8, "sd": 9.0}],
        initial, {"ssr": 484.1, "source": "Table 2B (combined analysis, model with CO2 exchange)"},
        ["The 2012 supplement prints reactions without atom transitions. The network is "
         "Leighty & Antoniewicz 2013 Table S1 (same lab, same reactions) with v1 as printed "
         "here (hexokinase, Gluc.ext + ATP -> G6P), checked reaction by reaction against "
         "the carbon species of Table 2B; reversibility from Table 2B.",
         "MIDs: Supplementary Table 1 (uncorrected fractions), 20/40/60/80% columns; the 0% "
         "and 100% experiments were not part of the combined fit.",
         f"[U-13C]glucose purity is not reported: {LEIGHTY2012_U_PURITY} assumed.",
         "Acetate 33.8 +- 9: the measured value is not printed. Every single-data-set fit in "
         "Table 2B has Ac.ext within 33.0-34.2 with a 95% interval of +-17.6 (sd 9.0); 33.8 "
         "is the combined fit's value."])


# ============================================================================
# Gonzalez, Long & Antoniewicz 2017
# ============================================================================

GONZALEZ_CONDITIONS = ["Aerobic glucose", "Aerobic xylose", "Anaerobic glucose", "Anaerobic xylose"]
GONZALEZ_TRACERS = {   # condition -> [(experiment id, column label, substrate, atoms, purity)]
    "Aerobic glucose": [("glc12", "[1,2]Glc", "Gluc.ext", [1, 2], 0.999),
                        ("glc16", "[1,6]Glc", "Gluc.ext", [1, 6], 0.996)],
    "Aerobic xylose": [("xyl12", "[1,2]Xyl", "Xyl.ext", [1, 2], 0.993),
                       ("xyl5", "[5]Xyl", "Xyl.ext", [5], 0.996)],
}
GONZALEZ_TRACERS["Anaerobic glucose"] = GONZALEZ_TRACERS["Aerobic glucose"]
GONZALEZ_TRACERS["Anaerobic xylose"] = GONZALEZ_TRACERS["Aerobic xylose"]
GONZALEZ_RATES = {     # Table 1 yields (mol/mol) x 100, as fitted
    "Aerobic glucose": [("v73", 65, 1)],
    "Aerobic xylose": [("v73", 33, 1)],
    "Anaerobic glucose": [("v73", 56, 2), ("v74", 125, 5), ("v75", 61, 4), ("v76", 15, 2)],
    "Anaerobic xylose": [("v73", 51, 2), ("v74", 100, 3), ("v75", 56, 1), ("v76", 10, 1)],
}


def gonzalez2017():
    print("gonzalez2017")
    raw = LIT / "gonzalez2017" / "raw"
    rows = lc.sheet_rows(raw / "mmc5.xlsx")
    flux = lc.metran_flux_table(lc.sheet_rows(raw / "mmc3.xlsx"))
    mrows = lc.sheet_rows(raw / "mmc4.xlsx")
    cond_row = next(r for r in mrows if r and str(r[0]).startswith("Condition"))
    tracer_row = next(r for r in mrows if r and str(r[0]).startswith("Tracer"))
    cols, cond = {}, None
    for j in range(1, len(tracer_row)):
        if cond_row[j]:
            cond = str(cond_row[j]).strip()
        if tracer_row[j]:
            cols[j] = (cond, str(tracer_row[j]).strip())
    table, labels = mid_rows(mrows, cols)
    specs = []
    for ci, cname in enumerate(GONZALEZ_CONDITIONS):
        network = []
        for r in rows:
            if not r or len(r) < 6 or not isinstance(r[4], (int, float)) or not r[ci]:
                continue
            eq = str(r[5])
            if r[4] == 82:     # biomass: drop the cofactor counterparts that occur nowhere else
                subs, prods, rev = lc.parse_equation(eq)
                subs = [t for t in subs if t[1] not in BIOMASS_DROP]
                prods = [t for t in prods if t[1] not in BIOMASS_DROP]
                eq = lc.equation_text(subs, prods, rev)
            network.append(lc.reaction(f"v{int(r[4])}", eq))
        exps = []
        for eid, label, sub, atoms, pur in GONZALEZ_TRACERS[cname]:
            exps.append({"id": eid, "label": f"{label} ({cname.lower()})",
                         "tracers": [lc.tracer(eid, sub, atoms, 1.0, pur), co2_tracer(eid)],
                         "ms": ms_entries(table, (cname, label), labels)})
        network = with_co2_int(network, {"v34"}, [e["id"] for e in exps])
        check_published_equations(network, flux[cname]["eq"], skip={"v34"})
        sub_rxn = "v1" if "glucose" in cname else "v72"
        fit = cname.lower().replace(" ", "_")
        has35 = any(r["id"] == "v35" for r in network)
        specs.append(problem(
            "gonzalez2017", fit, f"Gonzalez et al. 2017, {cname.lower()}", network,
            [dict(reaction="v4", **FBA), dict(reaction="v25", **ICDH),
             dict(reaction="v33", **MAEB)],
            exps, {sub_rxn: 100.0},
            [{"reaction": r, "value": float(v), "sd": float(s)} for r, v, s in GONZALEZ_RATES[cname]],
            {k: v for k, v in published_fluxes(flux[cname]).items()
             if k in {r["id"] for r in network}},
            {"ssr": flux[cname]["ssr"], "source": "mmc3 flux results"},
            ["Network: mmc5 reactions marked for this condition. In the biomass reaction the "
             "counterparts ADP, Pi, NAD, NADP and THF, which no other reaction has, are dropped.",
             "MIDs: mmc4 (uncorrected, mol%), the two tracers of the integrated fit; the [U-13C] "
             "experiments were used only for model validation. One G-value per measured "
             "metabolite and experiment, glycogen and RNA included.",
             "Measured rates: Table 1 yields x 100 (substrate fixed at 100); biomass yield not "
             "fitted (the paper's fitted biomass flux disagrees with it in anaerobic cultures).",
             "Labeling of intracellular CO2 (mmc3, one parameter per tracer experiment) is "
             "written as in Long & Antoniewicz 2019's network: PEP carboxylase (v34) takes "
             "CO2.int, made from a source labelled only in its own experiment (co2_<exp>) and "
             "an unlabelled one (co2_unl)."
             + ("" if has35 else " PEP carboxykinase (v35) is not in this network.")],
            co2_int=True))
    return specs


# ============================================================================
# Long et al. 2016 (glycogen and RNA)
# ============================================================================

def long2016():
    print("long2016")
    raw = LIT / "long2016" / "raw"
    out = []

    def network_from(docx):
        net = []
        for rid, eq in docx_reactions(raw / docx):
            eq = eq.replace("Lower Metabolism", "Pyr.out")
            net.append(lc.reaction(rid, eq))
        return net

    # [1,6]Glc, full model
    net = network_from("mmc5.docx")
    flux = lc.metran_flux_table(lc.sheet_rows(raw / "mmc9.xlsx"))
    pub = flux["[1,6-13C]Gluc (AA+Glg+RNA)"]
    check_published_equations(net, pub["eq"])
    rows = lc.sheet_rows(raw / "mmc1.xlsx")
    table, labels = mid_rows(rows, {1: "v"})
    exps = [{"id": "glc16", "label": "[1,6-13C]glucose",
             "tracers": [lc.tracer("glc16", "Gluc.ext", [1, 6], 1.0, 0.992)],
             "ms": ms_entries(table, "v", labels)}]
    out.append(problem(
        "long2016", "wt_glc16", "Long et al. 2016, wild type [1,6-13C]glucose (full model)",
        net, [dict(reaction="v4", **FBA), dict(reaction="v23", **ICDH),
              dict(reaction="v31", **MAEB), dict(reaction="v32", **MAEA)],
        exps, {"v1": 100.0}, [{"reaction": "v65", "value": 71.4, "sd": 7.0}],
        published_fluxes(pub), {"ssr": pub["ssr"], "source": "mmc9 (AA+Glg+RNA)"},
        ["Network mmc5 (Crown et al. 2015 full model). MIDs mmc1: amino acids, glycogen (G6P) "
         "and RNA ribose (R5P), uncorrected.",
         "Acetate 71.4 +- 7.0: the value is Long & Antoniewicz 2019's measured wild-type yield "
         "(the same culture: its [1,6]Glc MIDs are identical); the sd is inferred from "
         "mmc9's 95% interval (70.7 [57.1, 84.5]).",
         "Measurement error 0.3 mol%, as the paper."]))

    # parallel [1]/[2]/[3]+[4,5,6]Glc, upper metabolism
    net = network_from("mmc6.docx")
    flux = lc.metran_flux_table(lc.sheet_rows(raw / "mmc10.xlsx"))
    pub = flux["Phe+Glg+RNA"]
    check_published_equations(net, pub["eq"])
    rows = lc.sheet_rows(raw / "mmc2.xlsx")
    head = next(r for r in rows if r and r[1] and "Gluc" in str(r[1]))
    table, labels = mid_rows(rows, {j: str(head[j]).strip() for j in range(1, len(head)) if head[j]})
    exps = []
    for pos, label in ((1, "[1]+[456]Gluc"), (2, "[2]+[456]Gluc"), (3, "[3]+[456]Gluc")):
        exps.append({"id": f"glc{pos}_456", "label": f"[{pos}-13C]glucose + [4,5,6-13C]glucose (1:1)",
                     "tracers": [lc.tracer(f"glc{pos}", "Gluc.ext", [pos], 0.5, 0.995),
                                 lc.tracer("glc456", "Gluc.ext", [4, 5, 6], 0.5, 0.995)],
                     "ms": ms_entries(table, label, labels)})
    out.append(problem(
        "long2016", "parallel_upper", "Long et al. 2016, [1/2/3]+[4,5,6]Glc (upper metabolism)",
        net, [dict(reaction="v4", **FBA)], exps, {"v1": 100.0, "v22": 1.0}, [],
        published_fluxes(pub), {"ssr": pub["ssr"], "source": "mmc10 (Phe+Glg+RNA)"},
        ["Network mmc6 (upper metabolism; pyruvate leaves as Pyr.out, 'lower metabolism'). "
         "Glucose uptake 100 and the biomass reaction (v22) 1 are fixed, as in mmc10. "
         "MIDs mmc2 (Phe, glycogen, RNA). No TCA cycle: only aldolase is decomposed.",
         "Measurement error 0.3 mol%, as the paper."]))

    # ptsG, [1,2]Glc + [1,2]Xyl, upper metabolism with xylose
    net = network_from("mmc7.docx")
    flux = lc.metran_flux_table(lc.sheet_rows(raw / "mmc11.xlsx"))
    pub = flux["Phe+Glg+RNA"]
    check_published_equations(net, pub["eq"])
    rows = lc.sheet_rows(raw / "mmc3.xlsx")
    table, labels = mid_rows(rows, {1: "v"})
    exps = [{"id": "glc12_xyl12", "label": "[1,2-13C]glucose + [1,2-13C]xylose (ptsG)",
             "tracers": [lc.tracer("glc12", "Gluc.ext", [1, 2], 1.0, 0.997),
                         lc.tracer("xyl12", "Xyl.ext", [1, 2], 1.0, 0.992)],
             "ms": ms_entries(table, "v", labels)}]
    out.append(problem(
        "long2016", "ptsg_glc_xyl", "Long et al. 2016, ptsG [1,2]Glc + [1,2]Xyl (upper metabolism)",
        net, [dict(reaction="v4", **FBA)], exps, {"v20": 100.0, "v24": 1.0}, [],
        published_fluxes(pub), {"ssr": pub["ssr"], "source": "mmc11 (Phe+Glg+RNA)"},
        ["Network mmc7. Xylose uptake 100 and biomass (v24) 1 fixed, glucose uptake free, as "
         "in the paper. MIDs mmc3.",
         "Measurement error 0.3 mol%, as the paper."]))
    return out


# ============================================================================
# Long & Antoniewicz 2019 (wild type and 20 knockouts)
# ============================================================================

LONG2019_ACETATE_SD = 3.5   # inferred: mmc1 acetate 95% intervals are +-6.4 to 6.9 for every strain
LONG2019_PURITY = {"glc12": 0.997, "glc16": 0.992}   # Long et al. 2016's lots (same lab)
LONG2019_AMINO_ACIDS = {"Ala", "Arg", "Asn", "Asp", "Cys", "Glu", "Gln", "Gly", "His", "Ile",
                        "Leu", "Lys", "Met", "Phe", "Pro", "Ser", "Thr", "Trp", "Tyr", "Val"}


def long2019():
    print("long2019")
    raw = LIT / "long2019" / "raw"
    docx = docx_reactions(raw / "mmc5.docx")
    base = [(rid, eq) for rid, eq in docx if int(rid[1:]) <= 75]
    extra_pfka = [docx[k] for k in range(len(docx)) if docx[k][0] == "v80"][:1]
    extra_tpia = [d for d in docx if d[0] in ("v80", "v81", "v82")][1:]
    if [d[0] for d in extra_tpia] != ["v80", "v81", "v82"] or len(base) != 75:
        raise ValueError("long2019: unexpected reaction list")
    flux = lc.metran_flux_table(lc.sheet_rows(raw / "mmc1.xlsx"), label_row="Strain")
    meas = lc.sheet_rows(raw / "mmc2.xlsx")
    bio = lc.sheet_rows(raw / "mmc3.xlsx")
    head = meas[0]
    acetate = next(r for r in meas if r and str(r[0]).startswith("Acetate"))
    cols = {j: str(head[j]).strip() for j in range(1, len(head)) if head[j]}
    table, labels = mid_rows(meas, cols)
    bhead = next(r for r in bio if r and r[1] == "WT")
    # mmc3 ends with a note and Neidhardt's (1987) Ala/Arg/Cys/Trp reference values (WT
    # column only), from which the authors inferred Arg, Cys and Trp: keep the first row
    # of each name, the composition table.
    brows = {}
    for r in bio:
        if r and r[0]:
            brows.setdefault(str(r[0]).strip(), r)
    strains = [s for s in bhead[1:] if s]
    out = []
    for strain in strains:
        j = bhead.index(strain)
        terms = []
        for name in ["Ala", "Arg", "Asn", "Asp", "Cys", "Glu", "Gln", "Gly", "His", "Ile", "Leu",
                     "Lys", "Met", "Phe", "Pro", "Ser", "Thr", "Trp", "Tyr", "Val", "G6P", "F6P",
                     "R5P", "E4P", "GAP", "3PG", "PEP", "Pyr", "AcCoA", "AKG", "OAC", "ATP",
                     "NADPH", "C-1"]:
            v = float(brows[name][j] or 0.0)   # blank = 0 (E4P for some strains)
            if v:
                terms.append(f"{v:g} {'MEETHF' if name == 'C-1' else name}")
        amino = [t for t in terms if t.split()[1] in LONG2019_AMINO_ACIDS]
        if len(amino) != 20 or any(float(t.split()[0]) > 10 for t in terms   # Neidhardt's: 54-488
                                   if t.split()[1] not in ("ATP", "NADPH")):
            raise ValueError(f"long2019 {strain}: biomass terms {terms}")
        c_mol = float(brows["C"][j])
        nadh = -float(brows["NADH"][j])
        biomass = " + ".join(terms) + f" -> {c_mol:g} Biomass + {nadh:g} NADH"
        net = []
        for rid, eq in base:
            if rid == "v75":
                eq = biomass
            net.append(lc.reaction(rid, eq))
        fixed = {"v1": 100.0}
        mapping = {n: None for n in range(76, 80)}
        flip = set()
        if strain == "pfkA":   # glucose excretion: net glucose uptake (v1 - v80) is 100
            net = [dict(r, equation=r["equation"] + " + NetGlc") if r["id"] == "v1" else r
                   for r in net]
            net.append(lc.reaction("v80", "G6P (abcdef) + NetGlc -> Glucose.out (abcdef)"))
            net.append(lc.reaction("glc_net", "NetGlc -> NetGlc.out"))
            fixed = {"glc_net": 100.0}
            mapping[76] = "v80"
        if strain == "tpiA":
            net += [lc.reaction(rid, eq) for rid, eq in extra_tpia]
            mapping.update({77: "v80", 78: "v81", 79: "v82", 83: "v82"})
            flip = {"v82"}   # mmc1 writes it Pyr + NADH <=> Lact
        exps = []
        for eid, tag, atoms in (("glc12", "[12]Glc", [1, 2]), ("glc16", "[16]Glc", [1, 6])):
            col = f"{strain.lower() if strain != 'WT' else 'wt'} {tag}"
            col = next(c for c in cols.values() if c.lower() == col.lower())
            exps.append({"id": eid, "label": f"[{','.join(map(str, atoms))}-13C]glucose ({strain})",
                         "tracers": [lc.tracer(eid, "Gluc.ext", atoms, 1.0, LONG2019_PURITY[eid]),
                                     co2_tracer(eid)],
                         "ms": ms_entries(table, col, labels)})
        carbox = {"v25", "v27", "v36", "v49"}
        net = [r for r in net if r["id"] not in ("v76", "v77", "v78", "v79")]
        net = with_co2_int([dict(r, equation=r["equation"].replace("CO2.int", "CO2"))
                            if r["id"] in carbox else r for r in net], carbox,
                           [e["id"] for e in exps])
        pub = flux[strain]
        check_published_equations(net, {n: t for n, t in pub["eq"].items() if n <= 75},
                                  skip={"v49"})   # mmc1 misprints v49's arrow
        ac = lc.num(acetate[next(k for k, c in cols.items()
                                 if c.lower().startswith((strain.lower() if strain != "WT" else "wt") + " "))])
        initial = published_fluxes(pub, mapping=mapping, scale={"v75": c_mol}, flip=flip)
        out.append(problem(
            "long2019", strain.lower(), f"Long & Antoniewicz 2019, {strain}", net,
            [dict(reaction="v5", **FBA), dict(reaction="v24", backward="v25", **ICDH),
             dict(reaction="v34", **MAEB), dict(reaction="v35", **MAEA)],
            exps, fixed, [{"reaction": "v70", "value": ac, "sd": LONG2019_ACETATE_SD}],
            initial, {"ssr": pub["ssr"], "source": "mmc1"},
            ["Network: Table S2 (mmc5), biomass reaction from mmc3 (C-1 = MEETHF, product "
             "'C Biomass' with C the biomass carbon content) for this strain.",
             "Carboxylations take CO2.int as in Table S2. Its sources v76-v78 (CO2.16G, CO2.12G, "
             "CO2.unlabeled -> CO2.int + X1) and drain v79 are written as co2_glc12, co2_glc16 "
             "and co2_unl without the drain: the same free CO2.int labelling per experiment, "
             "without the scale that only the X1 total fixes.",
             "MIDs mmc2 (uncorrected, mol%), [1,2]Glc and [1,6]Glc. Tracer purities are not "
             "reported; Long et al. 2016's lots (99.7%, 99.2%) assumed.",
             f"Acetate yield from mmc2, sd {LONG2019_ACETATE_SD} inferred from mmc1's 95% "
             "intervals. Glucose uptake fixed at 100."]
            + (["Glucose excretion (v80): v1 and v80 carry a carbon-free marker NetGlc, "
                "whose drain glc_net is fixed at 100, so the net uptake v1 - v80 is 100."]
               if strain == "pfkA" else [])
            + (["Methylglyoxal pathway v80-v82 added. The third tracer experiment ([1]+[4,5,6]"
                "Glc) measured only GLP591, whose fragment formula is not given; it is left out."]
               if strain == "tpiA" else [])
            + (["No G6P fragments, as in the paper."] if strain == "pgm" else []),
            co2_int=True, xch_cap=1e5))
    return out


# ============================================================================


# ============================================================================
# Toya et al. 2010 (pyk and pgi batch cultures), via Maeda 2016 and Garcia Martin 2015
# ============================================================================

TOYA_DATASETS = {   # fit -> (Maeda 2016 sheet, Garcia Martin 2015 dataset)
    "pyk_5h": ("S1D", "pyk5h"), "pyk_6h": ("S1D", "pyk6h"), "pyk_7h": ("S1D", "pyk7h"),
    "pgi_16h": ("S1C", "pgi16h"), "pgi_21h": ("S1C", "pgi21h"), "pgi_23h": ("S1C", "pgi23h"),
}
TOYA_METABOLITES = {"3pg": "PGA", "dhap": "DHAP", "fdp": "FBP", "mal-L": "Mal", "pep": "PEP",
                    "pyr": "Pyr", "r5p": "R5P", "ru5p-D": "Ru5P", "s7p": "S7P"}
TOYA_RENAME = {"6PG": "PG6"}
TOYA_DECOMPOSITIONS = [{"reaction": "r5", **FBA},                                   # aldolase
                       {"reaction": "r16", "release": "aKG", "bound": "ICDH_AKG"},  # ICDH
                       {"reaction": "r27", "release": "Pyr", "bound": "ME_Pyr"}]    # malic enzyme
TOYA_SYMMETRIC = {"Suc", "Fum"}   # both orientations equally likely; the published maps keep one
TOYA_EXTERNAL = re.compile(r"(ex|^Glc|^Subs\w+)$")


def toya_reactions(rows):
    """[(id, substrates, products, flux, fixed)] from a Maeda 2016 S1 sheet; each side is
    [(name, atoms or '')]."""
    out = []
    for r in rows:
        if not r or not isinstance(r[0], str) or not re.fullmatch(r"r\d+", r[0]):
            continue
        rid, stoich, atoms, flux, kind = r[:5]
        sides = [[t.strip() for t in side.split("+")] for side in stoich.split("-->")]
        if str(atoms).strip() == "nd":
            maps = [[""] * len(side) for side in sides]
        else:
            maps = [[t.strip().lower() for t in side.split("+")] for side in atoms.split("-->")]
        if [len(x) for x in sides] != [len(x) for x in maps]:
            raise ValueError(f"{rid}: {stoich} does not match {atoms}")
        subs, prods = ([(TOYA_RENAME.get(n, n), a) for n, a in zip(names, m)]
                       for names, m in zip(sides, maps))
        out.append((rid, subs, prods, float(flux), kind.strip() == "fixed"))
    return out


def transitions(subs, prods):
    """{(product, position): (substrate, position)} of a reaction's atom map."""
    where = {c: (n, i) for n, a in subs for i, c in enumerate(a)}
    return {(n, i): where[c] for n, a in prods for i, c in enumerate(a)}


def toya_network(rows):
    """Network with every forward/backward pair of the published model merged into one
    reversible reaction (named after the forward one), its fluxes as net and exchange.
    Succinate and fumarate are symmetric here, unlike in the published atom maps."""
    rxns = toya_reactions(rows)
    by_id = {r[0]: r for r in rxns}
    partner = {}
    for i, (rx, sx, px, _, _) in enumerate(rxns):
        for ry, sy, py, _, _ in rxns[i + 1:]:
            if (rx in partner or ry in partner or sorted(n for n, _ in sx) != sorted(n for n, _ in py)
                    or sorted(n for n, _ in px) != sorted(n for n, _ in sy)):
                continue
            tx = transitions(sx, px)
            if tx == {v: k for k, v in transitions(sy, py).items()}:
                partner[rx], partner[ry] = ry, rx
    network, initial, fixed, pairs = [], {}, {}, []
    for rid, subs, prods, flux, is_fixed in rxns:
        if rid in partner and int(partner[rid][1:]) < int(rid[1:]):
            continue
        term = lambda side: [(1.0, n, [a, a[::-1]] if a and n in TOYA_SYMMETRIC else [a] if a
                              else []) for n, a in side]
        rev = rid in partner
        network.append(lc.reaction(rid, lc.equation_text(term(subs), term(prods), rev), rev))
        if rev:
            back = by_id[partner[rid]][3]
            initial[rid] = {"net": flux - back, "xch": min(flux, back)}
            pairs.append(f"{rid}/{partner[rid]}")
        else:
            initial[rid] = {"net": flux}
        if is_fixed:
            fixed[rid] = flux
    return network, initial, fixed, pairs


def imbalances(network, initial, tol=1e-3):
    """Steady-state imbalances of the published net fluxes over internal species."""
    acc = Counter()
    for r in network:
        subs, prods, _ = lc.parse_equation(r["equation"])
        v = initial[r["id"]]["net"]
        for c, n, _ in subs:
            acc[n] -= c * v
        for c, n, _ in prods:
            acc[n] += c * v
    return {n: round(x, 4) for n, x in acc.items()
            if abs(x) > tol and not TOYA_EXTERNAL.search(n)}


def gams_table(text):
    """{row: [values]} of a GAMS 'Table' block."""
    rows = {}
    for line in text.splitlines()[2:]:
        parts = line.split()
        if len(parts) > 1:
            rows[parts[0]] = [float(x) for x in parts[1:]]
    return rows


def toya_mids(archive, datasets):
    """{dataset: {GAMS file: text}} for the MID files, read in one pass over the archive."""
    want = {f"GAMSfiles/{d}/{f}": (d, f) for d in datasets
            for f in ("GCMSout.txt", "GCMSerr.txt", "Source_Labeling.txt", "frag_carbon_numbers.txt")}
    out = {d: {} for d in datasets}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.name in want and member.isfile():
                d, f = want[member.name]
                out[d][f] = io.TextIOWrapper(tar.extractfile(member)).read()
    missing = [k for k, (d, f) in want.items() if f not in out[d]]
    if missing:
        raise ValueError(f"not in the archive: {missing}")
    return out


def toya2010():
    print("toya2010")
    raw = LIT / "toya2010" / "raw"
    wb = {sheet: lc.sheet_rows(raw / "maeda2016_mmc1.xlsx", sheet)
          for sheet in {s for s, _ in TOYA_DATASETS.values()}}
    files = toya_mids(raw / "garciamartin2015_s004.gz", [d for _, d in TOYA_DATASETS.values()])
    for fit, (sheet, ds) in TOYA_DATASETS.items():
        network, initial, fixed, pairs = toya_network(wb[sheet])
        imb = imbalances(network, initial)   # Maeda's rounded values; INCA projects them
        label = files[ds]["Source_Labeling.txt"]
        for pos, frac in (("1", 0.5), ("2", 0.2), ("3", 0.2)):   # [1]: 30% + 20% [U]; [2]: 20%
            m = re.search(rf"f\.fx\('glc_D_e_{pos}','1'\)=([\d.]+);", label)
            if not m or abs(float(m.group(1)) - frac) > 1e-9:
                raise ValueError(f"{ds}: glucose labelling is not 50:30:20 unlabelled:[1]:[U]")
        sizes = {k: int(v) for k, v in re.findall(r"ncarbonsf\('([^']+)'\)=(\d+);",
                                                    files[ds]["frag_carbon_numbers.txt"])}
        mid = gams_table(files[ds]["GCMSout.txt"])
        sd = gams_table(files[ds]["GCMSerr.txt"])
        if set(mid) != set(TOYA_METABOLITES):
            raise ValueError(f"{ds}: measured {sorted(mid)}")
        ms = []
        for frag, met in TOYA_METABOLITES.items():
            n = sizes[frag] + 1
            vals, sds = mid[frag][:n], sd[frag][:n]
            if any(mid[frag][n:]) or abs(sum(vals) - 1) > 0.01:
                raise ValueError(f"{ds} {frag}: MID {mid[frag]}")
            ms.append({"id": met, "fragment": frag, "metabolite": met,
                       "atoms": list(range(1, n)), "formula": None, "more": None,
                       "mid": vals, "sd": sds})
            if min(sds) <= 0:
                raise ValueError(f"{ds} {frag}: zero SD {sds}")
        exp = {"id": ds, "label": f"Toya 2010 {ds}: 50% unlabelled, 30% [1-13C], 20% [U-13C]glucose",
               "tracers": [lc.tracer("glc1", "Glc", [1], 0.3, 1.0),
                           lc.tracer("glcU", "Glc", [1, 2, 3, 4, 5, 6], 0.2, 1.0)],
               "ms": ms}
        notes = (f"Network, atom maps, fixed fluxes and initial fluxes: Maeda et al. 2016 sheet "
                 f"{sheet} (Toya 2010's model and fluxes). Forward/backward pairs merged into "
                 f"reversible reactions: {', '.join(pairs)}. Succinate and fumarate are made symmetric "
                 f"(the published atom maps keep one orientation). MIDs and SDs: Garcia Martin et al. "
                 f"2015 S1 Code, GAMSfiles/{ds} (Toya's CE-TOF-MS MIDs of free intracellular "
                 f"metabolites, natural-abundance corrected: fitted without natural isotopes "
                 f"and without G-values). SD: the published SD of each isotopologue (0.001-0.021). Tracer purity 1, as "
                 f"in the GAMS inputs. Drains fixed at the strain's published values for every "
                 f"time point. The published fluxes, used as initial values, do not balance exactly "
                 f"(imbalances {imb}); INCA projects them onto the steady state.")
        problem("toya2010", fit, f"Toya et al. 2010, {ds}", network,
                TOYA_DECOMPOSITIONS, [exp], fixed, [], initial,
                {"ssr": None, "source": f"Maeda 2016 {sheet}"}, notes,
                g_values=False, na_corrected=True)


# ============================================================================
# Park et al. 2016: the authors' FluxML model and replicate MIDs
# ============================================================================

PARK_NS = {"f": "http://www.13cflux.net/fluxml"}
PARK_COPY = re.compile(r"_(3|5050)$")          # the FluxML's per-tracer network copies
PARK_INPUTS = {"upt12", "upt3", "upt5050"}      # tracer pools into GLC, one per copy
# Symmetric halves the FluxML ties (equal net and exchange flux): merged into one reaction
# with the symmetric species written in both orientations. Succ and Fum are fully symmetric
# (INCA sym); PHPYR and Tyr have fixed ring atoms and are written as both orientations at
# half the coefficient, which INCA handles only for irreversible reactions.
PARK_MERGE = {"sucoas": ("sucoasA", "sucoasB", "Succ"), "fum": ("fumA", "fumB", "Fum"),
              "icl": ("iclA", "iclB", "Succ"), "PEP_PHPYR": ("PEP_PHPYRA", "PEP_PHPYRB", "PHPYR"),
              "PEP_Tyr": ("PEP_TyrA", "PEP_TyrB", "Tyr")}
PARK_MADE_IRREVERSIBLE = {"PEP_PHPYR", "PEP_Tyr", "OAA_LysA", "OAA_LysB"}
PARK_LYS = ("OAA_LysA", "OAA_LysB", "EX_OAA_Lys")
PARK_XCH_IRREVERSIBLE = 1e-6    # an exchange cap this small is written as irreversible
PARK_SHEETS = {"12_13C": ("glc12", "[1,2-13C2]glucose", [([1, 2], 1.0)]),
               "3_13C": ("glc3", "[3-13C1]glucose", [([3], 1.0)]),
               "5050_13C": ("glc5050", "50% [U-13C6]glucose", [([1, 2, 3, 4, 5, 6], 0.5)])}
PARK_DS1_COLUMN = {"12_13C": 17, "3_13C": 20, "5050_13C": 23}   # E. coli columns of Data Set 1
PARK_DS1_NAMES = {
    "G6P": "glucose-6-phosphate", "FBP": "fructose-1,6-bisphosphate",
    "DHAP": "dihydroxyacetone phosphate", "GAM6P": "D-glucosamine-1/6-phosphate",
    "ACGAM1P": "N-acetyl-glucosamine-1/6-phosphate", "GLYC3P": "sn-glycerol-3-phosphate",
    "PGA": "3-phosphoglycerate", "PYR": "pyruvate", "PEP": "phosphoenolpyruvate",
    "OGA": "α-ketoglutarate", "MAL": "malate", "m6PG": "6-phospho-D-gluconate",
    "R5P": "ribose-5-phosphate", "X5P": "xylulose-5-phosphate",
    "S7P": "sedoheptulose-7-phosphate", "Asp": "aspartate", "Thr": "threonine",
    "Asn": "asparagine", "CBASP": "N-carbamoyl-L-aspartate", "UMP": "uridine monophosphate",
    "dTTP": "deoxythymidine triphosphate", "Ala": "alanine", "Val": "valine",
    "AKV": "α-keto-isovalerate", "IPPM": "2-isopropylmalic acid",
    "PRPP": "5-phosphoribosyl-1-pyrophosphate",
    "AICAR": "aminoimidazole carboxamide ribonucleotide", "Tyr": "tyrosine",
    "Trp": "tryptophan", "SKM": "shikimate(-3-phosphate)", "Glu": "glutamate",
    "Pro": "proline", "Gln": "glutamine", "Ser": "serine", "Gly": "glycine",
    "Met": "methionine", "ATP": "adenosine triphosphate", "AcGlu": "N-acetyl-glutamate",
    "PSer": "3-phospho-serine", "ORN": "ornithine", "CITRL": "citrulline",
    "AcCoA": "acetyl-group in acetyl-CoA**"}     # BPG and SBP are fitted but not in Data Set 1
# Supplementary Table 1 rows (E. coli columns) and the model reactions they report; a
# symmetric pair is reported as its total. PGM has no model reaction (eno is 3PG -> PEP).
PARK_SI_FLUXES = {
    "Glc Uptake": ["upt"], "PGI": ["pgi"], "PFK": ["pfk"], "FBA": ["fba"], "TPI": ["tpi"],
    "GAPD": ["gapd"], "PGK": ["pgk"], "ENO": ["eno"], "PYK": ["pyk"], "G6PDH": ["g6pdh"],
    "GND": ["gnd"], "EDD, EDA": ["eda"], "RPI": ["rpi"], "RPE": ["rpe"], "TKT1": ["tkt1"],
    "TAL": ["tal"], "TKT2": ["tkt2"], "PDH": ["pdh"], "CS": ["cs"], "IDH": ["icdh"],
    "AKGDH": ["akgdh"], "SUCOAS": ["sucoas"], "SUCD": ["sucd"], "FUM": ["fum"],
    "MDH": ["mdh"], "ME": ["me"], "PPC": ["ppc"], "Glyoxylate shunt": ["icl", "mals"]}
# Supplementary Table 1 effluxes and the fixed model drains they report (the flux scale)
PARK_SI_EFFLUX = {
    "EX_AC": ["EX_AC", "EX_AC_AcetAld"], "EX_G6P": ["EX_G6P"], "EX_F6P": ["EX_F6P_ACGAM1P"],
    "EX_DHAP_GLYC3P": ["EX_DHAP_GLYC3P"], "EX_Asn": ["EX_OAA_Asn"], "EX_Asp": ["EX_OAA_Asp"],
    "EX_Gly": ["EX_OAA_Gly"], "EX_Ile": ["EX_OAA_Ile"], "EX_Lys": ["EX_OAA_Lys"],
    "EX_Met": ["EX_OAA_Met"], "EX_Thr": ["EX_OAA_Thr"], "EX_Pyrimidine": ["EX_OAA_UMP"],
    "EX_dTMP": ["EX_OAA_dTTP"], "EX_Arg": ["EX_OGA_Arg"], "EX_Gln": ["EX_OGA_Gln"],
    "EX_Glu": ["EX_OGA_Glu"], "EX_Pro": ["EX_OGA_Pro"], "EX_Phe": ["EX_PEP_Phe"],
    "EX_Trp": ["EX_PEP_Trp"], "EX_Tyr": ["EX_PEP_Tyr"], "EX_Cys": ["EX_PGA_Cys"],
    "EX_Ser": ["EX_PGA_Ser"], "EX_Ala": ["EX_PYR_Ala"], "EX_Leu": ["EX_PYR_Leu"],
    "EX_Val": ["EX_PYR_Val"], "EX_ATP": ["EX_R5P_ATP"], "EX_His": ["EX_R5P_His"]}
PARK_DECOMPOSITIONS = [{"reaction": "fba", "release": "DHAP", "bound": "FBA_DHAP"},
                       {"reaction": "icdh", "release": "OGA", "bound": "ICDH_AKG"},
                       {"reaction": "me", "release": "PYR", "bound": "ME_Pyr"}]


def park_fluxml(path):
    """Base-copy reactions {id: (substrates, products)} as [(pool, cfg)], and the textual
    net and exchange constraints of the FluxML, as lists of 'lhs = rhs'."""
    root = ET.parse(path).getroot()
    rxns = {}
    for r in root.iterfind(".//f:reaction", PARK_NS):
        rid = r.get("id")
        if PARK_COPY.search(rid):
            continue
        side = lambda tag: [(e.get("id"), e.get("cfg")) for e in r.iterfind(f"f:{tag}", PARK_NS)]
        rxns[rid] = (side("reduct"), side("rproduct"))
    cons = root.find(".//f:constraints", PARK_NS)
    out = {}
    for kind in ("net", "xch"):
        text = cons.find(f"f:{kind}/f:textual", PARK_NS).text
        eqs = [" ".join(s.split()) for s in text.split(";")]
        out[kind] = [e for e in eqs if e and not PARK_COPY.search(e.split("=")[0].strip())]
    return rxns, out


def park_inequalities(rows):
    """{reaction: [lb, ub]} from an inequality sheet ('R <= v', 'v <= R'), and the rows on
    linear combinations, which INCA cannot bound."""
    bounds, combos = {}, []
    for r in rows:
        if r[0] is None:
            continue
        op = str(r[1]).replace("&lt;", "<").replace("&gt;", ">")
        if op != "<=":
            raise ValueError(f"inequality {r}")
        lhs, rhs = r[0], r[2]
        if isinstance(lhs, str) and isinstance(rhs, (int, float)):
            name, k, val = lhs.strip(), 1, float(rhs)
        elif isinstance(rhs, str) and isinstance(lhs, (int, float)):
            name, k, val = rhs.strip(), 0, float(lhs)
        else:
            raise ValueError(f"inequality {r}")
        if re.search(r"[-+]", name):
            combos.append(f"{lhs} <= {rhs}")
            continue
        bounds.setdefault(name, [None, None])[k] = val
    return bounds, combos


def park_relabel(subs, prods):
    """Terms with each reaction's atoms renamed a, b, c, ... in order of appearance."""
    letters = {}
    for _, cfg in subs:
        for c in cfg:
            letters.setdefault(c, "abcdefghijklmnopqrstuvwxyz"[len(letters)])
    term = lambda side: [(1.0, n, ["".join(letters[c] for c in cfg)] if cfg else [])
                         for n, cfg in side]
    return term(subs), term(prods)


def park_merge(a, b, sym):
    """One reaction from tied halves a and b: b's form of `sym`, in a's atom names."""
    (sa, pa), (sb, pb) = a, b
    if [n for _, n, _ in sa] != [n for _, n, _ in sb] or [n for _, n, _ in pa] != [n for _, n, _ in pb]:
        raise ValueError(f"halves differ in species: {a} / {b}")
    rename = {}
    for (_, n, fa), (_, _, fb) in zip(sa + pa, sb + pb):
        if n != sym and fa:
            rename.update(zip(fb[0], fa[0]))
    out = []
    for side_a, side_b in ((sa, sb), (pa, pb)):
        terms = []
        for (c, n, fa), (_, _, fb) in zip(side_a, side_b):
            if n == sym:
                other = "".join(rename[x] for x in fb[0])
                if sorted(other) != sorted(fa[0]) or other == fa[0]:
                    raise ValueError(f"{sym}: forms {fa[0]} and {other} are not two orientations")
                fa = [fa[0], other]
            terms.append((c, n, fa))
        out.append(terms)
    return out


def park_sheet_mids(path):
    """{sheet: {metabolite: (mean MID, sd)}}: the replicate mean and the authors' sd, the
    replicate sd raised to the square root of a tenth of the mean variance over all sheets
    (ecoli_script.m; Data Set 1 footnote)."""
    reps = {}
    for sheet in PARK_SHEETS:
        cur = None
        for r in lc.sheet_rows(path, sheet):
            vals = [float(x) for x in r[1:] if isinstance(x, (int, float))]
            if r[0]:
                cur = PARK_COPY.sub("", str(r[0]).strip())
                reps.setdefault(sheet, {})[cur] = []
            reps[sheet][cur].append(vals)
    var = {s: {m: [statistics.variance(v) for v in rows] for m, rows in d.items()}
           for s, d in reps.items()}
    every = [x for d in var.values() for v in d.values() for x in v]
    floor = 0.1 * sum(every) / len(every)
    out = {s: {m: ([statistics.fmean(v) for v in rows],
                   [math.sqrt(max(x, floor)) for x in var[s][m]])
               for m, rows in d.items()} for s, d in reps.items()}
    return out, math.sqrt(floor), len(every)


def park_check_data_set_1(mids, path):
    """Means and sds against Supplementary Data Set 1 (printed to ~3 decimals)."""
    rows = lc.sheet_rows(path)
    blocks, cur = {}, None
    for r in rows[4:]:
        if r[0] and r[1] is None:
            break
        if r[0]:
            cur = r[0]
        blocks.setdefault(cur, []).append(r)
    worst, skipped, ssr, n = 0.0, [], 0.0, 0
    for sheet, col in PARK_DS1_COLUMN.items():
        for met, (mean, sd) in mids[sheet].items():
            name = PARK_DS1_NAMES.get(met)
            rr = [x for x in blocks.get(name, []) if x[col] is not None]
            if not rr:
                skipped.append(f"{sheet}/{met}")
                continue
            meas, sim, dsd = ([float(x[col + k]) for x in rr] for k in range(3))
            if sheet == "12_13C" and met == "ATP" and meas[2] == 0 == sim[2]:
                # Data Set 1 prints an extra M+2 = 0 row for ATP ([1,2]Glc) and drops M+10
                meas, sim, dsd = (v[:2] + v[3:] for v in (meas, sim, dsd))
                mean, sd = mean[:-1], sd[:-1]
            if len(meas) != len(mean):
                raise ValueError(f"Data Set 1 {sheet}/{met}: {len(meas)} isotopologues")
            d = max(max(abs(x - y) for x, y in zip(meas, mean)),
                    max(abs(x - y) for x, y in zip(dsd, sd)))
            worst = max(worst, d)
            ssr += sum(((x - y) / s) ** 2 for x, y, s in zip(meas, sim, dsd))
            n += len(meas)
    if worst > 1e-3:
        raise ValueError(f"MIDs or sds differ from Data Set 1 by {worst}")
    return worst, skipped, ssr, n


def park_si_table1(text):
    """{model reaction: {net, net_lb, net_ub, xch, xch_lb, xch_ub}} (E. coli columns, the
    paper's flux units) and {efflux: value} from Supplementary Table 1. The table is printed
    over a page break that repeats some rows; the later copy is kept (the first copy of
    SUCOAS carries the page number)."""
    start = text.index("Supplementary Table 1.")
    body = text[start:text.index("Supplementary Table 2.")]
    rows, efflux, cur = {}, {}, None
    num = lambda s: None if s == "-" else float(s)
    for line in body.splitlines():
        tok = line.split()
        kinds = [i for i, s in enumerate(tok) if s in ("net", "xch", "for", "rev")]
        if not kinds:
            continue
        i = kinds[0]
        name = " ".join(tok[:i])
        if name:
            cur = name
        if tok[i] not in ("net", "xch"):
            continue
        if cur in PARK_SI_EFFLUX and tok[i] == "net":
            efflux[cur] = num(tok[-1])
        elif cur in PARK_SI_FLUXES:
            rows[(cur, tok[i])] = [num(s) for s in tok[-3:]]
    out = {}
    for (name, kind), (best, lb, ub) in rows.items():
        if best is None:
            continue
        for rid in PARK_SI_FLUXES[name]:
            e = out.setdefault(rid, {})
            e[kind] = best
            if lb is not None and ub is not None:
                if not lb <= best <= ub:
                    raise ValueError(f"SI Table 1 {name} {kind}: {best} outside [{lb}, {ub}]")
                e[f"{kind}_lb"], e[f"{kind}_ub"] = lb, ub
    missing = sorted(set(PARK_SI_FLUXES) - {n for n, _ in rows})
    if missing or set(efflux) != set(PARK_SI_EFFLUX):
        raise ValueError(f"SI Table 1: missing {missing}, effluxes {sorted(efflux)}")
    return out, efflux


def park2016():
    print("park2016")
    raw = LIT / "park2016" / "raw"
    rxns, cons = park_fluxml(raw / "ecoli.xml")

    # constraints: fixed drains, tied halves, irreversible reactions, flux bounds
    fixed_all, ties = {}, set()
    for e in cons["net"]:
        lhs, rhs = (s.strip() for s in e.split("="))
        if re.fullmatch(r"[\d.eE+\- ]+", rhs):
            fixed_all[lhs] = sum(float(x) for x in rhs.split("+"))
        else:
            ties.add(frozenset((lhs, rhs)))
    xch_zero = set()
    for e in cons["xch"]:
        lhs, rhs = (s.strip() for s in e.split("="))
        if rhs == "0":
            xch_zero.add(lhs)
        elif frozenset((lhs, rhs)) not in ties:
            raise ValueError(f"exchange constraint {e} has no net counterpart")
    pairs = {frozenset(v[:2]) for v in PARK_MERGE.values()} | {frozenset(PARK_LYS[:2])}
    if ties != pairs:
        raise ValueError(f"tied reactions {ties} are not the expected symmetric halves")
    net_b, net_combos = park_inequalities(lc.sheet_rows(raw / "ecoli_mea.xlsx", "net"))
    xch_b, xch_combos = park_inequalities(lc.sheet_rows(raw / "ecoli_mea.xlsx", "xch"))
    if xch_combos or any(lb is not None for lb, _ in xch_b.values()):
        raise ValueError("exchange sheet has lower bounds or combinations")
    fmea = lc.sheet_rows(raw / "ecoli_mea.xlsx", "fmea")
    if len(fmea) != 1 or fmea[0][0] != "upt":
        raise ValueError(f"flux measurements {fmea}")
    upt_value, upt_var = float(fmea[0][1]), float(fmea[0][2])

    # network: base copy, symmetric halves merged, zero drains dropped
    zero = sorted(r for r, v in fixed_all.items() if v == 0)
    half = {a: k for k, (a, b, _) in PARK_MERGE.items()} | {b: None for _, b, _ in PARK_MERGE.values()}
    network, bounds, kept = [], {}, []
    for rid, (subs, prods) in rxns.items():
        if rid in PARK_INPUTS or rid in zero or half.get(rid, rid) is None:
            continue
        name = half.get(rid, rid)
        if rid.startswith("EX_"):
            if prods or len(subs) != 1:
                raise ValueError(f"{rid}: not a drain")
            terms = ([(1.0, subs[0][0], [])], [(1.0, f"{subs[0][0]}.out", [])])
        else:
            terms = park_relabel(subs, prods)
        if name != rid:
            a, b, sym = PARK_MERGE[name]
            terms = park_merge(terms, park_relabel(*rxns[b]), sym)
        cap = xch_b.get(rid, [None, None])[1]
        k = 2.0 if name != rid else 1.0          # a merged reaction carries both halves
        rev = not (rid.startswith("EX_") or rid == "IN_CO2" or rid in xch_zero
                   or (cap is not None and cap <= PARK_XCH_IRREVERSIBLE)
                   or name in PARK_MADE_IRREVERSIBLE)
        if (not rev and cap is not None and cap <= PARK_XCH_IRREVERSIBLE
                and name not in PARK_MADE_IRREVERSIBLE):
            kept.append(name)
        if rev and cap is None:
            raise ValueError(f"{rid}: reversible without an exchange bound")
        network.append(lc.reaction(name, lc.equation_text(*terms, rev), rev))
        nb = net_b.get(rid)
        b = {}
        if nb:
            b["net"] = [None if x is None else k * x for x in nb]
        if rev:
            b["xch"] = k * cap
        if b:
            bounds[name] = b
    ids = {r["id"] for r in network}
    unknown = sorted((set(net_b) | set(xch_b)) - set(rxns))
    if unknown:
        raise ValueError(f"bounds on unknown reactions {unknown}")

    # fixed fluxes: the nonzero drains; lysine's two halves at half the lysine drain each
    fixed = {r: v for r, v in fixed_all.items() if v != 0}
    lys = fixed.pop(PARK_LYS[2])
    fixed[PARK_LYS[0]] = fixed[PARK_LYS[1]] = lys / 2
    measured = [{"reaction": "upt", "value": upt_value, "sd": math.sqrt(upt_var)}]

    # MIDs and the authors' sds
    mids, sd_floor, n_iso = park_sheet_mids(raw / "ecoli_mea.xlsx")
    worst, skipped, ds1_ssr, ds1_n = park_check_data_set_1(mids, raw / "data_set_1.xlsx")
    experiments = []
    for sheet, (eid, label, tracers) in PARK_SHEETS.items():
        ms = []
        for met, (mean, sd) in mids[sheet].items():
            ms.append({"id": met, "fragment": met, "metabolite": met,
                       "atoms": list(range(1, len(mean))), "formula": None, "more": None,
                       "mid": mean, "sd": sd})
        experiments.append({
            "id": eid, "label": f"Park 2016 E. coli, {label}",
            "tracers": [lc.tracer(f"{eid}_{j}", "GLC", atoms, frac, 1.0)
                        for j, (atoms, frac) in enumerate(tracers, start=1)],
            "ms": ms})

    # published fluxes: SI Table 1 in the paper's units, divided by the scale of the drains
    si, efflux = park_si_table1(lc.pdf_text(raw / "si.pdf"))
    model = {k: sum(fixed_all[r] for r in v) for k, v in PARK_SI_EFFLUX.items()}
    scale = sum(efflux.values()) / sum(model.values())
    off = {k: round(efflux[k] - scale * model[k], 3) for k in model
           if abs(efflux[k] - scale * model[k]) > 0.05 + 0.002 * efflux[k]}   # rounding
    if off:
        raise ValueError(f"SI effluxes not one multiple ({scale:.2f}) of the drains: {off}")
    initial = {rid: {k: v / scale for k, v in e.items()} for rid, e in si.items()}
    for rid, e in initial.items():
        if rid not in ids:
            raise ValueError(f"SI Table 1 reaction {rid} not in the network")
        for k in ("xch", "xch_lb", "xch_ub"):
            if k in e:
                e[k] = min(e[k], XCH_CAP)

    unique_mets = len({m for e in experiments for m in (d["metabolite"] for d in e["ms"])})
    notes = (
        f"The authors' model: network, carbon maps and flux equalities from the FluxML "
        f"(github.com/PrincetonUniversity/flux-ratio-based-gibbs-energy ecoli/ecoli.xml, one of "
        f"its three identical per-tracer copies), flux bounds and the uptake measurement from "
        f"ecoli_mea.xlsx (sheets net, xch, fmea), MIDs from its sheets 12_13C, 3_13C and "
        f"5050_13C ({n_iso} isotopologues of {unique_mets} metabolites; LC-MS of whole "
        f"metabolites, corrected for natural 13C and tracer impurity: fitted without natural "
        f"isotopes or G-values; tracers pure). SD: the authors' error model "
        f"(ecoli_script.m), each isotopologue's replicate SD raised to sqrt(0.1 x mean "
        f"replicate variance) = {sd_floor:.6f}; means and SDs agree with Supplementary Data "
        f"Set 1 to {worst:.1e} (not in Data Set 1: {', '.join(skipped)}; Data Set 1's ATP "
        f"[1,2]Glc block has an extra M+2 = 0 row). Fluxes in the authors' units (glucose "
        f"uptake measured as 1 +- 0.2, bounded to [0.7, 1.7]). Symmetric halves merged "
        f"(net and exchange doubled): "
        + ", ".join(f"{k} = {a} + {b}" for k, (a, b, _) in PARK_MERGE.items())
        + f". Lysine synthesis keeps its two carbon maps ({PARK_LYS[0]}, {PARK_LYS[1]}), "
        f"each fixed at half the lysine drain ({lys / 2:.6g}), which the FluxML's equal-flux "
        f"constraint implies. Made irreversible: PEP_PHPYR, PEP_Tyr (the authors cap their "
        f"exchange at 2 x 50; INCA cannot write a reversible reaction whose product has a "
        f"symmetry with fixed atoms) and the lysine halves (exchange <= 0.1 each), and "
        f"reactions whose exchange cap is <= {PARK_XCH_IRREVERSIBLE:g}: "
        + ", ".join(kept)
        + f". Drains fixed at zero are left out: {', '.join(zero)}. Net-flux bounds of the "
        f"net sheet are kept; INCA bounds forward and backward fluxes, so a reversible "
        f"reaction with exchange cap X and net bounds [lb, ub] gets v_f <= X + max(ub, 0), "
        f"v_b <= X + max(-lb, 0), with lb = 0 where the net sheet gives none (every such "
        f"reaction runs forward in the published fit). Not expressible and dropped: "
        f"{'; '.join(net_combos)} (net CO2 release; checked after the fit). Published fluxes: "
        f"Supplementary Table 1 divided by {scale:.3f}, the ratio of its effluxes to the "
        f"fixed drains (every efflux agrees within its rounding). Data Set 1's best-fit MIDs "
        f"give SSR {ds1_ssr:.1f} over its {ds1_n} isotopologues.")
    problem("park2016", "ecoli", "Park et al. 2016, E. coli", network, PARK_DECOMPOSITIONS,
            experiments, fixed, measured, initial,
            {"ssr": None, "source": "Park 2016 Supplementary Table 1",
             "flux_scale": scale, "ssr_data_set_1": ds1_ssr, "n_data_set_1": ds1_n},
            notes, g_values=False, na_corrected=True, bounds=bounds)


def main():
    lc.check_fragments()
    l13 = leighty2013()
    leighty2012(l13["networks"]["lumped"])
    gonzalez2017()
    long2016()
    long2019()
    toya2010()
    park2016()


if __name__ == "__main__":
    main()
