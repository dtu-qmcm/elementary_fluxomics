#!/usr/bin/env python3
"""
Build the Crown et al. (2015) E. coli network and flux maps for freeflux.

Inputs (PMC5845449 supplements, in this directory):
  NIHMS940978-supplement-Supplement_4.docx  Table S1, network with atom transitions.
      Arrows are Symbol-font characters: F0AE (->) irreversible, F0AB (<=>) reversible.
  NIHMS940978-supplement-Supplement_1.xlsx  Table S4, best fit and 95% CI of net fluxes,
      exchange fluxes and G-values for the 14 single-tracer fits and the COMPLETE-MFA fit.

Outputs, in models/ecoli_crown2015/:
  reactions.tsv   freeflux reaction file: Table S1 with succinate's symmetry written as two
                  half reactions (see SPLIT_SYMMETRIC) and v71 rewritten (see CO2_DILUTION)
  fluxes.csv      per (fit, reactions.tsv reaction): net and exchange flux with 95% CI,
                  and the forward/backward fluxes to give freeflux (v_f, v_b). A half
                  reaction carries half the values of its Table S1 reaction
                  (table_s1_reaction). Where Table S4 gives the best exchange flux as
                  '>1000' or 'Inf', exch is 1000 or inf and exch_censored is True; a
                  simulation must cap these
  g_values.csv    per (fit, data set, amino acid): G-value with 95% CI, the fraction of
                  the amino acid made from labelled glucose (the rest is unlabelled
                  biomass from the inoculum)
  reactions_elementary.tsv
                  proposal: reactions.tsv with fructose-bisphosphate aldolase (v4),
                  isocitrate dehydrogenase (v23) and the two malic enzymes (v31, v32)
                  written as the elementary steps of their ordered mechanisms, through
                  enzyme-bound carbon pools (see ELEMENTARY)

Metabolites are renamed where freeflux's parser would misread them: a leading digit is
taken as a stoichiometric coefficient (3PG -> 3 x PG) and names may only hold word
characters and dots. See RENAME.

Run: uv run python data_sources/crown2015/build_crown_model.py
"""

import math
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
NETWORK_DOCX = SCRIPT_DIR / "NIHMS940978-supplement-Supplement_4.docx"
FLUX_XLSX = SCRIPT_DIR / "NIHMS940978-supplement-Supplement_1.xlsx"
MODEL_DIR = PROJECT_DIR / "models" / "ecoli_crown2015"

sys.path.insert(0, str(SCRIPT_DIR))
from parse_crown_mdvs import TRACERS  # noqa: E402

RENAME = {"3PG": "PG3", "6PG": "PG6", "TK-C2": "TK_C2", "TA-C3": "TA_C3",
          "LL-DAP": "LLDAP", "ATP:ext": "ATP.ext"}
# v71 dilutes intracellular CO2 with unlabelled CO2:
#   CO2.unlabeled (a) + CO2 (b) -> CO2 (a) + CO2.out (b)
# freeflux nets a metabolite on both sides of a reaction to +1, so it is rewritten as
#   CO2.unlabeled (a) -> 0 CO2 (a)
# CO2 keeps a net coefficient of 0 and CO2.unlabeled stays a boundary substrate (natural
# labelling), while freeflux's EMU balance, whose diagonal sums all forming fluxes, still
# sees an unlabelled CO2 inflow of v71. CO2.out was a boundary product, in no balance.
CO2_DILUTION = ("v71", [(1.0, "CO2.unlabeled", ["a"])], [(0.0, "CO2", ["a"])])
# freeflux merges a symmetric metabolite's equivalent EMUs (Suc_3 into Suc_2) but leaves
# the dropped one inside convolutions. Reversed isocitrate lyase (v29) builds ICit from
# Glyox + Suc, so its decomposition asks for (Glyox, Suc_3), which is never computed, and
# simulation fails. Succinate's symmetry is therefore written out: each reaction with
# Suc (½ x + ½ y) becomes <id>a with Suc (x) and <id>b with Suc (y), each carrying half
# the flux. freeflux takes a metabolite as symmetric if any reaction writes it so, hence
# every such reaction is split. Fum and LL-DAP keep freeflux's notation: they never
# react together with another molecule, so their EMUs never appear in a convolution.
SPLIT_SYMMETRIC = "Suc"
ARROWS = {"F0AE": False, "F0AB": True}  # Symbol-font char -> reversible

COMPLETE_MFA = "complete_mfa"
FIT_IDS = {label: tracer_id for tracer_id, label, *_ in TRACERS}
FIT_IDS["COMPLETE-MFA"] = COMPLETE_MFA
# Table S4 labels G-values "data set #k". In the single-tracer fits, k follows the column
# order, but the COMPLETE-MFA column numbers five data sets differently: its #1-#3 are
# [4,5,6], [1,2] and [2,3]Glc, and #5/#6 are [1]+[U] (1:1) and [1]+[4,5,6] (1:1). Two
# independent checks agree: each experiment's own-fit G-values are closest to that set
# (check_complete_mfa_g), and forward simulation with the COMPLETE-MFA fluxes fits each
# experiment best with it, matching its SSR contribution in Table 3.
COMPLETE_MFA_DATASETS = ["glc_456", "glc_12", "glc_23", "glc_23456", "glc_1_U_1to1",
                         "glc_1_456_1to1", "glc_1_U_4to1", "glc_U20", "glc_1", "glc_2",
                         "glc_3", "glc_4", "glc_5", "glc_6"]

# Crown 2015 Table 3: minimised SSR of each fit. Matching them confirms which Table S4
# column holds which fit. (The scaled exchange fluxes quoted in section 3.3 do not match
# Table S4 for 6 of 9 reactions, so they are not used as a check.)
PAPER_SSR = {"glc_12": 11, "glc_23": 8, "glc_456": 32, "glc_23456": 31,
             "glc_1_456_1to1": 11, "glc_1_U_1to1": 10, "glc_1_U_4to1": 33, "glc_U20": 54,
             "glc_1": 6, "glc_2": 8, "glc_3": 5, "glc_4": 15, "glc_5": 14, "glc_6": 13,
             COMPLETE_MFA: 690}
# Proposal: ordered mechanisms as elementary steps through enzyme-bound carbon pools, like
# FBA1/FBA2 (FBA_dhap) and Crown's own TK_C2/TA_C3. A bound pool is written only where a
# carbon-carrying species binds or leaves while other carbon stays on the enzyme. Cofactor
# binding (NAD(P)+, CoA: no tracked carbon) and the chemistry in between are lumped into the
# step; the reduced cofactor goes with the step that ends the cycle. Per lumped reaction:
# (step id, substrates, products, reversible), in Table S1 notation. Sources in the README.
ELEMENTARY = {
    # Fructose-bisphosphate aldolase: FBP binds; cleavage releases GAP while the DHAP half
    # stays bound (Schiff base in class I, Zn2+-bound enediolate in class II aldolases, such as
    # E. coli FbaA) and leaves in a second step. As FBA1/FBA2 (FBA_dhap) in the glycolysis
    # models and FBA_DHAP in the literature networks.
    "v4": [("v4_1", "FBP (abcdef)", "FBA_DHAP (cba) + GAP (def)", True),
           ("v4_2", "FBA_DHAP (abc)", "DHAP (abc)", True)],
    # Citrate synthase (v21) and 2-oxoglutarate dehydrogenase (v24) stay lumped: each has an
    # irreversible chemical step, so their bound pools cannot change steady-state labelling.
    # Isocitrate dehydrogenase: NADP+ and isocitrate bind (NADP+ first, or random); oxidation
    # to oxalosuccinate and decarboxylation; CO2 leaves first, then 2-oxoglutarate, then NADPH.
    "v23": [("v23_1", "ICit (abcdef)", "ICDH_AKG (abcde) + CO2 (f)", True),
            ("v23_2", "ICDH_AKG (abcde)", "AKG (abcde) + NADPH", True)],
    # Malic enzymes, MaeB (NADP, v31) and MaeA (NAD, v32): NAD(P)+ binds first, then malate;
    # CO2 leaves first, then pyruvate, then NAD(P)H. Both steps reversible, although Table S1
    # has v31/v32 irreversible: the lumped reaction is the limit with no backward v3x_1.
    "v31": [("v31_1", "Mal (abcd)", "MaeB_Pyr (abc) + CO2 (d)", True),
            ("v31_2", "MaeB_Pyr (abc)", "Pyr (abc) + NADPH", True)],
    "v32": [("v32_1", "Mal (abcd)", "MaeA_Pyr (abc) + CO2 (d)", True),
            ("v32_2", "MaeA_Pyr (abc)", "Pyr (abc) + NADH", True)],
}
BOUND_POOLS = {"FBA_DHAP", "ICDH_AKG", "MaeB_Pyr", "MaeA_Pyr"}
BALANCE_TOL = 0.02  # Table S4 gives ~6 significant figures
NAME_RE = re.compile(r"^[A-Za-z_][.\w]*$")  # what freeflux's reaction regex can read
TERM_RE = re.compile(r"^(?:(½|\d+(?:\.\d+)?)\s+)?([^\s(]+)\s*(?:\(([a-z,]+)\))?$")


# ---------------------------------------------------------------- Table S1 (network)

def docx_rows(path):
    """Rows of the docx table as lists of cell strings; Symbol arrows become [SYM:xxxx]."""
    xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf8")
    rows = []
    for row in re.findall(r"<w:tr[ >].*?</w:tr>", xml, re.S):
        cells = []
        for cell in re.findall(r"<w:tc>.*?</w:tc>", row, re.S):
            parts = re.finditer(
                r'<w:t(?: [^>]*)?>([^<]*)</w:t>|<w:sym [^>]*w:char="([0-9A-F]+)"', cell)
            cells.append("".join(m.group(1) if m.group(1) is not None
                                 else f"[SYM:{m.group(2)}]" for m in parts).strip())
        rows.append(cells)
    return rows


def parse_side(text):
    """'2 NADPH + Suc (½ abcd + ½ dcba)' -> [(coef, name, [atom strings] or None)]."""
    text = re.sub(r"\(½\s*([a-z]+)\s*\+\s*½\s*([a-z]+)\)", r"(\1,\2)", text)
    terms = []
    for term in text.split("+"):
        match = TERM_RE.match(term.strip())
        if match is None:
            raise ValueError(f"cannot parse term {term!r} in {text!r}")
        coef, name, atoms = match.groups()
        coef = 0.5 if coef == "½" else float(coef or 1)
        name = RENAME.get(name, name)
        if not NAME_RE.match(name):
            raise ValueError(f"metabolite name {name!r} is not readable by freeflux")
        terms.append((coef, name, atoms.split(",") if atoms else None))
    return terms


def read_network():
    """Return [(rxn_id, section, reversible, substrates, products)] from Table S1."""
    reactions, section = [], None
    for cells in docx_rows(NETWORK_DOCX):
        if len(cells) == 1 or (len(cells) > 1 and not any(cells[1:])):
            if cells[0] and not cells[0].startswith("Table S1"):
                section = cells[0]
            continue
        rxn_id, equation = cells[0], cells[1]
        arrows = re.findall(r"\[SYM:([0-9A-F]+)\]", equation)
        if len(arrows) != 1 or arrows[0] not in ARROWS:
            raise ValueError(f"{rxn_id}: expected one arrow, found {arrows}")
        left, right = re.split(r"\s*\[SYM:[0-9A-F]+\]\s*", equation)
        reactions.append((rxn_id, section, ARROWS[arrows[0]],
                          parse_side(left), parse_side(right)))
    ids = [r[0] for r in reactions]
    if ids != [f"v{i}" for i in range(1, len(ids) + 1)]:
        raise ValueError(f"reaction IDs are not v1..vN in order: {ids}")
    return reactions


def rewrite_co2_dilution(reactions):
    rxn_id, subs, pros = CO2_DILUTION
    i = next(k for k, r in enumerate(reactions) if r[0] == rxn_id)
    original = reactions[i]
    expected = ([(1.0, "CO2.unlabeled", ["a"]), (1.0, "CO2", ["b"])],
                [(1.0, "CO2", ["a"]), (1.0, "CO2.out", ["b"])])
    if (original[3], original[4]) != expected or original[2]:
        raise ValueError(f"{rxn_id} is not the expected CO2 exchange: {original}")
    reactions[i] = (rxn_id, original[1], False, subs, pros)
    return original


def split_symmetric(reactions):
    """Write SPLIT_SYMMETRIC's symmetry as half reactions; return them and half -> original."""
    split, origin = [], {}
    for rxn_id, section, rev, subs, pros in reactions:
        sym = [(side, k) for side, terms in enumerate((subs, pros))
               for k, (_, name, atoms) in enumerate(terms)
               if name == SPLIT_SYMMETRIC and atoms and len(atoms) > 1]
        if not sym:
            split.append((rxn_id, section, rev, subs, pros))
            origin[rxn_id] = rxn_id
            continue
        if len(sym) > 1 or len((subs, pros)[sym[0][0]][sym[0][1]][2]) != 2:
            raise ValueError(f"{rxn_id}: expected one two-form {SPLIT_SYMMETRIC}")
        side, k = sym[0]
        coef, name, atoms = (subs, pros)[side][k]
        for suffix, form in zip("ab", atoms):
            sides = [list(subs), list(pros)]
            sides[side][k] = (coef, name, [form])
            split.append((rxn_id + suffix, section, rev, *sides))
            origin[rxn_id + suffix] = rxn_id
    return split, origin


def split_fluxes(fluxes, origin):
    """Give each half reaction half of its Table S1 reaction's fluxes (and CI bounds)."""
    share = pd.Series(origin).value_counts().rdiv(1.0)
    rows = pd.DataFrame({"reaction": list(origin), "table_s1_reaction": list(origin.values())})
    out = rows.merge(fluxes.rename(columns={"reaction": "table_s1_reaction"}),
                     on="table_s1_reaction")
    scale = out.table_s1_reaction.map(share)
    for col in ["net", "net_lb95", "net_ub95", "exch", "exch_lb95", "exch_ub95",
                "forward", "backward"]:
        out[col] = out[col] * scale
    order = {f: i for i, f in enumerate(FIT_IDS.values())}
    position = {r: i for i, r in enumerate(origin)}
    out = out.sort_values(["fit", "reaction"],
                          key=lambda s: s.map(order if s.name == "fit" else position))
    first = ["fit", "reaction", "table_s1_reaction"]
    return out[first + [c for c in out.columns if c not in first]].reset_index(drop=True)


def split_elementary(reactions):
    """Replace each ELEMENTARY reaction by its steps; return them and step -> reaction."""
    out, origin = [], {}
    for rxn_id, section, rev, subs, pros in reactions:
        if rxn_id not in ELEMENTARY:
            out.append((rxn_id, section, rev, subs, pros))
            origin[rxn_id] = rxn_id
            continue
        for step_id, left, right, step_rev in ELEMENTARY[rxn_id]:
            out.append((step_id, section, step_rev, parse_side(left), parse_side(right)))
            origin[step_id] = rxn_id
    if missing := set(ELEMENTARY) - set(origin.values()):
        raise ValueError(f"ELEMENTARY reactions not in the network: {sorted(missing)}")
    return out, origin


def carbon_map(subs, pros):
    """Product carbon (metabolite, position) -> reactant carbon it comes from."""
    source = {a: (name, i) for _, name, atoms in subs if atoms for i, a in enumerate(atoms[0])}
    return {(name, i): source[a]
            for _, name, atoms in pros if atoms for i, a in enumerate(atoms[0])}


def check_compositions(lumped, steps, S_lumped, S_steps):
    """Each reaction's steps, run in sequence, must give its carbon map and stoichiometry."""
    lumped = {r[0]: r for r in lumped}
    steps = {r[0]: r for r in steps}
    for rxn_id, group in ELEMENTARY.items():
        _, _, _, subs, pros = lumped[rxn_id]
        if any(atoms and len(atoms) > 1 for _, _, atoms in subs + pros):
            raise ValueError(f"{rxn_id}: symmetric metabolites are not supported here")
        produced = {}
        for step_id, *_ in group:
            produced.update(carbon_map(steps[step_id][3], steps[step_id][4]))

        def resolve(atom):
            while atom[0] in BOUND_POOLS:
                atom = produced[atom]
            return atom

        composed = {a: resolve(src) for a, src in produced.items() if a[0] not in BOUND_POOLS}
        if composed != carbon_map(subs, pros):
            raise ValueError(f"{rxn_id}: composed carbon map differs from Table S1")
        net = S_steps[[s for s, *_ in group]].sum(axis=1)
        diff = net - S_lumped[rxn_id].reindex(net.index, fill_value=0.0)
        if (diff.abs() > 1e-12).any():
            raise ValueError(f"{rxn_id}: steps do not sum to its stoichiometry: {diff[diff != 0]}")


def check_atoms(reactions):
    """Carbon atoms must balance in every reaction, and each metabolite keep its size."""
    sizes = {}
    for rxn_id, _, _, subs, pros in reactions:
        sides = []
        for terms in (subs, pros):
            letters = Counter()
            for coef, name, atoms in terms:
                if atoms is None:
                    continue
                if coef != 1 and rxn_id != CO2_DILUTION[0]:
                    raise ValueError(f"{rxn_id}: {name} has atoms and coefficient {coef}")
                if len({len(a) for a in atoms}) != 1 or len({frozenset(a) for a in atoms}) != 1:
                    raise ValueError(f"{rxn_id}: {name} symmetric forms differ: {atoms}")
                if sizes.setdefault(name, len(atoms[0])) != len(atoms[0]):
                    raise ValueError(f"{name}: {sizes[name]} carbons elsewhere, "
                                     f"{len(atoms[0])} in {rxn_id}")
                letters.update(atoms[0])
            sides.append(letters)
        if sides[0] != sides[1]:
            raise ValueError(f"{rxn_id}: carbon atoms do not balance: {sides}")


def write_reactions(reactions, path):
    def side(terms):
        return "+".join(f"{'' if c == 1 else f'{c:g}'}{n}{'(' + ','.join(a) + ')' if a else ''}"
                        for c, n, a in terms)

    lines = ["#reaction_ID\tsubstrate_IDs(atom)\tproduct_IDs(atom)\treversibility"]
    section = None
    for rxn_id, sec, rev, subs, pros in reactions:
        if sec != section:
            lines.append(f"#{sec}")
            section = sec
        lines.append(f"{rxn_id}\t{side(subs)}\t{side(pros)}\t{int(rev)}")
    path.write_text("\n".join(lines) + "\n")


def stoichiometry(reactions):
    """Net stoichiometric matrix (metabolites x reactions) and the balanced metabolites."""
    columns = {}
    for rxn_id, _, _, subs, pros in reactions:
        col = Counter()
        for c, n, _ in subs:
            col[n] -= c
        for c, n, _ in pros:
            col[n] += c
        columns[rxn_id] = col
    S = pd.DataFrame(columns).fillna(0.0).sort_index()
    # Same rule as freeflux: a metabolite only ever consumed (or produced), counting
    # both directions of reversible reactions, is a boundary metabolite.
    reversible = {r[0] for r in reactions if r[2]}
    consumed = S.apply(lambda row: any(v < 0 or (v > 0 and r in reversible)
                                       for r, v in row.items()), axis=1)
    produced = S.apply(lambda row: any(v > 0 or (v < 0 and r in reversible)
                                       for r, v in row.items()), axis=1)
    return S, S.index[consumed & produced].tolist()


# ---------------------------------------------------------------- Table S4 (fluxes)

def as_float(value):
    """Table S4 reports unbounded values as 'Inf' and large ones as '>1000'."""
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("+-").lower() == "inf":
            return -math.inf if text.startswith("-") else math.inf
        if text.startswith(">"):
            return float(text[1:])
    return float(value) if value is not None else math.nan


def read_table_s4():
    """Return (net, exch, g) long DataFrames for every fit in Table S4."""
    rows = list(openpyxl.load_workbook(FLUX_XLSX, data_only=True).worksheets[0]
                .iter_rows(values_only=True))
    header = next(r for r in rows if r[1] and str(r[1]).startswith("Data set"))
    fits = {}  # fit id -> column of "Best Fit"; LB95 and UB95 follow
    for col, label in enumerate(header):
        if col > 1 and label:
            fits[FIT_IDS[label.strip()]] = col - 2
    if sorted(fits.values()) != [4 * k + 2 for k in range(len(FIT_IDS))]:
        raise ValueError(f"unexpected Table S4 column layout: {fits}")
    ssr_row = next(r for r in rows if r[1] and str(r[1]).startswith("SSR"))
    for fit, col in fits.items():
        if round(ssr_row[col + 2]) != PAPER_SSR[fit]:
            raise ValueError(f"{fit}: Table S4 SSR {ssr_row[col + 2]} vs {PAPER_SSR[fit]} "
                             "in Table 3 of the paper")

    records = {"net": [], "exch": [], "g": []}
    section = None
    for row in rows:
        first = str(row[0] or "").strip().upper()
        if first.startswith("INTRACELLULAR"):
            section = "net"
        elif first.startswith("EXCHANGE"):
            section = "exch"
        elif first.startswith("FRACTIONAL"):
            section = "g"
        if not isinstance(row[0], (int, float)) or row[1] is None or section is None:
            continue
        name = str(row[1]).strip()
        for fit, col in fits.items():
            best, lb, ub = (as_float(row[col + i]) for i in range(3))
            if math.isnan(best):
                continue
            censored = isinstance(row[col], str)
            if section == "g":
                match = re.match(r"Fractional labeling of (\w+) \(data set #(\d+)\)", name)
                k = int(match.group(2)) - 1
                dataset = COMPLETE_MFA_DATASETS[k] if fit == COMPLETE_MFA else TRACERS[k][0]
                records["g"].append((fit, dataset, match.group(1), best, lb, ub))
            else:
                records[section].append((fit, f"v{int(row[0])}", name, best, lb, ub, censored))
    columns = ["fit", "reaction", "description", "value", "lb95", "ub95", "censored"]
    net = pd.DataFrame(records["net"], columns=columns)
    exch = pd.DataFrame(records["exch"], columns=columns)
    g = pd.DataFrame(records["g"], columns=["fit", "dataset", "amino_acid",
                                            "g_value", "lb95", "ub95"])
    # A single-tracer fit only has G-values for its own data set; this pins the
    # "data set #k" numbering to the fits.
    single = g[g.fit != COMPLETE_MFA]
    if (single.fit != single.dataset).any():
        raise ValueError("G-value data set numbering does not follow the fit columns")
    check_complete_mfa_g(g)
    return net, exch, g


def check_complete_mfa_g(g):
    """Each of Crown's eight experiments must match its COMPLETE-MFA G-value set best.

    Distance: mean |G_own - G_COMPLETE-MFA| over amino acids, without the poorly determined
    Gly. Leighty's six single-position fits are left out, since many of their G-values are
    unidentifiable and sit at 0 or 1.
    """
    from scipy.optimize import linear_sum_assignment

    crown = [t[0] for t in TRACERS[:8]]
    own = g[g.fit == g.dataset].pivot(index="dataset", columns="amino_acid", values="g_value")
    cm = g[g.fit == COMPLETE_MFA].pivot(index="dataset", columns="amino_acid", values="g_value")
    cols = [c for c in own.columns if c != "Gly"]
    dist = np.array([[np.abs(own.loc[j, cols] - cm.loc[k, cols]).mean() for k in crown]
                     for j in crown])
    rows, best = linear_sum_assignment(dist)
    if (best != rows).any():
        raise ValueError("COMPLETE-MFA G-value sets do not match their experiments: "
                         f"{dict((crown[i], crown[k]) for i, k in zip(rows, best) if i != k)}")


def build_fluxes(reactions, net, exch):
    """Fluxes per Table S1 reaction, with Table S1's reversibility."""
    reversible = {r[0]: r[2] for r in reactions}
    n_reactions = len(reactions)
    for fit, group in net.groupby("fit"):
        if sorted(group.reaction, key=lambda r: int(r[1:])) != list(reversible):
            raise ValueError(f"{fit}: net fluxes do not cover v1..v{n_reactions}")
    exch_rxns = set(exch.reaction)
    rev_rxns = {r for r, rev in reversible.items() if rev}
    if exch_rxns != rev_rxns:
        raise ValueError(f"exchange fluxes {sorted(exch_rxns ^ rev_rxns)} disagree with "
                         "the reversibility of Table S1")
    for desc in net.description[net.reaction.isin(rev_rxns)].unique():
        if not desc.endswith("(net)"):
            raise ValueError(f"reversible reaction without '(net)' in Table S4: {desc}")

    if net.censored.any():
        raise ValueError(f"censored net fluxes:\n{net[net.censored]}")
    fluxes = net.drop(columns="censored").rename(
        columns={"value": "net", "lb95": "net_lb95", "ub95": "net_ub95"})
    fluxes = fluxes.merge(
        exch[["fit", "reaction", "value", "lb95", "ub95", "censored"]].rename(
            columns={"value": "exch", "lb95": "exch_lb95", "ub95": "exch_ub95",
                     "censored": "exch_censored"}),
        on=["fit", "reaction"], how="left")
    fluxes["exch_censored"] = fluxes.exch_censored.fillna(False).astype(bool)
    fluxes.insert(2, "reversible", fluxes.reaction.map(reversible))
    # v_net = v_f - v_b and v_exch = min(v_f, v_b) (Crown 2015, section 2.5).
    exch_val = fluxes.exch.where(fluxes.reversible, 0.0).fillna(0.0)
    fluxes["forward"] = exch_val + fluxes.net.clip(lower=0)
    fluxes["backward"] = np.where(fluxes.reversible, exch_val + (-fluxes.net).clip(lower=0), 0.0)
    irreversible_negative = fluxes[~fluxes.reversible & (fluxes.net < -1e-6)]
    if len(irreversible_negative):
        raise ValueError(f"negative irreversible fluxes:\n{irreversible_negative}")
    order = {f: i for i, f in enumerate(FIT_IDS.values())}
    fluxes = fluxes.sort_values(["fit", "reaction"], key=lambda s: s.map(order) if s.name == "fit"
                                else s.str[1:].astype(int))
    return fluxes.drop(columns="description").reset_index(drop=True)


def check_balance(S, balanced, fluxes):
    worst = {}
    for fit, group in fluxes.groupby("fit"):
        v = group.set_index("reaction").net.reindex(S.columns)
        residual = S.loc[balanced] @ v
        worst[fit] = (residual.abs().max(), residual.abs().idxmax())
    bad = {f: w for f, w in worst.items() if w[0] > BALANCE_TOL}
    if bad:
        raise ValueError(f"net fluxes do not balance (max |S v|, metabolite): {bad}")
    return worst


def check_freeflux(path, S):
    """freeflux must read the same stoichiometry from reactions.tsv."""
    from freeflux import Model

    model = Model("crown2015")
    model.read_from_file(str(path))
    ff = model._full_net_stoichiometric_matrix(tuple(model.metabolites), tuple(model.reactions))
    ff = ff.reindex(index=S.index, columns=S.columns)
    if ff.isna().any().any() or not np.allclose(ff.values, S.values):
        diff = (ff - S).abs().stack()
        raise ValueError(f"freeflux reads a different stoichiometry:\n{diff[diff > 1e-9]}")
    return model


def main():
    reactions = read_network()
    check_atoms(reactions)
    S_original, balanced_original = stoichiometry(reactions)
    rewrite_co2_dilution(reactions)
    check_atoms(reactions)
    S, balanced = stoichiometry(reactions)
    if balanced != balanced_original or not np.allclose(
            S.loc[balanced], S_original.loc[balanced, S.columns]):
        raise ValueError("rewriting the CO2 exchange changed the mass balances")
    net, exch, g = read_table_s4()
    fluxes = build_fluxes(reactions, net, exch)
    check_balance(S, balanced, fluxes)

    halves, origin = split_symmetric(reactions)
    check_atoms(halves)
    S_half, balanced_half = stoichiometry(halves)
    fluxes = split_fluxes(fluxes, origin)
    if balanced_half != balanced:
        raise ValueError("splitting the symmetric reactions changed the balanced metabolites")
    worst = check_balance(S_half, balanced_half, fluxes)
    write_reactions(halves, MODEL_DIR / "reactions.tsv")
    model = check_freeflux(MODEL_DIR / "reactions.tsv", S_half)
    fluxes.to_csv(MODEL_DIR / "fluxes.csv", index=False)
    g.to_csv(MODEL_DIR / "g_values.csv", index=False)

    steps, step_origin = split_elementary(halves)
    check_atoms(steps)
    S_steps, balanced_steps = stoichiometry(steps)
    if set(balanced_steps) != set(balanced_half) | BOUND_POOLS:
        raise ValueError("the elementary steps change the balanced metabolites: "
                         f"{sorted(set(balanced_steps) ^ (set(balanced_half) | BOUND_POOLS))}")
    check_compositions(halves, steps, S_half, S_steps)
    # In steady state every step of a reaction carries its net flux.
    step_net = pd.DataFrame({"reaction": list(step_origin), "source": list(step_origin.values())}
                            ).merge(fluxes[["fit", "reaction", "net"]].rename(
                                columns={"reaction": "source"}), on="source")
    worst_steps = check_balance(S_steps, balanced_steps, step_net)
    write_reactions(steps, MODEL_DIR / "reactions_elementary.tsv")
    check_freeflux(MODEL_DIR / "reactions_elementary.tsv", S_steps)

    split = sorted({o for h, o in origin.items() if h != o}, key=lambda r: int(r[1:]))
    print(f"Network: {len(reactions)} Table S1 reactions ({sum(r[2] for r in reactions)} "
          f"reversible) -> {len(halves)} in freeflux ({sum(r[2] for r in halves)} reversible); "
          f"{', '.join(split)} split into {SPLIT_SYMMETRIC} halves; "
          f"{len(S)} metabolites, {len(balanced)} balanced")
    print(f"  boundary substrates: {model.end_substrates}")
    print(f"  boundary products:   {model.end_products}")
    print(f"  renamed: {RENAME}")
    print(f"Fluxes: {fluxes.fit.nunique()} fits; largest |S v| per fit:")
    for fit, (res, met) in worst.items():
        print(f"  {fit:16s} {res:.2e} ({met})")
    print(f"G-values: {len(g)} rows, {g[g.fit == COMPLETE_MFA].shape[0]} in COMPLETE-MFA")
    print(f"Elementary proposal: {', '.join(ELEMENTARY)} -> {len(steps)} reactions "
          f"({sum(r[2] for r in steps)} reversible), bound pools {sorted(BOUND_POOLS)}; "
          f"carbon maps and stoichiometry compose to Table S1; largest |S v| "
          f"{max(w[0] for w in worst_steps.values()):.2e}")
    print(f"Wrote {MODEL_DIR.relative_to(PROJECT_DIR)}/reactions.tsv, reactions_elementary.tsv, "
          "fluxes.csv, g_values.csv")


if __name__ == "__main__":
    main()
