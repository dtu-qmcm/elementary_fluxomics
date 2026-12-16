#!/usr/bin/env python3
"""
Parse Crown et al. (2015) Table S3 into fitting-ready MDV measurements.

Input: NIHMS940978-supplement-Supplement_2.xlsx, sheet "GCMS Data". It holds the mass
isotopomer distributions (mol%) of 14 TBDMS amino-acid fragments for all 14 glucose
tracer experiments (8 from Crown 2015, the six singly labelled tracers from Leighty &
Antoniewicz 2013). The values still contain the natural isotopes of the derivatisation
atoms: Ala232 carries two alanine carbons but is reported as M0..M4.

Outputs, in models/ecoli_crown2015/measurements/:
  mdv_raw.csv        tracer, fragment, emu, isotopologue, abundance (fraction, as published)
  mdv_corrected.csv  the same after correcting the derivatisation atoms for natural
                     abundance, truncated to the backbone length and renormalised
  fragments.csv      per fragment: EMU, formula, corrected atoms, largest truncated tail
  tracers.toml       freeflux labelling strategy for each experiment
  freeflux/<id>.tsv  corrected MDVs of one experiment in freeflux's measured-MDV format

Only the derivatisation atoms are corrected. freeflux gives unlabelled substrate carbons
their natural 13C abundance, so the amino-acid backbone carbons must keep theirs.

Run: uv run python data_sources/crown2015/parse_crown_mdvs.py
"""

import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import toml
from freeflux.core.mdv import get_natural_MDV

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
SUPPLEMENT = SCRIPT_DIR / "NIHMS940978-supplement-Supplement_2.xlsx"
MODEL_DIR = PROJECT_DIR / "models" / "ecoli_crown2015"
REACTIONS_FILE = MODEL_DIR / "reactions.tsv"
OUT_DIR = MODEL_DIR / "measurements"

SUBSTRATE = "Gluc.ext"
# Crown 2015, section 3.2: "the precision of isotopomer measurements was assumed to be 0.4 mol%".
MDV_SD = 0.004
# Abundance left above the backbone length after correction. Noise-level tails mean the
# fragment formula is right; anything larger points to a wrong formula or EMU.
TAIL_TOL = 0.01
SUM_TOL = 0.05  # mol%, rounding slack on each published MID summing to 100

NOMINAL_MASS = {"C": 12, "H": 1, "N": 14, "O": 16, "Si": 28, "S": 32}

# fragment -> (network metabolite, fragment formula, amino-acid carbons in the fragment).
# TBDMS fragments: [M-57]+ keeps every carbon, [M-85]+ loses C1, m/z 302 keeps C1-C2.
FRAGMENTS = {
    "Ala232": ("Ala", "C10H26NOSi2", [2, 3]),
    "Ala260": ("Ala", "C11H26NO2Si2", [1, 2, 3]),
    "Gly218": ("Gly", "C9H24NOSi2", [2]),
    "Val260": ("Val", "C12H30NOSi2", [2, 3, 4, 5]),
    "Val288": ("Val", "C13H30NO2Si2", [1, 2, 3, 4, 5]),
    "Leu274": ("Leu", "C13H32NOSi2", [2, 3, 4, 5, 6]),
    "Ile274": ("Ile", "C13H32NOSi2", [2, 3, 4, 5, 6]),
    "Ser362": ("Ser", "C16H40NO2Si3", [2, 3]),
    "Phe302": ("Phe", "C14H32NO2Si2", [1, 2]),
    "Phe308": ("Phe", "C16H30NOSi2", [2, 3, 4, 5, 6, 7, 8, 9]),
    "Asp390": ("Asp", "C17H40NO3Si3", [2, 3, 4]),
    "Asp418": ("Asp", "C18H40NO4Si3", [1, 2, 3, 4]),
    "Glu432": ("Glu", "C19H42NO4Si3", [1, 2, 3, 4, 5]),
    "Tyr302": ("Tyr", "C14H32NO2Si2", [1, 2]),
}

# Crown 2015 Table 1 gives the tracer fractions (the ~2.5% remainder is unlabelled glucose
# carried over from the inoculum); section 2.1 gives the isotopic purities of each lot.
# The singly labelled tracers come from Leighty & Antoniewicz (2013), which is not open
# access; their purity of 0.99 is assumed, matching Crown's [1-13C]glucose lot.
LEIGHTY_PURITY = 0.99
TRACERS = [
    # id, label in Table S3, patterns, fractions, purities
    ("glc_12", "[1,2]Glc", ["110000"], [0.975], [0.995]),
    ("glc_23", "[2,3]Glc", ["011000"], [0.975], [0.995]),
    ("glc_456", "[4,5,6]Glc", ["000111"], [0.975], [0.999]),
    ("glc_23456", "[2,3,4,5,6]Glc", ["011111"], [0.975], [0.985]),
    ("glc_1_456_1to1", "[1] + [4,5,6]Glc (1:1)", ["100000", "000111"], [0.475, 0.500], [0.99, 0.999]),
    ("glc_1_U_1to1", "[1] + [U]Glc (1:1)", ["100000", "111111"], [0.475, 0.500], [0.99, 0.985]),
    ("glc_1_U_4to1", "[1] + [U]Glc (4:1)", ["100000", "111111"], [0.770, 0.205], [0.99, 0.985]),
    ("glc_U20", "20% [U]Glc", ["111111"], [0.205], [0.985]),
] + [
    (f"glc_{i}", f"[{i}]Glc", ["".join("1" if j == i else "0" for j in range(1, 7))],
     [1.0], [LEIGHTY_PURITY])
    for i in range(1, 7)
]

ISOTOPOLOGUE_ROW = re.compile(r"^(\S+)\s*\(M(\d+)\)$")


def parse_formula(formula):
    return {el: int(n or 1) for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula)}


def check_fragments():
    """Each formula must match the fragment's m/z and the network metabolite's size."""
    network = REACTIONS_FILE.read_text()
    for frag, (met, formula, carbons) in FRAGMENTS.items():
        atoms = parse_formula(formula)
        mz = sum(NOMINAL_MASS[el] * n for el, n in atoms.items())
        if mz != int(re.sub(r"\D", "", frag)):
            raise ValueError(f"{frag}: formula {formula} has nominal mass {mz}")
        match = re.search(rf"(?:^|[\t+ ]){re.escape(met)} \(([a-z]+)\)", network, re.M)
        if match is None:
            raise ValueError(f"{frag}: metabolite {met} not found in {REACTIONS_FILE.name}")
        if max(carbons) > len(match.group(1)):
            raise ValueError(f"{frag}: {met} has only {len(match.group(1))} carbons")
        if atoms["C"] <= len(carbons):
            raise ValueError(f"{frag}: formula has no derivatisation carbons")


def correction_atoms(frag):
    """Atoms to correct: all but the amino-acid carbons that carry the tracer."""
    _, formula, carbons = FRAGMENTS[frag]
    atoms = parse_formula(formula)
    atoms["C"] -= len(carbons)
    return atoms


def correct(raw, atoms):
    """Invert the lower-triangular natural-abundance matrix of `atoms` (unclipped)."""
    natural = np.array([1.0])
    for element, n in atoms.items():
        natural = np.convolve(natural, get_natural_MDV(n, base_atom=element).value)
    size = len(raw)
    natural = np.pad(natural, (0, max(0, size - len(natural))))[:size]
    matrix = np.array([[natural[i - j] if i >= j else 0.0 for j in range(size)]
                       for i in range(size)])
    return np.linalg.solve(matrix, raw)


def read_table():
    """Return {tracer label: {fragment: raw MID (fractions)}} from Table S3."""
    sheet = openpyxl.load_workbook(SUPPLEMENT, data_only=True)["GCMS Data"]
    rows = list(sheet.iter_rows(values_only=True))
    header = next(r for r in rows if r[0] == "Tracer:")
    columns = {label.strip(): i for i, label in enumerate(header) if i > 0 and label}

    mids = {label: {} for label in columns}
    for row in rows:
        match = ISOTOPOLOGUE_ROW.match(str(row[0] or "").strip())
        if not match:
            continue
        frag, mass = match.group(1), int(match.group(2))
        if frag not in FRAGMENTS:
            raise ValueError(f"fragment {frag} in Table S3 has no definition in FRAGMENTS")
        for label, col in columns.items():
            values = mids[label].setdefault(frag, [])
            if mass != len(values):
                raise ValueError(f"{label} {frag}: isotopologue M{mass} out of order")
            values.append(row[col])

    for label, frags in mids.items():
        for frag, values in frags.items():
            if any(v is None for v in values):
                raise ValueError(f"{label} {frag}: missing isotopologue")
            if abs(sum(values) - 100) > SUM_TOL:
                raise ValueError(f"{label} {frag}: MID sums to {sum(values):.3f} mol%")
            frags[frag] = np.array(values, dtype=float) / 100
    missing = set(FRAGMENTS) - set.intersection(*(set(f) for f in mids.values()))
    if missing:
        raise ValueError(f"fragments missing from Table S3: {sorted(missing)}")
    return mids


def main():
    check_fragments()
    mids = read_table()
    labels = {t[1] for t in TRACERS}
    if set(mids) != labels:
        raise ValueError(f"tracer mismatch: table {sorted(set(mids) - labels)}, "
                         f"TRACERS {sorted(labels - set(mids))}")

    raw_rows, corrected_rows, tails = [], [], {f: [] for f in FRAGMENTS}
    freeflux_tables = {}
    for tracer_id, label, *_ in TRACERS:
        lines = []
        for frag, (met, _, carbons) in FRAGMENTS.items():
            emu = f"{met}_{''.join(map(str, carbons))}"
            raw = mids[label][frag]
            full = correct(raw, correction_atoms(frag))
            n = len(carbons)
            tails[frag].append(full[n + 1:].sum())
            kept = np.clip(full[:n + 1], 0, None)
            kept /= kept.sum()
            raw_rows += [(tracer_id, frag, emu, m, v) for m, v in enumerate(raw)]
            corrected_rows += [(tracer_id, frag, emu, m, v) for m, v in enumerate(kept)]
            lines.append(f"{emu}\t{','.join(f'{v:.6f}' for v in kept)}\t"
                         f"{','.join([str(MDV_SD)] * len(kept))}")
        freeflux_tables[tracer_id] = lines

    worst = {f: max(t, key=abs) for f, t in tails.items()}
    bad = {f: t for f, t in worst.items() if abs(t) > TAIL_TOL}
    if bad:
        raise ValueError(f"abundance left above backbone length exceeds {TAIL_TOL}: {bad}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    columns = ["tracer", "fragment", "emu", "isotopologue", "abundance"]
    pd.DataFrame(raw_rows, columns=columns).to_csv(OUT_DIR / "mdv_raw.csv", index=False)
    pd.DataFrame(corrected_rows, columns=columns).to_csv(
        OUT_DIR / "mdv_corrected.csv", index=False, float_format="%.6f")

    fragment_rows = []
    for frag, (met, formula, carbons) in FRAGMENTS.items():
        atoms = correction_atoms(frag)
        fragment_rows.append({
            "fragment": frag,
            "emu": f"{met}_{''.join(map(str, carbons))}",
            "formula": formula,
            "backbone_carbons": len(carbons),
            "corrected_atoms": " ".join(f"{el}{n}" for el, n in atoms.items()),
            "raw_isotopologues": len(mids[TRACERS[0][1]][frag]),
            "max_abs_tail": abs(worst[frag]),
        })
    fragments = pd.DataFrame(fragment_rows)
    fragments.to_csv(OUT_DIR / "fragments.csv", index=False, float_format="%.5f")

    freeflux_dir = OUT_DIR / "freeflux"
    freeflux_dir.mkdir(exist_ok=True)
    for tracer_id, lines in freeflux_tables.items():
        (freeflux_dir / f"{tracer_id}.tsv").write_text(
            "#fragment_ID\tmean\tsd\n" + "\n".join(lines) + "\n")

    tracers = {
        "substrate": SUBSTRATE,
        "mdv_sd": MDV_SD,
        "source": "Crown, Long & Antoniewicz (2015) Metab Eng 28:151, Table 1 and section 2.1",
        "note": f"purity of the singly labelled tracers ({LEIGHTY_PURITY}) is assumed",
        "tracers": {
            tracer_id: {"label": label, "patterns": patterns,
                        "percentages": percentages, "purities": purities}
            for tracer_id, label, patterns, percentages, purities in TRACERS
        },
    }
    (OUT_DIR / "tracers.toml").write_text(toml.dumps(tracers))

    print(fragments.to_string(index=False))
    print(f"\n{len(TRACERS)} tracers x {len(FRAGMENTS)} fragments: "
          f"{len(raw_rows)} raw and {len(corrected_rows)} corrected values")
    print(f"Wrote {OUT_DIR.relative_to(PROJECT_DIR)}/")


if __name__ == "__main__":
    main()
