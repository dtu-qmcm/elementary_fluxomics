#!/usr/bin/env python3
"""
E. coli metabolite concentrations of Park et al. 2016 (SI Table 5) for the CODE-MFA fits.

Only directly measured concentrations are written as data. The SI marks the others with '*'
(G6P, F6P, GAP, BPG, 2PG, Ru5P, R5P, X5P, E4P, OAA, isocitrate, fumarate[c]): Park inferred them
from the flux-derived dG of their own (lumped) fit, so fitting them again would be circular.
Two measured pools are sums of isomers (hexose-P = G6P + F6P, pentose-P = R5P + Ru5P + X5P); they
are compared with the summed model concentrations, as CODE-MFA compares a whole-cell
concentration with the sum over compartments. CO2 and phosphate were not measured ('**', Henry's
law and literature); their published ranges are used as bounds.

Output: models/literature/park2016/thermo/concentrations.csv (kind = measured | range; species,
value, lb, ub in M; sd_ln = ln(ub/lb) / (2 * 1.96), the published 95% interval on a log scale).

Run from the repository root: uv run python data_sources/literature/park2016_concentrations.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import literature_common as lc                                              # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[2]
SI = PROJECT_DIR / "data_sources" / "literature" / "park2016" / "raw" / "si.pdf"
OUT = PROJECT_DIR / "models" / "literature" / "park2016" / "thermo" / "concentrations.csv"

# SI row name -> model species (BiGG ids of park2016_multitfa.py) whose sum was measured
MEASURED = {
    "hexose-phosphate***": "g6p f6p", "pentose-phosphate***": "r5p ru5p__D xu5p__D",
    "fructose-1,6-bisphosphate": "fdp", "dihydroxyacetonephosphate": "dhap",
    "3-phosphoglycerate": "3pg", "phosphoenolpyruvate": "pep", "pyruvate": "pyr",
    "6-phospho-D-gluconate": "6pgc", "sedoheptulose-7-phosphate": "s7p",
    "acetyl-CoA": "accoa", "coenzyme-A": "coa", "citrate": "cit", "a-ketoglutarate": "akg",
    "succinyl-CoA": "succoa", "succinate": "succ", "fumarate": "fum", "malate": "mal__L",
    "ATP": "atp", "ADP": "adp", "NAD+": "nad", "NADH": "nadh", "NADP+": "nadp", "NADPH": "nadph",
}
RANGES = {"carbon dioxide[c]**": "co2", "phosphate (orthophosphate)[c]**": "pi"}


def main():
    text = lc.pdf_text(SI)
    table = text[text.index("Supplementary Table 5."):text.index("Supplementary Table 6.")]
    number = re.compile(r"-?\d+\.\d+E[+-]?\d+")
    rows = []
    for kind, names in (("measured", MEASURED), ("range", RANGES)):
        for name, species in names.items():
            hits = {tuple(number.findall(ln)[-3:]) for ln in table.splitlines()   # E. coli last
                    if re.match(re.escape(name) + r"(\s|$)", ln.strip())}
            if len(hits) != 1 or len(next(iter(hits))) != 3:     # rows repeat at the page break
                raise ValueError(f"{name}: {hits} in SI Table 5")
            value, lb, ub = (float(x) for x in hits.pop())
            if not lb <= value <= ub:
                raise ValueError(f"{name}: {lb} {value} {ub}")
            rows.append(dict(name=name.rstrip("*"), kind=kind, species=species, value=value,
                             lb=lb, ub=ub, sd_ln=np.log(ub / lb) / (2 * 1.96)))
    table = pd.DataFrame(rows)
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
