#!/usr/bin/env python3
"""
Standard Gibbs energies of the Park 2016 E. coli reactions from multiTFA, with the covariance
between them.

multiTFA (Mahamkali et al. 2021, doi:10.1093/bioinformatics/btab151) writes the formation energy
of a compound as its component vector c (reactant and group contributions of the component
contribution method) times the component energies mu, whose estimation errors have covariance
V (shipped with multiTFA). The reaction energies then have

    dG0' = S^T (C mu + transform),    cov(dG0') = S^T C V C^T S,

so reactions that share compounds (ATP/ADP, NAD/NADH, GAP ...) have correlated errors. The
script builds a multiTFA model (tmodel) of the reactions below at Park's E. coli conditions
(pH 7.7, I = 0.25 M) and exports these numbers; model_fits/park2016_concentrations/park2016_code_mfa.py uses them.

multiTFA 0.1.2 needs Python 3.8 and reads the component-contribution parameters from Quilt,
which no longer serves them. The script takes them from Zenodo instead, 10.5281/zenodo.4013789,
and checks that they give exactly the covariance shipped with multiTFA (the "legacy" release,
zenodo.4037939, does not: its MSE differs by 4%). Compounds come from multiTFA's own cache.

Outputs, in models/literature/park2016/thermo/:
  dG0.csv          per reaction: equation, dG0' and its standard error (kJ/mol), and
                   Park's own values (SI Table 8)
  covariance.csv   covariance of the dG0' estimates (kJ/mol)^2
  correlation.csv  the correlation matrix of the same

Run from the repository root:
  uv run --no-project --python 3.8 --with multitfa==0.1.2 --with "setuptools<60" --with "numpy<1.24" \
      python data_sources/literature/park2016_multitfa.py
"""

import hashlib
import urllib.request
from pathlib import Path

import equilibrator_api
import numpy as np
import pandas as pd
from component_contribution import CCModelParameters

PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_DIR / "data_sources" / "literature" / "park2016" / "raw"
OUT_DIR = PROJECT_DIR / "models" / "literature" / "park2016" / "thermo"

CC_URL = "https://zenodo.org/records/4013789/files/cc_params.npz"
CC_FILE = RAW_DIR / "cc_params.npz"
CC_MD5 = "d20c72a47fe934228a6be9f4e49f96e4"

MSE_INF = 1e10              # multiTFA's variance of undetermined components

PH = 7.7                    # Park 2016, Online Methods: E. coli cytosol
IONIC_STRENGTH = 0.25       # M

# Reactions of models/literature/park2016 whose dG depends on known metabolites, with BiGG ids.
# eno is 3PG -> PEP (phosphoglycerate mutase + enolase), eda Entner-Doudoroff (edd + eda),
# g6pdh includes the lactonase and icdh aconitase, as in the network's lumped pools.
REACTIONS = {
    "pgi": "g6p -> f6p",
    "pfk": "f6p + atp -> fdp + adp + h",
    "fba": "fdp -> dhap + g3p",
    "tpi": "dhap -> g3p",
    "gapd": "g3p + nad + pi -> 13dpg + nadh + h",
    "pgk": "13dpg + adp -> 3pg + atp",
    "eno": "3pg -> pep + h2o",
    "pyk": "pep + adp + h -> pyr + atp",
    "ppc": "pep + co2 + h2o -> oaa + pi + h",
    "me": "mal__L + nad -> pyr + nadh + co2",
    "eda": "6pgc -> pyr + g3p + h2o",
    "g6pdh": "g6p + nadp + h2o -> 6pgc + nadph + 2 h",
    "gnd": "6pgc + nadp -> ru5p__D + nadph + co2",
    "rpi": "ru5p__D -> r5p",
    "rpe": "ru5p__D -> xu5p__D",
    "tkt1": "xu5p__D + r5p -> s7p + g3p",
    "tkt2": "xu5p__D + e4p -> g3p + f6p",
    "tal": "g3p + s7p -> e4p + f6p",
    "sba": "dhap + e4p -> s17bp",
    "sbpase": "s17bp + h2o -> s7p + pi",
    "pdh": "pyr + coa + nad -> accoa + co2 + nadh",
    "cs": "oaa + accoa + h2o -> cit + coa + h",
    "icdh": "cit + nadp -> akg + co2 + nadph",
    "akgdh": "akg + coa + nad -> succoa + co2 + nadh",
    "sucoas": "succoa + adp + pi -> succ + coa + atp",
    "fum": "fum + h2o -> mal__L",
    "mdh": "mal__L + nad -> oaa + nadh + h",
    "icl": "cit -> glx + succ",
    "mals": "glx + accoa + h2o -> mal__L + coa + h",
}

# BiGG's r5p points to a stereoisomer without training data; cpd00101 is D-ribose 5-phosphate
# (KEGG C00117), whose reactions were measured.
ACCESSIONS = {"r5p": "seed:cpd00101"}

# Park 2016 SI Table 8, E. coli (dG0', s.e.), for comparison; sums where our reaction lumps two
PARK_DG0 = {
    "pgi": (2.47, 0.55), "pfk": (-22.11, 4.35), "fba": (22.07, 0.77), "tpi": (5.43, 0.79),
    "gapd": (-1.62, 4.28), "pgk": (-18.77, 0.64), "eno": (4.11 - 4.11, None),
    "pyk": (-21.78, 4.28), "pdh": (-35.50, 4.66), "gnd": (10.82, 4.62), "rpe": (-3.52, 1.67),
    "rpi": (-2.062, 1.106), "tkt1": (-4.15, 2.78), "tal": (-0.68, 2.04), "tkt2": (-10.35, 2.78),
    "cs": (-42.12, 4.29), "icdh": (7.63 + 5.92, None), "akgdh": (-29.42, 5.62),
    "sucoas": (1.34, 1.93), "fum": (-3.45, 0.40), "mdh": (23.59, 4.26), "me": (13.04, 4.53),
}


def load_parameters():
    """The component-contribution parameters multiTFA was built with, from Zenodo."""
    if not CC_FILE.exists():
        CC_FILE.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {CC_URL}")
        urllib.request.urlretrieve(CC_URL, CC_FILE)
    md5 = hashlib.md5(CC_FILE.read_bytes()).hexdigest()
    if md5 != CC_MD5:
        raise ValueError(f"{CC_FILE}: md5 {md5}, expected {CC_MD5}")
    return CCModelParameters.from_npz(CC_FILE)


PARAMS = load_parameters()
CCModelParameters.from_quilt = staticmethod(lambda *args, **kwargs: PARAMS)


class NoCompoundDatabase:
    """Stands in for eQuilibrator's compound database, also gone from Quilt. multiTFA asks it
    only for compounds missing from its own cache, which holds every compound used here."""

    def get_compound(self, accession):
        raise KeyError(f"{accession} is not in multiTFA's compound cache")


equilibrator_api.ComponentContribution = NoCompoundDatabase

import cobra                                                     # noqa: E402
from multitfa.core import tmodel                                 # noqa: E402
from multitfa.util.thermo_constants import covariance            # noqa: E402
from multitfa.util.util_func import cov2corr                     # noqa: E402


def cobra_model():
    model = cobra.Model("park2016")
    for rid, equation in REACTIONS.items():
        r = cobra.Reaction(rid, lower_bound=-1000, upper_bound=1000)
        model.add_reactions([r])
        stoich = {}
        for side, sign in zip(equation.split(" -> "), (-1, 1)):
            for term in side.split(" + "):
                *n, met = term.split()
                stoich[met] = stoich.get(met, 0) + sign * (float(n[0]) if n else 1.0)
        for met in stoich:
            if f"{met}_c" not in model.metabolites:
                model.add_metabolites([cobra.Metabolite(f"{met}_c", compartment="c")])
        r.add_metabolites({model.metabolites.get_by_id(f"{m}_c"): s for m, s in stoich.items()})
    return model


def check_covariance():
    """multiTFA's shipped covariance equals the one of the component-contribution parameters."""
    n = len(PARAMS.train_G.index)
    V = (PARAMS.V_rc * PARAMS.MSE.at["rc", "MSE"] + PARAMS.V_gc * PARAMS.MSE.at["gc", "MSE"]
         + PARAMS.V_inf * MSE_INF)
    if np.abs(covariance[:n, :n] - V).max() > 1e-9:
        raise ValueError("multiTFA's covariance does not belong to these CC parameters")


def main():
    check_covariance()
    info = pd.DataFrame({"c": {"pH": PH, "I": IONIC_STRENGTH, "T": 298.15}}).T
    psi = pd.DataFrame({"c": {"c": 0.0}})
    tm = tmodel(cobra_model(), Exclude_list=[], compartment_info=info, membrane_potential=psi)
    for m in tm.metabolites:
        m.Kegg_id = ACCESSIONS.get(m.id[:-2], "bigg.metabolite:" + m.id[:-2])
    missing = [m.id for m in tm.metabolites if m.equilibrator_accession is None or m.is_exclude]
    if missing:
        raise ValueError(f"no component vector for {missing}")

    # reaction energies and their covariance from multiTFA's component vectors
    S = np.array([[r.metabolites.get(m, 0.0) if not m.is_proton else 0.0
                   for r in tm.reactions] for m in tm.metabolites])
    C = tm.compound_vector_matrix
    cov = S.T @ C @ covariance @ C.T @ S
    cov = (cov + cov.T) / 2
    dg0 = np.array([float(np.squeeze(r.delG_prime)) for r in tm.reactions])
    se = np.sqrt(np.diag(cov))
    ids = [r.id for r in tm.reactions]
    if se.max() > 50:
        raise ValueError(f"undetermined reactions: {[i for i, s in zip(ids, se) if s > 50]}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(dict(
        reaction=ids, equation=[REACTIONS[i] for i in ids], dG0=dg0, se=se,
        dG0_park=[PARK_DG0.get(i, (None, None))[0] for i in ids],
        se_park=[PARK_DG0.get(i, (None, None))[1] for i in ids]))
    table.to_csv(OUT_DIR / "dG0.csv", index=False)
    pd.DataFrame(cov, ids, ids).to_csv(OUT_DIR / "covariance.csv", index_label="reaction")
    pd.DataFrame(cov2corr(cov), ids, ids).to_csv(OUT_DIR / "correlation.csv",
                                                 index_label="reaction")
    print(table.round(2).to_string(index=False))
    w = np.linalg.eigvalsh(cov)
    print("eigenvalues of the covariance:", np.array2string(w, precision=3))


if __name__ == "__main__":
    main()
