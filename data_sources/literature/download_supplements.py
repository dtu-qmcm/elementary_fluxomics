#!/usr/bin/env python3
"""
Download the supplementary files of the five Antoniewicz-lab E. coli 13C-MFA studies in
summary_of_papers.csv whose published material is complete enough to refit (see
FEASIBILITY.md):

  leighty2012   Leighty & Antoniewicz (2012) Metab Eng 14:533, doi:10.1016/j.ymben.2012.06.003
  leighty2013   Leighty & Antoniewicz (2013) Metab Eng 20:49,  doi:10.1016/j.ymben.2013.08.006
  long2016      Long et al. (2016) Metab Eng 38:65,            doi:10.1016/j.ymben.2016.06.007
  gonzalez2017  Gonzalez et al. (2017) Metab Eng 39:9,         doi:10.1016/j.ymben.2016.11.003
  long2019      Long & Antoniewicz (2019) Metab Eng 55:249,    doi:10.1016/j.ymben.2019.08.003

and the data of a sixth, Toya et al. (2010) Biotechnol Prog 26:975 (doi:10.1002/btpr.420),
which is not open access but whose data two open-access papers republish (OTHER below):

  toya2010      Garcia Martin et al. (2015) PLoS Comput Biol 11:e1004363, S1 Code: GAMS input
                files with Toya's intracellular MIDs (wild type, pyk, pgi; 3 time points each)
                Maeda et al. (2016) Metab Eng Commun 3:187, Supplementary data S1: Toya's pgi and
                pyk networks with atom maps and fluxes

The Elsevier files come from Elsevier's supplementary-file server (ars.els-cdn.com),
addressed by the article's PII and the mmc number. PMC's copies of the NIHMS supplements sit
behind a proof-of-work page that scripted clients cannot pass. The toya2010 files come from
the PMC open-access data bucket (pmc-oa-opendata.s3.amazonaws.com).

One more study was added after a second screen (FEASIBILITY.md, "Further E. coli
studies"); its files come from the authors' GitHub repository (pinned to a commit) and
Nature's supplementary-file server:

  park2016      Park et al. (2016) Nat Chem Biol 12:482, doi:10.1038/nchembio.2077: FluxML
                network with carbon maps, replicate MIDs, flux bounds (PrincetonUniversity/
                flux-ratio-based-gibbs-energy), Supplementary Data Set 1 and the SI

Outputs: data_sources/literature/<study>/raw/<file> (downloaded data only) and
data_sources/literature/SOURCES.md (URLs, sizes, SHA-256).

Run: uv run python data_sources/literature/download_supplements.py
"""

import hashlib
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SOURCES_MD = SCRIPT_DIR / "SOURCES.md"
URL = "https://ars.els-cdn.com/content/image/1-s2.0-{pii}-mmc{n}.{ext}"
GH_PARK = "https://raw.githubusercontent.com/PrincetonUniversity/flux-ratio-based-gibbs-energy/a92bce5bfaeead4a04aebd7aadaf885e4414fcdf/ecoli/"
NATURE_PARK = ("https://static-content.springer.com/esm/art%3A10.1038%2Fnchembio.2077/"
               "MediaObjects/41589_2016_BFnchembio2077_MOESM")
USER_AGENT = "Mozilla/5.0"
REDOWNLOAD = False  # True replaces files that are already present

STUDIES = {
    "leighty2012": {
        "citation": "Leighty RW, Antoniewicz MR. Parallel labeling experiments with "
                    "[U-13C]glucose validate E. coli metabolic network model for 13C metabolic "
                    "flux analysis. Metab Eng 14:533-541 (2012). doi:10.1016/j.ymben.2012.06.003",
        "pii": "S1096717612000687",
        "files": {1: ("pdf", "Supplementary Table 1: amino-acid MIDs, 0-100% [U-13C]glucose"),
                  2: ("pdf", "Supplementary Table 2A/B: 13C-MFA fluxes, original and CO2-exchange models")},
    },
    "leighty2013": {
        "citation": "Leighty RW, Antoniewicz MR. COMPLETE-MFA: complementary parallel labeling "
                    "experiments technique for metabolic flux analysis. Metab Eng 20:49-55 "
                    "(2013). doi:10.1016/j.ymben.2013.08.006",
        "pii": "S1096717613000840",
        "files": {1: ("pdf", "Tables S1-S6, Figs S7-S8: network, biomass/glucose, tracer and "
                             "amino-acid MIDs, fluxes")},
    },
    "long2016": {
        "citation": "Long CP, Au J, Gonzalez JE, Antoniewicz MR. 13C metabolic flux analysis of "
                    "microbial and mammalian systems is enhanced with GC-MS measurements of "
                    "glycogen and RNA labeling. Metab Eng 38:65-72 (2016). "
                    "doi:10.1016/j.ymben.2016.06.007",
        "pii": "S1096717616300519",
        "files": {1: ("xlsx", "MIDs, E. coli [1,6]Glc (amino acids, glycogen, RNA)"),
                  2: ("xlsx", "MIDs, E. coli [1]+[456], [2]+[456], [3]+[456]Glc (Phe, glycogen, RNA)"),
                  3: ("xlsx", "MIDs, E. coli ptsG [1,2]Glc + [1,2]Xyl (Phe, glycogen, RNA)"),
                  4: ("xlsx", "MIDs, CHO cells"),
                  5: ("docx", "Network, E. coli full model"),
                  6: ("docx", "Network, E. coli upper metabolism"),
                  7: ("docx", "Network, E. coli upper metabolism with xylose"),
                  8: ("docx", "Network, CHO cells upper metabolism"),
                  9: ("xlsx", "Fluxes, E. coli [1,6]Glc"),
                  10: ("xlsx", "Fluxes, E. coli parallel [1/2/3]+[456]Glc"),
                  11: ("xlsx", "Fluxes, E. coli ptsG glucose + xylose"),
                  12: ("xlsx", "Fluxes, CHO cells")},
    },
    "gonzalez2017": {
        "citation": "Gonzalez JE, Long CP, Antoniewicz MR. Comprehensive analysis of glucose and "
                    "xylose metabolism in Escherichia coli under aerobic and anaerobic "
                    "conditions by 13C metabolic flux analysis. Metab Eng 39:9-18 (2017). "
                    "doi:10.1016/j.ymben.2016.11.003",
        "pii": "S1096717616302154",
        "files": {1: ("xlsx", "Biomass composition"),
                  2: ("docx", "Supplemental figure: SSR of alternative dilution models"),
                  3: ("xlsx", "Fluxes, G-values and cofactor balances, four conditions"),
                  4: ("xlsx", "MIDs, four conditions x three tracers, and [U-13C] metabolites"),
                  5: ("xlsx", "Networks, four conditions")},
    },
    "long2019": {
        "citation": "Long CP, Antoniewicz MR. Metabolic flux responses to deletion of 20 core "
                    "enzymes reveal flexibility and limits of E. coli metabolism. Metab Eng "
                    "55:249-257 (2019). doi:10.1016/j.ymben.2019.08.003",
        "pii": "S1096717619302058",
        "files": {1: ("xlsx", "Data file S1: 13C-MFA fluxes, 21 strains"),
                  2: ("xlsx", "Data file S2: MIDs and acetate yields, 21 strains"),
                  3: ("xlsx", "Data file S3: biomass compositions and biomass reactions"),
                  4: ("xlsx", "Data file S4: random flux maps"),
                  5: ("docx", "Figs S1-S8, Tables S1-S2 (Table S2: network)")},
    },
}

OTHER = {
    "toya2010": {
        "citation": "Toya Y, Ishii N, Nakahigashi K, Hirasawa T, Soga T, Tomita M, Shimizu K. "
                    "13C-metabolic flux analysis for batch culture of Escherichia coli and its "
                    "pyk and pgi gene knockout mutants based on mass isotopomer distribution of "
                    "intracellular metabolites. Biotechnol Prog 26:975-992 (2010). "
                    "doi:10.1002/btpr.420. Data republished by Garcia Martin H et al. PLoS Comput "
                    "Biol 11:e1004363 (2015), doi:10.1371/journal.pcbi.1004363, and Maeda K et "
                    "al. Metab Eng Commun 3:187-195 (2016), doi:10.1016/j.meteno.2016.06.001.",
        "files": {
            "garciamartin2015_s004.gz": (
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC4574858.1/pcbi.1004363.s004.gz",
                "Garcia Martin 2015 S1 Code (tar.gz): GAMSfiles/<dataset>/GCMSout.txt and "
                "GCMSerr.txt hold Toya's MIDs and SDs"),
            "maeda2016_mmc1.xlsx": (
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC5678827.1/mmc1.xlsx",
                "Maeda 2016 Supplementary data S1: sheets S1C (pgi) and S1D (pyk) are Toya's "
                "networks, atom maps and fluxes"),
        },
    },
    "park2016": {
        "citation": "Park JO, Rubin SA, Xu YF, Amador-Noguez D, Fan J, Shlomi T, Rabinowitz JD. "
                    "Metabolite concentrations, fluxes and free energies imply efficient enzyme "
                    "usage. Nat Chem Biol 12:482-489 (2016). doi:10.1038/nchembio.2077. Model "
                    "and data: github.com/PrincetonUniversity/flux-ratio-based-gibbs-energy "
                    "(MIT licence), commit a92bce5.",
        "files": {
            "ecoli.xml": (GH_PARK + "ecoli.xml",
                          "FluxML network: carbon maps, one copy per tracer, flux equalities"),
            "ecoli_mea.xlsx": (GH_PARK + "ecoli_mea.xlsx",
                               "Replicate MIDs (sheets 12_13C, 3_13C, 5050_13C), net and "
                               "exchange flux bounds (net, xch), measured uptake (fmea)"),
            "data_set_1.xlsx": (NATURE_PARK + "584_ESM.xlsx",
                                "Supplementary Data Set 1: measured and best-fit MIDs with SDs"),
            "si.pdf": (NATURE_PARK + "583_ESM.pdf",
                       "Supplementary Information: Tables 1-8 (fluxes and dG with 95% bounds)"),
        },
    },
}

MAGIC = {"pdf": b"%PDF", "xlsx": b"PK", "docx": b"PK", "gz": b"\x1f\x8b", "xml": b"<?xml"}
HTML = (b"<html", b"<!doctype", b"<!DOCTYPE", b"<HTML")   # challenge or error pages


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    lines = ["# Supplementary files of the refitted literature studies", "",
             f"Downloaded {date.today().isoformat()} by `download_supplements.py` from Elsevier's "
             "and Nature's supplementary-file servers, the PMC open-access data bucket and the "
             "authors' GitHub repositories (pinned commits).", ""]
    files = {study: {f"mmc{n}.{ext}": (URL.format(pii=spec["pii"], n=n, ext=ext), desc)
                     for n, (ext, desc) in spec["files"].items()}
             for study, spec in STUDIES.items()}
    files.update({study: spec["files"] for study, spec in OTHER.items()})
    citations = {study: spec["citation"] for study, spec in {**STUDIES, **OTHER}.items()}
    for study, entries in files.items():
        raw = SCRIPT_DIR / study / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        lines += [f"## {study}", "", citations[study], "",
                  "| File | Contents | Bytes | SHA-256 | URL |", "|---|---|---|---|---|"]
        for name, (url, desc) in entries.items():
            path = raw / name
            ext = name.rsplit(".", 1)[1]
            if REDOWNLOAD or not path.exists():
                try:
                    blob = fetch(url)
                except urllib.error.HTTPError as err:
                    raise RuntimeError(f"{study} {name}: {err}") from err
                head = blob.lstrip()[:16]
                if (ext in MAGIC and not blob.startswith(MAGIC[ext])) or head.startswith(HTML):
                    raise ValueError(f"{study} {name} is not a {ext} file")
                path.write_bytes(blob)
                print(f"{study}: {name} ({len(blob)} bytes)")
            lines.append(f"| `{study}/raw/{path.name}` | {desc} | {path.stat().st_size} | "
                         f"`{sha256(path)}` | {url} |")
        lines.append("")
    SOURCES_MD.write_text("\n".join(lines))
    print(f"wrote {SOURCES_MD.relative_to(SCRIPT_DIR.parent.parent)}")


if __name__ == "__main__":
    main()
