#!/usr/bin/env python3
"""
Parse the Park et al. (2019) labelling data, flux constraints and published results.

Inputs (from download_park2019.py, in data_sources/park2019/raw/):
  GibbsIT/<set>/*.xlsx    per condition: sheets '1_2_13C' and '5D' hold the replicate
                          MIDs from [1,2-13C2]- and [5-2H1]glucose (corrected for natural
                          abundance and tracer impurity, zero-padded to C+H+1 entries);
                          'net' and 'xch' hold inequality bounds on net and exchange
                          fluxes; 'fmea' the measured fluxes as (reaction, mean, VARIANCE)
  GibbsIT/<set>/*.mat     per condition: the processed inputs of the published fit (mea,
                          var, fmea, ineqStr); per experiment pair: published confidence
                          intervals (lub1/lub2: lumped dG; lb/ub: per-reaction fluxes)
  nature_si/..._MOESM1_ESM.pdf  Supplementary Tables 1-12 (measured mean, s.e. and best-fit
                          simulated MIDs; dG with s.e.)

Outputs, in models/park2019/:
  conditions.toml                       the 11 conditions and their sources
  measurements/<condition>/mid_replicates.csv   tracer, metabolite, isotopologue, replicate, value
  measurements/<condition>/mid.csv      per measured isotopologue: mean, n, sd (the SD used in
                                        every fit), sd_floored, sd_raw, sd_paper
  measurements/<condition>/fluxes.csv   measured fluxes: reaction, mean, sd
  measurements/<condition>/bounds.csv   bounds from the 'net' and 'xch' sheets
  published/mid_si.csv                  SI labelling tables (measured, s.e., simulated)
  published/dG_si.csv                   SI dG tables
  published/dG_ci_mat.csv               lub1/lub2 of the *.mat CI files, every level
  published/flux_ci_mat.csv             lb/ub of the *.mat CI files, every level

SDs. The fits use sd = max(replicate SD, MIN_SD) with MIN_SD = 0.004 (0.4 mol%). sd_raw is
the replicate SD (ddof = 1); sd_floored marks the isotopologues raised to MIN_SD. With 3-4
replicates, near-zero isotopologues can have replicate SDs down to ~1e-8, and without a
minimum they dominate every fit. The paper instead floored and capped the variances with
percentiles (*_script.m, "account for low variance to avoid overfitting"); that value is
kept only as sd_paper, to check this parse against the .mat files and the SI s.e. columns.

Kept isotopologues: M+0..M+nC for 13C, and M+0..M+1 for 2H. The 2H data come from a single
deuterium, so M+2 and up are structural zeros of the correction, not measurements (the
script checks they are all zero), as is the zero padding beyond M+nC for 13C.

Run: uv run python data_sources/park2019/parse_park2019.py
"""

import difflib
import re
import subprocess
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import scipy.io as sio
import toml

warnings.filterwarnings("ignore", message="Unknown extension is not supported")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
RAW_DIR = SCRIPT_DIR / "raw"
GIBBSIT = RAW_DIR / "GibbsIT"
SI_PDF = RAW_DIR / "nature_si" / "41589_2019_364_MOESM1_ESM.pdf"
OUT_DIR = PROJECT_DIR / "models" / "park2019"

NETWORK_XML = {
    "ecoli": GIBBSIT / "ecoli_nupshift" / "ec_ccm.xml",
    "ibmk": GIBBSIT / "oligomycin" / "ibmk_ccm.xml",
    "clostridia": GIBBSIT / "clostridia" / "ccell.xml",
}

# ci_mat: (file, slot) of the published confidence intervals; slot 1 is the condition
# before the perturbation, 2 after (checked against the SI below where possible).
# si: (labelling table 2H, labelling table 13C, dG table, column index within each table).
# uptake: glucose uptake rate quoted in the main text (mmol/gCDW/h), None if not given.
CONDITIONS = {
    "ecoli_nh4": dict(label="E. coli N-replete (NH4Cl)", organism="Escherichia coli NCM3722",
                      network="ecoli", xlsx="ecoli_nupshift/ec_ccm.xlsx", mat="ecoli_nupshift/ec_nh4.mat",
                      ci_mat=None, si=(1, 2, 3, 0), uptake=None),
    "ecoli_arg": dict(label="E. coli N-limited (arginine)", organism="Escherichia coli NCM3722",
                      network="ecoli", xlsx="ecoli_nupshift/ec_ccm_arg.xlsx", mat="ecoli_nupshift/ec_arg.mat",
                      ci_mat=("ecoli_nupshift/nupshift.mat", 1), si=(1, 2, 3, 1), uptake=7.29),
    "ecoli_nup": dict(label="E. coli N-upshift (5 min)", organism="Escherichia coli NCM3722",
                      network="ecoli", xlsx="ecoli_nupshift/ec_ccm_nup.xlsx", mat="ecoli_nupshift/ec_nup.mat",
                      ci_mat=("ecoli_nupshift/nupshift.mat", 2), si=(1, 2, 3, 2), uptake=11.70),
    "ecoli_plim": dict(label="E. coli P-limited", organism="Escherichia coli RL3000",
                       network="ecoli", xlsx="ecoli_pupshift/ec_ccm_plim.xlsx", mat="ecoli_pupshift/ec_plim.mat",
                       ci_mat=("ecoli_pupshift/pupshift.mat", 1), si=(4, 5, 6, 0), uptake=3.0),
    "ecoli_pup": dict(label="E. coli P-upshift (5 min)", organism="Escherichia coli RL3000",
                      network="ecoli", xlsx="ecoli_pupshift/ec_ccm_pup.xlsx", mat="ecoli_pupshift/ec_pup.mat",
                      ci_mat=("ecoli_pupshift/pupshift.mat", 2), si=(4, 5, 6, 1), uptake=12.0),
    "ecoli_anaer": dict(label="E. coli anaerobic", organism="Escherichia coli NCM3722",
                        network="ecoli", xlsx="ecoli_oupshift/ec_ccm_olim.xlsx", mat="ecoli_oupshift/ec_olim.mat",
                        ci_mat=("ecoli_oupshift/oupshift.mat", 1), si=(4, 5, 6, 2), uptake=20.0),
    "ecoli_oup": dict(label="E. coli O2-upshift (5 min)", organism="Escherichia coli NCM3722",
                      network="ecoli", xlsx="ecoli_oupshift/ec_ccm_oup.xlsx", mat="ecoli_oupshift/ec_oup.mat",
                      ci_mat=("ecoli_oupshift/oupshift.mat", 2), si=(4, 5, 6, 3), uptake=13.0),
    "ibmk_dmso": dict(label="iBMK cells, DMSO (untreated)", organism="Mus musculus iBMK (Bax-/-Bak-/-)",
                      network="ibmk", xlsx="oligomycin/ibmk_dmso.xlsx", mat="oligomycin/ccm_dmso.mat",
                      ci_mat=("oligomycin/oligomycin.mat", 1), si=(7, 8, 9, 0), uptake=None),
    "ibmk_olig": dict(label="iBMK cells, oligomycin (30 min)", organism="Mus musculus iBMK (Bax-/-Bak-/-)",
                      network="ibmk", xlsx="oligomycin/ibmk_olig.xlsx", mat="oligomycin/ccm_olig.mat",
                      ci_mat=("oligomycin/oligomycin.mat", 2), si=(7, 8, 9, 1), uptake=None),
    "cacet": dict(label="C. acetobutylicum", organism="Clostridium acetobutylicum ATCC 824",
                  network="clostridia", xlsx="clostridia/cacet_mea.xlsx", mat="clostridia/cacet.mat",
                  ci_mat=("clostridia/clostridia.mat", 1), si=(10, 11, 12, 0), uptake=None),
    "ccell": dict(label="C. cellulolyticum", organism="Ruminiclostridium cellulolyticum ATCC 35319",
                  network="clostridia", xlsx="clostridia/ccell_mea.xlsx", mat="clostridia/ccell.mat",
                  ci_mat=("clostridia/clostridia.mat", 2), si=(10, 11, 12, 1), uptake=1.9),
}

# Sheet -> (tracer, metabolite suffix in the sheet), in the order the MATLAB scripts read them
SHEETS = {"5D": ("2H", "__5H"), "1_2_13C": ("13C", "__12C")}
TRACER_ELEMENT = {"13C": "C", "2H": "H"}
MAX_2H_ISOTOPOLOGUE = 1
MIN_SD = 0.004  # minimum SD of a fitted isotopologue (mole fraction)

# Variance rule of the published fits (*_script.m), used only for sd_paper
PAPER_ZERO_VAR = 0.01 ** 2
PAPER_MIN_VAR = 0.004 ** 2
PAPER_MAX_VAR = 0.035 ** 2

# The .mat CI files store 10 levels; Methods: 10%, 20%, ..., 90% and 99%
CI_LEVELS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 99]
CI_FLUX_COLUMNS = ["net", "xch", "f", "b", "ratio", "dG"]

SI_METABOLITE = {"G6P": "g6p", "F6P": "f6p", "FBP": "fbp", "DHAP": "dhap", "3PG": "pg3",
                 "23BPG": "bpg23", "PEP": "pep", "6PG": "pg6", "S7P": "s7p"}
# SI Tables 7 and 8 footnote: iBMK "G6P" is the 6PG measurement
SI_METABOLITE_OVERRIDE = {"ibmk": {"G6P": "pg6"}}
SI_DG_QUANTITIES = ["PGI:PFK", "PGI", "PFK", "FBA", "TPI", "GAPD:PGK", "PGM:ENO", "PGI:ENO"]
# Column layout of the numbers in each SI dG table: per condition (dG, s.e.), then P-values
SI_DG_LAYOUT = {
    3: ["dG0", "se0", "dG1", "se1", "dG2", "se2", "p2"],
    6: ["dG0", "se0", "dG1", "se1", "p1", "dG2", "se2", "dG3", "se3", "p3"],
    9: ["dG0", "se0", "dG1", "se1", "p1"],
    12: ["dG0", "se0", "dG1", "se1", "p1"],
}
SI_ROUNDING = 0.0005 + 1e-9  # SI percentages are rounded to 0.1%
SI_DG_ROUNDING = 0.005 + 1e-9

# Known, explained differences between the SI tables and the GibbsIT inputs. Each entry:
# (condition, tracer, metabolite) -> reason.
SI_MISMATCH_OK = {
    **{(c, "2H", "pep"): "PEP 2H (100% M+0) is shown in the SI but is no model input; enolase "
                         "removes the H5 label, so it carries no information"
       for c in CONDITIONS},
    **{(c, "2H", "dhap"): "every replicate is exactly 1.000/0.000; the SI prints the raw s.e. (0) "
                          "instead of the paper's floored variance"
       for c in ("cacet", "ccell")},
}

# The *_script.m files reread the xlsx (xlsreadplus, xlsreadineq, xlsreadfmea) after loading
# the .mat, so the xlsx is what the published fits used. Where the .mat holds a stale copy,
# the difference is recorded here instead of failing: (condition, item) -> reason.
MAT_DIFFERENCE_OK = {
    ("ibmk_dmso", "bounds"): "the .mat holds older bounds (glycogen, PYR_IN, R5P_IN); the script rereads the xlsx",
    ("ibmk_olig", "bounds"): "the .mat holds older bounds (glycogen, PYR_IN, R5P_IN); the script rereads the xlsx",
}


# ------------------------------------------------------------------ networks

def network_atoms(xml_path):
    """{metabolite: (n carbons, n hydrogens)} from a FluxML file."""
    root = ET.parse(xml_path).getroot()
    ns = {"f": "http://www.13cflux.net/fluxml"}
    return {p.get("id"): (int(p.get("C")), int(p.get("H")))
            for p in root.iterfind(".//f:pool", ns)}


# ------------------------------------------------------------------ xlsx

def read_mid_sheet(ws):
    """{metabolite name with suffix: array (n entries, n replicate columns)} of one sheet.

    Blank cells become NaN. A block starts at each row with a name in column A.
    """
    rows = [r for r in ws.iter_rows(values_only=True) if any(v is not None for v in r)]
    ncol = max(len(r) for r in rows)
    blocks, name = {}, None
    for r in rows:
        r = list(r) + [None] * (ncol - len(r))
        if isinstance(r[0], str):
            name = r[0].strip()
            blocks[name] = []
        values = [np.nan if v is None else float(v) for v in r[1:]]
        blocks[name].append(values)
    width = max(len(v) for b in blocks.values() for v in b)
    out = {}
    for name, b in blocks.items():
        arr = np.array([v + [np.nan] * (width - len(v)) for v in b])
        # drop replicate columns that are empty in every sheet row
        out[name] = arr
    keep = np.any(np.concatenate([~np.isnan(a) for a in out.values()]), axis=0)
    return {name: a[:, keep] for name, a in out.items()}


def matlab_prctile(x, p):
    """MATLAB prctile: linear interpolation at (i - 0.5)/n."""
    return float(np.percentile(np.asarray(x, float), p, method="hazen"))


def paper_variances(var):
    """The variance rule of the published fits (*_script.m) on the full padded vector."""
    var = var.copy()
    nz = var[var != 0]
    p25, p75 = matlab_prctile(nz, 25), matlab_prctile(nz, 75)
    var[var == 0] = PAPER_ZERO_VAR
    var[var < p25] = p25
    var[var < PAPER_MIN_VAR] = PAPER_MIN_VAR
    var[var > p75] = p75
    var[var > PAPER_MAX_VAR] = PAPER_MAX_VAR
    return var


def parse_mids(cond, info, atoms):
    """Replicates and summary statistics of one condition's MIDs, with the .mat check.

    Replicates come from the xlsx. A metabolite that only the .mat holds (C. cellulolyticum:
    r5p and xu5p for 2H, pg3 and xu5p for 13C) is taken from the .mat's raw replicates
    (source = 'mat'). Order follows the .mat, which is the order the paper's variance rule
    saw, so sd_paper can be checked against the .mat var exactly.
    """
    wb = openpyxl.load_workbook(GIBBSIT / info["xlsx"], data_only=True)
    xlsx = {}
    for sheet, (tracer, suffix) in SHEETS.items():
        for name, arr in read_mid_sheet(wb[sheet]).items():
            if not name.endswith(suffix):
                raise ValueError(f"{cond}: {name} in sheet {sheet}")
            xlsx[name] = arr

    mat = sio.loadmat(GIBBSIT / info["mat"], squeeze_me=True, struct_as_record=False)
    mat_names = list(mat["mea"]._fieldnames)
    if set(xlsx) - set(mat_names):
        raise ValueError(f"{cond}: xlsx metabolites missing from .mat: {set(xlsx) - set(mat_names)}")
    blocks = []  # (tracer, metabolite, name, values (entries x replicates), source)
    for name in mat_names:
        tracer, suffix = next(v for v in SHEETS.values() if name.endswith(v[1]))
        if name in xlsx:
            blocks.append((tracer, name[: -len(suffix)], name, xlsx[name], "xlsx"))
        else:
            raw = np.atleast_2d(getattr(mat["raw"], name)).T
            blocks.append((tracer, name[: -len(suffix)], name, raw, "mat"))

    # MATLAB: mean over the samples whose M+0 is present; variance per entry, NaN-pairwise
    means, variances = [], []
    for tracer, met, name, arr, source in blocks:
        samples = arr[:, ~np.isnan(arr[0])]
        if np.isnan(samples).any():
            raise ValueError(f"{cond}: {name} has a partly missing sample")
        means.append(samples.mean(axis=1))
        variances.append(np.array([np.var(row[~np.isnan(row)], ddof=1) for row in arr]))
    var_all = np.concatenate(variances)
    var_paper = paper_variances(var_all)

    # Check against the processed inputs of the published fit
    mat_mean = np.concatenate([np.atleast_1d(getattr(mat["mea"], n)) for n in mat_names])
    if not np.allclose(np.concatenate(means), mat_mean, atol=1e-12, rtol=0):
        raise ValueError(f"{cond}: means differ from .mat mea")
    if not np.allclose(var_paper, np.diag(mat["var"]), atol=1e-15, rtol=1e-10):
        raise ValueError(f"{cond}: paper variances differ from .mat var")

    rep_rows, rows = [], []
    offset = 0
    for (tracer, met, name, arr, source), var, mean in zip(blocks, variances, means):
        n_entries = arr.shape[0]
        sl = slice(offset, offset + n_entries)
        offset += n_entries
        nC, nH = atoms[met]
        n_atoms = nC if tracer == "13C" else nH
        n_keep = n_atoms + 1 if tracer == "13C" else MAX_2H_ISOTOPOLOGUE + 1
        dropped = arr[n_keep:]
        if np.nanmax(np.abs(dropped), initial=0.0) > 0:
            raise ValueError(f"{cond}: {name} has nonzero values beyond M+{n_keep - 1}")
        n_samples = int((~np.isnan(arr[0])).sum())
        for k in range(n_keep):
            for j in range(arr.shape[1]):
                if not np.isnan(arr[k, j]):
                    rep_rows.append(dict(tracer=tracer, metabolite=met, isotopologue=k,
                                         replicate=j + 1, value=arr[k, j], source=source))
            rows.append(dict(
                tracer=tracer, metabolite=met,
                emu=f"{met}_{''.join(str(i) for i in range(1, n_atoms + 1))}",
                n_atoms=n_atoms, isotopologue=k, mean=mean[k], n=n_samples, source=source,
                sd_raw=float(np.sqrt(var[k])),
                sd_paper=float(np.sqrt(var_paper[sl][k])),
            ))
    mid = pd.DataFrame(rows)
    mid["sd_floored"] = mid["sd_raw"] < MIN_SD
    mid["sd"] = np.maximum(mid["sd_raw"], MIN_SD)
    mid = mid[["tracer", "metabolite", "emu", "n_atoms", "isotopologue", "mean", "n", "sd",
               "sd_floored", "sd_raw", "sd_paper", "source"]]
    return pd.DataFrame(rep_rows), mid, mat


# ------------------------------------------------------------------ bounds and fluxes

def fmt(v):
    return "%g" % v


def parse_bounds(cond, info, mat):
    """Bounds of the 'net' and 'xch' sheets, checked against the .mat ineqStr."""
    wb = openpyxl.load_workbook(GIBBSIT / info["xlsx"], data_only=True)
    rows, text = [], []
    for sheet in ("net", "xch"):
        for a, op, c in wb[sheet].iter_rows(min_col=1, max_col=3, values_only=True):
            if a is None and c is None:
                continue
            if op not in ("<=", "&lt;="):
                raise ValueError(f"{cond} {sheet}: operator {op!r}")
            if isinstance(a, str) and not isinstance(c, str):
                name, lb, ub = a.strip(), -np.inf, float(c)
                text.append(f"{name}<={fmt(c)}")
            elif isinstance(c, str) and not isinstance(a, str):
                name, lb, ub = c.strip(), float(a), np.inf
                text.append(f"{fmt(a)}<={name}")
            else:
                raise ValueError(f"{cond} {sheet}: row {a, op, c}")
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ValueError(f"{cond} {sheet}: expression bound {name!r}")
            rows.append(dict(reaction=name, kind=sheet, lb=lb, ub=ub))
    ineq = [str(s) for s in mat["ineqStr"]]
    first = next(i for i, s in enumerate(ineq) if "<=" in s)
    diff = [line for line in difflib.unified_diff(ineq[first:], text, "mat", "xlsx", lineterm="", n=0)
            if line[:1] in "+-" and line[:3] not in ("+++", "---")]
    df = pd.DataFrame(rows)
    # One row per (reaction, kind): the tightest lower and upper bound
    bounds = (df.groupby(["reaction", "kind"], sort=False)
                .agg(lb=("lb", "max"), ub=("ub", "min")).reset_index())
    return bounds, diff


def parse_fluxes(cond, info, mat):
    wb = openpyxl.load_workbook(GIBBSIT / info["xlsx"], data_only=True)
    rows = [dict(reaction=str(r[0]).strip(), mean=float(r[1]), var=float(r[2]))
            for r in wb["fmea"].iter_rows(min_col=1, max_col=3, values_only=True)
            if isinstance(r[0], str)]
    df = pd.DataFrame(rows)
    fm = mat["fmea"]
    if (list(map(str, np.atleast_1d(mat["fmeaStr"]))) != df["reaction"].tolist()
            or not np.allclose(df["mean"], np.atleast_1d(fm.avg), atol=1e-12)
            or not np.allclose(df["var"], np.atleast_1d(fm.var), atol=1e-15)):
        raise ValueError(f"{cond}: measured fluxes differ from .mat fmea")
    df["sd"] = np.sqrt(df["var"])
    return df[["reaction", "mean", "sd", "var"]]


# ------------------------------------------------------------------ published CIs (.mat)

def parse_ci_mats():
    dg_rows, flux_rows = [], []
    for cond, info in CONDITIONS.items():
        if info["ci_mat"] is None:
            continue
        path, slot = info["ci_mat"]
        d = sio.loadmat(GIBBSIT / path, squeeze_me=True, struct_as_record=False)
        model = sio.loadmat(GIBBSIT / info["mat"], squeeze_me=True, struct_as_record=False)["model"]
        rxns = [str(r) for r in model.rxns]
        for level, lub, lb, ub in zip(CI_LEVELS, d[f"lub{slot}"], d[f"lb{slot}"], d[f"ub{slot}"]):
            for name, dg_lo, dg_hi, r_lo, r_hi in lub:
                dg_rows.append(dict(condition=cond, source=path, slot=slot, level=level,
                                    quantity=str(name), dG_lo=float(dg_lo), dG_hi=float(dg_hi),
                                    ratio_lo=float(r_lo), ratio_hi=float(r_hi)))
            if lb.shape[0] != len(rxns):
                raise ValueError(f"{cond}: {path} has {lb.shape[0]} reactions, model {len(rxns)}")
            for i, rxn in enumerate(rxns):
                row = dict(condition=cond, source=path, slot=slot, level=level, reaction=rxn)
                for j, col in enumerate(CI_FLUX_COLUMNS):
                    row[f"{col}_lo"] = float(lb[i, j])
                    row[f"{col}_hi"] = float(ub[i, j])
                flux_rows.append(row)
    return pd.DataFrame(dg_rows), pd.DataFrame(flux_rows)


# ------------------------------------------------------------------ SI tables (PDF)

def pdf_words():
    """Words of the SI PDF with page and bounding box (pdftotext -tsv)."""
    tsv = subprocess.run(["pdftotext", "-tsv", str(SI_PDF), "-"], capture_output=True,
                         text=True, check=True).stdout
    rows = []
    for line in tsv.splitlines()[1:]:
        f = line.split("\t")
        if len(f) < 12 or f[0] != "5" or f[11].startswith("###"):
            continue
        rows.append(dict(page=int(f[1]), left=float(f[6]), top=float(f[7]),
                         width=float(f[8]), text=f[11]))
    w = pd.DataFrame(rows)
    w["x"] = w["left"] + w["width"] / 2
    return w


def table_regions(words):
    """{table number: words of that table} split at the 'Supplementary Table N.' headings."""
    heads = []
    for page, pw in words.groupby("page"):
        pw = pw.sort_values(["top", "left"]).reset_index(drop=True)
        for i in range(len(pw) - 2):
            if pw.text[i] == "Supplementary" and pw.text[i + 1] == "Table" and re.fullmatch(r"\d+\.", pw.text[i + 2]):
                heads.append((page, pw.top[i], int(pw.text[i + 2][:-1])))
    regions = {}
    for k, (page, top, num) in enumerate(heads):
        nxt = heads[k + 1] if k + 1 < len(heads) else None
        end = nxt[1] if nxt and nxt[0] == page else np.inf
        regions[num] = words[(words.page == page) & (words.top >= top) & (words.top < end)]
    return regions


def lines(region, tol=2.0):
    """Words grouped into lines by their top coordinate."""
    out = []
    for _, w in region.sort_values(["top", "left"]).iterrows():
        if out and abs(w.top - out[-1][0]) <= tol:
            out[-1][1].append(w)
        else:
            out.append([w.top, [w]])
    return [ws for _, ws in out]


def parse_si_mid_table(region, num, conds, tracer, network):
    headers = region[region.text.isin(["Measured", "s.e.", "Simulated"])].sort_values("x")
    kinds = headers.text.tolist()
    if kinds != ["Measured", "s.e.", "Simulated"] * len(conds):
        raise ValueError(f"SI Table {num}: header {kinds}")
    centers = headers.x.to_numpy()
    rename = {**SI_METABOLITE, **SI_METABOLITE_OVERRIDE.get(network, {})}
    rows, metabolite = [], None
    for ws in lines(region):
        if ws[0].text.rstrip("*") in SI_METABOLITE:
            metabolite = ws[0].text.rstrip("*")
        labels = [w for w in ws if re.fullmatch(r"M\+\d+", w.text)]
        if not labels:
            continue
        k = int(labels[0].text[2:])
        values = [w for w in ws if w.text.endswith("%") and w.left > labels[0].left]
        cols = [int(np.argmin(np.abs(centers - w.x))) for w in values]
        if len(set(cols)) != len(cols):
            raise ValueError(f"SI Table {num}: ambiguous columns in {metabolite} M+{k}")
        cells = {c: float(w.text[:-1]) / 100 for c, w in zip(cols, values)}
        for i, cond in enumerate(conds):
            row = dict(table=num, condition=cond, tracer=tracer, si_metabolite=metabolite,
                       metabolite=rename[metabolite], isotopologue=k)
            for j, kind in enumerate(["measured", "se", "simulated"]):
                row[kind] = cells.get(3 * i + j, np.nan)
            rows.append(row)
    return rows


def parse_si_dg_table(region, num, conds):
    layout = SI_DG_LAYOUT[num]
    rows = []
    for ws in lines(region):
        if ws[0].text not in SI_DG_QUANTITIES:
            continue
        numbers = [float(w.text) for w in ws if re.fullmatch(r"-?\d+\.\d+", w.text)]
        if len(numbers) != len(layout):
            raise ValueError(f"SI Table {num} {ws[0].text}: {numbers}")
        vals = dict(zip(layout, numbers))
        names = [w.text for w in ws[1:] if not re.fullmatch(r"-?\d+\.\d+", w.text)]
        for i, cond in enumerate(conds):
            rows.append(dict(table=num, condition=cond, quantity=ws[0].text,
                             reaction_text=" ".join(names), dG=vals[f"dG{i}"], se=vals[f"se{i}"],
                             p_value=vals.get(f"p{i}", np.nan)))
    return rows


def parse_si():
    words = pdf_words()
    regions = table_regions(words)
    by_table = {}
    for cond, info in CONDITIONS.items():
        t2h, t13c, tdg, col = info["si"]
        for t in (t2h, t13c, tdg):
            by_table.setdefault(t, {})[col] = cond
    mid_rows, dg_rows = [], []
    for cond, info in CONDITIONS.items():
        t2h, t13c, tdg, col = info["si"]
        if col != 0:
            continue
        for t, tracer in ((t2h, "2H"), (t13c, "13C")):
            conds = [by_table[t][i] for i in sorted(by_table[t])]
            mid_rows += parse_si_mid_table(regions[t], t, conds, tracer, info["network"])
        conds = [by_table[tdg][i] for i in sorted(by_table[tdg])]
        dg_rows += parse_si_dg_table(regions[tdg], tdg, conds)
    return pd.DataFrame(mid_rows), pd.DataFrame(dg_rows)


def check_against_si(cond, mid, mid_si):
    """Measured means and s.e. (from the paper's variances) against the SI tables."""
    si = mid_si[(mid_si.condition == cond) & mid_si.measured.notna()]
    merged = si.merge(mid, on=["tracer", "metabolite", "isotopologue"], how="left")
    problems = []
    for _, r in merged.iterrows():
        key = (cond, r.tracer, r.metabolite)
        if pd.isna(r["mean"]):
            problems.append((key, f"M+{r.isotopologue} in the SI but not in the GibbsIT input"))
            continue
        se_paper = r.sd_paper / np.sqrt(r.n)
        if abs(r.measured - r["mean"]) > SI_ROUNDING or abs(r.se - se_paper) > SI_ROUNDING:
            problems.append((key, f"M+{r.isotopologue}: SI {r.measured:.3f} ± {r.se:.3f}, "
                                  f"input {r['mean']:.4f} ± {se_paper:.4f}"))
    return problems


# ------------------------------------------------------------------ main

def main():
    (OUT_DIR / "published").mkdir(parents=True, exist_ok=True)
    atoms = {net: network_atoms(path) for net, path in NETWORK_XML.items()}
    mid_si, dg_si = parse_si()

    problems = []
    for cond, info in CONDITIONS.items():
        out = OUT_DIR / "measurements" / cond
        out.mkdir(parents=True, exist_ok=True)
        reps, mid, mat = parse_mids(cond, info, atoms[info["network"]])
        bounds, diff = parse_bounds(cond, info, mat)
        if diff:
            reason = MAT_DIFFERENCE_OK.get((cond, "bounds"))
            print(f"  {cond}: bounds differ from .mat ineqStr: {diff}" + (f"  [{reason}]" if reason else ""))
            if reason is None:
                raise ValueError(f"{cond}: bounds differ from .mat ineqStr")
        fluxes = parse_fluxes(cond, info, mat)
        reps.to_csv(out / "mid_replicates.csv", index=False)
        mid.to_csv(out / "mid.csv", index=False)
        bounds.to_csv(out / "bounds.csv", index=False)
        fluxes.to_csv(out / "fluxes.csv", index=False)
        problems += check_against_si(cond, mid, mid_si)
        n13, n2 = (mid.tracer == "13C").sum(), (mid.tracer == "2H").sum()
        print(f"{cond:12s} {n13:3d} 13C + {n2:2d} 2H isotopologues "
              f"({mid.sd_floored.sum()} floored SDs), {len(fluxes)} fluxes, {len(bounds)} bounds")

    unexplained = [(k, msg) for k, msg in problems if k not in SI_MISMATCH_OK]
    for k, msg in problems:
        note = SI_MISMATCH_OK.get(k)
        print(f"  SI vs input {k}: {msg}" + (f"  [{note}]" if note else ""))
    if unexplained:
        raise ValueError(f"{len(unexplained)} unexplained differences between SI and inputs")

    dg_ci, flux_ci = parse_ci_mats()
    mid_si.to_csv(OUT_DIR / "published" / "mid_si.csv", index=False)
    dg_si.to_csv(OUT_DIR / "published" / "dG_si.csv", index=False)
    dg_ci.to_csv(OUT_DIR / "published" / "dG_ci_mat.csv", index=False)
    flux_ci.to_csv(OUT_DIR / "published" / "flux_ci_mat.csv", index=False)

    conditions = {
        cond: {
            "label": info["label"], "organism": info["organism"], "network": info["network"],
            "xlsx": f"data_sources/park2019/raw/GibbsIT/{info['xlsx']}",
            "mat": f"data_sources/park2019/raw/GibbsIT/{info['mat']}",
            "ci_mat": (f"data_sources/park2019/raw/GibbsIT/{info['ci_mat'][0]}" if info["ci_mat"] else ""),
            "ci_slot": info["ci_mat"][1] if info["ci_mat"] else 0,
            "si_tables": list(info["si"][:3]), "si_column": info["si"][3],
            "glucose_uptake_mmol_gCDW_h": info["uptake"] if info["uptake"] is not None else "",
        }
        for cond, info in CONDITIONS.items()
    }
    header = ("# Park et al. 2019 conditions. Written by data_sources/park2019/parse_park2019.py.\n"
              "# Fluxes are normalised to glucose uptake = 1; glucose_uptake is the rate quoted\n"
              "# in the main text (empty if not given).\n")
    (OUT_DIR / "conditions.toml").write_text(header + toml.dumps(conditions))
    print(f"SI: {len(mid_si)} MID rows, {len(dg_si)} dG rows; .mat CIs: {len(dg_ci)} dG rows")


if __name__ == "__main__":
    main()
