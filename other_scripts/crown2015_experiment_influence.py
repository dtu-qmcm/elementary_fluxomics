#!/usr/bin/env python3
"""
Which of Crown et al.'s (2015) 14 parallel labelling experiments make the elementary and the
lumped fits' fluxes differ? Reads the refits of other_scripts/crown2015_experiment_influence.m
(one folder per subset): both networks fitted to all 14 experiments ('full'), to all but one
('loo_<id>'), to one alone ('only_<id>'), and to groups of experiments alone or left out
('group_only_<name>', 'group_drop_<name>').

For every fit it takes the fluxes that separate the two full-data fits (KEY_FLUXES; an
elementary reaction's flux is its first, CO2-releasing step's) and the exchange fluxes of the
CO2-releasing steps (KEY_EXCHANGES), and, per subset:
  - the gap elementary − lumped of each key flux, and that gap as a fraction of the
    full-data gap (1: unchanged; 0: the difference is gone);
  - ΔSSR = SSR_lumped − SSR_elementary, Δk and the likelihood-ratio test p = P(χ²(Δk) > ΔSSR)
    (nested: release steps at equilibrium give the lumped network);
and, at the two full-data fits, each experiment's and each fragment's share of ΔSSR.

Outputs, in results/other_scripts/crown2015_experiment_influence/:
  summary.csv, fluxes.csv, experiment_ssr.csv, start_objectives.csv
                            the subset folders' tables joined
  key_fluxes.csv            per subset and model: SSR_verified, dof, the key fluxes and
                            exchange fluxes
  difference_by_subset.csv  per subset: ΔSSR, Δk, LRT p, and per key flux the gap and its
                            fraction of the full-data gap
  full_fit_ssr.csv          per experiment and fragment of the full-data fits: SSR of each
                            model and the difference
  figures/experiment_influence.png/pdf
        rows: ΔSSR and the key fluxes; columns: one experiment left out, one experiment
        alone, groups; lumped and elementary fit per subset, the full-data fits as dashed
        lines

Run: uv run python other_scripts/crown2015_experiment_influence.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import toml
from scipy.stats import chi2

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR / "paper_scripts" / "common"))
from style import DOUBLE_COL, apply_style  # noqa: E402

RESULTS = PROJECT_DIR / "results" / "other_scripts" / "crown2015_experiment_influence"
FIG_DIR = RESULTS / "figures"
TRACERS = PROJECT_DIR / "models" / "ecoli_crown2015" / "measurements" / "tracers.toml"
ALPHA = 0.05

# key flux: (label, lumped reactions, elementary reactions); the flux is the sum of the nets
KEY_FLUXES = {
    "glyoxylate_shunt": ("Isocitrate lyase\n(v29)", ["v29"], ["v29"]),
    "icdh": ("Isocitrate DH\n(v23)", ["v23"], ["v23_1"]),
    "akgdh": ("2-Oxoglutarate DH\n(v24)", ["v24"], ["v24"]),
    "malic_enzyme": ("Malic enzymes\n(v31 + v32)", ["v31", "v32"], ["v31_1", "v32_1"]),
    "ppc": ("PEP carboxylase\n(v33)", ["v33"], ["v33"]),
}
# exchange fluxes of the CO2-releasing steps: (lumped reactions, elementary reactions), summed;
# the lumped malic enzymes are irreversible (exchange 0)
KEY_EXCHANGES = {
    "icdh_xch": (["v23"], ["v23_1"]),
    "malic_decarboxylation_xch": ([], ["v31_1", "v32_1"]),
}
KIND_ORDER = {"full": 0, "loo": 1, "only": 2, "group_only": 3, "group_drop": 4}
GROUP_LABEL = {"group_only_better": "10 better alone",
               "group_only_worse": "4 worse alone",
               "group_only_top3": "[2,3],[5],[6] alone",
               "group_drop_top3": "all but [2,3],[5],[6]"}
COLOR_LUMPED = "#191919"
COLOR_ELEMENTARY = "#f47230"   # validated categorical slot 2 (dataviz default palette)
COLOR_MUTED = "#999999"


def key_fluxes(fluxes, summary):
    """One row per subset and model: SSR, dof, n_params and the key fluxes."""
    idx = fluxes.set_index(["subset", "model", "reaction"])
    net, xch = idx.net, idx.xch
    rows = []
    for r in summary.itertuples():
        row = {"subset": r.subset, "kind": r.kind, "experiment": r.experiment_changed,
               "model": r.model, "SSR_verified": r.SSR_verified, "dof": r.dof,
               "n_params": r.n_params}
        for key, (_, lumped, elementary) in KEY_FLUXES.items():
            ids = lumped if r.model == "lumped" else elementary
            row[key] = sum(net[(r.subset, r.model, rid)] for rid in ids)
        for key, (lumped, elementary) in KEY_EXCHANGES.items():
            ids = lumped if r.model == "lumped" else elementary
            row[key] = sum(xch[(r.subset, r.model, rid)] for rid in ids)
        rows.append(row)
    return pd.DataFrame(rows)


def differences(keys):
    """One row per subset: ΔSSR, LRT and the elementary − lumped gap of each key flux."""
    wide = keys.pivot(index="subset", columns="model")
    full = wide.loc["full"]
    rows = []
    for subset, w in wide.iterrows():
        dssr = w[("SSR_verified", "lumped")] - w[("SSR_verified", "elementary")]
        dk = int(w[("n_params", "elementary")] - w[("n_params", "lumped")])
        row = {"subset": subset, "kind": w[("kind", "lumped")],
               "experiment": w[("experiment", "lumped")],
               "SSR_lumped": w[("SSR_verified", "lumped")],
               "SSR_elementary": w[("SSR_verified", "elementary")],
               "dSSR": dssr, "dk": dk, "LRT_p": chi2.sf(max(dssr, 0.0), dk)}
        for key in KEY_FLUXES:
            gap = w[(key, "elementary")] - w[(key, "lumped")]
            full_gap = full[(key, "elementary")] - full[(key, "lumped")]
            row[f"{key}_lumped"] = w[(key, "lumped")]
            row[f"{key}_elementary"] = w[(key, "elementary")]
            row[f"{key}_gap"] = gap
            row[f"{key}_gap_fraction"] = gap / full_gap
        for key in KEY_EXCHANGES:
            row[f"{key}_lumped"] = w[(key, "lumped")]
            row[f"{key}_elementary"] = w[(key, "elementary")]
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(["kind", "subset"], key=lambda s: s.map(KIND_ORDER) if
                           s.name == "kind" else s).reset_index(drop=True)


def full_fit_ssr(essr):
    """SSR of each experiment and fragment at the two full-data fits."""
    f = essr[essr.subset == "full"]
    t = f.pivot_table(index=["experiment", "fragment"], columns="model", values="SSR",
                      aggfunc="sum").reset_index()
    t["dSSR"] = t.lumped - t.elementary
    return t[["experiment", "fragment", "lumped", "elementary", "dSSR"]]


def plot(diff, labels, order):
    apply_style()
    rows = [("dSSR", "ΔSSR\n(lumped − elem.)")] + \
           [(key, lab) for key, (lab, _, _) in KEY_FLUXES.items()]
    groups = [g for g in GROUP_LABEL if g in set(diff.subset)]
    fig, axes = plt.subplots(len(rows), 3, figsize=(DOUBLE_COL, 1.3 * len(rows) + 1.1),
                             sharex="col", sharey="row",
                             gridspec_kw={"width_ratios": [len(order), len(order),
                                                           max(len(groups), 1) + 0.6]})
    full = diff[diff.kind == "full"].iloc[0]
    columns = [("One experiment left out", diff[diff.kind == "loo"].set_index("experiment")
                .loc[order], [labels[e] for e in order]),
               ("One experiment alone", diff[diff.kind == "only"].set_index("experiment")
                .loc[order], [labels[e] for e in order]),
               ("Groups", diff.set_index("subset").loc[groups],
                [GROUP_LABEL[g] for g in groups])]
    for col, (title, d, ticks) in enumerate(columns):
        x = np.arange(len(d))
        for row, (key, lab) in enumerate(rows):
            ax = axes[row, col]
            if key == "dSSR":
                ax.axhline(full.dSSR, color=COLOR_MUTED, ls="--", lw=0.8)
                ax.axhline(chi2.ppf(1 - ALPHA, int(full.dk)), color=COLOR_MUTED, ls=":", lw=0.8)
                ax.plot(x, d.dSSR, "o", ms=4, color=COLOR_LUMPED, ls="none")
            else:
                ax.axhline(full[f"{key}_lumped"], color=COLOR_LUMPED, ls="--", lw=0.8)
                ax.axhline(full[f"{key}_elementary"], color=COLOR_ELEMENTARY, ls="--", lw=0.8)
                ax.plot(x, d[f"{key}_lumped"], "o", ms=4.5, mfc="white", color=COLOR_LUMPED,
                        ls="none", label="lumped")
                ax.plot(x, d[f"{key}_elementary"], "o", ms=3, color=COLOR_ELEMENTARY,
                        ls="none", label="elementary")
            if col == 0:
                ax.set_ylabel(lab, fontsize=6.5)
            ax.grid(axis="y", color="#e6e6e6", lw=0.5)
            ax.set_xlim(-0.6, len(d) - 0.4)
        axes[0, col].set_title(title, fontsize=8.5)
        axes[-1, col].set_xticks(x)
        axes[-1, col].set_xticklabels(ticks, rotation=60, ha="right", fontsize=6)
    axes[1, 0].legend(loc="best", fontsize=6.5, frameon=False)
    fig.text(0.01, 0.004, "Dashed: fits to all 14 experiments (top row: their ΔSSR; dotted: "
             f"95% χ²({int(full.dk)}) threshold). Fluxes per 100 glucose; an elementary "
             "reaction's is its CO2-releasing step's.\nGroups: the 10 experiments the "
             "elementary fit to all 14 fits better, the 4 it fits worse, and the three that "
             "gain most ([2,3], [5], [6]Glc).", fontsize=6, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"experiment_influence.{ext}", dpi=300)
    plt.close(fig)


def join_subsets():
    """The subset folders' tables, joined and written to RESULTS."""
    out = {}
    for name in ("summary", "fluxes", "experiment_ssr", "start_objectives"):
        files = sorted((RESULTS / "subsets").glob(f"*/{name}.csv"))
        if not files:
            raise FileNotFoundError(f"no {name}.csv under {RESULTS / 'subsets'}")
        out[name] = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        out[name].to_csv(RESULTS / f"{name}.csv", index=False)
    return out


def main():
    tables = join_subsets()
    summary, fluxes, essr = tables["summary"], tables["fluxes"], tables["experiment_ssr"]
    summary.experiment_changed = summary.experiment_changed.fillna("")
    bad = summary[summary.consistent == 0]
    if len(bad):
        print("warning: INCA SSR and SSR_verified differ for", bad[["subset", "model"]].values.tolist())

    keys = key_fluxes(fluxes, summary)
    keys.to_csv(RESULTS / "key_fluxes.csv", index=False)
    diff = differences(keys)
    diff.to_csv(RESULTS / "difference_by_subset.csv", index=False)
    ffs = full_fit_ssr(essr)
    ffs.to_csv(RESULTS / "full_fit_ssr.csv", index=False)

    spec = toml.load(TRACERS)["tracers"]
    labels = {k: v["label"] for k, v in spec.items()}
    order = list(spec)

    pd.set_option("display.width", 200)
    print("Full-data fits, ΔSSR by experiment (lumped − elementary):")
    print(ffs.groupby("experiment")[["lumped", "elementary", "dSSR"]].sum()
          .loc[order].round(2).to_string())
    cols = ["subset", "SSR_lumped", "SSR_elementary", "dSSR", "LRT_p"] + \
        [f"{k}_gap" for k in KEY_FLUXES]
    print(diff[cols].round(3).to_string(index=False))
    cols = ["subset"] + [f"{k}_{m}" for k in KEY_EXCHANGES for m in ("lumped", "elementary")]
    print(diff[cols].round(3).to_string(index=False))
    plot(diff, labels, order)


if __name__ == "__main__":
    main()
