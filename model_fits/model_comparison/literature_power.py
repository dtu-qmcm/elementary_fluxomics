#!/usr/bin/env python3
"""
Power of the published labelling experiments to show the elementary steps of aldolase, isocitrate
dehydrogenase and malic enzyme, from literature_power_screen.m (noise-free signal lambda) and
literature_power_noise.m (noisy data, optional).

Power: probability that the likelihood-ratio test (5%) prefers the mechanistic network when the
mechanism is real, P(chi2(dk, lambda) > chi2_0.95(dk)). With no signal it is 5%. The real SSR
drops of the INCA fits are listed next to it.

power_actual_noise is less conservative: most fits have a reduced SSR far below 1, so the SDs
overstate the noise. lambda is divided by the reduced SSR of the study's lumped fit, and the
threshold is chi2_0.95(1) = 3.84, close to the thresholds of the noisy simulations (1.9-4.3).

Outputs, in results/model_fits/literature_power/: power.csv, noise_summary.csv

Run: uv run python model_fits/model_comparison/literature_power.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, ncx2

PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_DIR / "results" / "model_fits"
OUT_DIR = RESULTS / "literature_power"
ALPHA = 0.05
LOW, HIGH = 0.2, 0.8


def power(lam, dk):
    return ncx2.sf(chi2.ppf(1 - ALPHA, dk), dk, np.maximum(lam, 1e-9))


def real_drops():
    lit = pd.read_csv(RESULTS / "literature_inca" / "model_comparison.csv")
    crown = pd.read_csv(RESULTS / "crown2015_experiment_influence" / "difference_by_subset.csv")
    crown = crown.assign(study="crown2015", fit=crown.subset.replace("full", "all_14"))
    return pd.concat([lit, crown]).set_index(["study", "fit"]).dSSR


def main():
    t = pd.read_csv(OUT_DIR / "screen.csv")
    if t.SSR_at_truth.max() > 1e-3 or t[t.scenario == "nested"]["lambda"].max() > 1e-2:
        raise ValueError("the simulated data do not reproduce their truth")
    t["power"] = power(t["lambda"], t.dk)
    t["real_drop"] = real_drops().reindex(pd.MultiIndex.from_frame(t[["study", "fit"]])).to_numpy()
    c = pd.read_csv(RESULTS / "literature_inca" / "model_comparison.csv").set_index(["study", "fit"])
    reduced = (c.SSR_lumped / c.dof_lumped).clip(upper=1)
    t["reduced_SSR"] = reduced.reindex(pd.MultiIndex.from_frame(t[["study", "fit"]])).to_numpy()
    t["power_actual_noise"] = ncx2.sf(chi2.ppf(1 - ALPHA, 1), 1,
                                      np.maximum(t["lambda"] / t.reduced_SSR, 1e-9))
    t.to_csv(OUT_DIR / "power.csv", index=False)
    lit = t[(t.study != "crown2015") & (t.scenario != "nested")]
    print(lit.pivot(index=["study", "fit", "real_drop"], columns="scenario",
                    values=["lambda", "power"]).round(3).to_string())
    print(t[t.study == "crown2015"][["fit", "scenario", "lambda", "power", "real_drop",
                                      "n_within_0p1"]].round(3).to_string(index=False))
    for column in ("power", "power_actual_noise"):
        print(column, lit.groupby("scenario")[column].agg(
            n="size", median="median", largest="max", low=lambda p: (p < LOW).sum(),
            high=lambda p: (p > HIGH).sum()).round(3).to_string(), sep="\n")
    print("worst agreement between starts:",
          t.nsmallest(5, "n_within_0p1")[["study", "fit", "scenario", "n_within_0p1"]].to_string())

    noise = OUT_DIR / "noise.csv"
    if noise.exists():
        n = pd.read_csv(noise)
        null = n[n.mechanism == "without"].groupby(["study", "fit"])["drop"]
        rows = []
        for (study, fit, scenario), g in n[n.mechanism == "with"].groupby(
                ["study", "fit", "scenario"]):
            without = null.get_group((study, fit))
            threshold = without.quantile(1 - ALPHA)
            screen = t[(t.study == study) & (t.fit == fit) & (t.scenario == scenario)].iloc[0]
            rows.append(dict(study=study, fit=fit, scenario=scenario, n=len(g),
                             threshold=threshold, chi2_threshold=chi2.ppf(1 - ALPHA, screen.dk),
                             median_drop_without=without.median(), median_drop_with=g["drop"].median(),
                             power_simulated=(g["drop"] > threshold).mean(),
                             power_chi2_threshold=(g["drop"] > chi2.ppf(1 - ALPHA, screen.dk)).mean(),
                             power_from_lambda=screen.power, real_drop=screen.real_drop))
        s = pd.DataFrame(rows)
        s.to_csv(OUT_DIR / "noise_summary.csv", index=False)
        print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
