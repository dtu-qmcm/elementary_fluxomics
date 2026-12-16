# E. coli Crown et al. 2015 Model

## Source

**Paper**: "Integrated 13C-metabolic flux analysis of 14 parallel labeling experiments in Escherichia coli"

**Authors**: Crown SB, Long CP, Antoniewicz MR

**Journal**: Metabolic Engineering, 2015, Volume 28, Pages 151-158

**DOI**: 10.1016/j.ymben.2015.01.001

**PMID**: 25596508

## Model Description

This directory contains the E. coli metabolic network model used for COMPLETE-MFA (complementary parallel labeling experiments technique for metabolic flux analysis). The model includes:

- **Central carbon metabolism**: Glycolysis, pentose phosphate pathway, TCA cycle
- **Anaplerotic reactions**: PEP carboxylase, malic enzyme
- **Amino acid biosynthesis**: Lumped pathways for all proteinogenic amino acids
- **Biomass formation**: Lumped reaction representing cell growth

## Original Data Location

The original supplementary materials are available at:
- https://www.sciencedirect.com/science/article/abs/pii/S1096717615000038
- https://pmc.ncbi.nlm.nih.gov/articles/PMC5845449/

Supplementary files (in `data_sources/crown2015/`, as `NIHMS940978-supplement-Supplement_N.*`):
1. **Supplement 1 (Excel)**: Table S4, net and exchange fluxes with 95% CI for the 14 single-tracer fits and the COMPLETE-MFA fit
2. **Supplement 2 (Excel)**: Table S3, mass isotopomer distributions of biomass amino acids for all 14 experiments
3. **Supplement 3 (Word)**: Table captions only
4. **Supplement 4 (Word)**: Table S1, network model with atom transitions

Table S2 (biomass and glucose measurements) is in none of them; growth rates and yields are in Table 2 of the paper.

## Files in This Directory

### Model Files

Generated from Tables S1 and S4 by `data_sources/crown2015/build_crown_model.py`:

- **reactions.tsv**: Table S1 in freeflux format (76 reactions). It differs from Table S1 in three ways, all forced by freeflux:
  - Renamed metabolites: `3PG`→`PG3`, `6PG`→`PG6`, `TK-C2`→`TK_C2`, `TA-C3`→`TA_C3`, `LL-DAP`→`LLDAP`, `ATP:ext`→`ATP.ext`. freeflux reads a leading digit as a coefficient and splits names at `-` or `:`
  - v71, the CO2 dilution `CO2.unlabeled (a) + CO2 (b) → CO2 (a) + CO2.out (b)`, is written `CO2.unlabeled(a) → 0CO2(a)`. freeflux nets a metabolite on both sides to +1; the rewrite keeps every mass balance and the unlabelled CO2 inflow of the EMU balance
  - Succinate's symmetry is written as two half reactions. Each reaction with `Suc (½ x + ½ y)` (v25, v26, v29, v48, v51) becomes `<id>a` with `Suc(x)` and `<id>b` with `Suc(y)`, each carrying half the flux. freeflux's symmetric notation fails for reversed isocitrate lyase (v29), which builds ICit from Glyox + Suc (`KeyError: EMU Suc_3`). freeflux treats a metabolite as symmetric if any reaction writes it so, so all five are split. Fum and LL-DAP keep freeflux's notation; they never react together with another molecule, where the bug arises
- **fluxes.csv**: per fit (14 single-tracer fits and `complete_mfa`) and reactions.tsv reaction: net and exchange fluxes with 95% CI, and `forward`/`backward` fluxes for freeflux (`<id>_f`/`<id>_b` if `reversible`, else `<id>` = `forward`). A half reaction carries half of every value of its Table S1 reaction (`table_s1_reaction`); sum the halves to get Table S4's values. Exchange fluxes Table S4 reports as `>1000` or `Inf` are stored as 1000 or `inf` with `exch_censored` True; cap them before simulating
- **g_values.csv**: per fit, data set and amino acid: the G-value with 95% CI. To simulate a fragment, mix `G × simulated + (1 − G) × natural MDV`. Table S4 numbers five COMPLETE-MFA data sets differently from the single-tracer fits: its data sets #1–#3 are [4,5,6], [1,2] and [2,3]Glc, and #5/#6 are [1]+[U] (1:1) and [1]+[4,5,6] (1:1). This file uses the corrected order. Two independent checks give it: each experiment's own-fit G-values are closest to that set, and simulating with the COMPLETE-MFA fluxes fits each experiment best with it

Every fit closes all 60 internal mass balances (cofactors included) to within 1.3e-3. Simulating each experiment with its own fit, G-values and `tracers.toml` gives SSRs close to Crown's Table 3 (total 337 vs 251). The COMPLETE-MFA fluxes and G-values give 735 vs 690, and each experiment comes close to its Table 3 contribution. Two inputs explain most of the remaining excess. They were tested with skewed-corrected data (Fernandez 1996) and a simulation without natural isotopes:
  - **Natural ¹³C abundance.** Crown's data appear to be corrected with 1.10% ¹³C; freeflux uses 1.07%. With 1.07%, every experiment is simulated slightly too unlabelled (M+0 about 0.4 SD too high). With 1.10%, that bias disappears at exactly Table 1's 97.5% tracer fraction in all eight Crown experiments.
  - **Purity of the six single-carbon tracers** (assumed 0.99 here). Each experiment's own fit and COMPLETE-MFA agree on about 0.995 for [1], [2] and [3]Glc, 0.99 for [4] and [5]Glc, and ≤0.985 for [6]Glc.

  With both, every experiment comes within 0–8 SSR units of its Table 3 value (own fits 284 vs 251, COMPLETE-MFA 746 vs 689). Leaving out near-zero isotopologues, as Crown did, changes almost nothing.

The scaled exchange fluxes quoted in section 3.3 of the paper (e.g. fumarase 98%) disagree with Table S4 for 6 of 9 reactions. Table S4 is used here.

### Measurements Directory

`measurements/` is generated from Table S3 by `data_sources/crown2015/parse_crown_mdvs.py`:

- `mdv_raw.csv`: MIDs as published (fractions). They still contain the natural isotopes of the TBDMS derivatisation atoms, e.g. Ala232 runs M0..M4
- `mdv_corrected.csv`: corrected for natural abundance of the derivatisation atoms only, truncated to the amino-acid carbons and renormalised. The backbone carbons keep their natural 13C, because freeflux simulates it from the substrate
- `fragments.csv`: fragment → EMU, formula, corrected atoms, and the largest abundance left above the backbone length after correction (≤ 0.9 mol%, i.e. noise)
- `tracers.toml`: freeflux labelling strategy (patterns, fractions, purities) of each experiment
- `freeflux/<tracer>.tsv`: corrected MDVs of one experiment, readable by `set_measured_MDVs_from_file`, sd = 0.4 mol%

## Tracers Used

The 14 parallel labeling experiments used various 13C-glucose tracers:

1. [1-13C]glucose
2. [U-13C]glucose (uniformly labeled)
3. [2,3-13C]glucose
4. [4,5,6-13C]glucose
5. [2,3,4,5,6-13C]glucose
6. Mixtures: 80% [1-13C] + 20% [U-13C]glucose
7. Additional labeled glucose positional isomers

## Data Import

Run `other_scripts/crown2015_data_import.py` to:
1. Parse Excel supplementary files
2. Extract reaction network with atom mappings
3. Convert to freeflux-compatible formats
4. Extract MDV measurements for all 14 experiments
5. Extract flux values and confidence intervals

## Measurement Details

- **Measured metabolites**: 14 TBDMS fragments of protein-bound amino acids (Ala, Gly, Val, Leu, Ile, Ser, Phe, Asp, Glu, Tyr)
- **Analysis method**: GC-MS
- **Error model**: Constant 0.4 mol% for all measurements
- **Tracer fractions**: 97.5% labelled glucose in the Crown experiments; the rest is unlabelled glucose carried over from the inoculum
- **G-values**: Crown fitted one G-value (fraction made from labelled glucose) per amino acid and experiment, on top of the 97.5% tracer fractions; both are needed to reproduce the data. freeflux has no G-value, so a fit must add it (e.g. as dilution reactions, as in freeflux's E. coli example)
- **Zero isotopologues**: Crown left out isotopologues that are zero after correction; the measurement files keep them

## Usage

Forward simulation of one experiment with its own fit:

```python
import pandas as pd, toml
from freeflux import Model, get_natural_MDV

d = "models/ecoli_crown2015"
tracer = "glc_12"
fluxes = pd.read_csv(f"{d}/fluxes.csv").query("fit == @tracer")
g = pd.read_csv(f"{d}/g_values.csv").query("fit == @tracer").set_index("amino_acid").g_value
spec = toml.load(f"{d}/measurements/tracers.toml")
t = spec["tracers"][tracer]

model = Model("crown2015")
model.read_from_file(f"{d}/reactions.tsv")
with model.simulator("ss") as sim:
    sim.set_target_EMUs({"Ala": ["23", "123"]})
    sim.set_labeling_strategy(spec["substrate"], t["patterns"], t["percentages"], t["purities"])
    for r in fluxes.itertuples():
        if r.reversible:  # cap 'Inf' exchange fluxes
            sim.set_flux(f"{r.reaction}_f", min(r.forward, 1e4 + max(r.net, 0)))
            sim.set_flux(f"{r.reaction}_b", min(r.backward, 1e4 + max(-r.net, 0)))
        else:
            sim.set_flux(r.reaction, r.forward)
    sim.prepare()
    mdv = sim.simulate().simulated_MDV("Ala_23").value
pred = g["Ala"] * mdv + (1 - g["Ala"]) * get_natural_MDV(len(mdv) - 1).value
```

## Notes

- This model is based on the network developed by Leighty & Antoniewicz (2012, 2013)
- The COMPLETE-MFA approach integrates all 14 experiments simultaneously
- Flux precision is significantly improved vs. individual experiment fits
- More than 1200 mass isotopomer measurements constrain the flux solution
