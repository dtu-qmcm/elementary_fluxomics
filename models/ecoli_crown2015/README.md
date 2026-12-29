# E. coli Crown et al. 2015 Model

`other_scripts/` and `results/other_scripts/` named below were removed from `main`; commit `f74124e` still has them.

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
- **reactions_elementary.tsv**: a proposal that writes v4, v23, v31 and v32 as elementary steps of ordered mechanisms (see [Elementary proposal](#elementary-proposal-reactions_elementarytsv))
- **g_values.csv**: per fit, data set and amino acid: the G-value with 95% CI. To simulate a fragment, mix `G × simulated + (1 − G) × natural MDV`. Table S4 numbers five COMPLETE-MFA data sets differently from the single-tracer fits: its data sets #1–#3 are [4,5,6], [1,2] and [2,3]Glc, and #5/#6 are [1]+[U] (1:1) and [1]+[4,5,6] (1:1). This file uses the corrected order. Two independent checks give it: each experiment's own-fit G-values are closest to that set, and simulating with the COMPLETE-MFA fluxes fits each experiment best with it

Every fit closes all 60 internal mass balances (cofactors included) to within 1.3e-3. Simulating each experiment with its own fit, G-values and `tracers.toml` gives SSRs close to Crown's Table 3 (total 337 vs 251). The COMPLETE-MFA fluxes and G-values give 735 vs 690, and each experiment comes close to its Table 3 contribution. Two inputs explain most of the remaining excess. They were tested with skewed-corrected data (Fernandez 1996) and a simulation without natural isotopes:
  - **Natural ¹³C abundance.** Crown's data appear to be corrected with 1.10% ¹³C; freeflux uses 1.07%. With 1.07%, every experiment is simulated slightly too unlabelled (M+0 about 0.4 SD too high). With 1.10%, that bias disappears at exactly Table 1's 97.5% tracer fraction in all eight Crown experiments.
  - **Purity of the six single-carbon tracers** (assumed 0.99 here). Each experiment's own fit and COMPLETE-MFA agree on about 0.995 for [1], [2] and [3]Glc, 0.99 for [4] and [5]Glc, and ≤0.985 for [6]Glc.

  With both, every experiment comes within 0–8 SSR units of its Table 3 value (own fits 284 vs 251, COMPLETE-MFA 746 vs 689). Leaving out near-zero isotopologues, as Crown did, changes almost nothing.

The scaled exchange fluxes quoted in section 3.3 of the paper (e.g. fumarase 98%) disagree with Table S4 for 6 of 9 reactions. Table S4 is used here.

### Elementary proposal (`reactions_elementary.tsv`)

A proposal, not part of Crown's model. It is `reactions.tsv` with fructose-bisphosphate aldolase (v4), isocitrate dehydrogenase (v23) and the two malic enzymes (v31, v32) written as the elementary steps of their ordered mechanisms, through enzyme-bound carbon pools. The literature networks' mechanistic models (`models/literature/`) split the same reactions, the glycolysis models split aldolase the same way (FBA1/FBA2 through `FBA_dhap`), and Crown's own transketolase/transaldolase steps (`TK_C2`, `TA_C3`) are written like this too. `build_crown_model.py` writes it from `ELEMENTARY`. It checks that each reaction's steps, run in sequence, give its Table S1 carbon map and stoichiometry, that the COMPLETE-MFA and single-tracer net fluxes balance, and that freeflux reads the same stoichiometry.

A bound pool is written only where a carbon-carrying species leaves while other carbon stays on the enzyme. Binding of NAD(P)⁺, conformational changes and the chemistry between binding and release are lumped into the step around them. The reduced cofactor goes with the step that ends the cycle. Every step carries its reaction's net flux.

| Reaction | Steps | Order (carbon species in **bold**) |
|---|---|---|
| v4 fructose-bisphosphate aldolase | `v4_1` FBP(abcdef) ↔ FBA_DHAP(cba) + GAP(def)<br>`v4_2` FBA_DHAP(abc) ↔ DHAP(abc) | **FBP** binds. Cleavage releases **GAP**; the **DHAP** half stays bound (Schiff base in class I, Zn²⁺-bound enediolate in class II aldolases such as FbaA) and leaves second |
| v23 isocitrate dehydrogenase | `v23_1` ICit(abcdef) ↔ ICDH_AKG(abcde) + CO2(f)<br>`v23_2` ICDH_AKG(abcde) ↔ AKG(abcde) + NADPH | NADP⁺ and **isocitrate** bind. Oxidation to oxalosuccinate and decarboxylation. **CO₂** leaves, then **2-oxoglutarate**, then NADPH |
| v31 malic enzyme MaeB (NADP) | `v31_1` Mal(abcd) ↔ MaeB_Pyr(abc) + CO2(d)<br>`v31_2` MaeB_Pyr(abc) ↔ Pyr(abc) + NADPH | NAD(P)⁺ binds, then **malate**. **CO₂** leaves, then **pyruvate**, then NAD(P)H |
| v32 malic enzyme MaeA (NAD) | `v32_1` Mal(abcd) ↔ MaeA_Pyr(abc) + CO2(d)<br>`v32_2` MaeA_Pyr(abc) ↔ Pyr(abc) + NADH | as v31 |

Extra bound states in series with a single exit each do not change steady-state labelling, so they are left out. They would add pools in an instationary model.

All steps are reversible. Table S1 has v31/v32 irreversible; with no backward flux in `v3x_1` and `v3x_2` at equilibrium, they reduce to Crown's reactions.

Citrate synthase (v21) and 2-oxoglutarate dehydrogenase (v24) stay lumped. Each has an irreversible chemical step (citryl-CoA hydrolysis; decarboxylation on E1), so a bound pool would be labelled like the free pool it exchanges with. Written as steps, their MIDs differ from `reactions.tsv` by ≤ 5e-12 for bound-pool exchanges from 0 to 1e4.

**Effect on steady-state labelling.** `other_scripts/crown2015_elementary_simulation.py` simulates all 14 experiments at the COMPLETE-MFA fluxes and G-values, for Crown's 14 fragments (910 isotopologues). One reaction at a time gets an overall ΔG and a share of it on the first, CO₂-releasing step; every other flux is Crown's. Aldolase keeps Crown's v4 fluxes on `v4_1`, with DHAP release at equilibrium, which is Crown's lumped v4. The differences are summed as Δχ² = Σ(ΔMID / 0.004)², without refitting. Results are in `results/other_scripts/crown2015_elementary/`.
- **Without refitting, Δχ² overstates what a fit would see.** ICDH at the ends of Crown's 95% interval (−2.61 and −0.10 kJ/mol) gives Δχ² 6.1 and 9.7 here, although refitting puts both at the 95% limit.
- **ICDH: the labelling sees only the decarboxylation step.**
  - At fixed `v23_1` fluxes, the exchange of `v23_2` changes no MID (≤ 7e-12). Every carbon of 2-oxoglutarate comes from ICDH (Glu, Gln, Pro and the transaminases return the same atoms), so bound and free 2-oxoglutarate are labelled alike.
  - The MIDs therefore depend on ΔG(`v23_1`) alone. Crown's −1.16 kJ/mol is the ΔG of the decarboxylation step. The overall ΔG can be anything more negative, with the rest on 2-oxoglutarate release.
  - With ΔG(`v23_1`) anywhere from 0 to −2.61 kJ/mol, Δχ² against Crown's fit stays ≤ 12. The largest change is 4.3e-3, in Asp418 M+3 under [4,5,6]Glc.
  - The split would show in instationary labelling, or with a second source of 2-oxoglutarate carbon, such as glutamate uptake.
- **Malic enzyme: large effects, from reversibility and from the split.** Both v31 and v32 get the same ΔG; v32 carries 5.10 of their 5.31 net flux.
  - Lumped and reversible (pyruvate release at equilibrium) against Crown's irreversible reactions: Δχ² 0.2, 11, 218, 935 and 2610 at ΔG −10, −5, −2, −1 and −0.5 kJ/mol.
  - The split adds to this. The decarboxylation can run backward while pyruvate release stays nearly one-way. The bound pyruvate then comes from malate, so the reverse step exchanges malate C4 with CO₂ without bringing in free pyruvate. Δχ² against the lumped reaction at the same overall ΔG:

    | ΔG (kJ/mol) | 25% on `v3x_1` | 50% | 75% |
    |---|---|---|---|
    | −10 | 54 | 3.6 | 0.2 |
    | −5 | 260 | 29 | 3.0 |
    | −2 | 1029 | 161 | 20 |
    | −1 | 1937 | 377 | 53 |
    | −0.5 | 2563 | 626 | 99 |

  - With the decarboxylation at equilibrium, Δχ² is 7e3–2e4 whatever the overall ΔG.
  - The largest changes are in Asp390 (C2–4) and Asp418 (C1–4), via oxaloacetate. They reach 0.1 with the decarboxylation at equilibrium.

**Fits** (`other_scripts/crown2015_fit.py`, results in `results/other_scripts/crown2015_fit/`). Both networks are fitted to all 14 experiments at once, as Crown's COMPLETE-MFA. Glucose uptake is fixed at 100 and acetate measured at 70 ± 5. There is one G-value per amino acid and experiment, and all 910 isotopologues are fitted. Each network had 50 random starts. The lumped fit also started from Crown's fluxes, and the elementary fit from the lumped best fit. No confidence intervals were computed.
- Best SSR: lumped 670.1, elementary 619.4. Four lumped and six elementary starts reached the best SSR (within 0.01). Both pass the χ² test (95% upper bounds 815 and 809).
  - The elementary landscape has several optima within about 1 of each other (619.42, 619.78, 619.79), which differ mainly in poorly determined exchange fluxes. With 20 random starts, none reached 619.42; 50 are used.
- The elementary network has 6 more parameters (the exchange fluxes of `v4_2`, `v23_2` and the four malic-enzyme steps). Likelihood-ratio test: ΔSSR 50.7, p = 3e-9. AIC falls from 1016 to 977 and BIC from 1849 to 1839.
- **Aldolase:** the split changes nothing. The elementary network without it (DHAP release at equilibrium) reaches the same SSR, 619.42. At equal SSR, the steps range from (−0.9, −0.02 kJ/mol) to (−16, −21 kJ/mol). The lumped fit puts v4 at −22 kJ/mol, and Crown's own v4 exchange interval is 1e-8 to ∞. The amino-acid data do not determine aldolase's reversibility, so they cannot see its split.
- The improvement comes from moving the CO₂ exchange from ICDH to malic enzyme:
  - **ICDH:** the lumped fit has ICDH at −0.95 kJ/mol. In the elementary fit, its decarboxylation `v23_1` is irreversible (exchange at the 1e-6 floor).
  - **MaeA:** its decarboxylation `v32_1` runs near equilibrium (−0.71 kJ/mol, exchange 8.3 at a net flux of 2.6), while pyruvate release `v32_2` is irreversible (−19 kJ/mol). Malate C4 then exchanges with CO₂ without free pyruvate returning, which a lumped reaction cannot do.
  - **Where the fit improves:** mostly Asp418 (ΔSSR −36) and Ala260 (−11), and the [2,3]-, [5]- and [6]-glucose experiments. The Val fragments and the [1]+[U] (1:1) and 20% [U] experiments fit slightly worse.
- Net fluxes shift too: the glyoxylate shunt (v29/v30) goes from 2.3 to 0, and ICDH/AKGD go up by 3.5–3.8.
- Not separated here: how much of the gain needs the split, and how much only needs a reversible malic enzyme. Crown's v31/v32 are irreversible in the lumped fit.

**Which step matters** (`crown2015_inca_fit.m`, 14 experiments). `reactions_reversible_me.tsv` (both malic enzymes reversible, single step) reaches SSR 568.7 and `reactions_maea_steps.tsv` (only MaeA in two steps) 523.8, against 573.2 lumped and 523.8 for the full elementary network. The MaeA steps alone give the whole gain; reversibility does not explain it.

**Which experiments make the fits differ** (`model_fits/model_comparison/crown2015_experiment_influence.m`, then `.py`; results in `results/model_fits/crown2015_experiment_influence/`). The INCA fits to all 14 experiments (`crown2015_inca_fit.m`: SSR lumped 573.2, elementary 523.8) show the same shift. Splitting aldolase too left every INCA SSR here unchanged (largest change 0.17), and only added a parameter. Both networks were refitted with each experiment left out, with each experiment alone, and with groups of experiments. Each fit had 10 random starts, both full-data best fits as starts and, for the elementary network, the same subset's lumped best fit.
- **No single experiment is needed.** With any one left out, ΔSSR (lumped − elementary) stays 33–54 (95% χ²(6) threshold 12.6). The flux shift also stays: isocitrate lyase −1.7 to −2.8, ICDH and AKGDH +2.6 to +4.4.
  - Leaving out [2,3]Glc or [5]Glc lowers ΔSSR most (to 33 and 34), then [2,3,4,5,6]Glc (38) and [6]Glc (41).
  - Leaving out [1,2]Glc raises it (54) and widens the flux gap.
- **No single experiment is enough.** Alone, every experiment gives ΔSSR ≤ 2.2. A single tracer leaves many fluxes free: both networks reach the same SSR at very different fluxes.
- **The 10 experiments the elementary fit improves carry the whole difference.** Together they give ΔSSR 63.8 and the full flux shift. The other four ([1,2]Glc, [1]Glc, [1]+[U] (1:1), 20% [U]) give ΔSSR 0.3.
- **The difference is spread over several experiments.**
  - [2,3], [5] and [6]Glc alone give ΔSSR 15. The lumped fit then puts ICDH at equilibrium (exchange at the cap). The ICDH/AKGDH gap is about 45% of the full one; the isocitrate lyase gap is 16%.
  - Without those three, ΔSSR is still 17, with 53–58% of the flux gaps.
- **[2,3]Glc fixes the direction of the elementary malic enzyme.** Without it, the elementary best fit runs the malic enzymes backwards: net −12.6 with [2,3]Glc left out, and −21 with [5] and [6]Glc left out as well. PEP carboxylase falls to 10 and 0 to make up for it.
- In every subset with a significant ΔSSR, the elementary fit has the ICDH decarboxylation irreversible and the malic-enzyme decarboxylation reversible (exchange 7–11).

**Sources for the mechanisms.**
- **Isocitrate dehydrogenase.**
  - E. coli substrate binding is NADP⁺ first, compulsory order (Nimmo 1986, [doi:10.1042/bj2340317](https://doi.org/10.1042/bj2340317)), or steady-state random (Dean & Koshland 1993, [doi:10.1021/bi00087a007](https://doi.org/10.1021/bi00087a007)). Neither changes the carbon pools.
  - Product release is CO₂, 2-oxoglutarate, then NADPH. This was shown for M. tuberculosis ICDH-1, which cites the E. coli enzyme in support of CO₂ leaving first (Quartararo et al. 2013, [doi:10.1021/bi400037w](https://doi.org/10.1021/bi400037w)).
- **Malic enzyme.** The ordered Bi-Ter mechanism (NADP⁺, then malate; CO₂, pyruvate, then NADPH) is shown in:
  - pigeon liver (Schimerlik & Cleland 1977, [doi:10.1021/bi00623a001](https://doi.org/10.1021/bi00623a001), [doi:10.1021/bi00623a003](https://doi.org/10.1021/bi00623a003));
  - human cytosolic enzyme (Chang et al. 1992, [doi:10.1016/0003-9861(92)90599-r](https://doi.org/10.1016/0003-9861(92)90599-r));
  - maize (Spampinato & Andreo 1995, [doi:10.1007/BF00029456](https://doi.org/10.1007/BF00029456)).

  The order for E. coli MaeA and MaeB is **assumed** from these. Bologna et al. 2007 ([doi:10.1128/JB.00428-07](https://doi.org/10.1128/JB.00428-07)) characterise both isoforms but give no kinetic mechanism. Chang et al. note that the mitochondrial enzymes follow a different mechanism.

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
