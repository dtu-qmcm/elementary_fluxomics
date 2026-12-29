# Literature ¹³C-MFA problems: lumped vs mechanistic

Refits of six E. coli studies from `summary_of_papers.csv`, and of Park et al. 2016
(screened afterwards), whose published material is complete enough for a full model inference
(`data_sources/literature/FEASIBILITY.md`).
Each is fitted in INCA 2.5 twice: with the published (lumped) network and with a
mechanistic network in which aldolase, isocitrate dehydrogenase and the malic enzymes run
as two elementary steps through an enzyme-bound pool.

| Study | Problems (`<study>/<fit>.json`) | Experiments fitted together | Published SSR |
|---|---|---|---|
| Leighty & Antoniewicz 2013 | `complete_mfa` | 6 single-position [n-¹³C]glucose tracers | 257 (378 meas.) |
| Leighty & Antoniewicz 2012 | `combined_u13c` | 20/40/60/80% [U-¹³C]glucose | 484.1 |
| Gonzalez et al. 2017 | `aerobic_glucose`, `aerobic_xylose`, `anaerobic_glucose`, `anaerobic_xylose` | [1,2]- and [1,6]Glc or [1,2]- and [5]Xyl | 173.0, 32.8, 45.3, 175.3 |
| Long et al. 2016 | `wt_glc16`, `parallel_upper`, `ptsg_glc_xyl` | [1,6]Glc; [1/2/3]+[4,5,6]Glc; [1,2]Glc + [1,2]Xyl | 40.0, 63.4, 34.7 |
| Long & Antoniewicz 2019 | wild type and 20 knockouts (`wt`, `pgi`, ...) | [1,2]Glc + [1,6]Glc | mmc1, per strain |
| Toya et al. 2010 | `pyk_5h`, `pyk_6h`, `pyk_7h`, `pgi_16h`, `pgi_21h`, `pgi_23h` | 50:30:20 unlabelled:[1-¹³C]:[U-¹³C]glucose | not published |
| Park et al. 2016 | `ecoli` | [1,2-¹³C₂], [3-¹³C₁] and 50% [U-¹³C₆]glucose | 1846 (Data Set 1, 684 meas.) |

The published SSRs come from each paper's own error model and isotopologue set, so they are
not comparable with the SSRs here.

## Pipeline

```bash
uv run python data_sources/literature/download_supplements.py      # supplements -> data_sources/literature/<study>/raw/
uv run python data_sources/literature/build_literature_models.py   # problems -> models/literature/<study>/<fit>.json
uv run python model_fits/fluxomics/literature_to_inca.py                  # INCA models -> models/literature/<study>/inca/
matlab -batch "addpath('model_fits/fluxomics'); literature_inca_fit"    # fits -> results/model_fits/literature_inca/
uv run python model_fits/model_comparison/literature_inca_compare.py             # model/dG/flux comparison CSVs, figures
```

Each problem file holds both networks, the experiments (tracers and MIDs), fixed and
measured fluxes, the published best fit (initial values, with each net flux's published 95%
interval as `net_lb`/`net_ub`), the nested-start rules and notes.
The INCA directory has, per problem, `<study>_<fit>_lumped.m`, `..._mechanistic.m` and
`..._mechanistic_nested.m` (the mechanistic model at a lumped fit). `inca_problems.csv`
indexes them.

## Mechanistic networks

| Reaction | Step 1 | Step 2 (release, reversible) |
|---|---|---|
| FBA | FBP ⇌ FBA_DHAP + GAP | FBA_DHAP ⇌ DHAP |
| ICDH | ICit ⇌ ICDH_AKG + CO2 | ICDH_AKG ⇌ AKG + NADPH |
| NADP malic enzyme | Mal ⇌ MaeB_Pyr + CO2 | MaeB_Pyr ⇌ Pyr + NADPH |
| NAD malic enzyme | Mal ⇌ MaeA_Pyr + CO2 | MaeA_Pyr ⇌ Pyr + NADH |

As in the repository's Crown 2015 elementary proposal and Park 2019 FBA1/FBA2 split:
the reduced cofactor leaves in step 2, CO2 in step 1. Where the network writes carboxylations
with an intracellular CO2 pool `CO2.int` (Long 2019; Gonzalez 2017 as built here), step 1 is
an irreversible decarboxylation plus an irreversible carboxylation from `CO2.int`. Long 2019's
separate ICDH back reaction (v25) becomes that carboxylation. Every elementary step may run
backwards, also where the published network makes the reaction irreversible (ICDH and the
malic enzymes in Leighty, Gonzalez and Toya): the lumped fit is then the limit with no
backward step-1 flux. The Long 2016 upper-metabolism networks have no TCA cycle and get
only FBA. Toya's network has a single malic enzyme (bound pool ME_Pyr) and no cofactors.

With every release step at equilibrium the mechanistic network gives the lumped labelling,
so the fits are nested. The likelihood-ratio test uses Δk = the extra free parameters INCA
counts.

## Common choices

- **MIDs**: every published isotopologue, weighted with each study's own measurement error,
  with no floor (`STUDY_MID_SD` in `build_literature_models.py`; `mid_sd_source` in each
  problem file):

  | Study | MID sd | Source |
  |---|---|---|
  | Gonzalez 2017 | 0.4 mol% | the paper, section 3.6 ("constant measurement error of 0.4 mol% for all GC-MS measurements") |
  | Long 2016 | 0.3 mol% | the paper, sections 3.2-3.4 |
  | Leighty 2013 | 0.4 mol% | methods closed access; Crown 2015 (same lab) refitted these six data sets with 0.4 mol% |
  | Leighty 2012, Long 2019 | 0.4 mol% | methods closed access; the lab's convention (Crown 2015, Gonzalez 2017) |
  | Toya 2010 | published sd per isotopologue (0.001-0.021) | Garcia Martin 2015 `GCMSerr.txt` |
  | Park 2016 | max(replicate sd, 0.00599) per isotopologue | the authors' `ecoli_script.m`: replicate sd raised to sqrt(0.1 × mean replicate variance); equals Supplementary Data Set 1 |

  Toya's 0.001 SDs carry 48-67% of the lumped SSR in four of its six data sets (S7P M+3,
  published as 0.000 +- 0.001, contributes up to 2980 alone).

  The papers corrected the MIDs for natural isotopes and fitted the non-zero isotopologues
  (Crown 2015 states this; e.g. Leighty 2013 fitted 378 against 666 here). Here the raw MIDs
  are fitted, every isotopologue, with the same sd.
- **Natural isotopes**: the Antoniewicz-lab MIDs are raw GC-MS data. INCA simulates natural
  isotopes of the carbon backbone (`sim_na`) and of each fragment's derivatisation atoms
  (`sim_more`, with the TBDMS fragment formulas of `literature_common.FRAGMENTS`). Toya's
  CE-TOF-MS and Park's LC-MS MIDs are corrected and fitted without natural isotopes.
- **G-values**: one per measured metabolite and experiment (unlabelled biomass from the
  inoculum), as Crown 2015 here, glycogen, RNA and succinate included. Toya's and Park's
  free intracellular metabolites have none.
- **Scaling factors**: INCA fits one per MID (it cannot be switched off). `SSR_unscaled`
  in the results sets them to 1.
- **Bounds**: every forward/backward flux in [0, 1000 + xch_cap], xch_cap = 1e4 (Long
  2019: 1e5; its published exchange fluxes include ∞, with interval bounds up to 1e5).
  Published exchange fluxes above xch_cap start at xch_cap. Park 2016 keeps the authors' own
  bounds (problem file `bounds`, see below).

## Per-study assumptions

**Leighty 2013.** Network Table S1; reversibility from Table S5's (net)/(exch) rows; MIDs
Table S4 (raw); purities Table S3; glucose 100, acetate 70 ± 5 (as Crown 2015, whose six
single tracers are these experiments).

**Leighty 2012.** The supplement prints reactions without atom transitions. The network is
Leighty 2013's (same lab and reactions), with v1 as printed (Gluc.ext + ATP → G6P), checked
against Table 2B's species, reversibility from Table 2B. MIDs Table 1, 20-80% columns.
[U-¹³C]glucose purity 0.99 assumed. Acetate 33.8 ± 9 inferred: the measurement is not
printed, but every single-data-set fit has 33.0-34.2 ± 17.6.

**Gonzalez 2017.** Network mmc5 per condition. The biomass reaction's cofactor counterparts
(ADP, Pi, NAD, NADP, THF) occur nowhere else and are dropped. MIDs mmc4 (raw), the two
tracers of the integrated fit. Rates: Table 1 yields × 100. The paper fits intracellular CO2
labelling per experiment. Here PEP carboxylase takes `CO2.int`, fed by a source labelled only
in its own experiment and by an unlabelled one, as in Long 2019's network.

**Long 2016.** `wt_glc16`: network mmc5 (Crown full model), MIDs mmc1 (amino acids,
glycogen, RNA). Acetate 71.4 ± 7: Long 2019's measured wild-type yield, the same culture
(identical [1,6]Glc MIDs), with the sd from mmc9's interval. `parallel_upper` and
`ptsg_glc_xyl`: upper-metabolism networks (mmc6, mmc7) with the substrate and biomass fixed
as in the paper.

**Long 2019.** Network Table S2; the strain's biomass reaction from mmc3 ('C Biomass', with C
the biomass carbon content). mmc3 ends with Neidhardt's (1987) Ala/Arg/Cys/Trp values (WT
column only), from which the authors inferred Arg, Cys and Trp; only the composition table
above them is read (fits before 2026-12-21 took 488/281/87/54 for WT and dropped the four
amino acids for the knockouts, and WT's biomass fitted to 0.08 instead of 8.35). The CO2.int sources v76-v78 with the X1 drain v79 are written
as sources without the drain: the same free labelling per experiment. Purities 0.997/0.992
(Long 2016's lots) assumed. Acetate from mmc2, sd 3.5 from mmc1's intervals. Only glucose
and acetate are measured (mmc2), so the biomass flux is free, as in the paper. pfkA: the
glucose bypass is written with a `NetGlc` pseudo-metabolite. tpiA: the methylglyoxal pathway
(v80-v82). Its third experiment ([1]+[4,5,6]Glc) measured only GLP591, whose fragment
formula is not given, so it is left out. pgm: no G6P fragments, as in the paper.

**Toya 2010.** Networks, atom maps, fixed drains and initial fluxes: Maeda 2016 sheets S1C
(pgi) and S1D (pyk). Forward/backward pairs are merged into reversible reactions. MIDs and
SDs: Garcia Martin 2015 S1 Code. Succinate and fumarate are symmetric here (INCA `sym`), while
the published atom maps keep one orientation (user decision 2026-12-29). The fits with the
published maps are in commit `f74124e`, `results/other_scripts/toya2010_inca_no_symmetry/`. Tracer purity 1,
as in those files. Each time point is fitted
on its own, with the strain's drains from Maeda.

**Park 2016.** The authors' FluxML (`ecoli/ecoli.xml` of
`PrincetonUniversity/flux-ratio-based-gibbs-energy`, one of its three identical per-tracer
copies) and `ecoli_mea.xlsx` (bounds, uptake measurement, MIDs; checked against Supplementary
Data Set 1). Fluxes are in the authors' units, with glucose uptake measured as 1 ± 0.2 and
every other drain fixed.
- Symmetric halves (sucoas, fum, icl, PEP→PHPYR, PEP→Tyr) are merged into one reaction on a
  symmetric species. PEP→PHPYR, PEP→Tyr and the two lysine maps (each fixed at half the
  lysine drain) are made irreversible: INCA cannot write a reversible reaction whose product
  has a symmetry with fixed atoms. Reactions with an exchange cap ≤ 1e-6 (g6pdh, cs, mals,
  ...) are irreversible, and zero drains are left out.
- Bounds: the `xch` sheet's exchange caps and the `net` sheet's net bounds. INCA bounds only
  forward and backward fluxes, so a reversible reaction gets v_f ≤ cap + max(ub, 0) and v_b ≤
  cap + max(−lb, 0). The release step of a mechanistic reaction takes the net bounds and an
  exchange cap of xch_cap. The two CO₂ combination constraints (EX_CO2 − IN_CO2 ≤ 7.5 and ≥ 0)
  cannot be written and are dropped; both fits satisfy them (net release 2.1).
- The xlsx also has BPG and SBP MIDs, which Data Set 1 lacks; they are fitted (33 of 718
  measurements).
- Published fluxes: SI Table 1 divided by 61.329, the ratio of its effluxes to the fixed
  drains.

## Results notes

**Park 2016.** Lumped SSR 1747.9, mechanistic 1590.0 (ΔSSR 158 for 3 extra parameters); both
fail the χ² test, as the authors' own fit (1846 on Data Set 1). The drop is real and comes
from aldolase alone:
- refitting the mechanistic model with FBA's release step pinned at equilibrium (backward
  flux fixed at 1e4) gives 1747.6, the lumped SSR; pinning ICDH's release step instead gives
  1589.9;
- by metabolite, FBP (127; [3-¹³C] 73.4 → 0.5, [1,2-¹³C] 58.1 → 4.7) and glycerol-3-phosphate,
  i.e. DHAP (42) account for the drop;
- the mechanistic fit has ΔG(FBA step 1) = −1.91 and ΔG(release) = −1.58 kJ/mol (overall
  −3.49), against the lumped −1.99 and the published −1.93 [−2.08, −1.90]. Free GAP returns
  to FBP at 0.90 and free DHAP at about 0.34 (in the lumped model both at 0.86).

## Comparison with the published fluxes

`literature_inca_compare.py` compares every free net flux with the published best fit and
its 95% interval (`flux_comparison.csv`, `flux_comparison_summary.csv`,
`figures/flux_comparison.png`). The summary's `*_carbon` columns use only atom-mapped
reactions, since the ATP drain, transhydrogenase, NH3 uptake and biomass follow from the
cofactor balances. Known differences:

- **CO2 export.** Where carboxylations take `CO2.int` (Long 2019, Gonzalez PEP carboxylase),
  the CO2 export also carries the CO2 fixed from `CO2.int`. In Long 2019 the ICDH exchange
  through `CO2.int` (v25) is undetermined without the X1 total, so v71 can reach the flux
  bound.
- **Malic enzyme.** The mechanistic steps may run backwards, and the labelling does not tell
  pyruvate carboxylation through malic enzyme from PEP carboxylase. 14 of the 58
  mechanistic malic-enzyme nets are negative (down to −23; published 0-4), with PEP
  carboxylase lower by the same amount.
- **Long 2019 rpe, rpiB.** Their published fits have acetate 50.1 and 95.2, while mmc2's
  measured yields (fitted here) are 59.4 and 65.7. rpe's published fit has 208 measurements,
  not 212.
- **Gonzalez anaerobic xylose.** The published fit has ethanol 66.4 [60.0, 72.9], ten sd from
  the Table 1 yield (56 ± 1) fitted here, so the authors' flux constraints differ; the
  biomass and every biosynthetic flux are 28% higher here.
- **Toya.** Maeda gives one flux map per strain, without intervals, and its net fluxes do not
  balance; every Toya fit fails the χ² test. With symmetric succinate and fumarate the lumped
  SSR falls slightly for pgi (4464 → 4432, 5072 → 5061, 528 → 525) and rises for pyk (112 → 119,
  646 → 696, 492 → 534). ΔG(FBA) changes by at most 0.06 kJ/mol, and the lumped vs mechanistic
  comparison keeps its outcome in every data set except pgi_21h, where ΔBIC stays near 0. The
  mechanistic pgi_16h fit ends 0.8 above the lumped one, which it contains as a limit: read it
  as no improvement. Fluxes around malate and pyruvate move most: in pgi_23h the oxidative TCA flux
  (r17) goes from 0.2 to 42.5 and the glyoxylate shunt from 43 to about 1.
- **Park 2016.** 10 of 29 lumped net fluxes lie in the published 95% intervals (5 of 29
  mechanistic), but the median difference is 0.02 (in units of glucose uptake 1.22; the
  largest is GAPDH, 2.08 against 2.12). The published intervals are narrow (±1-2%). Glucose
  uptake fits to 1.219 against 1.239 [1.228, 1.259], and the TCA and PEP carboxylase fluxes
  are 5-8% lower. INCA's per-MID scaling factors are a likely cause: at the fit, the SSR
  without them, with BPG and SBP left out, is 1896, above the authors' 1846.

## Power: could these experiments show the elementary steps?

The 30 fits of Gonzalez, Leighty, Long 2016 and Long 2019 show no gain from the FBA, ICDH and
malic-enzyme steps. `model_fits/model_comparison/literature_power_screen.m` simulates data with these steps from
each study's own fluxes, tracers, fragments and SDs, and fits the published (lumped) network; the
SSR it cannot remove, lambda, is the signal of the mechanism. Transketolase and transaldolase are
half reactions in both networks. Step energies: `crown` (Crown 2015's INCA fit: FBA -1.0/-3.0, ICDH
irreversible/-0.84, MaeB irreversible/-3.5, MaeA -0.81/irreversible), `weak` (three times further
from equilibrium), `strong` (-0.5 each). `literature_power.py` gives `power.csv`:

| Step energies | Power < 20% | Power > 80% | with the actual, smaller noise: < 20% / > 80% |
|---|---|---|---|
| crown | 29 of 30 | 0 | 29 / 1 |
| weak | 30 of 30 | 0 | 29 / 0 |
| strong | 28 of 30 | 2 | 23 / 2 |

- **Controls.** Crown with 14 tracers: lambda 43 (real SSR drop 49); each tracer alone 0-2.7 (real
  0-2.2). With the release steps at equilibrium lambda is 0.
- **The null results are uninformative**, except Long 2019 `tpia`: lambda 9.4, and in noisy
  simulations (`noise_summary.csv`) 88% power. Its real drop, 0.74, is below all 60 simulated data
  sets with the mechanism. Gonzalez's aerobic xylose excludes only the strong case (lambda 19.8).
- **All of the signal is malic enzyme** (`enzymes.csv`, one enzyme at a time): in Crown MaeA gives
  43.1 of 43.1; FBA and ICDH give 0.000, even in the strong case. The FBA steps cannot be seen in
  these data at any strength tested, so **Crown 2015 is not evidence for the FBA steps**.
- **Crown's gain needs the MaeA steps, not just a reversible malic enzyme** (INCA fits,
  `results/model_fits/crown2015_inca/summary.csv`): lumped 573.2; both malic enzymes reversible
  in one step 568.7 (2 more parameters, p = 0.11); only MaeA in two steps 523.8 (2 more, p = 2e-11,
  dBIC 35.8 in favour); all steps 523.8 (6 more). MaeA's first step is close to equilibrium (-0.8)
  and pyruvate release irreversible: malate exchanges its C4 with CO2 without taking up free pyruvate.
- Net fluxes are those of each lumped fit. Many have malic enzyme near 0, which leaves nothing to
  see. With Crown's fluxes, the six single-carbon tracers of Leighty 2013 give lambda 2.8.
- The chi2(dk) threshold is far too strict: 5% of data sets without the mechanism exceed 1.9-4.3,
  not 11-12.6.

## CODE-MFA of Park 2016 (E. coli)

`model_fits/park2016_concentrations/park2016_code_mfa.py`; method and assumptions in `model_fits/park2016_concentrations/code_mfa.py`, the
three models in `park2016_setup.py`. `mechanistic` splits FBA, ICDH and ME into two steps and
writes transketolase and transaldolase as half reactions; `mechanistic_lumped_ppp` keeps TKT1,
TKT2 and TAL as single reactions. kJ/mol, 95% profile-likelihood intervals:

| | aggregated | mechanistic_lumped_ppp | mechanistic | Published |
|---|---|---|---|---|
| SSR (629 data) | 1383.5 | 1351.2 | 1167.0 | |
| Parameters | 62 | 65 | 67 | |
| FBA | −1.73 [−1.83, −1.64] | −2.92 [−3.54, −2.42] | −2.96 [−3.58, −2.46] | −1.93 [−2.08, −1.90] |
| TKT1 | −0.40 [−0.43, −0.38] | −0.40 [−0.42, −0.37] | −2.66 [−3.34, −2.25] | −0.39 [−0.42, −0.39] |
| TKT2 | −1.54 [−1.82, −1.27] | −1.50 [−1.79, −1.23] | −0.90 [−1.26, −0.44] | −1.58 [−1.79, −1.44] |
| TAL | −5.23 [−6.23, −4.58] | −5.19 [−6.17, −4.55] | −3.06 [−3.76, −2.70] | −5.25 [−5.91, −5.21] |

Steps of the `mechanistic` model (each pair adds up to the reaction above):

| Step | ΔG |
|---|---|
| fba_1 (GAP release) / fba_2 (DHAP release) | −2.04 [−2.19, −1.91] / −0.92 [−1.46, −0.49] |
| tkt_x5p: X5P → GAP + E·C2 (shared by TKT1 and TKT2) | −0.40 [−0.45, −0.35] |
| tkt_s7p: R5P + E·C2 → S7P | −2.26 [−2.93, −1.86] |
| tkt_f6p: E4P + E·C2 → F6P | −0.50 [−0.82, −0.09] |
| tal_s7p: S7P → E4P + E·C3 | −2.25 [−2.78, −1.97] |
| tal_f6p: GAP + E·C3 → F6P | −0.81 [−1.08, −0.64] |

- Half reactions: SSR −184.2 for 2 parameters (ΔBIC −171), mostly S7P (103), SBP (32) and GAM6P
  (20). They are not nested in TKT1/TKT2/TAL (they add exchange such as F6P <-> E4P + C2), so only
  AIC/BIC apply.
- FBA, ICDH and ME steps: SSR −32.3 for 3 parameters (F test p = 0.004, ΔBIC −12.9), mostly FBP
  and glycerol-3-P.
- No model passes the χ² test (upper bound ~630).
- Net directions: 17 of 29 follow from thermodynamics alone, the other 12 from the labelling. The
  weakest is TKT2 in `mechanistic` (SSR +5.2 at zero net flux).
- The data do not resolve the steps of ICDH and ME. ICDH's step 2 is at equilibrium (at its
  exchange cap), with intervals covering almost any split; ME carries no flux (net flux at its
  lower limit, 1e-5).
- All fits end on the edge of the 95% ΔG'° ellipsoid.

Sensitivity (`sensitivity.csv`): SSR, and FBA ΔG of `mechanistic`.

| ΔG'° treatment | aggregated | mechanistic_lumped_ppp | mechanistic | FBA |
|---|---|---|---|---|
| multiTFA 95% ellipsoid (main) | 1383.5 | 1351.2 | 1167.0 | −2.96 |
| multiTFA covariance as a Gaussian prior | 1417.8 | 1358.8 | 1176.2 | −3.27 |
| independent 95% bounds (original CODE-MFA) | 1381.2 | 1351.3 | 1167.1 | −2.95 |
| ellipsoid, M+0 included | 2072.9 | 1928.0 | 1683.4 | −3.39 |

### Robustness (`model_fits/park2016_concentrations/park2016_robustness.py`, `robustness/*.csv`)

One mechanism at a time (`mechanisms.csv`; SSR of `aggregated` 1383.5):

| Mechanism | SSR drop | Parameters |
|---|---|---|
| FBA in two steps, GAP released first (the model used) | 31.8 | 1 |
| FBA in two steps, DHAP released first | 0.0 | 1 |
| ICDH / ME in two steps | 0.0 / 0.4 | 1 / 1 |
| transketolase / transaldolase half reactions alone | 154.4 / 73.5 | 1 / 1 |
| both | 193.2 | 2 |
| both + FBA, GAP first / DHAP first | 215.6 / 193.2 | 3 / 3 |

GAP first is also the order expected of the E. coli class II enzyme: in the condensation direction
DHAP is activated before GAP adds (Plater et al. 1999, doi:10.1006/jmbi.1998.2376). Random-order
release was not tested.

| Test | Half reactions | FBA steps (+ ICDH, ME) |
|---|---|---|
| SSR drop, real data | 184.2 | 32.3 |
| Largest drop in 50 data sets simulated without the mechanism, replicate noise | 12.3 | 25.7 |
| Same, with systematic errors as large as the misfit | 39.7 | 54.2 (p = 0.04) |
| Smallest drop when one metabolite is left out | 102.1 (S7P) | 1.0 (FBP) |
| Drop without the 10 worst-fitted metabolites | 149.7 | 42.0 |
| Drop with pooled SDs / pooled SDs / sqrt(n) | 59.3 / 168.7 | 5.0 / 9.4 |

- **The half reactions are robust; the FBA steps are not.** The FBA evidence comes from FBP, whose
  decisive isotopologues have SDs of 0.006-0.007 from two replicates, against about 0.03 for other
  isotopologues of similar abundance.
- The profile-likelihood intervals are too narrow. Refits of data simulated from `mechanistic`
  with replicate noise give 95% ranges of FBA -4.71 to -2.06, TKT1 -3.82 to -2.08, TKT2 -1.36 to
  -0.32 and TAL -4.35 to -2.58; the aggregated FBA range is -2.12 to -1.43.
- The chi2 bound (~630) does not apply, because the SDs are themselves estimated from 2-4
  replicates. A correct model would give an SSR of 457-723 (median 575). The real 1167 is still
  beyond every simulation.
- The misfit is concentrated: Tyr, R5P and Met exceed every simulation (excess SSR 113, 80, 71),
  Tyr mostly through M+4 of [1,2]glucose (0.282 measured, 0.228 fitted). Without the 10
  worst-fitted metabolites the mechanistic SSR is 465 for 382 degrees of freedom (chi2 bound 438),
  with FBA -3.10, TKT1 -3.90, TAL -3.59. Its cause is not known.
- PGA and PSer, which every model predicts to be equal, differ by more than the replicate noise
  (`equal_pools.csv`), so part of the misfit is not a matter of the flux model.

Validation:
- The EMU simulator agrees with a brute-force isotopomer balance that shares no code with it (all
  pools with flux, both networks, `tests/test_code_mfa_isotopomers.py`) and with INCA (< 1e-7).
  Succinate and fumarate are symmetric (mirror-image isotopomers equal).
- All 717 mean MIDs and SDs equal those recomputed from the authors' replicates.
- Without thermodynamics, BPG and SBP, and with M+0, the aggregated model reaches SSR 1817.7
  (published best fit 1846).
- RT at 298.15 K instead of 310.15 K: mechanistic SSR 1166.9, FBA −2.84, TKT1 −2.55, TAL −2.94.
- The 95% ellipsoid is joint, so a single ΔG'° may move by more than 1.96 SE (up to 6.3). The
  independent-bounds row above limits each to 1.96 SE.
- As in the authors' network, the succinate released by lysine and methionine synthesis and the
  fumarate released by arginine and purine synthesis are not modelled.
