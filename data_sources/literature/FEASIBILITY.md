# Which studies in `summary_of_papers.csv` can be refitted

A full model inference, as done in this repository for Crown et al. 2015 and Park et al.
2019, needs four things from the published material:

1. the reaction network **with atom transitions**;
2. the tracer composition (labelled positions, fractions, purities);
3. the measured MIDs (raw or corrected, with the fragments named);
4. the measured external fluxes (or the fixed fluxes the authors used).

Each study was checked against its article, supplements and, where the article is closed,
open-access papers that republish its data. Closed articles were not obtained.

| Study | Network + atoms | Tracers | MIDs | External fluxes | Verdict |
|---|---|---|---|---|---|
| Park et al. 2019 | yes (GibbsIT repository) | yes | yes | yes | done earlier: `paper_scripts/park2019_fit/` |
| Park et al. 2016 | yes: FluxML with carbon maps in the authors' GitHub repository (see [Park et al. 2016](#park-et-al-2016-re-screened)) | yes | yes | uptake measured, effluxes fixed | **feasible** (re-screened 2026-12-21; this row first said no atom transitions were published, which was wrong) |
| Callaghan et al. 2023 | no | ²H₂O | bar charts only | partly | **not feasible**: no tabulated MIDs |
| Long et al. 2017 | no | yes | flux-ratio data only | no | **not feasible**: no network, no MIDs for a full fit |
| Noronha et al. 2000 | TCA-cycle/glyoxylate local model only | yes | not obtainable (closed) | no | **not feasible** |
| Nanchen et al. 2006 | no (METAFoR/FiatFlux) | yes | ratios only (supplement read) | yes | **not feasible**: flux ratios and FiatFlux fluxes, no MIDs |
| Haverkorn van Rijsewijk et al. 2011 | no (METAFoR/FiatFlux) | yes | ratios only (supplement read) | yes | **not feasible**: as Nanchen 2006 |
| Peng et al. 2004 | not obtainable (closed) | ? | ? | ? | **not feasible**: nothing can be verified |
| Li et al. 2006 | not obtainable (closed) | ? | ? | ? | **not feasible**: nothing can be verified |
| Toya et al. 2010 | yes, pyk and pgi only (Maeda et al. 2016, S1C/S1D) | yes | yes (Garcia Martin et al. 2015 S1 Code) | drains fixed as in Maeda S1 | **feasible from secondary sources**, pyk and pgi (wild type: no network/drains published) |
| Crown et al. 2015 | yes | yes | yes | yes | done earlier: `model_fits/fluxomics/crown2015_*` |
| Leighty & Antoniewicz 2013 | yes (Table S1) | yes, purities | yes (Table S4, raw) | glucose, acetate | **built**: `leighty2013/complete_mfa` |
| Leighty & Antoniewicz 2012 | Leighty 2013 network + CO2 exchange (Table 2B) | [U-¹³C] fractions | yes (Table 1, raw) | acetate inferred | **built**: `leighty2012/combined_u13c` |
| Gonzalez et al. 2017 | yes (mmc5, per condition) | yes, purities | yes (mmc4, raw) | yes (Table 1 yields) | **built**: 4 conditions |
| Long et al. 2016 | yes (mmc5-7) | yes | yes (mmc1-3, raw) | yes | **built**: 3 E. coli fits (the CHO data are out of scope) |
| Long & Antoniewicz 2019 | yes (Table S2 + strain biomass, mmc3) | yes | yes (mmc2, raw) | glucose, acetate (mmc2) | **built**: wild type and 20 knockouts |

The built problems are in `models/literature/<study>/<fit>.json`, their INCA models in
`models/literature/<study>/inca/`; `models/literature/README.md` lists the assumptions each
needed. Sources and checksums: `SOURCES.md`.

## Toya et al. 2010 through two later papers

The article (Biotechnol Prog 26:975, doi:10.1002/btpr.420) is closed. Two open-access papers
republish its data:

- Garcia Martin et al. 2015 (PLoS Comput Biol 11:e1004363, doi:10.1371/journal.pcbi.1004363),
  S1 Code: GAMS input files for Toya's nine data sets (wild type and pyk at 5, 6 and 7 h,
  pgi at 16, 21 and 23 h): MIDs and SDs of nine free intracellular metabolites (3PG, DHAP,
  FBP, malate, PEP, pyruvate, R5P, Ru5P, S7P) and the tracer (50% unlabelled, 30% [1-¹³C],
  20% [U-¹³C]glucose). The GAMS model simulates no natural isotopes, so the MIDs are taken as
  corrected.
- Maeda et al. 2016 (Metab Eng Commun 3:187, doi:10.1016/j.meteno.2016.06.001), Supplementary
  data S1, sheets C and D: Toya's pgi and pyk networks with atom maps, fixed drains and
  fluxes. No sheet gives Toya's wild-type model, so the wild type is not fitted.

Each time point is fitted on its own (Toya computed fluxes per time point), with the strain's
drains from Maeda for every time point.

# Further E. coli studies (not in `summary_of_papers.csv`)

Screened 2026-12-21 against the same four criteria. These studies were chosen because they
bring labs, measurement platforms and conditions that the refitted set lacks. Six of its seven
datasets come from the Antoniewicz lab, and nearly all are aerobic glucose batch cultures
measured by GC-MS of proteinogenic amino acids. The files were first read from scratch
copies. Park 2016 has since been refitted (`models/literature/README.md`). McCloskey's tpiA
strains were refitted too, then removed from the benchmark (below). Article texts came from PMC where they are open. Chen 2011 and
Wolfsberg 2018 are closed, so only their abstracts and Elsevier supplements were read.

| Study | Network + atoms | Tracers | MIDs | External fluxes | Published fluxes | Verdict |
|---|---|---|---|---|---|---|
| Park et al. 2016, Nat Chem Biol 12:482, doi:10.1038/nchembio.2077 | yes: authors' FluxML | yes | yes: LC-MS, free metabolites, with SDs | uptake measured, effluxes fixed | SI Table 1 (95% bounds), Table 2 (ΔG) | **feasible** |
| Okahashi et al. 2014, Metabolites 4:408, doi:10.3390/metabo4020408 | yes: SI Table S1 | yes | yes: GC-MS, proteinogenic and free amino acids, corrected, no SDs | yes, but biomass coefficients not tabulated | 25 net fluxes with 95% bounds | **feasible with assumptions** |
| Wolfsberg et al. 2018, Metab Eng 49:242, doi:10.1016/j.ymben.2018.08.013 | partial: reactions without atoms; they match Long 2016's full model | yes, no purities | yes: GC-MS raw, no SDs | no: everything per 100 glucose | net and exchange fluxes with 95% CIs, 4 fits | **feasible with assumptions** (3 single-population fits) |
| Chen et al. 2011, Metab Eng 13:38, doi:10.1016/j.ymben.2010.11.004 | yes, without reversibilities | **not found** | yes: GC-MS corrected, with SDs | **not tabulated** | figure only | **not feasible** from the public material |
| Hollinshead et al. 2016, Biotechnol Biofuels 9:212, doi:10.1186/s13068-016-0630-y | no (not a ¹³C-MFA study) | partly | 4 fragments of Ala and Ser, 2 decimals | growth rates only | pathway splits only | **not feasible** |
| McCloskey et al. 2018, 5 papers (below) | yes: genome-scale iDM2015 | ratio not in the papers | **none published** | yes (4 of 5 papers) | sampling statistics only | **not feasible** from the papers; the unevolved tpiA knockout is feasible from the first author's GitHub test data |

Feasible additions: Park 2016 (1 fit, 3 tracers; **refitted**), Okahashi 2014 (1 culture,
2 data sets), Wolfsberg 2018 (3 fits, plus 1 with a two-population model) and McCloskey's
unevolved tpiA knockout (1 fit, plus 4 evolved strains with assumptions; refitted with the
authors' genome-scale model, then **removed** from the benchmark).

## Park et al. 2016 (re-screened)

Refitted (lumped and mechanistic) in `models/literature/park2016/`; the problem file is built
by `build_literature_models.park2016()`, which also checks the MIDs against Data Set 1 and the
fluxes against SI Table 1. The SD in the rebuild is the authors' rule: max(replicate SD,
sqrt(0.1 × mean replicate variance)) = max(replicate SD, 0.00599), as `ecoli_script.m`.

- **Code availability.** The paper names the GitHub repository
  `PrincetonUniversity/flux-ratio-based-gibbs-energy` for "the carbon mapping, and cumulated
  isotopomer models". `ecoli/ecoli.xml` is a FluxML (13CFLUX2) network with a carbon map for
  every reaction (e.g. `icdh: CitICit(ABCDEF) -> OGA(ABCEF) + CO2(D)`).
  - It has 381 reactions: three copies of a 127-reaction network, one per tracer, tied by
    net and exchange equalities. Each copy has 83 internal reactions, 42 drains, glucose
    uptake and unlabelled CO₂ inflow.
  - It covers glycolysis, the oxidative and non-oxidative PPP, ED, PDH, the TCA cycle, the
    glyoxylate shunt, PPC, malic enzyme, OAA decarboxylase, and amino-acid and nucleotide
    synthesis.
  - Six symmetric pairs (succinyl-CoA synthetase, fumarase, isocitrate lyase, and the
    OAA→Lys, PEP→Tyr and PEP→PHPYR steps) are tied in net and exchange flux.
  - Reversibility is set by exchange bounds in the `xch` sheet of `ecoli/ecoli_mea.xlsx`
    (e.g. pfk ≤ 0.2, fba ≤ 10, tpi ≤ 20, icdh ≤ 100; cs and mals ≤ 1e-6).
- **Tracers.** [1,2-¹³C₂], [3-¹³C₁] and 50% [U-¹³C₆]glucose.
- **MIDs.** `ecoli_mea.xlsx` and Supplementary Data Set 1 (Nature ESM `MOESM584_ESM.xlsx`).
  - Coverage: 39, 39 and 34 metabolites (254, 244 and 219 isotopologues), measured by LC-MS
    as whole molecules.
  - Corrected for natural ¹³C and tracer impurity.
  - SD = max(replicate SD, 0.006). The replicate means equal Data Set 1's measured column,
    which leaves out the BPG and SBP MIDs that the xlsx contains.
- **Fluxes.** Uptake is measured (`fmea`). All effluxes are fixed equalities normalised to
  uptake. Unlabelled CO₂ inflow is free.
- **Rebuild.** The format is Park 2019's, which `build_park_models.read_fluxml` and
  `parse_park2019.py` already read. Keep one copy of the network, add the symmetric pairs,
  fit the three tracers as experiments sharing one flux vector, and switch natural abundance
  off.
  - Checks: stoichiometry against the authors' `ecoli_031514.h5` (not downloaded); simulated MIDs at the
    published fit against Data Set 1's simulated column; fluxes against SI Table 1.
  - Borrowing atom maps from the Park 2019 and Crown 2015 networks would not have worked.
    Together they cover 48 of Park 2016's 71 metabolites; 16 of the missing 23 are measured.

## Okahashi et al. 2014

- **Source.** PMC4101513, supplement `metabolites-04-00408-s001.pdf`.
- **Network.** Table S1 lists 63 reactions r1–r63 with carbon maps (taken from Fischer & Sauer
  2003), e.g. `r15 AcCoA + Oxa --> IsoCit  AB + CDEF --> FEDBAC`.
  - Reversible steps are written as forward/backward pairs.
  - It includes ED, the glyoxylate shunt (one lumped reaction, r24), PPC/PCK, malic enzyme,
    Ser/Gly with C1, and unlabelled CO₂ uptake (r61).
  - There is no succinate/fumarate symmetry, and the biomass drains r44–r55 have no
    coefficients.
- **Experiment.** One aerobic glucose-limited chemostat of MG1655 at D = 0.2 h⁻¹.
  - Feed: 1.0% unlabelled, 49.2% [1-¹³C] and 49.8% [U-¹³C]glucose (purities 98–99%).
  - Rates: glucose 3.41, acetate 1.13, formate 0.98, lactate 0.09 and ethanol 0.01
    mmol/gDCW/h.
- **MIDs.** Corrected, 3 decimals, no SDs.
  - Table S1-2: proteinogenic amino acids, 25 fragments of 11 amino acids, 92 values.
  - Table S2-2: free amino acids, 19 fragments, means of 15–25 h.
- **Fit and fluxes.** OpenMebius fitted an unweighted RSS, with RSS/(n−p) = 2e-5, i.e.
  about 0.45 mol%. Fluxes are integers per 100 glucose, with 95% bounds from a grid search.
- **Assumptions a refit needs:**
  - biomass coefficients from Neidhardt's precursor requirements × D. The paper cites them but
    does not tabulate them. The 2024 OpenMebius2 E. coli model has coefficients but is not
    stated to be this model.
  - standard TBDMS fragment atoms: M-57 all carbons, M-85 and M-159 without C1, f302 C1–C2.
  - an MID SD, since none is published.

## Wolfsberg et al. 2018

- **Sources.** PII S1096717618301939: `mmc1.xlsx` (fluxes) and `mmc2.xlsx` (MIDs).
- **Network.** `mmc1` lists 70 reactions without atoms. They match Long 2016's full model
  (`long2016/raw/mmc5.docx`, already downloaded), except that the NADH malic enzyme is
  absent. That this network was used is inferred, since the main text is closed.
- **Experiments.** Wild type and ΔackA, each in liquid and on agar, each with [1,2], [1,6] and
  [4,5,6]-¹³C glucose. The [U-¹³C]glucose experiment on wild type on agar was measured but
  not fitted.
- **MIDs.** Raw, in %, no SDs. 30 fragments (193 values) per liquid experiment and 26 on
  agar, including RNA ribose and glycogen glucose.
- **Fluxes.** There are no external rates: all fluxes are per 100 glucose, and acetate cannot
  be measured on agar.
- **Fits.** Wild type liquid, ΔackA liquid and ΔackA agar are single-population fits.
  - Wild type on agar is fitted with two network copies and one population fraction per data
    set, following Gebreselassie & Antoniewicz 2015 (doi:10.1016/j.ymben.2015.07.005).
  - That needs a custom mixture of simulated MIDs.
- **Assumptions:** atoms and biomass from Long 2016 mmc5, tracer purities, and an MID SD.

## Chen et al. 2011

- **Sources.** PII S1096717610001023: `mmc1.doc` (Tables S1–S6) and `mmc2.doc` (figures).
- **Network.** Table S4 is a 13CFLUX network of 109 reactions with carbon maps. It has no
  reversibility section, and upper glycolysis is lumped.
- **MIDs.** Table S1 gives 24 amino-acid fragments for each condition (aerobic, anaerobic),
  corrected, with SDs (replicate SD + 0.005). It also has LC-MS data for G6P, F6P, 2/3PG and
  PEP, and NMR data for secreted products.
- **Missing.** The tracer is not in the supplements; the G6P labelling suggests about 80%
  [1-¹³C] + 20% [U-¹³C]glucose. The measured rates appear only in figure legends.
  - It would probably become feasible with the closed main text.
- **Table defects.** Anaerobic His rows are duplicated, aerobic Phe stops at M+6, and the
  anaerobic Ala SDs are in %.

## Hollinshead et al. 2016

- **Method.** Pathway splits come from algebraic equations on alanine labelling from
  [1-¹³C]glucose, then FBA with iJO1366. No carbon-mapped network is fitted.
- **Data.** The only tabulated labelling is `MOESM5_ESM.docx` Table S1: 4 fragments of Ala
  and Ser for 4 strains, 2 decimals. There are no uptake or secretion rates.
- **Repositories.** The JBEI jQMM repository holds no data from this study.

## McCloskey et al. 2018 (Palsson lab)

The five papers are:
- Nat Commun 9:3796 (doi:10.1038/s41467-018-06219-9)
- Front Microbiol 9:1793 (gnd, sdhCB; doi:10.3389/fmicb.2018.01793)
- Appl Environ Microbiol 84:e00823-18 (pgi; doi:10.1128/AEM.00823-18)
- Metab Eng 48:82 (tpiA; doi:10.1016/j.ymben.2018.05.012)
- Metab Eng 48:233 (ptsHIcrr; doi:10.1016/j.ymben.2018.06.005)

Details:
- **Method.** LC-MS/MS of free intracellular metabolites, fitted with INCA 1.4 to a
  genome-scale model (`150526_iDM2015`, mapping `full05`). The model includes unlabelled CO₂
  exchange.
- **Scope.** 30 MFA fits: reference, evolved reference, and the unevolved and evolved pgi,
  tpiA, gnd, sdhCB and ptsHIcrr knockouts.
- **Model files.**
  - The model CSV is identical in Front Microbiol Table S7, tpiA mmc10 and ptsHIcrr mmc11.
  - In all three, the biomass equation overflowed Excel's 32,767-character cell limit. From
    the EDA row on, each equation sits one row below its ID (e.g. ICDHyr's equation is under
    `ICDHyr_reverse`).
  - A clean copy is in the first author's GitHub repository `dmccloskey/SBaaS_models`.
- **Missing.** No paper publishes MIDs or MFA best fits; only optGpSampler statistics are
  given. The tracer ratio is not in the papers. Data are "available from the corresponding
  author upon reasonable request".
  - The AEM supplements sit behind PMC's proof-of-work page and ASM's challenge, so they
    were not obtained.
- **Unevolved tpiA knockout.** The first author's GitHub repositories hold test data from the
  same experiment (`ALEsKOs01`) that make it refittable:
  - tracer: 80% [1-¹³C] + 20% [U-¹³C]glucose, purity 0.99
    (`SBaaS_MFA/.../150917_Isotopomer_ALEsKOs01_tracers01.csv`);
  - MIDs: 80 fragments of 30 metabolites with means and SDs, not corrected for natural
    abundance (`150917_MFA_ALEsKOs01_OxicEvo04tpiAEcoli13CGlc_measuredFragments.csv`);
  - measured fluxes: `..._measuredFluxes.csv`.
  - Assumption: these are the data the published fit used.
- **Evolved tpiA strains.** eTpiA01–04 have MRM averages with CVs and replicate-level EPI data
  (`dmccloskey/SBaaS_isotopomer`). They are feasible with assumptions: SDs from CVs and the
  exclusion filters re-applied.
- **Removed from the benchmark (2026-12-22).** The five strains were refitted (lumped and
  mechanistic) with the authors' genome-scale model and then removed, with their pipeline.
  Findings, for anyone reconsidering:
  - The authors' atom mapping has a few errors (citrate lyase duplicates a carbon; four
    nucleoside phosphorylases map the base wrongly in one direction).
  - The eTpiA averages are reproducible after all: the authors' rule (each replicate's
    spectrum over M..M+nC normalised to 1; per mass, mean and population sd of the positive
    values; one spectrum per replicate number) gives 133 of their 178 MRM averages exactly
    and 96% of isotopologues within 0.01. The EPI spectra can be averaged the same way, and
    `dmccloskey/SBaaS_LIMS` (`data/tests/lims/150902_ms_components.csv`) holds the carbon
    map of every fragment (its 'tuning' maps agree with all 64 uTpiA fragment maps).
  - The authors also bounded O₂ uptake at 16 and closed the ethanol, formate, fumarate,
    pyruvate, acetaldehyde, glycolate, glycerol and succinate exchanges (and D-lactate for
    the unevolved strain) in `SBaaS_MFA/template_scripts/template_makeSimulation.py`.
  - Of ~272 free fluxes, the labelling determines only ~60–75 combinations (Fisher
    information rank), with or without EPI. Several routes have identical carbon maps (PDH
    vs PFL + FHL, enolase/pyruvate kinase vs the serine route, PTS vs H⁺ symport +
    hexokinase), so only constraints, not more MIDs, can separate them.
- **Other strains.** No MIDs were found for the remaining 25 fits.
- **Overlap with Long & Antoniewicz 2019.** pgi, tpiA and gnd; only tpiA has obtainable MIDs.
