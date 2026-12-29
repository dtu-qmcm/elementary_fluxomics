# Park et al. 2019 models and data

These files are built by `data_sources/park2019/parse_park2019.py` (data) and
`build_park_models.py` (networks); see `data_sources/park2019/README.md` for the sources and
the quirks found in them. `paper_scripts/park2019_fit/` fits them.

## Networks: `<network>/reactions_<variant>_<C|H>.tsv`

| network | from | content |
|---|---|---|
| `ecoli` | `ec_ccm.xml` | glycolysis, oxidative and non-oxidative PPP, ED pathway, SBP aldolase/phosphatase |
| `ibmk` | `ibmk_ccm.xml` | as `ecoli` without the ED pathway |
| `clostridia` | `ccell.xml` | as `ibmk` without pyruvate (PEP is the end point), no ribose/pyruvate inputs |

Each network has two variants. Both replace the paper's TKT1/TKT2/TAL with five half reactions
through the carriers `EC2` (transketolase, C1–C2) and `EC3` (transaldolase, C1–C3), as the
repository's glycolysis models do. They differ only in FBA:

- **`lumped`**: FBA is one reaction, as in the paper.
- **`elementary`**: FBA → `FBA1: fbp → gap + FBA_dhap`, then `FBA2: FBA_dhap + H → dhap`. FBA_dhap is the enzyme-bound DHAP carbanion (an enamine in class I aldolases, an enediolate in class II ones such as E. coli FbaA); solvent protonates it at the position the lumped FBA takes from H.

SBA stays lumped in both. The paper's own network (TKT1/TKT2/TAL lumped) is built for the
checks against its `model.S` but not written.

| half reaction | |
|---|---|
| `X5P_EC2` | xu5p → EC2 + gap |
| `F6P_EC2` | f6p → EC2 + e4p |
| `S7P_EC2` | s7p → EC2 + r5p |
| `F6P_EC3` | f6p → EC3 + gap |
| `S7P_EC3` | s7p → EC3 + e4p |

TKT1 = X5P_EC2 − S7P_EC2, TKT2 = X5P_EC2 − F6P_EC2 and TAL = S7P_EC3 − F6P_EC3, so F6P_EC2,
S7P_EC2 and F6P_EC3 usually carry negative net fluxes and positive ΔG.

Each network and variant has two reaction files with identical reactions and stoichiometry:

- `_C` holds the carbon map, for the [1,2-¹³C₂]glucose experiment.
- `_H` holds the hydrogen map, for the [5-²H₁]glucose experiment. Glucose H order is H1, H2,
  H3, H4, H5, H6a, H6b, and the tracer is `0000100`.

Conventions:
- A species with no atoms of an element is written without parentheses.
- The solvent proton pool `H` is balanced, with `H_IN`/`H_EX` bounded to 500–7000 as in the paper, so released ²H is diluted.
- NADH, NADPH and CO2 are balanced too.
- `*_IN`/`*_EX` reactions are irreversible; every other reaction is reversible.

Pyruvate's three methyl hydrogens are equivalent (FluxML `equiv` on PYK and EDA): the methyl
group rotates freely, so an enzyme that later removes one methyl H (PYK or EDA running
backwards) takes any of the three. freeflux handles only two-fold equivalents, so each of
these reactions is written as three copies, `PYK__eq1`–`PYK__eq3` (and `EDA__eq…`). Their
pyruvate H maps are the three rotations. `park_model` treats the copies as one reaction and
gives each a third of its flux, as the `f/3` terms of the paper's `ec_ccm_H.m` do.

Solvent leaks (FluxML `leak` on PGI, g6p H2, and RPI, ru5p H1): in a fraction L of the
reaction's flux, that hydrogen goes to the solvent and a solvent proton takes its place.
- **Files:** each such reaction is written as `PGI__retain` (the normal map) and `PGI__leak` (the same reaction with H on both sides, exchanging that hydrogen).
- **Fit:** `park_model` gives the two copies 1 − L and L of the reaction's fluxes and fits ln(L) within the paper's `PGI_leak`/`RPI_leak` exchange bounds (L ≤ 1). The fitted values are `leak_PGI`/`leak_RPI` in `fit_summary.csv`.
- **Check:** at the authors' saved C. acetobutylicum best fit (`cacet.mat`), every ¹³C and ²H MID matches their simulation to 1e-10.
- **Size:** glucose H5 reaches these positions only through the solvent pool, whose ²H fraction is at most about 1/H_EX (~0.17% at H_IN = 500), so the leak changes ²H MIDs by at most ~2.3e-3.

freeflux 0.3.7 mishandles a species that sits on both sides of a reaction (solvent H in TPI,
RPE, EDD and the `__leak` copies): it nets it to +1, and its EMU decomposition drops the
reaction's backward release into that species. `park_model.py` patches both, and the build
checks the matrix against the paper's.

## Measurements: `measurements/<condition>/`

- `mid.csv`: one row per fitted isotopologue.
  - `tracer` (`13C` or `2H`), `emu` (all atoms of the metabolite for that element), `isotopologue`, `mean`, `n` replicates.
  - **`sd` is the SD used in the fits: the paper's (= `sd_paper`).** `sd_floored` and `sd_capped` mark the isotopologues the paper's rule raised and lowered.
  - `sd_raw`: the unfloored replicate SD.
  - `sd_paper`: the paper's clipped value, checked against the `.mat` files.
  - `source`: `xlsx` or `mat` (C. cellulolyticum extras).
  - ¹³C keeps M+0…M+nC. ²H keeps M+0 and M+1; one deuterium cannot give more, so higher isotopologues are structural zeros.
- `mid_replicates.csv`: the replicate values behind `mid.csv`.
- `fluxes.csv`: measured net fluxes (glucose uptake 1, sd 0.01; biomass drains, sd 0.001). The xlsx holds variances, and `sd` = √var.
- `bounds.csv`: the `net` and `xch` sheet bounds, one row per (reaction, kind).
  - Defaults added by the fit: net ≥ 0 for irreversible reactions, and xch ≥ 0.
  - The half reactions take the bounds of the paper's reactions: X5P_EC2/S7P_EC2 TKT1's, F6P_EC2 TKT2's, and S7P_EC3/F6P_EC3 TAL's. In the elementary variant, FBA1 takes FBA's. FBA2 takes FBA's lower bound, but its upper bound is 1e4 (`STEP_XCH_UB` in `park_model.py`), so it can reach equilibrium; the lumped variant is that limit.

## Published results: `published/`

- `mid_si.csv`: SI Tables 1, 2, 4, 5, 7, 8, 10, 11: measured, s.e., and the paper's best-fit simulated MIDs.
- `dG_si.csv`: SI Tables 3, 6, 9, 12: ΔG, s.e. (= 95% CI / 4) and P-value.
- `dG_ci_mat.csv`, `flux_ci_mat.csv`: the CI arrays of the `.mat` files at all 10 levels.

`conditions.toml` lists each condition's label, organism, network, source files, SI tables,
and the glucose uptake rate quoted in the paper (mmol/gCDW/h, where given).

## INCA 2.5 models: `inca/`

`model_fits/fluxomics/park2019_to_inca.py` writes one INCA model per condition and variant, with the
set-up of `paper_scripts/park2019_fit` (data, SDs, measured fluxes and bounds come from
`park_model.ParkProblem`). `model_fits/fluxomics/park2019_inca_fit.m` fits them, and
`model_fits/model_comparison/park2019_inca_compare.py` compares the fits with the freeflux ones. Results
are in `results/model_fits/park2019_inca/`.

- **Files:**
  - `park2019_<condition>_<variant>.m`: the model, with its fluxes at the freeflux best fit.
  - `_fluxes.csv`: every INCA flux, with the reaction it belongs to, its role, bounds and freeflux value.
  - `_starts.csv`: 100 random starting flux vectors.
  - `.mat`: the model, for the GUI (written by the fit).
- **One network for both tracers.** Each species' atom map is its carbons (upper case), then its hydrogens (lower case). Experiment `C13` measures the carbon positions, `H2` the hydrogen ones. Simulation uses pure tracers and no natural abundance.
- **Equivalent methyl hydrogens.** The `__eq` copies are one reaction, and pyruvate's methyl hydrogens are an INCA equivalent-atom group.
- **Solvent leaks.** Each leak becomes four irreversible reactions (`<id>_retain_f/_b`, `<id>_leak_f/_b`). Their forward and backward totals go through the sinks `<id>_fwd_out`/`<id>_bwd_out`, which carry the reaction's exchange bounds.
  - Unlike freeflux, the leak fraction is fitted per direction: one more parameter per leak.
- **Bounds.** INCA bounds forward and backward fluxes, not net and exchange fluxes.
  - Upper exchange bound: it goes on the backward flux where the freeflux best fit has net ≥ 0, else on the forward flux. Within that sign the bounds equal the paper's. Across it they are tighter, so the feasible set is part of the paper's and holds the freeflux best fit.
  - Net bounds of reversible reactions (PFK, EDD, GND, SBPASE): a dummy species with a bounded sink (plus a fixed source when the lower bound is negative).
- **Check.** At the freeflux best fit, INCA's MIDs equal freeflux's (checked to 3e-12 for E. coli NH₄; `comparison.csv` holds `max_sim_diff` for every model).
- **Scaling factors.** INCA always fits one scaling factor per MID. Its SSR is therefore lower than freeflux's, and `SSR_unscaled` is the same fit with every scaling factor set to 1.
