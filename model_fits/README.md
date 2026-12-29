# Model fits

Fits of published ¹³C data with two kinds of network, and the comparison between them:

- **Lumped (aggregated):** each enzyme is one reaction.
- **Mechanistic (elementary):** aldolase, isocitrate dehydrogenase and malic enzyme run in two steps
  through an enzyme-bound pool. The step energies add up to the reaction's ΔG.

Run everything from the repository root. Results go to `results/model_fits/<name>/`. Every script
starts with a description of its method and output files, and its settings are constants at the top.
The INCA fits need MATLAB and INCA 2.5 in `~/matlab_programs/inca2.5`.

## 1. Fits to labelling and flux data: `fluxomics/`

For each data set, a Python script writes the INCA models and a MATLAB script fits them.

| Data | Write the models | Fit | Results |
|---|---|---|---|
| 37 fits of 7 E. coli studies (`models/literature/`) | `literature_to_inca.py` | `literature_inca_fit.m` | `literature_inca/` |
| Crown et al. 2015, 14 parallel tracers (`models/ecoli_crown2015/`) | `crown2015_to_inca.py` | `crown2015_inca_fit.m` | `crown2015_inca/` |
| Park et al. 2019, 7 E. coli conditions, ¹³C and ²H (`models/park2019/`) | `park2019_to_inca.py` | `park2019_inca_fit.m` | `park2019_inca/` |

```bash
uv run python model_fits/fluxomics/crown2015_to_inca.py
matlab -batch "addpath('model_fits/fluxomics'); crown2015_inca_fit"
```

A fit that is already saved is not repeated unless `REFIT` is set to true; its tables are rebuilt.
The Park 2019 models start from the freeflux fits of `paper_scripts/park2019_fit/`.

## 2. Park 2016 with concentrations: `park2016_concentrations/`

CODE-MFA: net fluxes, concentrations and standard reaction energies are fitted together to the
labelling, flux and concentration data. Results: `park2016_code_mfa/`.

| File | Content |
|---|---|
| `emu.py` | simulation of the labelling |
| `code_mfa.py` | the fit problem: parameters, constraints, solver, profile likelihood |
| `direction_milp.py` | which net directions are thermodynamically feasible |
| `park2016_setup.py` | data, networks and model variants |
| `park2016_code_mfa.py` | **run this**: fits and compares the three models |
| `park2016_code_mfa_plot.py` | figures |
| `park2016_robustness.py` | single mechanisms, left-out metabolites, other SDs, simulated data |

```bash
uv run python model_fits/park2016_concentrations/park2016_code_mfa.py        # ~10 min
uv run python model_fits/park2016_concentrations/park2016_code_mfa_plot.py
uv run python model_fits/park2016_concentrations/park2016_robustness.py      # ~12 min
uv run pytest tests/test_code_mfa.py tests/test_code_mfa_isotopomers.py
```

## 3. Comparison between the models: `model_comparison/`

| Question | Script | Main output |
|---|---|---|
| Does the mechanistic network fit the literature data better? | `literature_inca_compare.py` | `literature_inca/model_comparison.csv` |
| The same for Park 2019, and INCA against freeflux | `park2019_inca_compare.py` | `park2019_inca/comparison.csv` |
| Which of Crown's experiments make the models differ? | `crown2015_experiment_influence.m`, then `.py` | `crown2015_experiment_influence/difference_by_subset.csv` |
| Could the published experiments have shown the mechanism? | `literature_power_screen.m`, `_noise.m`, `_enzymes.m`, then `literature_power.py` | `literature_power/power.csv` |

The comparisons of the Crown networks and of the Park 2016 models are in
`crown2015_inca/summary.csv` and `park2016_code_mfa/model_comparison.csv`.

## Shared code

- `common/inca_writer.py`: writing INCA models (used by the literature and Crown writers).
- `common/+incafit/`: MATLAB functions for running INCA and reading its fits, called as
  `incafit.local_fit(...)`.
- `model_comparison/+powertest/`: MATLAB functions of the power test.
