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

Supplementary files contain:
1. **Supplement 1 (Excel)**: MID measurements from 14 parallel labeling experiments
2. **Supplement 2 (Excel)**: E. coli network model, atom mappings, flux values with 95% CI
3. **Supplement 3 (Word)**: Additional methods and figures
4. **Supplement 4 (Word)**: Extended results

## Files in This Directory

### Model Files (to be created from supplements)

- **reactions.tsv**: Metabolic reactions with atom transitions (freeflux format)
- **ecoli_fluxes.toml**: Net flux values from COMPLETE-MFA fit
- **ecoli_network.toml**: Network topology definition

### Measurements Directory

The `measurements/` subdirectory will contain MDV (mass distribution vector) data from 14 labeling experiments:

- exp01_*.csv through exp14_*.csv
- Each file contains isotopologue measurements for specific metabolites
- Measurement error: 0.4 mol% standard deviation for GC-MS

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

- **Measured metabolites**: Proteinogenic amino acids, glycogen/RNA sugars, fatty acids
- **Derivatization**: TBDMS for amino acids, FAME for fatty acids
- **Analysis method**: GC-MS
- **Error model**: Constant 0.4 mol% for all measurements
- **Confidence intervals**: 95% CI computed via sensitivity analysis

## Usage

```python
from freeflux import Model

# Load model
model = Model("models/ecoli_crown2015/reactions.tsv")

# Load measurements for a specific labeling experiment
model.set_labeling(...) # See crown2015_complete_mfa_analysis.py
```

## Notes

- This model is based on the network developed by Leighty & Antoniewicz (2012, 2013)
- The COMPLETE-MFA approach integrates all 14 experiments simultaneously
- Flux precision is significantly improved vs. individual experiment fits
- More than 1200 mass isotopomer measurements constrain the flux solution
