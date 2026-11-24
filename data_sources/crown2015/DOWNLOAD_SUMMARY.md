# Crown et al. 2015 Data Download Summary

**Date:** 2026-11-23
**Task:** Download supplementary materials for Crown et al. 2015 E. coli 13C-MFA paper

## What Was Successfully Downloaded

### FreeFlux E. coli Model Files (3 files, ~31 KB total)

Successfully downloaded from GitHub repository:
- **reactions.xlsx** (14 KB) - E. coli metabolic network with reactions and atom mappings
- **measured_MDVs.xlsx** (8.8 KB) - Mass distribution vector measurements
- **measured_fluxes.xlsx** (8.4 KB) - Measured metabolic flux rates

**Location:** `/Users/nicow/papers/elementary_fluxomics/data_sources/crown2015/freeflux_ecoli/`

**Source:** https://github.com/Chaowu88/freeflux/tree/main/models/ecoli/experimental_data

**Status:** Verified as valid Microsoft Excel 2007+ files

## What Could NOT Be Downloaded

### Crown et al. 2015 Original Supplements (4 files)

The official supplementary materials from the Crown et al. 2015 paper could **not** be downloaded via automated methods due to reCAPTCHA protection on the PubMed Central website.

**Required files:**
1. Supplement 1 (Excel, ~93 KB) - 14 parallel labeling experiments MID data
2. Supplement 2 (Excel, ~26 KB) - E. coli model and flux values with confidence intervals
3. Supplement 3 (Word, ~21 KB) - Supplementary methods and figures
4. Supplement 4 (Word, ~25 KB) - Extended results

**Manual download required from:** https://pmc.ncbi.nlm.nih.gov/articles/PMC5845449/

## Issues Encountered

1. **ScienceDirect access denied** (403 error)
   - URL: https://www.sciencedirect.com/science/article/abs/pii/S1096717615000038
   - Likely requires institutional subscription

2. **PubMed Central reCAPTCHA protection**
   - Direct download URLs return reCAPTCHA challenge page
   - Automated curl/wget downloads blocked
   - Manual browser download required

3. **ACS supporting information access denied** (403 error)
   - FreeFlux paper SI PDF could not be downloaded
   - URL: https://pubs.acs.org/doi/suppl/10.1021/acssynbio.3c00265/suppl_file/sb3c00265_si_001.pdf

## Recommendations

### For Immediate Use
The FreeFlux E. coli model files provide:
- A complete E. coli metabolic network with atom mappings
- Example MDV measurements
- Example flux measurements

These can be used to:
- Understand the data format and structure
- Test computational workflows
- Compare with the glycolysis models in this repository

### To Get the Crown et al. 2015 Data

**Option 1: Manual browser download (recommended)**
1. Open https://pmc.ncbi.nlm.nih.gov/articles/PMC5845449/ in a web browser
2. Complete the reCAPTCHA if prompted
3. Download all 4 supplements to this directory
4. Run validation script to inspect contents

**Option 2: Institutional access**
1. Access through university/institution with journal subscriptions
2. Download from ScienceDirect: https://doi.org/10.1016/j.ymben.2015.01.001
3. May provide better access to supplementary materials

**Option 3: Contact authors**
If supplements are not accessible:
- Contact corresponding author (Maciek Antoniewicz, maciek@udel.edu)
- Request supplementary materials directly
- Cite the specific data needed (model, MID measurements, flux values)

## Expected Contents of Crown et al. 2015 Supplements

Based on the paper description:

### Supplement 1 (Excel)
- MID measurements from 14 parallel labeling experiments
- Different glucose tracers (combinations of 13C labels)
- Multiple metabolite fragments measured
- Raw MDV data with measurement errors

### Supplement 2 (Excel) - Most Important
- **E. coli metabolic network model**
  - Reaction definitions
  - Atom transition mappings
  - Stoichiometry
- **Fitted flux distributions**
  - Net fluxes for all reactions
  - 95% confidence intervals
  - Statistical information
- **Measurement specifications**
  - Which metabolites were measured
  - Measurement uncertainties

### Supplements 3 & 4 (Word)
- Extended methods
- Supplementary figures
- Additional validation
- Discussion of results

## Next Steps

1. **Manual download:** Download the 4 Crown et al. supplements via web browser
2. **Extract data:** Use Python scripts to read Excel files and extract:
   - Reaction network (reactions, atom mappings)
   - MID measurements (metabolites, isotopologues, values, errors)
   - Flux distributions (fluxes, confidence intervals)
3. **Convert format:** Transform to format compatible with this repository's models
4. **Validate:** Compare FreeFlux model with Crown et al. model
5. **Document:** Add model conversion scripts and documentation

## Files in This Directory

```
crown2015/
├── README.md                    # Detailed documentation
├── DOWNLOAD_SUMMARY.md          # This file
└── freeflux_ecoli/              # Successfully downloaded FreeFlux files
    ├── reactions.xlsx           # Reaction network
    ├── measured_MDVs.xlsx       # MDV measurements
    └── measured_fluxes.xlsx     # Flux measurements
```

## References

Crown, S. B., Long, C. P., & Antoniewicz, M. R. (2015). Integrated 13C-metabolic flux analysis of 14 parallel labeling experiments in Escherichia coli. Metabolic Engineering, 28, 151-158.

Wu, C., et al. (2024). FreeFlux: a Python package for robust, flexible and high-throughput analysis of 13C-metabolic flux using the elementary metabolite unit framework. ACS Synthetic Biology.
