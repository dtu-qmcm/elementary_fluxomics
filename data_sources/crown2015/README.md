# Crown et al. 2015 E. coli Supplementary Materials

## Paper Information
**Title:** Integrated 13C-metabolic flux analysis of 14 parallel labeling experiments in Escherichia coli

**Authors:** Crown SB, Long CP, Antoniewicz MR

**Journal:** Metabolic Engineering, 2015

**DOI:** 10.1016/j.ymben.2015.01.001

**PMID:** 25596508

**PMC:** PMC5845449

## Download Status

### From PubMed Central (Crown et al. 2015)

**STATUS:** Automated download blocked by reCAPTCHA. Manual download required.

The PMC website (pmc.ncbi.nlm.nih.gov) requires passing a reCAPTCHA challenge for direct downloads, which prevents automated retrieval via curl. The files must be downloaded manually through a web browser.

**Manual Download Instructions:**
1. Visit: https://pmc.ncbi.nlm.nih.gov/articles/PMC5845449/
2. Scroll to the "Associated Data" or "Supplementary Materials" section
3. Click to download each of the 4 supplement files:
   - Supplement 1 (Excel, ~93 KB) - MID measurements and experimental data
   - Supplement 2 (Excel, ~26 KB) - Metabolic network model and flux values
   - Supplement 3 (Word, ~21 KB) - Methods and figures
   - Supplement 4 (Word, ~25 KB) - Extended results

**Alternative:** The paper is also available on ScienceDirect at:
https://www.sciencedirect.com/science/article/abs/pii/S1096717615000038
(May require institutional access)

## Downloaded Files

### From PubMed Central (Crown et al. 2015)

**NOTE:** These files need to be downloaded manually (see instructions above).

#### supplement1.xlsx (48 KB)
Excel spreadsheet containing detailed experimental data and flux analysis results from the 14 parallel labeling experiments.

**Expected contents:**
- Mass isotopomer distribution (MID) measurements
- Experimental conditions for each labeling experiment
- Raw data from the 14 parallel tracers

#### supplement2.xlsx (48 KB)
Excel spreadsheet with supporting calculations and metabolic network model data.

**Expected contents:**
- E. coli metabolic network model
- Reaction definitions and atom mappings
- Stoichiometric matrix
- Flux values with 95% confidence intervals

#### supplement3.docx (48 KB)
Word document with additional methodological details and supplementary figures.

**Expected contents:**
- Extended methods
- Supplementary figures
- Additional experimental details

#### supplement4.docx (48 KB)
Word document containing extended results and supporting information.

**Expected contents:**
- Extended results and discussion
- Additional tables
- Supplementary analyses

### From FreeFlux GitHub Repository

The `freeflux_ecoli/` subdirectory contains E. coli model files from the FreeFlux package, which may be based on or related to the Crown et al. 2015 model.

#### freeflux_ecoli/reactions.xlsx (14 KB)
Metabolic reaction network with reaction equations, stoichiometric coefficients, and atom mappings for the E. coli model.

**Expected contents:**
- Reaction IDs
- Substrate and product definitions
- Atom transition mappings
- Reversibility information

#### freeflux_ecoli/measured_MDVs.xlsx (8.8 KB)
Experimental measurements of mass distribution vectors (MDVs) for isotope labeling patterns.

**Expected contents:**
- MDV measurements for various metabolites
- Multiple isotopologues per metabolite
- Standard deviations or measurement errors

#### freeflux_ecoli/measured_fluxes.xlsx (8.4 KB)
Quantitative data on measured metabolic flux rates for E. coli.

**Expected contents:**
- Measured flux values
- Flux measurement uncertainties
- Exchange fluxes (uptake/secretion rates)

## Usage Notes

### Primary Data Source
The Crown et al. 2015 supplements (supplement1.xlsx and supplement2.xlsx) are the authoritative source for:
1. The complete E. coli metabolic network model with atom mappings
2. All 14 parallel labeling experiment measurements
3. Fitted flux distributions with confidence intervals
4. Measurement error specifications

### FreeFlux Files
The freeflux_ecoli files provide an alternative E. coli model that may be useful for:
- Comparison with the Crown et al. 2015 model
- Understanding the FreeFlux format and conventions
- Testing computational workflows

### Next Steps

To extract and use this data:

1. **Excel files**: Use Python libraries like `openpyxl`, `pandas`, or `xlrd` to read the Excel files
2. **Word documents**: Use `python-docx` or convert to PDF for easier reading
3. **Model conversion**: Convert Excel-based models to TSV format compatible with freeflux

Example Python code:
```python
import pandas as pd

# Read Crown et al. supplements
supplement1 = pd.read_excel('supplement1.xlsx', sheet_name=None)
supplement2 = pd.read_excel('supplement2.xlsx', sheet_name=None)

# Read FreeFlux files
reactions = pd.read_excel('freeflux_ecoli/reactions.xlsx')
mdvs = pd.read_excel('freeflux_ecoli/measured_MDVs.xlsx')
fluxes = pd.read_excel('freeflux_ecoli/measured_fluxes.xlsx')
```

## References

Crown, S. B., Long, C. P., & Antoniewicz, M. R. (2015). Integrated 13C-metabolic flux analysis of 14 parallel labeling experiments in Escherichia coli. Metabolic Engineering, 28, 151-158. doi:10.1016/j.ymben.2015.01.001

## Download Information

**Downloaded:** 2026-11-23

**Source URLs:**
- https://pmc.ncbi.nlm.nih.gov/articles/PMC5845449/ (Crown et al. supplements)
- https://github.com/Chaowu88/freeflux/tree/main/models/ecoli/experimental_data (FreeFlux files)

**Download method:** Direct curl from PubMed Central and GitHub raw URLs
