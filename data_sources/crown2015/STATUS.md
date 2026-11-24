# Crown et al. 2015 E. coli COMPLETE-MFA Data - Setup Status

## ✅ Completed

### 1. Directory Structure Created
```
models/ecoli_crown2015/
├── README.md                    # Model documentation
└── measurements/                # Directory for 14 labeling experiments (empty)

data_sources/crown2015/
├── README.md                    # Data source documentation
├── DOWNLOAD_SUMMARY.md          # Download attempt summary
├── DOWNLOAD_URLS.txt            # Direct URLs for manual download
├── validate_downloads.py        # Validation script
├── inspect_files.py             # Excel inspection script
└── freeflux_ecoli/              # Alternative E. coli model (downloaded)
    ├── reactions.xlsx
    ├── measured_MDVs.xlsx
    └── measured_fluxes.xlsx
```

### 2. Data Import Script Created
- **Location**: `other_scripts/crown2015_data_import.py`
- **Purpose**: Parse Crown et al. 2015 supplementary Excel files
- **Outputs**:
  - `models/ecoli_crown2015/reactions.tsv` (freeflux format)
  - `models/ecoli_crown2015/ecoli_fluxes.toml` (flux values)
  - `models/ecoli_crown2015/measurements/*.csv` (MDV data)

### 3. FreeFlux E. coli Model Downloaded
- **Source**: https://github.com/Chaowu88/freeflux
- **Location**: `data_sources/crown2015/freeflux_ecoli/`
- **Files**: reactions.xlsx, measured_MDVs.xlsx, measured_fluxes.xlsx
- **Status**: Downloaded successfully (~31 KB total)
- **Use**: Reference format for understanding E. coli MFA data structure

## ⏳ Pending - User Action Required

### Manual Download of Crown et al. 2015 Supplements

**❗ CRITICAL**: The original Crown et al. 2015 supplementary files could not be downloaded automatically due to website access restrictions (reCAPTCHA, 403 errors).

**You need to manually download these files:**

#### From PubMed Central (Recommended)
📍 URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC5845449/

**Required files** (download to `data_sources/crown2015/`):
1. ✅ **supplement1.xlsx** (~93 KB)
   - MID measurements from 14 parallel labeling experiments
   - Multiple sheets, one per tracer
   - Contains: Metabolite, Fragment, m+0, m+1, m+2, ... isotopologue data

2. ✅ **supplement2.xlsx** (~26 KB)
   - E. coli metabolic network model
   - Reaction definitions with atom transition mappings
   - Fitted flux distributions from COMPLETE-MFA
   - 95% confidence intervals
   - Measurement error specifications

3. ⚪ **supplement3.docx** (~21 KB) - Optional
   - Additional methodological details
   - Supplementary figures

4. ⚪ **supplement4.docx** (~25 KB) - Optional
   - Extended results
   - Supporting information

#### Alternative: ScienceDirect (Requires Institutional Access)
📍 URL: https://www.sciencedirect.com/science/article/abs/pii/S1096717615000038
- Files named: mmc1, mmc2, mmc3, mmc4

### After Download: Run Import Script

Once you have `supplement1.xlsx` and `supplement2.xlsx` in `data_sources/crown2015/`:

```bash
# 1. Run the data import script
uv run python other_scripts/crown2015_data_import.py

# This will:
# - Parse the E. coli reaction network with atom mappings
# - Convert to freeflux TSV format
# - Extract MDV measurements for all 14 experiments
# - Extract flux values with confidence intervals
# - Save everything to models/ecoli_crown2015/
```

### Verify Import Success

After running the import script, you should have:
```
models/ecoli_crown2015/
├── README.md
├── reactions.tsv                # ~100 reactions with atom mappings
├── ecoli_fluxes.toml            # Net flux values (mmol/gDCW/h)
└── measurements/
    ├── exp01_*.csv
    ├── exp02_*.csv
    ├── ...
    └── exp14_*.csv              # 14 labeling experiments
```

## 📊 Expected Data Contents

### Supplement 1: MDV Measurements
- **14 parallel labeling experiments** using different 13C-glucose tracers:
  1. [1-13C]glucose
  2. [U-13C]glucose
  3. [2,3-13C]glucose
  4. [4,5,6-13C]glucose
  5. [2,3,4,5,6-13C]glucose
  6. Mixed tracers (e.g., 80% [1-13C] + 20% [U-13C])
  7. Additional positional isomers

- **Measured metabolites**:
  - Proteinogenic amino acids (TBDMS derivatives)
  - Glycogen and RNA sugars
  - Fatty acids (FAME derivatives)
  - Total: >1200 mass isotopomer measurements

- **Measurement error**: 0.4 mol% standard deviation (GC-MS)

### Supplement 2: Network Model & Fluxes
- **E. coli metabolic network**:
  - Central carbon metabolism (glycolysis, PPP, TCA)
  - Anaplerotic reactions
  - Lumped amino acid biosynthesis
  - Lumped biomass formation
  - ~100 reactions total

- **Atom transition mappings**: Carbon atom tracking through reactions

- **COMPLETE-MFA flux results**:
  - Net flux values (mmol/gDCW/h)
  - 95% confidence intervals (via sensitivity analysis)
  - Individual experiment fits (14 sets)
  - Integrated COMPLETE-MFA fit (1 set, highest precision)

## 🔧 Troubleshooting

### If import script fails:
1. **Check file names**: Rename downloads to exactly `supplement1.xlsx` and `supplement2.xlsx`
2. **Check file location**: Files must be in `data_sources/crown2015/`
3. **Check Excel format**: Files should be modern Excel format (.xlsx, not .xls)
4. **Inspect structure**: Run `uv run python data_sources/crown2015/inspect_files.py`
5. **Manual column mapping**: Edit `crown2015_data_import.py` if columns don't match expected names

### If files won't download from PMC:
- Try using a different browser
- Disable ad blockers
- Use institutional VPN if available
- Contact authors for direct access

## 📝 Next Steps After Import

1. ✅ Verify import with `validate_downloads.py`
2. 📊 Create analysis script: `other_scripts/crown2015_complete_mfa_analysis.py`
3. 🔬 Run freeflux fits on each of 14 experiments individually
4. 🔬 Run integrated COMPLETE-MFA fit
5. ✓ Compare fitted fluxes with published values
6. ✓ Validate measurement error propagation
7. 📈 Generate flux comparison plots
8. 📈 Generate confidence interval visualizations

## 📚 References

**Crown et al. 2015 Paper**:
- DOI: 10.1016/j.ymben.2015.01.001
- PMID: 25596508
- Citation: Crown SB, Long CP, Antoniewicz MR. Integrated 13C-metabolic flux analysis of 14 parallel labeling experiments in Escherichia coli. Metab Eng. 2015;28:151-8.

**COMPLETE-MFA Methodology**:
- Leighty RW, Antoniewicz MR. COMPLETE-MFA: complementary parallel labeling experiments technique for metabolic flux analysis. Metab Eng. 2013;20:49-55.

**Base E. coli Model**:
- Leighty RW, Antoniewicz MR. Parallel labeling experiments with [U-13C]glucose validate E. coli metabolic network model for 13C metabolic flux analysis. Metab Eng. 2012;14(5):533-41.
