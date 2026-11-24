# Crown et al. 2015 Supplementary Files - Successfully Downloaded

## ✅ Downloaded Files

### mmc1.xlsx (93 KB)
**Source**: https://ars.els-cdn.com/content/image/1-s2.0-S1096717615000038-mmc1.xlsx

**Content**: Flux Results (Table S4)
- Sheet: "Flux Results for Suppl Data" (254 rows)
- Contains: 13C-MFA flux analysis results for E. coli
- Data includes:
  - Net and exchange fluxes (normalized to glucose uptake = 100)
  - 95% confidence intervals (LB95, UB95)
  - Results for different glucose tracers: [1,2]Glc, [2,3]Glc, [4,5,6]Glc, etc.
  - SSR (sum of squared residuals) for each fit
  - Individual experiment results + COMPLETE-MFA integrated result

**Format**: Microsoft Excel 2007+ (.xlsx)
**Status**: ✅ Ready to parse

---

### mmc2.docx (21 KB)
**Source**: https://ars.els-cdn.com/content/image/1-s2.0-S1096717615000038-mmc2.docx

**Content**: Table of Contents / Index
- Lists all supplementary tables:
  - Table S1: Metabolic network model
  - Table S2: Biomass and glucose measurements
  - Table S3: Mass isotopomer distributions (MDVs)
  - Table S4: Flux analysis results

**Format**: Microsoft Word 2007+ (.docx)
**Status**: ✅ Downloaded (index only, actual tables in mmc3.docx)

---

### mmc3.docx (24 KB)
**Source**: https://ars.els-cdn.com/content/image/1-s2.0-S1096717615000038-mmc3.docx

**Content**: Main Supplementary Data Tables
Contains:
- **Table S1**: Metabolic network model of E. coli
  - Reaction definitions with atom transitions
  - ~100 reactions for central carbon metabolism
  - Format: Reaction ID, Substrates(atoms), Products(atoms), Reversibility

- **Table S2**: Biomass and glucose measurements
  - Experimental measurements for each tracer

- **Table S3**: Mass isotopomer distributions (MDVs)
  - Amino acid isotopologue measurements
  - Data from 14 parallel labeling experiments
  - Multiple metabolite fragments per experiment
  - >1200 total measurements

**Format**: Microsoft Word 2007+ (.docx) with embedded tables
**Status**: ✅ Downloaded - **Needs table extraction**

---

### mmc4.docx (189 B) - ❌ NOT AVAILABLE
**Status**: File not available on publisher's server
**Content**: Likely would have been additional supplementary information

---

## 📊 Data Summary

### Available Data

1. **✅ Flux Results** (mmc1.xlsx)
   - Complete flux distributions for 14 experiments
   - COMPLETE-MFA integrated results
   - 95% confidence intervals

2. **⚠️  Network Model** (mmc3.docx - Table S1)
   - Needs extraction from Word table
   - Contains reaction definitions and atom mappings
   - Critical for 13C-MFA analysis

3. **⚠️  MDV Measurements** (mmc3.docx - Table S3)
   - Needs extraction from Word table
   - 14 labeling experiments worth of data
   - Amino acid isotopologue measurements

4. **⚠️  Experimental Conditions** (mmc3.docx - Table S2)
   - Biomass and glucose uptake rates
   - Needed for flux normalization

### Next Steps

#### 1. Extract Tables from mmc3.docx

Create a script to:
- Parse Word document XML structure
- Extract Table S1 (network model) → save as CSV/TSV
- Extract Table S2 (measurements) → save as CSV
- Extract Table S3 (MDV data) → save as CSV

Options:
a) Use python-docx library
b) Parse XML directly (word/document.xml)
c) Convert to HTML and parse tables
d) Manual copy-paste from Word (last resort)

#### 2. Convert to Freeflux Format

Once tables are extracted:
- Table S1 → `models/ecoli_crown2015/reactions.tsv`
- Table S3 → `models/ecoli_crown2015/measurements/*.csv` (14 files)
- Table S4 (mmc1.xlsx) → `models/ecoli_crown2015/ecoli_fluxes.toml`

#### 3. Run Analysis

```bash
# After extraction
uv run python other_scripts/crown2015_data_import.py
uv run python other_scripts/crown2015_complete_mfa_analysis.py
```

## 🔧 Extraction Commands

### Quick Excel Inspection
```bash
python3 << 'EOF'
import zipfile, xml.etree.ElementTree as ET, re
# (see inspect_files.py for full code)
EOF
```

### Word Table Extraction
```bash
# Method 1: Using python-docx (if available)
python3 -c "
from docx import Document
doc = Document('mmc3.docx')
for table in doc.tables:
    # Extract table data
    pass
"

# Method 2: Direct XML parsing
unzip -p mmc3.docx word/document.xml | python3 (parse_tables.py)
```

## 📝 File Checksums

```bash
# Verify file integrity
md5 mmc*.xlsx mmc*.docx
```

Expected sizes:
- mmc1.xlsx: 93 KB ✅
- mmc2.docx: 21 KB ✅
- mmc3.docx: 24 KB ✅

## 📚 References

**Paper**: Crown SB, Long CP, Antoniewicz MR. Integrated 13C-metabolic flux analysis of 14 parallel labeling experiments in Escherichia coli. Metab Eng. 2015;28:151-8.

**DOI**: 10.1016/j.ymben.2015.01.001
**PMID**: 25596508
**PMC**: PMC5845449
