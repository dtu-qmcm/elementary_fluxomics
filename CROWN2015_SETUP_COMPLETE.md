# Crown et al. 2015 E. coli COMPLETE-MFA Data - Setup Complete! ✅

## Summary

Successfully downloaded and processed the Crown et al. 2015 E. coli COMPLETE-MFA supplementary data (PMID: 25596508). The E. coli metabolic network model with atom transition mappings has been extracted and converted to freeflux-compatible format.

---

## ✅ What's Been Completed

### 1. Downloaded Supplementary Files

**Location**: `data_sources/crown2015/`

| File | Size | Content | Status |
|------|------|---------|--------|
| **mmc1.xlsx** | 93 KB | Flux results (Table S4) for 14 labeling experiments | ✅ Downloaded |
| **mmc2.docx** | 21 KB | Table of contents/index | ✅ Downloaded |
| **mmc3.docx** | 24 KB | Table S1 (metabolic network model) | ✅ Downloaded & Extracted |

### 2. Extracted Network Model

**Output**: `models/ecoli_crown2015/reactions.tsv` (4.1 KB)

- ✅ **71 reactions** extracted from mmc3.docx
- ✅ Converted to freeflux TSV format
- ✅ Atom transition mappings preserved
- ✅ Includes:
  - Glycolysis (8 reactions)
  - Pentose Phosphate Pathway (11 reactions)
  - TCA cycle (13 reactions)
  - Amino acid biosynthesis (21 reactions)
  - Transport reactions (5 reactions)
  - Biomass formation (1 reaction)
  - CO2 exchange (1 reaction)
  - Others (11 reactions)

**Format Example**:
```tsv
#reaction_ID    reactant_IDs(atom)    product_IDs(atom)    reversibility
v1    Gluc.ext (abcdef) + PEP (ghi)    G6P (abcdef) + Pyr (ghi)    0
v2    G6P (abcdef)    F6P (abcdef)    0
v4    FBP (abcdef)    DHAP (cba) + GAP (def)    0
...
```

### 3. Created Infrastructure

**Directory Structure**:
```
models/ecoli_crown2015/
├── README.md                           # Model documentation
├── reactions.tsv                       # 71 reactions with atom mappings ✅
└── measurements/                       # For MDV data (to be added)

data_sources/crown2015/
├── mmc1.xlsx                          # Flux results ✅
├── mmc2.docx                          # TOC ✅
├── mmc3.docx                          # Network model ✅
├── extracted_tables/
│   └── table_1.csv                    # Raw extracted network data
├── extract_word_tables.py             # Table extraction script
├── convert_network_to_tsv.py          # TSV conversion script
├── FILES_DOWNLOADED.md                # Download summary
└── STATUS.md                          # Setup status

other_scripts/
└── crown2015_data_import.py           # Data import script (ready to use)
```

---

## 📊 Available Data

### ✅ Metabolic Network Model (Table S1)
- **File**: `models/ecoli_crown2015/reactions.tsv`
- **Reactions**: 71
- **Format**: Freeflux-compatible TSV with atom mappings
- **Status**: Ready for use in 13C-MFA simulations

### ✅ Flux Results (Table S4)
- **File**: `data_sources/crown2015/mmc1.xlsx`
- **Content**: 254 rows of flux data
- **Includes**:
  - Net and exchange fluxes (normalized to glucose uptake = 100)
  - 95% confidence intervals (LB95, UB95)
  - Results for 14 different glucose tracers
  - SSR values for each fit
  - Individual + COMPLETE-MFA integrated results
- **Status**: Ready to parse

### ⏳ Still Needed: MDV Measurements (Table S3)
- **Missing**: Mass isotopomer distributions from 14 labeling experiments
- **Expected content**: >1200 isotopologue measurements
- **Possible locations**:
  - Separate supplement file (not found on publisher server)
  - Embedded in main paper supplementary information
  - Available upon request from authors
- **Workaround**: Can use freeflux E. coli model data as reference (`data_sources/crown2015/freeflux_ecoli/measured_MDVs.xlsx`)

---

## 🚀 Next Steps

### 1. Extract Flux Data from mmc1.xlsx

The flux results Excel file contains detailed flux distributions for all 14 experiments. To extract:

```bash
cd /Users/nicow/papers/elementary_fluxomics

# Option A: Use pandas to parse the Excel file
uv run python << 'EOF'
import pandas as pd
df = pd.read_excel('data_sources/crown2015/mmc1.xlsx',
                   sheet_name='Flux Results for Suppl Data')
# Parse and save flux values
EOF

# Option B: Modify crown2015_data_import.py to parse mmc1.xlsx
# (Script is already set up for this)
```

### 2. Obtain MDV Measurements

**Option A - Contact Authors**:
```
Email: Maciek Antoniewicz (mranton@udel.edu or antoniew@umich.edu)
Request: Table S3 (Mass isotopomer distributions) from PMID 25596508
```

**Option B - Use FreeFlux Reference Data**:
```bash
# Already downloaded
ls data_sources/crown2015/freeflux_ecoli/measured_MDVs.xlsx
```

**Option C - Extract from Paper PDF**:
- Tables might be embedded in main manuscript or supplementary PDFs

### 3. Run 13C-MFA Analysis

Once flux and MDV data are ready:

```bash
# Using freeflux
uv run python << 'EOF'
from freeflux import Model

# Load E. coli model
model = Model("models/ecoli_crown2015/reactions.tsv")

# Set labeling pattern (e.g., [1,2-13C]glucose)
model.set_labeling({
    'Gluc.ext_12': '110000',  # Carbons 1,2 labeled
})

# Add flux measurements
model.add_flux_measurement('v1', 100.0, 1.0)  # Glucose uptake

# Add MDV measurements
# model.add_mdv_measurement(...)

# Fit fluxes
result = model.fit()
print(result.fluxes)
EOF
```

### 4. Replicate COMPLETE-MFA Analysis

Create analysis script to:
- Load all 14 tracer datasets
- Run individual fits
- Run integrated COMPLETE-MFA fit
- Compare with published flux values and CIs
- Generate comparison plots

---

## 📖 Usage Example

```python
from pathlib import Path
import pandas as pd

# Load network model
reactions_file = Path("models/ecoli_crown2015/reactions.tsv")
reactions = pd.read_csv(reactions_file, sep='\t', comment='#')
print(f"Loaded {len(reactions)} reactions")

# Load flux results
flux_file = Path("data_sources/crown2015/mmc1.xlsx")
fluxes = pd.read_excel(flux_file, sheet_name=0)
print(f"Loaded {len(fluxes)} flux measurements")

# Example: Get glycolysis reactions
glycolysis = reactions[reactions['reaction_ID'].isin(['v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v7', 'v8'])]
print(f"\nGlycolysis reactions:")
print(glycolysis)
```

---

##  📚 References

**Paper**: Crown SB, Long CP, Antoniewicz MR. Integrated 13C-metabolic flux analysis of 14 parallel labeling experiments in Escherichia coli. Metab Eng. 2015;28:151-8.

**DOI**: https://doi.org/10.1016/j.ymben.2015.01.001
**PMID**: 25596508
**PMC**: PMC5845449

**COMPLETE-MFA Method**: Leighty RW, Antoniewicz MR. COMPLETE-MFA: complementary parallel labeling experiments technique for metabolic flux analysis. Metab Eng. 2013;20:49-55.

---

## 🔧 Troubleshooting

### If reactions.tsv format issues:
```bash
# Verify format
head models/ecoli_crown2015/reactions.tsv

# Check for proper tab separation
cat -A models/ecoli_crown2015/reactions.tsv | head
```

### If Excel parsing fails:
```bash
# Install openpyxl
uv add openpyxl

# Or use pandas with engine
uv run python -c "import pandas as pd; pd.read_excel('...', engine='openpyxl')"
```

### If MDV data missing:
- Use FreeFlux reference data as template
- Contact authors for original data
- Check paper PDF for embedded tables

---

## 📝 Notes

1. **Reversibility Values**: All reactions currently marked as irreversible (0). Adjust based on flux fitting results or thermodynamic constraints.

2. **Atom Mappings**: Preserved from original Table S1. Format: metabolite(atoms) where atoms are labeled a,b,c,d,e,f,g...

3. **Biomass Reaction (v70)**: Complex stoichiometric equation with 23 amino acids + precursors → biomass

4. **Exchange Reactions**: CO2 exchange (v71) for handling CO2 labeling dilution

5. **Tracers Used in Study**:
   - [1-13C]glucose
   - [2-13C]glucose
   - [1,2-13C]glucose
   - [2,3-13C]glucose
   - [4,5,6-13C]glucose
   - [U-13C]glucose
   - Mixed tracers (e.g., 80% [1-13C] + 20% [U-13C])
   - Additional positional isomers

---

## ✅ Success Checklist

- [x] Downloaded Crown et al. 2015 supplements
- [x] Extracted metabolic network model (Table S1)
- [x] Converted to freeflux TSV format
- [x] Verified 71 reactions with atom mappings
- [x] Created directory structure
- [x] Documented setup process
- [ ] Extract flux values from mmc1.xlsx
- [ ] Obtain MDV measurements (Table S3)
- [ ] Create COMPLETE-MFA analysis script
- [ ] Validate results vs. published values

---

**Status**: Core infrastructure complete! Ready for flux/MDV data integration and analysis. 🎉
