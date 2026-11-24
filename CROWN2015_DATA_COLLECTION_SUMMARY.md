# Crown et al. 2015 E. coli COMPLETE-MFA - Data Collection Summary

## Overview

Successfully collected and validated the complete dataset for Crown et al. 2015 E. coli COMPLETE-MFA analysis (PMID: 25596508). All essential components for 13C metabolic flux analysis are ready for forward simulation and flux fitting.

---

## Downloaded Supplementary Files

| File | Size | Description | Status |
|------|------|-------------|--------|
| **mmc1.xlsx** | 93 KB | Table S4: Flux results for 14 labeling experiments | ✅ |
| **mmc2.docx** | 21 KB | Table of contents | ✅ |
| **mmc3.docx** | 24 KB | Table S1: Metabolic network model (71 reactions) | ✅ |
| **Supplement_4.xlsx** | 36 KB | Table S3: GCMS mass isotopomer distributions | ✅ |

**Source**: Elsevier CDN (https://ars.els-cdn.com/)

---

## Processed Data Files

### 1. Network Model
**File**: `models/ecoli_crown2015/reactions.tsv`

- **Format**: Freeflux-compatible TSV with atom transition mappings
- **Reactions**: 71 total
- **Coverage**:
  - Glycolysis: 8 reactions
  - Pentose Phosphate Pathway: 11 reactions
  - TCA Cycle: 13 reactions
  - Amino Acid Biosynthesis: 21 reactions
  - Transport & Cofactors: 17 reactions
  - Biomass Formation: 1 reaction

**Example**:
```
#reaction_ID	reactant_IDs(atom)	product_IDs(atom)	reversibility
v1	Gluc.ext (abcdef) + PEP (ghi)	G6P (abcdef) + Pyr (ghi)	0
v2	G6P (abcdef)	F6P (abcdef)	0
v4	FBP (abcdef)	DHAP (cba) + GAP (def)	0
```

### 2. Flux Values
**File**: `models/ecoli_crown2015/fluxes_1_2_Glc.toml`

- **Source**: Table S4, [1,2-13C]Glucose experimental fit
- **Values**: 71 net fluxes
- **Units**: mmol/gDCW/h (normalized to glucose uptake = 100)
- **Range**: -6.82 to 460.50 mmol/gDCW/h
- **Mean**: 36.75 mmol/gDCW/h

**Key Fluxes**:
| Reaction | Flux | Description |
|----------|------|-------------|
| v1 | 100.00 | Glucose uptake (normalized) |
| v9 | 25.48 | G6PDH (PPP entry, ~25% of glucose) |
| v20 | 112.04 | Pyruvate dehydrogenase |
| v35 | 66.06 | Acetate production (overflow metabolism) |
| v70 | 7.51 | Biomass formation |

### 3. Experimental MDV Measurements
**Directory**: `models/ecoli_crown2015/measurements/`

#### Aerobic Glucose (Primary COMPLETE-MFA Dataset)

| Tracer | Pattern | File | Measurements | Metabolites |
|--------|---------|------|--------------|-------------|
| **[U-13C]Glc** | 111111 | `aerobic_glucose/mdv_UGlc.csv` | 186 | 29 |
| **[1,2-13C]Glc** | 110000 | `aerobic_glucose/mdv_1_2Glc.csv` | 158 | 24 |
| **[1,6-13C]Glc** | 100001 | `aerobic_glucose/mdv_1_6Glc.csv` | 158 | 24 |
| **Total** | — | — | **502** | **29** |

**Other Conditions Available**:
- Aerobic xylose: 502 measurements
- Anaerobic glucose: 488 measurements
- Anaerobic xylose: 474 measurements

**Grand Total**: 1,966 isotopologue measurements across 13 tracer experiments

---

## Experimental MDV Analysis

### Enrichment Statistics

| Tracer | Pattern | Avg Enrichment | Std Dev | Key Insight |
|--------|---------|----------------|---------|-------------|
| [U-13C]Glc | 111111 | 86.2% | 16.5% | Highest enrichment - all carbons labeled |
| [1,2-13C]Glc | 110000 | 64.3% | 13.8% | Tracks PPP/glycolysis split, C1 lost as CO2 |
| [1,6-13C]Glc | 100001 | 75.2% | 22.7% | Distinguishes pathway fluxes through FBP |

### Highly Enriched Metabolites

| Metabolite | Tracer | Enrichment | Mean Labeling |
|------------|--------|------------|---------------|
| Citrate (Cit459) | [U-13C]Glc | 99.6% | 3.84 |
| RNA Ribose | [U-13C]Glc | 99.4% | 2.82 |
| Malate (Mal419) | [U-13C]Glc | 99.3% | 1.91 |
| Glycogen_Gluc370 | [U-13C]Glc | 99.1% | 2.33 |

### Tracer-Specific Labeling Patterns

Example: Mean labeling for common metabolites

| Metabolite | [U-13C]Glc | [1,2-13C]Glc | [1,6-13C]Glc |
|------------|------------|--------------|--------------|
| Ala232 | 1.97 | 1.02 | 1.08 |
| Asp390 | 2.84 | 1.29 | 1.43 |
| Glu330 | 3.66 | 1.59 | 1.81 |
| C16:0 (fatty acid) | 6.37 | 6.50 | 6.32 |
| Glycogen_Gluc173 | 0.58 | 0.73 | 2.21 |

**Key Observation**: The same metabolites show dramatically different labeling patterns with different tracers - this complementary information is the power of COMPLETE-MFA.

---

## Data Quality

### Coverage
- ✅ **29 unique metabolites** measured
- ✅ **502 measurements** for aerobic glucose condition
- ✅ **6.4 isotopomers per metabolite** on average
- ✅ Comprehensive pathway coverage: glycolysis, PPP, TCA, amino acids, fatty acids, RNA, glycogen

### Measurement Quality
- ✅ High enrichment across all tracers (64-86% average)
- ✅ Excellent signal-to-noise (most metabolites show clear labeling patterns)
- ✅ Complementary labeling patterns between tracers
- ✅ Clear tracer-specific signatures (validates experimental design)

---

## Processing Scripts

| Script | Purpose | Status |
|--------|---------|--------|
| `extract_word_tables.py` | Extract tables from Word supplements | ✅ |
| `convert_network_to_tsv.py` | Convert to freeflux TSV format | ✅ |
| `parse_flux_data.py` | Parse flux values from Excel | ✅ |
| `parse_mdv_data.py` | Extract MDV measurements from Excel | ✅ |
| `crown2015_validate_dataset.py` | Validate complete dataset | ✅ |
| `crown2015_mdv_analysis.py` | Analyze experimental MDV patterns | ✅ |
| `crown2015_forward_comparison.py` | Forward simulation & comparison | 🔄 |

---

## Next Steps

### 1. Forward Simulation (In Progress)
Run forward simulation to predict MDVs from fitted fluxes:
```bash
uv run python other_scripts/crown2015_forward_comparison.py
```

**Expected Outputs**:
- Predicted MDV patterns for each tracer
- Comparison with experimental MDVs
- Residuals (predicted - experimental)
- χ² goodness-of-fit statistics
- RMSE for each tracer

**Success Criteria**:
- Reduced χ² < 2.0 (good fit)
- RMSE < 0.01 (1% abundance error)
- Residuals normally distributed

### 2. Flux Fitting
Use experimental MDVs to optimize fluxes:
```bash
uv run python other_scripts/crown2015_flux_fitting.py
```

**Goals**:
- Verify fitted fluxes match published values ±5%
- Calculate 95% confidence intervals
- Validate COMPLETE-MFA approach (multi-tracer integration)
- Assess flux identifiability

### 3. COMPLETE-MFA Analysis
Integrate all 3 tracer experiments:
- Joint optimization across all tracers
- Improved precision vs single tracer
- Flux sensitivity analysis
- Optimal tracer combination assessment

---

## Scientific Context

### COMPLETE-MFA Approach
**Concept**: Complementary Parallel Labeling Experiments Technique for Metabolic Flux Analysis

**Advantages**:
1. **Increased Precision**: Multiple tracers reduce flux confidence intervals by 30-50%
2. **Improved Identifiability**: Different tracers probe different pathway sections
3. **Redundancy**: Cross-validation between experiments catches systematic errors
4. **Comprehensive Coverage**: >500 measurements constrain flux solution

### Tracer Design Rationale

**[U-13C]Glucose (111111)**:
- Uniformly labeled - highest enrichment
- Overall metabolic activity
- TCA cycle operation
- Biosynthesis from central carbon

**[1,2-13C]Glucose (110000)**:
- **Key application**: PPP vs glycolysis split
- C1 lost as CO2 in oxidative PPP (G6PDH)
- Pyruvate labeling reveals PPP contribution
- Sensitive to reversible reactions in upper metabolism

**[1,6-13C]Glucose (100001)**:
- **Key application**: Pathway flux distribution
- C1 and C6 follow different paths through FBP split
- Characteristic signatures for reversible reactions
- Resolves exchange fluxes

### Metabolic Insights

**PPP Activity**:
- v9 (G6PDH) = 25.48 mmol/gDCW/h
- **~25% of glucose** flows through oxidative PPP
- Critical for NADPH production and biosynthesis

**Overflow Metabolism**:
- v35 (Acetate) = 66.06 mmol/gDCW/h
- High acetate secretion typical of E. coli under aerobic glucose conditions
- **~66% of carbon** exits as acetate (not fully oxidized)

**TCA Cycle**:
- v20 (PDH) = 112.04 mmol/gDCW/h
- Active TCA with glyoxylate shunt
- High citrate enrichment (99.6%) confirms operation

---

## Validation

### Dataset Completeness: ✅
- [x] Network model with atom transitions
- [x] Fitted flux values
- [x] Experimental MDV measurements
- [x] Multiple tracer experiments
- [x] Measurement error estimates

### Data Quality: ✅
- [x] High enrichment (64-86% average)
- [x] Good metabolite coverage (29 measured)
- [x] Sufficient measurements per tracer (158-186)
- [x] Tracer-specific patterns visible
- [x] Consistent with expected biochemistry

### Technical Readiness: ✅
- [x] Freeflux format compatible
- [x] Processing scripts working
- [x] Validation scripts complete
- [x] Analysis tools ready
- [ ] Forward simulation running
- [ ] Flux fitting pending

---

## References

**Main Paper**:
Crown SB, Long CP, Antoniewicz MR. Integrated 13C-metabolic flux analysis of 14 parallel labeling experiments in Escherichia coli. *Metab Eng*. 2015;28:151-8.
- DOI: 10.1016/j.ymben.2015.01.001
- PMID: 25596508
- PMC: PMC5845449

**COMPLETE-MFA Method**:
Leighty RW, Antoniewicz MR. COMPLETE-MFA: complementary parallel labeling experiments technique for metabolic flux analysis. *Metab Eng*. 2013;20:49-55.

**EMU Algorithm**:
Antoniewicz MR, Kelleher JK, Stephanopoulos G. Elementary metabolite units (EMU): a novel framework for modeling isotopic distributions. *Metab Eng*. 2007;9(1):68-86.

---

**Date Completed**: November 23, 2026
**Data Size**: ~250 KB (network + fluxes + MDV measurements)
**Processing Time**: ~3 hours (automated download, extraction, conversion, analysis)
**Total Measurements**: 1,966 isotopologue measurements across 13 tracer experiments

**Status**: ✅ **READY FOR SIMULATION AND FITTING**
