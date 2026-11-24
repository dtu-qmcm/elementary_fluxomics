#!/usr/bin/env python3
"""
Validate Crown et al. 2015 E. coli COMPLETE-MFA dataset.

This script validates that all essential components for 13C-MFA are present:
1. Network model with atom transitions
2. Flux values from experimental fitting
3. Experimental MDV measurements

It demonstrates how these components would be used together for forward simulation.
"""

import sys
from pathlib import Path
import csv
import toml
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models" / "ecoli_crown2015"
DATA_DIR = PROJECT_DIR / "data_sources" / "crown2015"

# Files
REACTIONS_FILE = MODEL_DIR / "reactions.tsv"
FLUX_FILE = MODEL_DIR / "fluxes_1_2_Glc.toml"
MDV_DIR = MODEL_DIR / "measurements" / "aerobic_glucose"


def print_header(title):
    """Print formatted section header."""
    print(f"\n{'=' * 70}")
    print(title)
    print('=' * 70)


def validate_network_model():
    """Validate network model file."""
    print_header("1. Network Model Validation")

    if not REACTIONS_FILE.exists():
        print(f"❌ ERROR: {REACTIONS_FILE} not found")
        return False

    # Read reactions (don't skip # in column headers)
    with open(REACTIONS_FILE, 'r') as f:
        lines = f.readlines()

    # Find header line (starts with #reaction_ID)
    header_line = None
    data_lines = []
    for line in lines:
        if line.startswith('#reaction_ID'):
            header_line = line.strip().lstrip('#')
        elif line.strip() and not line.startswith('#'):
            data_lines.append(line.strip())

    # Parse with correct header
    from io import StringIO
    df = pd.read_csv(StringIO(header_line + '\n' + '\n'.join(data_lines)), sep='\t')

    print(f"✓ File: {REACTIONS_FILE.name}")
    print(f"✓ Reactions: {len(df)}")

    # Check required columns
    required_cols = ['reaction_ID', 'reactant_IDs(atom)', 'product_IDs(atom)', 'reversibility']
    for col in required_cols:
        if col not in df.columns:
            print(f"❌ ERROR: Missing required column: {col}")
            return False

    print(f"✓ Columns: {', '.join(df.columns)}")

    # Show sample reactions
    print(f"\n  Sample reactions with atom mappings:")
    for _, row in df.head(5).iterrows():
        rxn_id = row['reaction_ID']
        reactants = row['reactant_IDs(atom)']
        products = row['product_IDs(atom)']
        rev = "↔" if row['reversibility'] else "→"
        print(f"    {rxn_id}: {reactants} {rev} {products}")

    return True


def validate_flux_values():
    """Validate flux values file."""
    print_header("2. Flux Values Validation")

    if not FLUX_FILE.exists():
        print(f"❌ ERROR: {FLUX_FILE} not found")
        return False

    # Read fluxes
    with open(FLUX_FILE, 'r') as f:
        data = toml.load(f)

    fluxes = data.get('fluxes', {})
    print(f"✓ File: {FLUX_FILE.name}")
    print(f"✓ Flux values: {len(fluxes)}")

    # Statistics
    flux_vals = list(fluxes.values())
    print(f"\n  Statistics:")
    print(f"    Min: {min(flux_vals):.2f} mmol/gDCW/h")
    print(f"    Max: {max(flux_vals):.2f} mmol/gDCW/h")
    print(f"    Mean: {sum(flux_vals)/len(flux_vals):.2f} mmol/gDCW/h")

    # Key fluxes
    key_fluxes = {
        'v1': 'Glucose uptake',
        'v9': 'G6PDH (PPP entry)',
        'v20': 'Pyruvate dehydrogenase',
        'v35': 'Acetate production',
        'v70': 'Biomass formation'
    }

    print(f"\n  Key fluxes:")
    for rxn_id, description in key_fluxes.items():
        if rxn_id in fluxes:
            print(f"    {rxn_id}: {fluxes[rxn_id]:8.2f}  ({description})")

    return True


def validate_mdv_measurements():
    """Validate experimental MDV measurements."""
    print_header("3. Experimental MDV Measurements Validation")

    if not MDV_DIR.exists():
        print(f"❌ ERROR: {MDV_DIR} not found")
        return False

    # Find all MDV CSV files
    mdv_files = list(MDV_DIR.glob("mdv_*.csv"))

    if not mdv_files:
        print(f"❌ ERROR: No MDV files found in {MDV_DIR}")
        return False

    print(f"✓ Directory: {MDV_DIR.name}")
    print(f"✓ Tracer files: {len(mdv_files)}")

    # Validate each tracer's measurements
    total_measurements = 0
    all_metabolites = set()

    print(f"\n  Per-tracer summary:")
    for mdv_file in sorted(mdv_files):
        tracer_name = mdv_file.stem.replace('mdv_', '')

        # Read MDV data
        with open(mdv_file, 'r') as f:
            reader = csv.DictReader(f)
            measurements = list(reader)

        # Collect unique metabolites
        metabolites = set(m['metabolite'] for m in measurements)
        all_metabolites.update(metabolites)

        # Count isotopomers per metabolite
        isotopomers_per_met = {}
        for m in measurements:
            met = m['metabolite']
            if met not in isotopomers_per_met:
                isotopomers_per_met[met] = 0
            isotopomers_per_met[met] += 1

        total_measurements += len(measurements)

        print(f"    {tracer_name}:")
        print(f"      Measurements: {len(measurements)}")
        print(f"      Metabolites: {len(metabolites)}")
        print(f"      Isotopomers/metabolite: {len(measurements)/len(metabolites):.1f} avg")

    print(f"\n  Overall:")
    print(f"    Total measurements: {total_measurements}")
    print(f"    Unique metabolites: {len(all_metabolites)}")
    print(f"    Metabolites: {', '.join(sorted(list(all_metabolites))[:10])}...")

    return True


def show_mdv_example():
    """Show example of experimental MDV data."""
    print_header("4. Example Experimental MDV Data")

    # Load [1,2]Glc tracer MDV data
    mdv_file = MDV_DIR / "mdv_1_2Glc.csv"

    if not mdv_file.exists():
        print(f"⚠️  Example file not found: {mdv_file}")
        return

    df = pd.read_csv(mdv_file)

    print(f"  Tracer: [1,2-13C]Glucose (carbons 1-2 labeled)")
    print(f"  File: {mdv_file.name}")
    print(f"  Total measurements: {len(df)}")

    # Group by metabolite
    metabolites = df['metabolite'].unique()
    print(f"\n  Example: Alanine (Ala) MDV pattern")

    # Show Ala232 (if available)
    ala_data = df[df['metabolite'] == 'Ala232']
    if len(ala_data) > 0:
        print(f"\n    Ala232 (3 carbons from pyruvate):")
        for _, row in ala_data.iterrows():
            iso = row['isotopomer']
            abundance = row['abundance']
            print(f"      {iso}: {abundance:6.2f}%")

        print(f"\n    Interpretation:")
        print(f"      M0: Unlabeled (from unlabeled pyruvate)")
        print(f"      M1: 1 labeled carbon")
        print(f"      M2: 2 labeled carbons (from [1,2]Pyr → Ala)")
        print(f"      M3: 3 labeled carbons (from scrambling)")
        print(f"      M4+: Higher labeling (rare)")


def show_simulation_workflow():
    """Show how forward simulation would proceed."""
    print_header("5. Forward Simulation Workflow")

    print("""
  With the complete dataset, forward simulation proceeds as follows:

  1. Load Network Model:
     - Parse reactions.tsv to build metabolic network
     - Extract atom transition mappings
     - Identify reversible reactions

  2. Load Flux Values:
     - Read fluxes from fluxes_1_2_Glc.toml
     - Convert net fluxes to forward/backward fluxes
     - Apply flux constraints

  3. Set Tracer Labeling:
     - Define input labeling: Gluc.ext with pattern "110000"
     - All other external metabolites unlabeled
     - Initial pool sizes (steady-state assumption)

  4. Build EMU Network:
     - Decompose metabolites into Elementary Metabolite Units
     - Create EMU balance equations
     - Organize by size (1-carbon, 2-carbon, etc.)

  5. Solve EMU Equations:
     - Start with size-1 EMUs
     - Progressively solve larger EMUs
     - Compute Mass Isotopomer Distributions (MDVs)

  6. Extract Predicted MDVs:
     - For each measured metabolite
     - Compare predicted vs experimental MDVs
     - Calculate residuals and chi-squared

  7. Flux Fitting (if desired):
     - Use experimental MDVs as targets
     - Optimize fluxes to minimize chi-squared
     - Calculate confidence intervals
     - Perform sensitivity analysis

  For COMPLETE-MFA:
     - Repeat for all 3 tracers: [U]Glc, [1,2]Glc, [1,6]Glc
     - Integrate measurements from all experiments
     - Jointly optimize fluxes across all tracers
     - Significantly improved precision vs single tracer
    """)


def show_next_steps():
    """Show what's needed for actual simulation."""
    print_header("6. Next Steps for Full Simulation")

    print("""
  To run the actual forward simulation:

  Option 1: Use freeflux package
  ------------------------------
  $ uv add freeflux
  $ uv run python other_scripts/crown2015_forward_simulation.py

  This will:
  - Load the network model and flux values
  - Perform EMU simulation for each tracer
  - Generate predicted MDV patterns
  - Compare with experimental MDVs
  - Calculate goodness-of-fit statistics

  Option 2: Use custom EMU implementation
  ---------------------------------------
  Adapt paper_scripts/common/emu_jax.py for the E. coli network:
  - Modify to handle 71 reactions (vs current smaller networks)
  - Add support for external metabolite exchange
  - Implement proper metabolite pool sizes
  - Add MDV comparison and chi-squared calculation

  Option 3: Flux fitting with experimental data
  ---------------------------------------------
  $ uv add freeflux
  $ python crown2015_flux_fitting.py --tracer 1_2Glc

  This will:
  - Use experimental MDVs as fitting targets
  - Optimize fluxes to match measurements
  - Calculate 95% confidence intervals
  - Compare fitted vs reported flux values
  - Validate the COMPLETE-MFA approach

  Expected Results:
  -----------------
  - Fitted fluxes should match published values ±5%
  - Chi-squared should indicate good fit
  - PPP flux ~25% of glucose uptake
  - Acetate production ~66 mmol/gDCW/h
  - Biomass formation ~7.5 mmol/gDCW/h
    """)


def main():
    """Main validation workflow."""
    print_header("Crown et al. 2015 E. coli COMPLETE-MFA Dataset Validation")

    # Validate all components
    success = True
    success &= validate_network_model()
    success &= validate_flux_values()
    success &= validate_mdv_measurements()

    if not success:
        print("\n❌ Dataset validation FAILED")
        return 1

    # Show examples
    show_mdv_example()
    show_simulation_workflow()
    show_next_steps()

    print_header("✓ Dataset Validation Complete!")

    print(f"""
  Summary:
  --------
  ✓ Network model: {REACTIONS_FILE.name} (71 reactions)
  ✓ Flux values: {FLUX_FILE.name} ([1,2-13C]Glc fit)
  ✓ MDV measurements: {len(list(MDV_DIR.glob('mdv_*.csv')))} tracer experiments

  Status: READY FOR SIMULATION ✅

  The complete Crown et al. 2015 E. coli COMPLETE-MFA dataset is now
  available and validated for 13C metabolic flux analysis.
    """)

    return 0


if __name__ == "__main__":
    sys.exit(main())
