#!/usr/bin/env python3
"""
Import and convert Crown et al. 2015 E. coli COMPLETE-MFA data.

This script processes the supplementary materials from:
Crown SB, Long CP, Antoniewicz MR. "Integrated 13C-metabolic flux analysis of
14 parallel labeling experiments in Escherichia coli." Metab Eng. 2015;28:151-8.
PMID: 25596508, DOI: 10.1016/j.ymben.2015.01.001

Expected inputs (from PMC5845449 supplements):
- Supplement 1 (Excel): MID measurements from 14 labeling experiments
- Supplement 2 (Excel): Network model, flux values, confidence intervals

Outputs:
- models/ecoli_crown2015/reactions.tsv
- models/ecoli_crown2015/ecoli_fluxes.toml
- models/ecoli_crown2015/measurements/*.csv
"""

import sys
from pathlib import Path
import pandas as pd
import toml

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data_sources" / "crown2015"
MODEL_DIR = PROJECT_DIR / "models" / "ecoli_crown2015"
MEASUREMENTS_DIR = MODEL_DIR / "measurements"

# Input files (manual download required)
SUPPLEMENT1 = DATA_DIR / "supplement1.xlsx"  # MID measurements
SUPPLEMENT2 = DATA_DIR / "supplement2.xlsx"  # Network model and fluxes

# Output files
REACTIONS_TSV = MODEL_DIR / "reactions.tsv"
FLUXES_TOML = MODEL_DIR / "ecoli_fluxes.toml"


def check_input_files():
    """Check if required supplement files exist."""
    missing = []
    for file in [SUPPLEMENT1, SUPPLEMENT2]:
        if not file.exists():
            missing.append(file)

    if missing:
        print("ERROR: Missing required supplement files:")
        for file in missing:
            print(f"  - {file}")
        print("\nPlease download supplements from:")
        print("  https://pmc.ncbi.nlm.nih.gov/articles/PMC5845449/")
        print("  https://www.sciencedirect.com/science/article/abs/pii/S1096717615000038")
        return False

    return True


def parse_reaction_network(supplement2_path):
    """
    Parse E. coli reaction network from Supplement 2.

    Expected format in Excel:
    - Sheet with reaction list
    - Columns: Reaction ID, Reactants (atom), Products (atom), Reversibility

    Returns:
        list of tuples: (reaction_id, reactants, products, reversibility)
    """
    print(f"\n📖 Parsing reaction network from {supplement2_path.name}...")

    # Try to identify the correct sheet
    xl = pd.ExcelFile(supplement2_path)
    print(f"   Available sheets: {xl.sheet_names}")

    # Look for sheets containing "reaction", "network", or "model"
    reaction_sheet = None
    for sheet_name in xl.sheet_names:
        lower_name = sheet_name.lower()
        if any(keyword in lower_name for keyword in ['reaction', 'network', 'model', 'stoich']):
            reaction_sheet = sheet_name
            break

    if not reaction_sheet:
        # Default to first sheet
        reaction_sheet = xl.sheet_names[0]

    print(f"   Using sheet: '{reaction_sheet}'")
    df = pd.read_excel(supplement2_path, sheet_name=reaction_sheet)

    print(f"   Found {len(df)} reactions")
    print(f"   Columns: {list(df.columns)}")

    reactions = []
    for idx, row in df.iterrows():
        # This will need adjustment based on actual column names
        # Common column name variations:
        columns_mapping = {
            'reaction_id': ['Reaction', 'Reaction ID', 'reaction_ID', 'ID', 'rxn', 'Rxn'],
            'reactants': ['Reactants', 'Substrates', 'reactant_IDs(atom)', 'Reactants(atom)'],
            'products': ['Products', 'product_IDs(atom)', 'Products(atom)'],
            'reversibility': ['Reversibility', 'Reversible', 'reversibility', 'rev']
        }

        # Try to find the correct columns
        def find_column(aliases):
            for alias in aliases:
                if alias in df.columns:
                    return alias
            return None

        rxn_col = find_column(columns_mapping['reaction_id'])
        reactants_col = find_column(columns_mapping['reactants'])
        products_col = find_column(columns_mapping['products'])
        rev_col = find_column(columns_mapping['reversibility'])

        if rxn_col and reactants_col and products_col:
            reaction_id = row[rxn_col]
            reactants = row[reactants_col]
            products = row[products_col]
            reversibility = row[rev_col] if rev_col else 0

            reactions.append((reaction_id, reactants, products, reversibility))

    if not reactions:
        print("   ⚠️  WARNING: Could not parse reactions. Manual column mapping needed.")

    return reactions


def convert_to_freeflux_tsv(reactions, output_path):
    """
    Convert reactions to freeflux TSV format.

    Format:
    #reaction_ID    reactant_IDs(atom)    product_IDs(atom)    reversibility
    """
    print(f"\n💾 Writing reactions to {output_path.name}...")

    with open(output_path, 'w') as f:
        f.write("#reaction_ID\treactant_IDs(atom)\tproduct_IDs(atom)\treversibility\n")
        for rxn_id, reactants, products, rev in reactions:
            f.write(f"{rxn_id}\t{reactants}\t{products}\t{rev}\n")

    print(f"   ✓ Wrote {len(reactions)} reactions")


def parse_flux_values(supplement2_path):
    """
    Parse fitted flux values from Supplement 2.

    Expected format:
    - Sheet with flux results
    - Columns: Reaction, Net flux, Lower 95%, Upper 95%

    Returns:
        dict: {reaction_id: net_flux_value}
    """
    print(f"\n📖 Parsing flux values from {supplement2_path.name}...")

    xl = pd.ExcelFile(supplement2_path)

    # Look for sheets containing "flux", "results", or "complete"
    flux_sheet = None
    for sheet_name in xl.sheet_names:
        lower_name = sheet_name.lower()
        if any(keyword in lower_name for keyword in ['flux', 'result', 'complete', 'fit']):
            flux_sheet = sheet_name
            break

    if not flux_sheet:
        # Try second sheet if exists
        flux_sheet = xl.sheet_names[1] if len(xl.sheet_names) > 1 else xl.sheet_names[0]

    print(f"   Using sheet: '{flux_sheet}'")
    df = pd.read_excel(supplement2_path, sheet_name=flux_sheet)

    print(f"   Columns: {list(df.columns)}")

    fluxes = {}
    # This will need adjustment based on actual column names
    for idx, row in df.iterrows():
        # Try to find reaction ID and net flux columns
        for rxn_col in ['Reaction', 'Reaction ID', 'reaction_ID', 'ID', 'rxn']:
            if rxn_col in df.columns:
                reaction_id = row[rxn_col]
                break
        else:
            reaction_id = row[df.columns[0]]  # Default to first column

        for flux_col in ['Net flux', 'Net Flux', 'net_flux', 'Flux', 'flux']:
            if flux_col in df.columns:
                flux_value = row[flux_col]
                fluxes[reaction_id] = float(flux_value)
                break

    print(f"   Found {len(fluxes)} flux values")

    return fluxes


def save_fluxes_toml(fluxes, output_path):
    """Save flux values to TOML format."""
    print(f"\n💾 Writing fluxes to {output_path.name}...")

    flux_data = {
        "metadata": {
            "source": "Crown et al. 2015 (PMID: 25596508)",
            "method": "COMPLETE-MFA (14 parallel labeling experiments)",
            "units": "mmol/gDCW/h"
        },
        "fluxes": fluxes
    }

    with open(output_path, 'w') as f:
        toml.dump(flux_data, f)

    print(f"   ✓ Wrote {len(fluxes)} flux values")


def parse_mdv_measurements(supplement1_path):
    """
    Parse MDV (mass distribution vector) measurements from Supplement 1.

    Expected format:
    - Multiple sheets, one per labeling experiment
    - Columns: Metabolite, Fragment, m+0, m+1, m+2, ...

    Returns:
        dict: {experiment_name: DataFrame}
    """
    print(f"\n📖 Parsing MDV measurements from {supplement1_path.name}...")

    xl = pd.ExcelFile(supplement1_path)
    print(f"   Available sheets: {xl.sheet_names}")

    measurements = {}
    for sheet_name in xl.sheet_names:
        df = pd.read_excel(supplement1_path, sheet_name=sheet_name)
        measurements[sheet_name] = df
        print(f"   Sheet '{sheet_name}': {len(df)} measurements")

    return measurements


def save_mdv_measurements(measurements, output_dir):
    """Save MDV measurements as individual CSV files."""
    print(f"\n💾 Writing MDV measurements to {output_dir}...")

    output_dir.mkdir(parents=True, exist_ok=True)

    for exp_name, df in measurements.items():
        # Clean experiment name for filename
        clean_name = exp_name.replace(' ', '_').replace('/', '_').lower()
        output_file = output_dir / f"{clean_name}.csv"
        df.to_csv(output_file, index=False)
        print(f"   ✓ Wrote {output_file.name}")


def main():
    """Main import workflow."""
    print("=" * 70)
    print("Crown et al. 2015 E. coli COMPLETE-MFA Data Import")
    print("=" * 70)

    # Check input files
    if not check_input_files():
        return 1

    # Create output directories
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    MEASUREMENTS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        # Parse and convert reaction network
        reactions = parse_reaction_network(SUPPLEMENT2)
        if reactions:
            convert_to_freeflux_tsv(reactions, REACTIONS_TSV)

        # Parse and save flux values
        fluxes = parse_flux_values(SUPPLEMENT2)
        if fluxes:
            save_fluxes_toml(fluxes, FLUXES_TOML)

        # Parse and save MDV measurements
        measurements = parse_mdv_measurements(SUPPLEMENT1)
        if measurements:
            save_mdv_measurements(measurements, MEASUREMENTS_DIR)

        print("\n" + "=" * 70)
        print("✓ Data import completed successfully!")
        print("=" * 70)
        print(f"\nOutputs:")
        print(f"  - Reactions: {REACTIONS_TSV}")
        print(f"  - Fluxes: {FLUXES_TOML}")
        print(f"  - Measurements: {MEASUREMENTS_DIR}/")
        return 0

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
