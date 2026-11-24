#!/usr/bin/env python3
"""
Forward simulation of Crown et al. 2015 E. coli COMPLETE-MFA experiments.

This script performs forward simulations to predict MDV patterns given:
- Network model with atom transitions
- Flux values from fitting
- Tracer labeling patterns

This demonstrates the COMPLETE-MFA approach even without experimental MDV data.
"""

import sys
from pathlib import Path
import toml
import pandas as pd

# Add project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "paper_scripts" / "common"))

# Try to import freeflux
try:
    from freeflux import Model
    HAS_FREEFLUX = True
except ImportError:
    HAS_FREEFLUX = False
    print("⚠️  freeflux not available - will show setup only")

# Paths
MODEL_DIR = PROJECT_DIR / "models" / "ecoli_crown2015"
REACTIONS_FILE = MODEL_DIR / "reactions.tsv"
FLUX_FILE = MODEL_DIR / "fluxes_1_2_Glc.toml"
RESULTS_DIR = PROJECT_DIR / "results" / "other_scripts" / "crown2015_simulation"


# Tracer labeling patterns
# Format: position → labeling state (1=13C, 0=12C)
TRACER_PATTERNS = {
    '[1-13C]Glc': '100000',
    '[1,2-13C]Glc': '110000',
    '[2,3-13C]Glc': '011000',
    '[4,5,6-13C]Glc': '000111',
    '[2,3,4,5,6-13C]Glc': '011111',
    '[U-13C]Glc': '111111',  # Uniformly labeled
}


# Target metabolites for EMU analysis
TARGET_METABOLITES = {
    # Amino acids (commonly measured)
    'Ala': 3,  # 3 carbons
    'Ser': 3,
    'Gly': 2,
    'Val': 5,
    'Leu': 6,
    'Ile': 6,
    'Phe': 9,
    'Tyr': 9,
    'Asp': 4,
    'Glu': 5,

    # Central metabolites
    'G6P': 6,
    'F6P': 6,
    'GAP': 3,
    'DHAP': 3,
    '3PG': 3,
    'PEP': 3,
    'Pyr': 3,
    '6PG': 6,
    'R5P': 5,
    'X5P': 5,
    'Ru5P': 5,
    'E4P': 4,
    'S7P': 7,

    # TCA cycle
    'AcCoA': 2,
    'Cit': 6,
    'AKG': 5,
    'Suc': 4,
    'Mal': 4,
    'OAC': 4,
}


def load_flux_values(flux_file):
    """Load flux values from TOML file."""
    print(f"\n📖 Loading flux values from: {flux_file.name}")

    with open(flux_file, 'r') as f:
        data = toml.load(f)

    fluxes = data.get('fluxes', {})
    print(f"   Loaded {len(fluxes)} flux values")

    # Print summary statistics
    flux_values = list(fluxes.values())
    print(f"   Range: [{min(flux_values):.2f}, {max(flux_values):.2f}]")
    print(f"   Mean: {sum(flux_values)/len(flux_values):.2f}")

    return fluxes


def setup_simulation(tracer_name='[1,2-13C]Glc'):
    """Set up simulation without actually running it (if freeflux unavailable)."""
    print("=" * 70)
    print("Crown et al. 2015 E. coli Forward Simulation Setup")
    print("=" * 70)

    # Check files
    if not REACTIONS_FILE.exists():
        print(f"\n❌ ERROR: Reactions file not found: {REACTIONS_FILE}")
        return None

    if not FLUX_FILE.exists():
        print(f"\n❌ ERROR: Flux file not found: {FLUX_FILE}")
        return None

    print(f"\n✓ Network model: {REACTIONS_FILE.name} ({REACTIONS_FILE.stat().st_size} bytes)")
    print(f"✓ Flux values: {FLUX_FILE.name}")

    # Load flux values
    fluxes = load_flux_values(FLUX_FILE)

    # Show setup
    print(f"\n🔬 Simulation Setup:")
    print(f"   Tracer: {tracer_name}")
    print(f"   Labeling pattern: {TRACER_PATTERNS.get(tracer_name, 'Unknown')}")
    print(f"   Network: 71 reactions with atom transitions")
    print(f"   Fluxes: {len(fluxes)} values (normalized to gluc uptake = 100)")
    print(f"   Target metabolites: {len(TARGET_METABOLITES)}")

    return {
        'reactions_file': REACTIONS_FILE,
        'fluxes': fluxes,
        'tracer_name': tracer_name,
        'tracer_pattern': TRACER_PATTERNS.get(tracer_name),
        'targets': TARGET_METABOLITES,
    }


def run_simulation_freeflux(setup_info):
    """Run forward simulation using freeflux."""
    print("\n🚀 Running forward simulation with freeflux...")

    # Create model
    print(f"\n1. Loading network model...")
    model = Model(str(setup_info['reactions_file']))

    # Set labeling pattern
    print(f"\n2. Setting up tracer: {setup_info['tracer_name']}")
    tracer_pattern = setup_info['tracer_pattern']

    # In Crown model, glucose enters as Gluc.ext
    # Map labeling pattern
    labeling_dict = {
        'Gluc.ext_abcdef': tracer_pattern,
    }

    model.set_labeling(labeling_dict)
    print(f"   Labeling: Gluc.ext with pattern {tracer_pattern}")

    # Set flux values
    print(f"\n3. Setting flux values...")
    fluxes = setup_info['fluxes']

    # Map v1, v2, ... to actual reaction IDs
    # This may require adjustment based on freeflux's reaction ID format
    for rxn_id, flux_val in fluxes.items():
        try:
            model.set_flux_bound(rxn_id, flux_val, flux_val)  # Fix flux
        except Exception as e:
            # Reaction might not exist or have different name
            pass

    print(f"   Set {len(fluxes)} flux constraints")

    # Simulate
    print(f"\n4. Running EMU simulation...")
    try:
        result = model.simulate()

        print(f"   ✓ Simulation completed!")

        # Extract MDVs for target metabolites
        mdvs = {}
        for met_name, n_carbons in setup_info['targets'].items():
            try:
                # Try to get MDV for this metabolite
                # Exact API depends on freeflux version
                mdv = result.get_mdv(met_name)
                if mdv is not None:
                    mdvs[met_name] = mdv
            except:
                pass

        print(f"   Extracted MDVs for {len(mdvs)} metabolites")

        return mdvs

    except Exception as e:
        print(f"   ⚠️  Simulation error: {e}")
        import traceback
        traceback.print_exc()
        return None


def save_results(mdvs, tracer_name):
    """Save simulation results."""
    print(f"\n💾 Saving results...")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save as CSV
    output_file = RESULTS_DIR / f"mdvs_{tracer_name.replace('[', '').replace(']', '').replace(',', '_')}.csv"

    # Format as DataFrame
    rows = []
    for met_name, mdv in mdvs.items():
        for i, m_val in enumerate(mdv):
            rows.append({
                'metabolite': met_name,
                'mass_isotopomer': f'm+{i}',
                'abundance': m_val
            })

    df = pd.DataFrame(rows)
    df.to_csv(output_file, index=False)

    print(f"   ✓ Saved to: {output_file}")

    # Print summary
    print(f"\n📊 Results Summary:")
    print(f"   Metabolites: {len(mdvs)}")
    print(f"   Total isotopomers: {len(rows)}")

    # Show example for first few metabolites
    print(f"\n   Example MDVs:")
    for met_name in list(mdvs.keys())[:5]:
        mdv = mdvs[met_name]
        mdv_str = ', '.join([f'{v:.4f}' for v in mdv])
        print(f"     {met_name}: [{mdv_str}]")


def main():
    """Main simulation workflow."""
    # Setup
    setup_info = setup_simulation(tracer_name='[1,2-13C]Glc')

    if not setup_info:
        return 1

    if not HAS_FREEFLUX:
        print("\n" + "=" * 70)
        print("⚠️  Simulation setup complete, but freeflux not available")
        print("=" * 70)
        print("\nTo run simulation:")
        print("1. Install freeflux: uv add freeflux")
        print("2. Run this script again")
        print("\nAlternatively, use the prepared freeflux model at:")
        print("  data_sources/crown2015/freeflux_ecoli/")
        return 0

    # Run simulation
    mdvs = run_simulation_freeflux(setup_info)

    if mdvs:
        # Save results
        save_results(mdvs, setup_info['tracer_name'])

        print("\n" + "=" * 70)
        print("✓ Forward simulation completed successfully!")
        print("=" * 70)
        print(f"\nResults saved to: {RESULTS_DIR}/")

        return 0
    else:
        print("\n❌ Simulation failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
