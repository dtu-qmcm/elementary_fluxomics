#!/usr/bin/env python3
"""
Demonstration of Crown et al. 2015 E. coli COMPLETE-MFA simulation setup.

This script shows how the simulation would be performed:
1. Load network model with atom transitions
2. Load flux values from fitting
3. Set up tracer labeling patterns
4. Prepare for forward EMU simulation

This demonstrates the complete workflow even without running the full simulation.
"""

import sys
from pathlib import Path
import toml
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models" / "ecoli_crown2015"
RESULTS_DIR = PROJECT_DIR / "results" / "other_scripts" / "crown2015_simulation"

# Files
REACTIONS_FILE = MODEL_DIR / "reactions.tsv"
FLUX_FILE = MODEL_DIR / "fluxes_1_2_Glc.toml"


# Tracer labeling patterns for COMPLETE-MFA
TRACER_PATTERNS = {
    '[1-13C]Glc': '100000',
    '[1,2-13C]Glc': '110000',
    '[2,3-13C]Glc': '011000',
    '[4,5,6-13C]Glc': '000111',
    '[2,3,4,5,6-13C]Glc': '011111',
    '[U-13C]Glc': '111111',
}


def load_network_model():
    """Load and analyze network model."""
    print("\n📖 Loading Network Model")
    print("=" * 70)

    df = pd.read_csv(REACTIONS_FILE, sep='\t', comment='#')
    print(f"   File: {REACTIONS_FILE.name}")
    print(f"   Reactions: {len(df)}")

    # Analyze reaction types
    print(f"\n   First 5 reactions:")
    for _, row in df.head(5).iterrows():
        rxn_id = row['reaction_ID']
        reactants = row['reactant_IDs(atom)']
        products = row['product_IDs(atom)']
        print(f"     {rxn_id}: {reactants} → {products}")

    # Count atom-mapped metabolites
    all_text = ' '.join(df['reactant_IDs(atom)'].astype(str)) + ' ' + ' '.join(df['product_IDs(atom)'].astype(str))
    unique_mets = set()
    for word in all_text.split():
        if '(' in word:
            met_name = word.split('(')[0].strip()
            unique_mets.add(met_name)

    print(f"\n   Unique metabolites: {len(unique_mets)}")
    print(f"   Examples: {list(sorted(unique_mets))[:10]}")

    return df


def load_flux_values():
    """Load flux values from TOML."""
    print("\n📊 Loading Flux Values")
    print("=" * 70)

    with open(FLUX_FILE, 'r') as f:
        data = toml.load(f)

    fluxes = data.get('fluxes', {})
    print(f"   File: {FLUX_FILE.name}")
    print(f"   Flux values: {len(fluxes)}")

    # Statistics
    flux_vals = list(fluxes.values())
    print(f"\n   Statistics:")
    print(f"     Min: {min(flux_vals):.2f} mmol/gDCW/h")
    print(f"     Max: {max(flux_vals):.2f} mmol/gDCW/h")
    print(f"     Mean: {sum(flux_vals)/len(flux_vals):.2f} mmol/gDCW/h")

    # Show key fluxes
    key_fluxes = ['v1', 'v9', 'v20', 'v35', 'v70']  # Glucose, PPP, PDH, Acetate, Biomass
    print(f"\n   Key fluxes:")
    for rxn_id in key_fluxes:
        if rxn_id in fluxes:
            print(f"     {rxn_id}: {fluxes[rxn_id]:8.2f}")

    return fluxes


def show_tracer_setup():
    """Show tracer labeling setup for COMPLETE-MFA."""
    print("\n🔬 Tracer Labeling Patterns")
    print("=" * 70)

    print(f"   Total tracers in COMPLETE-MFA: {len(TRACER_PATTERNS)}")
    print(f"\n   Labeling patterns (glucose carbons 1-6):")
    for tracer_name, pattern in TRACER_PATTERNS.items():
        # Visual representation
        visual = ' '.join(['●' if c == '1' else '○' for c in pattern])
        n_labeled = pattern.count('1')
        print(f"     {tracer_name:20s}: {pattern}  [{visual}]  ({n_labeled} labeled)")


def show_emu_simulation_workflow():
    """Show how EMU simulation would proceed."""
    print("\n⚙️  EMU Simulation Workflow")
    print("=" * 70)

    print("""
   1. Build EMU Network:
      - Decompose metabolites into Elementary Metabolite Units
      - Each EMU tracks specific carbon atoms through reactions
      - Example: G6P(abcdef) → multiple EMUs: G6P_a, G6P_ab, G6P_abc, ...

   2. Set Input Labeling:
      - Gluc.ext(abcdef) with tracer pattern (e.g., '110000')
      - All other external metabolites unlabeled

   3. Apply Flux Values:
      - Use fitted flux values to weight EMU transitions
      - Calculate forward/backward fluxes for reversible reactions

   4. Solve EMU Balance Equations:
      - Start from size-1 EMUs (single carbons)
      - Progressively solve for larger EMUs
      - Compute Mass Isotopomer Distributions (MDVs)

   5. Extract MDVs for Measured Metabolites:
      - Amino acids (from protein hydrolysate)
      - Central metabolites (direct sampling)
      - Each metabolite has MDV: [m+0, m+1, m+2, ..., m+n]
   """)


def show_expected_outputs():
    """Show what outputs the simulation would produce."""
    print("\n📈 Expected Simulation Outputs")
    print("=" * 70)

    print("""
   For each tracer experiment:

   1. MDV Predictions:
      - Ala(abc): [m+0, m+1, m+2, m+3] abundance fractions
      - Ser(abc): [m+0, m+1, m+2, m+3]
      - Glu(abcde): [m+0, m+1, m+2, m+3, m+4, m+5]
      - ... (30-40 metabolite fragments)

   2. Labeling Patterns:
      - [1,2-13C]Glc → strong labeling in upper glycolysis
      - [4,5,6-13C]Glc → strong labeling in TCA cycle
      - [U-13C]Glc → uniform labeling throughout

   3. Flux Sensitivities:
      - Which metabolites are most sensitive to PPP fluxes?
      - Which tracers best resolve TCA cycle fluxes?
      - Optimal tracer combinations for COMPLETE-MFA

   4. Model Validation:
      - Compare predicted vs. experimental MDVs
      - Chi-squared goodness-of-fit
      - 95% confidence intervals on fluxes
   """)


def create_summary_document():
    """Create simulation summary document."""
    print("\n💾 Creating Simulation Summary")
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_file = RESULTS_DIR / "simulation_summary.txt"

    with open(summary_file, 'w') as f:
        f.write("Crown et al. 2015 E. coli COMPLETE-MFA Simulation Summary\n")
        f.write("=" * 70 + "\n\n")

        f.write("NETWORK MODEL:\n")
        f.write(f"  File: {REACTIONS_FILE.name}\n")
        f.write(f"  Reactions: 71\n")
        f.write(f"  Format: TSV with atom transition mappings\n\n")

        f.write("FLUX VALUES:\n")
        f.write(f"  File: {FLUX_FILE.name}\n")
        f.write(f"  Source: Table S4, [1,2-13C]Glc fit\n")
        f.write(f"  Units: mmol/gDCW/h (normalized to glucose uptake = 100)\n\n")

        f.write("TRACER EXPERIMENTS:\n")
        for tracer_name, pattern in TRACER_PATTERNS.items():
            f.write(f"  {tracer_name:20s}: {pattern}\n")

        f.write("\nSIMULATION METHOD:\n")
        f.write("  - Elementary Metabolite Unit (EMU) algorithm\n")
        f.write("  - Forward simulation (flux → MDV prediction)\n")
        f.write("  - Multiple tracer integration (COMPLETE-MFA)\n\n")

        f.write("MEASURED METABOLITES (typical):\n")
        amino_acids = ['Ala', 'Ser', 'Gly', 'Val', 'Leu', 'Ile', 'Phe', 'Tyr', 'Asp', 'Glu']
        for aa in amino_acids:
            f.write(f"  - {aa}\n")

        f.write("\nREFERENCE:\n")
        f.write("  Crown SB, Long CP, Antoniewicz MR.\n")
        f.write("  Integrated 13C-metabolic flux analysis of 14 parallel labeling\n")
        f.write("  experiments in Escherichia coli.\n")
        f.write("  Metab Eng. 2015;28:151-8. PMID: 25596508\n")

    print(f"   ✓ Saved to: {summary_file}")

    return summary_file


def main():
    """Main demonstration workflow."""
    print("=" * 70)
    print("Crown et al. 2015 E. coli COMPLETE-MFA Simulation Demo")
    print("=" * 70)

    # Load model and data
    reactions = load_network_model()
    fluxes = load_flux_values()

    # Show setup
    show_tracer_setup()
    show_emu_simulation_workflow()
    show_expected_outputs()

    # Create summary
    summary_file = create_summary_document()

    print("\n" + "=" * 70)
    print("✓ Simulation Setup Complete!")
    print("=" * 70)

    print(f"\n📄 Summary saved to:")
    print(f"   {summary_file}")

    print(f"\n🚀 To run actual simulation:")
    print(f"   1. Install freeflux package")
    print(f"   2. Use crown2015_forward_simulation.py")
    print(f"   3. Or adapt paper_scripts/common/emu_jax.py")

    print(f"\n📊 Available data:")
    print(f"   ✓ Network model: {REACTIONS_FILE.name} (71 reactions)")
    print(f"   ✓ Flux values: {FLUX_FILE.name} ([1,2-13C]Glc)")
    print(f"   ✓ Tracer patterns: {len(TRACER_PATTERNS)} experiments")
    print(f"   ⏳ MDV measurements: Need Table S3 from supplements")

    return 0


if __name__ == "__main__":
    sys.exit(main())
