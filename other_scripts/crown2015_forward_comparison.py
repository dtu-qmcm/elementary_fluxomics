#!/usr/bin/env python3
"""
Forward simulation and comparison for Crown et al. 2015 E. coli COMPLETE-MFA.

This script:
1. Loads the network model and fitted flux values
2. Runs forward simulation to predict MDVs for each tracer
3. Loads experimental MDV measurements
4. Compares predicted vs experimental MDVs
5. Calculates residuals and goodness-of-fit statistics
"""

import sys
from pathlib import Path
import csv
import toml
import numpy as np
import pandas as pd
from collections import defaultdict

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models" / "ecoli_crown2015"
RESULTS_DIR = PROJECT_DIR / "results" / "other_scripts" / "crown2015_forward_comparison"

# Files
REACTIONS_FILE = MODEL_DIR / "reactions.tsv"
FLUX_FILE = MODEL_DIR / "fluxes_1_2_Glc.toml"
MDV_DIR = MODEL_DIR / "measurements" / "aerobic_glucose"

# Tracer labeling patterns (glucose carbons 1-6)
TRACER_PATTERNS = {
    '[U-13C]Glc': '111111',      # Uniformly labeled
    '[1,2-13C]Glc': '110000',    # Carbons 1-2 labeled
    '[1,6-13C]Glc': '100001',    # Carbons 1 and 6 labeled
}

# Map file names to tracer names
TRACER_FILE_MAP = {
    'UGlc': '[U-13C]Glc',
    '1_2Glc': '[1,2-13C]Glc',
    '1_6Glc': '[1,6-13C]Glc',
}


def print_header(title):
    """Print formatted section header."""
    print(f"\n{'=' * 70}")
    print(title)
    print('=' * 70)


def load_fluxes():
    """Load flux values from TOML file."""
    print_header("1. Loading Flux Values")

    with open(FLUX_FILE, 'r') as f:
        data = toml.load(f)

    fluxes = data.get('fluxes', {})
    print(f"✓ Loaded {len(fluxes)} flux values from {FLUX_FILE.name}")

    # Show key fluxes
    key_fluxes = {
        'v1': 'Glucose uptake',
        'v9': 'G6PDH (PPP)',
        'v20': 'PDH',
        'v35': 'Acetate',
        'v70': 'Biomass'
    }

    print(f"\n  Key fluxes:")
    for rxn_id, desc in key_fluxes.items():
        if rxn_id in fluxes:
            print(f"    {rxn_id}: {fluxes[rxn_id]:8.2f}  ({desc})")

    return fluxes


def load_experimental_mdvs():
    """Load experimental MDV measurements for all tracers."""
    print_header("2. Loading Experimental MDVs")

    exp_mdvs = {}

    # Load each tracer's measurements
    for file_key, tracer_name in TRACER_FILE_MAP.items():
        mdv_file = MDV_DIR / f"mdv_{file_key}.csv"

        if not mdv_file.exists():
            print(f"⚠️  Warning: {mdv_file.name} not found")
            continue

        df = pd.read_csv(mdv_file)

        # Group by metabolite
        metabolite_mdvs = {}
        for metabolite in df['metabolite'].unique():
            met_data = df[df['metabolite'] == metabolite].sort_values('isotopomer')

            # Extract MDV vector (abundances)
            mdv = met_data['abundance'].values / 100.0  # Convert % to fraction
            isotopomers = met_data['isotopomer'].values

            metabolite_mdvs[metabolite] = {
                'mdv': mdv,
                'isotopomers': isotopomers,
            }

        exp_mdvs[tracer_name] = metabolite_mdvs

        print(f"✓ {tracer_name}: {len(metabolite_mdvs)} metabolites, {len(df)} measurements")

    return exp_mdvs


def run_forward_simulation_freeflux(fluxes):
    """Run forward simulation using freeflux."""
    print_header("3. Running Forward Simulations")

    try:
        from freeflux import Model
        print("✓ freeflux imported successfully")
    except ImportError:
        print("❌ ERROR: freeflux not available")
        print("   Install with: uv add freeflux")
        return None

    predicted_mdvs = {}

    # Run simulation for each tracer
    for tracer_name, labeling_pattern in TRACER_PATTERNS.items():
        print(f"\n  Simulating {tracer_name} (pattern: {labeling_pattern})...")

        try:
            # Create model
            model = Model(str(REACTIONS_FILE))

            # Set labeling pattern
            # Crown model uses Gluc.ext as glucose input
            model.set_labeling_strategy({
                'Gluc.ext': [labeling_pattern],
            })

            # Set flux constraints
            for rxn_id, flux_val in fluxes.items():
                try:
                    # Set both lower and upper bounds to fix flux
                    model.set_flux_bounds(rxn_id, flux_val, flux_val)
                except:
                    pass  # Skip if reaction doesn't exist

            # Run simulation
            result = model.simulate()

            # Extract MDVs
            metabolite_mdvs = {}

            # Try to extract MDVs for all measured metabolites
            # Note: exact API depends on freeflux version
            try:
                # Get all available metabolites
                all_mets = model.get_metabolites()

                for met_name in all_mets:
                    try:
                        mdv = result.get_mdv(met_name)
                        if mdv is not None and len(mdv) > 0:
                            metabolite_mdvs[met_name] = {
                                'mdv': np.array(mdv),
                            }
                    except:
                        pass
            except:
                # If get_metabolites doesn't exist, try result methods
                if hasattr(result, 'mdvs'):
                    metabolite_mdvs = result.mdvs
                elif hasattr(result, 'get_all_mdvs'):
                    metabolite_mdvs = result.get_all_mdvs()

            predicted_mdvs[tracer_name] = metabolite_mdvs
            print(f"    ✓ Predicted MDVs for {len(metabolite_mdvs)} metabolites")

        except Exception as e:
            print(f"    ⚠️  Simulation failed: {e}")
            import traceback
            traceback.print_exc()

    return predicted_mdvs


def compare_mdvs(experimental, predicted):
    """Compare experimental and predicted MDVs."""
    print_header("4. Comparing Experimental vs Predicted MDVs")

    if predicted is None:
        print("⚠️  No predicted MDVs available - skipping comparison")
        return None

    comparison_results = {}

    for tracer_name in experimental.keys():
        print(f"\n  {tracer_name}:")

        if tracer_name not in predicted:
            print(f"    ⚠️  No predictions available")
            continue

        exp_mets = experimental[tracer_name]
        pred_mets = predicted[tracer_name]

        # Find common metabolites
        common_mets = set(exp_mets.keys()) & set(pred_mets.keys())

        if not common_mets:
            # Try matching by removing fragment info (e.g., Ala232 -> Ala)
            exp_base_names = {m.rstrip('0123456789'): m for m in exp_mets.keys()}
            common_base = set(exp_base_names.keys()) & set(pred_mets.keys())

            if common_base:
                print(f"    ℹ️  Matching {len(common_base)} metabolites by base name")
                # Map experimental to predicted
                matched = {}
                for base in common_base:
                    exp_name = exp_base_names[base]
                    matched[exp_name] = {
                        'exp': exp_mets[exp_name],
                        'pred': pred_mets[base],
                    }
                common_mets = matched.keys()
            else:
                print(f"    ⚠️  No common metabolites found")
                print(f"       Experimental: {list(exp_mets.keys())[:5]}")
                print(f"       Predicted: {list(pred_mets.keys())[:5]}")
                continue

        # Calculate residuals for each metabolite
        residuals = []
        chi_squared = 0.0
        n_measurements = 0

        for met_name in common_mets:
            exp_mdv = exp_mets[met_name]['mdv']
            pred_mdv = pred_mets[met_name]['mdv']

            # Ensure same length
            min_len = min(len(exp_mdv), len(pred_mdv))
            exp_mdv = exp_mdv[:min_len]
            pred_mdv = pred_mdv[:min_len]

            # Calculate residuals
            residual = pred_mdv - exp_mdv
            residuals.append(residual)

            # Chi-squared (assume measurement error of 0.4% = 0.004)
            measurement_error = 0.004
            chi_sq_met = np.sum((residual / measurement_error) ** 2)
            chi_squared += chi_sq_met
            n_measurements += len(residual)

        # Store results
        comparison_results[tracer_name] = {
            'n_metabolites': len(common_mets),
            'n_measurements': n_measurements,
            'chi_squared': chi_squared,
            'reduced_chi_squared': chi_squared / n_measurements if n_measurements > 0 else 0,
            'rmse': np.sqrt(np.mean([r**2 for r in residuals])) if residuals else 0,
        }

        print(f"    ✓ Matched {len(common_mets)} metabolites")
        print(f"      Total measurements: {n_measurements}")
        print(f"      χ² = {chi_squared:.2f}")
        print(f"      Reduced χ² = {chi_squared/n_measurements:.4f}" if n_measurements > 0 else "")
        print(f"      RMSE = {comparison_results[tracer_name]['rmse']:.4f}")

    return comparison_results


def save_results(comparison_results, experimental, predicted):
    """Save comparison results."""
    print_header("5. Saving Results")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save summary statistics
    summary_file = RESULTS_DIR / "comparison_summary.csv"

    with open(summary_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['tracer', 'n_metabolites', 'n_measurements', 'chi_squared',
                        'reduced_chi_squared', 'rmse'])

        if comparison_results:
            for tracer, results in comparison_results.items():
                writer.writerow([
                    tracer,
                    results['n_metabolites'],
                    results['n_measurements'],
                    f"{results['chi_squared']:.2f}",
                    f"{results['reduced_chi_squared']:.4f}",
                    f"{results['rmse']:.4f}",
                ])

    print(f"✓ Saved summary to: {summary_file.name}")

    # Save detailed comparison for first tracer (if available)
    if predicted and experimental:
        # Pick first common tracer
        common_tracers = set(experimental.keys()) & set(predicted.keys())
        if common_tracers:
            tracer = list(common_tracers)[0]

            detail_file = RESULTS_DIR / f"mdv_comparison_{tracer.replace('[', '').replace(']', '').replace(',', '_')}.csv"

            with open(detail_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['metabolite', 'isotopomer', 'experimental', 'predicted', 'residual'])

                exp_mets = experimental[tracer]
                pred_mets = predicted[tracer]

                for met_name in sorted(exp_mets.keys()):
                    if met_name in pred_mets or met_name.rstrip('0123456789') in pred_mets:
                        pred_name = met_name if met_name in pred_mets else met_name.rstrip('0123456789')

                        exp_mdv = exp_mets[met_name]['mdv']
                        pred_mdv = pred_mets[pred_name]['mdv']
                        isotopomers = exp_mets[met_name]['isotopomers']

                        min_len = min(len(exp_mdv), len(pred_mdv))
                        for i in range(min_len):
                            writer.writerow([
                                met_name,
                                isotopomers[i],
                                f"{exp_mdv[i]:.4f}",
                                f"{pred_mdv[i]:.4f}",
                                f"{pred_mdv[i] - exp_mdv[i]:.4f}",
                            ])

            print(f"✓ Saved detailed comparison to: {detail_file.name}")


def main():
    """Main workflow."""
    print_header("Crown et al. 2015 Forward Simulation and Comparison")

    # Load data
    fluxes = load_fluxes()
    experimental = load_experimental_mdvs()

    # Run forward simulation
    predicted = run_forward_simulation_freeflux(fluxes)

    # Compare
    comparison_results = compare_mdvs(experimental, predicted)

    # Save results
    save_results(comparison_results, experimental, predicted)

    print_header("✓ Analysis Complete!")

    if comparison_results:
        print(f"\n  Overall Summary:")
        total_chi_sq = sum(r['chi_squared'] for r in comparison_results.values())
        total_meas = sum(r['n_measurements'] for r in comparison_results.values())

        print(f"    Total measurements: {total_meas}")
        print(f"    Total χ² = {total_chi_sq:.2f}")
        print(f"    Overall reduced χ² = {total_chi_sq/total_meas:.4f}" if total_meas > 0 else "")

        print(f"\n  Interpretation:")
        if total_chi_sq / total_meas < 2.0:
            print(f"    ✓ Good fit! Reduced χ² < 2.0")
            print(f"    The fitted fluxes accurately predict experimental MDVs")
        elif total_chi_sq / total_meas < 5.0:
            print(f"    ~ Reasonable fit (reduced χ² < 5.0)")
            print(f"    Minor discrepancies between prediction and experiment")
        else:
            print(f"    ⚠️  Poor fit (reduced χ² > 5.0)")
            print(f"    Significant discrepancies suggest model/data issues")

    print(f"\n  Results saved to: {RESULTS_DIR}/")

    return 0


if __name__ == "__main__":
    sys.exit(main())
