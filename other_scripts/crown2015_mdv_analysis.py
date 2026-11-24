#!/usr/bin/env python3
"""
Analyze experimental MDV patterns from Crown et al. 2015.

This script analyzes the experimental MDV measurements to understand
the labeling patterns and prepare for forward simulation comparison.
"""

import sys
from pathlib import Path
import csv
import numpy as np
import pandas as pd
from collections import defaultdict

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models" / "ecoli_crown2015"
RESULTS_DIR = PROJECT_DIR / "results" / "other_scripts" / "crown2015_mdv_analysis"
MDV_DIR = MODEL_DIR / "measurements" / "aerobic_glucose"

# Try to import matplotlib
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
    # Import style if available
    try:
        sys.path.insert(0, str(PROJECT_DIR / "paper_scripts" / "common"))
        from style import setup_plot_style
        setup_plot_style()
    except:
        try:
            plt.style.use('seaborn-v0_8-darkgrid')
        except:
            pass
except ImportError:
    HAS_MATPLOTLIB = False
    print("⚠️  matplotlib not available - skipping plots")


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


def load_experimental_mdvs():
    """Load and analyze experimental MDV measurements."""
    print_header("Experimental MDV Data Analysis")

    exp_mdvs = {}
    all_stats = []

    for file_key, tracer_name in TRACER_FILE_MAP.items():
        mdv_file = MDV_DIR / f"mdv_{file_key}.csv"

        if not mdv_file.exists():
            continue

        df = pd.read_csv(mdv_file)
        df['abundance_fraction'] = df['abundance'] / 100.0

        print(f"\n{tracer_name}:")
        print(f"  Total measurements: {len(df)}")
        print(f"  Unique metabolites: {df['metabolite'].nunique()}")

        # Group by metabolite
        metabolite_mdvs = {}
        for metabolite in sorted(df['metabolite'].unique()):
            met_data = df[df['metabolite'] == metabolite].sort_values('isotopomer')

            mdv = met_data['abundance_fraction'].values
            isotopomers = met_data['isotopomer'].values

            # Calculate statistics
            mean_labeling = np.sum(mdv * np.arange(len(mdv)))
            enrichment = 1.0 - mdv[0]  # Fraction labeled

            metabolite_mdvs[metabolite] = {
                'mdv': mdv,
                'isotopomers': isotopomers,
                'mean_labeling': mean_labeling,
                'enrichment': enrichment,
            }

            all_stats.append({
                'tracer': tracer_name,
                'metabolite': metabolite,
                'n_isotopomers': len(mdv),
                'mean_labeling': mean_labeling,
                'enrichment': enrichment,
                'max_abundance': np.max(mdv),
                'max_isotopomer': isotopomers[np.argmax(mdv)],
            })

        exp_mdvs[tracer_name] = metabolite_mdvs

        # Show top metabolites by enrichment
        sorted_mets = sorted(metabolite_mdvs.items(),
                           key=lambda x: x[1]['enrichment'], reverse=True)
        print(f"\n  Top 5 by enrichment:")
        for met, data in sorted_mets[:5]:
            print(f"    {met:20s}: {data['enrichment']*100:5.1f}% labeled, "
                  f"mean = {data['mean_labeling']:.2f}")

    return exp_mdvs, pd.DataFrame(all_stats)


def analyze_tracer_specificity(exp_mdvs, stats_df):
    """Analyze how different tracers produce different labeling patterns."""
    print_header("Tracer-Specific Labeling Patterns")

    # Find common metabolites across all tracers
    tracer_mets = {tracer: set(mdvs.keys()) for tracer, mdvs in exp_mdvs.items()}
    common_mets = set.intersection(*tracer_mets.values())

    print(f"\nCommon metabolites across all tracers: {len(common_mets)}")
    print(f"Examples: {', '.join(sorted(list(common_mets))[:8])}")

    # Compare labeling patterns for common metabolites
    print(f"\nLabeling pattern comparison (mean labeling):")
    print(f"{'Metabolite':<20s} " + "  ".join([f"{t:>12s}" for t in TRACER_FILE_MAP.values()]))
    print("-" * 70)

    for met in sorted(list(common_mets))[:10]:
        values = []
        for tracer in TRACER_FILE_MAP.values():
            if tracer in exp_mdvs and met in exp_mdvs[tracer]:
                mean_lab = exp_mdvs[tracer][met]['mean_labeling']
                values.append(f"{mean_lab:12.2f}")
            else:
                values.append(f"{'—':>12s}")
        print(f"{met:<20s} " + "  ".join(values))


def plot_mdv_patterns(exp_mdvs):
    """Plot MDV patterns for key metabolites."""
    print_header("Generating MDV Pattern Plots")

    if not HAS_MATPLOTLIB:
        print("  ⚠️  Matplotlib not available - skipping plots")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Select interesting metabolites (present in all tracers)
    tracer_mets = {tracer: set(mdvs.keys()) for tracer, mdvs in exp_mdvs.items()}
    common_mets = set.intersection(*tracer_mets.values())

    # Pick metabolites with good enrichment
    interesting = []
    for met in common_mets:
        # Get average enrichment across tracers
        avg_enrich = np.mean([exp_mdvs[t][met]['enrichment']
                             for t in exp_mdvs.keys()])
        if 0.3 < avg_enrich < 0.9:  # Well-labeled but not saturated
            interesting.append((met, avg_enrich))

    interesting.sort(key=lambda x: x[1], reverse=True)
    selected_mets = [m for m, _ in interesting[:6]]

    if not selected_mets:
        selected_mets = sorted(list(common_mets))[:6]

    print(f"\n  Selected metabolites for plotting: {', '.join(selected_mets)}")

    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    colors = {'[U-13C]Glc': 'C0', '[1,2-13C]Glc': 'C1', '[1,6-13C]Glc': 'C2'}

    for idx, met in enumerate(selected_mets):
        ax = axes[idx]

        # Plot each tracer
        for tracer in exp_mdvs.keys():
            if met in exp_mdvs[tracer]:
                data = exp_mdvs[tracer][met]
                mdv = data['mdv']
                x = np.arange(len(mdv))

                ax.bar(x + (list(exp_mdvs.keys()).index(tracer) - 1) * 0.25,
                      mdv, width=0.25, label=tracer, alpha=0.8,
                      color=colors.get(tracer, 'gray'))

        ax.set_title(met, fontsize=10, fontweight='bold')
        ax.set_xlabel('Mass isotopomer', fontsize=9)
        ax.set_ylabel('Abundance', fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)

        if idx == 0:
            ax.legend(fontsize=8, loc='upper right')

    plt.tight_layout()

    output_file = RESULTS_DIR / "mdv_patterns_comparison.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.savefig(output_file.with_suffix('.pdf'), bbox_inches='tight')
    print(f"  ✓ Saved: {output_file.name}")

    plt.close()


def analyze_data_quality(stats_df):
    """Analyze data quality and coverage."""
    print_header("Data Quality Analysis")

    print(f"\nMeasurement coverage:")
    print(f"  Total metabolites measured: {stats_df['metabolite'].nunique()}")
    print(f"  Total isotopomer measurements: {len(stats_df)}")
    print(f"  Average isotopomers per metabolite: {stats_df.groupby('metabolite')['n_isotopomers'].first().mean():.1f}")

    print(f"\nEnrichment distribution:")
    print(f"  Mean: {stats_df['enrichment'].mean()*100:.1f}%")
    print(f"  Std:  {stats_df['enrichment'].std()*100:.1f}%")
    print(f"  Min:  {stats_df['enrichment'].min()*100:.1f}%")
    print(f"  Max:  {stats_df['enrichment'].max()*100:.1f}%")

    # Enrichment by tracer
    print(f"\nEnrichment by tracer:")
    for tracer in stats_df['tracer'].unique():
        tracer_data = stats_df[stats_df['tracer'] == tracer]
        print(f"  {tracer}: {tracer_data['enrichment'].mean()*100:.1f}% ± {tracer_data['enrichment'].std()*100:.1f}%")


def compare_expected_patterns():
    """Explain expected labeling patterns for each tracer."""
    print_header("Expected Labeling Patterns (Theoretical)")

    explanations = {
        '[U-13C]Glc': {
            'pattern': '111111',
            'description': 'Uniformly labeled glucose - all 6 carbons are 13C',
            'expected': [
                'High overall enrichment across all metabolites',
                'Most metabolites show high m+n isotopomers',
                'G6P/F6P: predominantly m+6',
                'Pyr/Ala: predominantly m+3',
                'TCA metabolites: mixed labeling from multiple entry points',
            ]
        },
        '[1,2-13C]Glc': {
            'pattern': '110000',
            'description': 'Carbons 1-2 labeled',
            'expected': [
                'Tracks upper glycolysis and PPP split',
                'C1 lost as CO2 in oxidative PPP (G6PDH)',
                'G6P: strong m+2 peak',
                'Pyr/Ala: m+2 from glycolysis, m+0 from PPP cycling',
                'Lower labeling in TCA (depends on PPP contribution)',
            ]
        },
        '[1,6-13C]Glc': {
            'pattern': '100001',
            'description': 'Carbons 1 and 6 labeled',
            'expected': [
                'Distinguishes PPP vs glycolysis flux',
                'C1 and C6 follow different pathways through FBP',
                'Pyr/Ala: m+1 patterns reveal PPP activity',
                'C1 lost in oxPPP, C6 through lower glycolysis',
                'Characteristic signature for reversible reactions',
            ]
        },
    }

    for tracer, info in explanations.items():
        print(f"\n{tracer} (pattern: {info['pattern']})")
        print(f"  {info['description']}")
        print(f"\n  Expected patterns:")
        for exp in info['expected']:
            print(f"    • {exp}")


def main():
    """Main analysis workflow."""
    print_header("Crown et al. 2015 Experimental MDV Analysis")

    # Load data
    exp_mdvs, stats_df = load_experimental_mdvs()

    # Analyze tracer specificity
    analyze_tracer_specificity(exp_mdvs, stats_df)

    # Plot patterns
    plot_mdv_patterns(exp_mdvs)

    # Data quality
    analyze_data_quality(stats_df)

    # Expected patterns
    compare_expected_patterns()

    print_header("✓ Analysis Complete!")

    print(f"""
  Summary:
  --------
  ✓ Analyzed {len(exp_mdvs)} tracer experiments
  ✓ {stats_df['metabolite'].nunique()} unique metabolites measured
  ✓ {len(stats_df)} total isotopomer measurements
  ✓ Average enrichment: {stats_df['enrichment'].mean()*100:.1f}%

  Next Steps:
  -----------
  1. Run forward simulation with fitted fluxes
  2. Compare predicted vs experimental MDVs
  3. Calculate goodness-of-fit (χ²)
  4. Validate COMPLETE-MFA approach

  Results saved to: {RESULTS_DIR}/
    """)

    return 0


if __name__ == "__main__":
    sys.exit(main())
