#!/usr/bin/env python3
"""
Convert extracted network model CSV to freeflux TSV format.

Input: extracted_tables/table_1.csv (from mmc3.docx)
Output: ../../models/ecoli_crown2015/reactions.tsv
"""

import sys
import re
from pathlib import Path

def parse_reaction_line(line):
    """
    Parse a reaction line like:
    "v1,Gluc.ext (abcdef) + PEP (ghi)  G6P (abcdef) + Pyr (ghi)"

    Returns: (reaction_id, reactants, products) or None if not a reaction
    """
    # Skip empty lines and section headers
    if not line.strip() or ',' not in line:
        return None

    # Split by first comma
    parts = line.split(',', 1)
    if len(parts) != 2:
        return None

    reaction_id = parts[0].strip()
    reaction_str = parts[1].strip()

    # Skip if not starting with v
    if not reaction_id.startswith('v'):
        return None

    # Split by arrow (→ or  or ->)
    if '  ' in reaction_str:
        arrow = '  '
    elif ' → ' in reaction_str:
        arrow = ' → '
    elif ' -> ' in reaction_str:
        arrow = ' -> '
    else:
        print(f"⚠️  Warning: No arrow found in reaction {reaction_id}: {reaction_str}")
        return None

    parts = reaction_str.split(arrow)
    if len(parts) != 2:
        print(f"⚠️  Warning: Unexpected format in {reaction_id}: {reaction_str}")
        return None

    reactants = parts[0].strip()
    products = parts[1].strip()

    return (reaction_id, reactants, products)


def main():
    """Convert network model to freeflux TSV format."""
    print("=" * 70)
    print("Convert Network Model to Freeflux TSV Format")
    print("=" * 70)

    # Paths
    script_dir = Path(__file__).parent
    input_file = script_dir / "extracted_tables" / "table_1.csv"
    output_file = script_dir.parent.parent / "models" / "ecoli_crown2015" / "reactions.tsv"

    # Check input
    if not input_file.exists():
        print(f"\n❌ ERROR: Input file not found: {input_file}")
        return 1

    print(f"\n📖 Reading reactions from: {input_file.name}")

    # Read and parse reactions
    reactions = []
    with open(input_file, 'r') as f:
        for line in f:
            result = parse_reaction_line(line)
            if result:
                reactions.append(result)

    print(f"   Found {len(reactions)} reactions")

    # Determine reversibility (all reactions are marked as irreversible (0) by default)
    # In freeflux format: 0 = irreversible, 1 = reversible
    # We'll set all to 0 and let the user adjust based on flux fitting

    print(f"\n💾 Writing to: {output_file}")

    # Write to TSV
    with open(output_file, 'w') as f:
        # Write header
        f.write("#reaction_ID\treactant_IDs(atom)\tproduct_IDs(atom)\treversibility\n")

        # Write reactions
        for reaction_id, reactants, products in reactions:
            # Default to irreversible (0)
            # The user can modify based on the actual model
            reversibility = 0
            f.write(f"{reaction_id}\t{reactants}\t{products}\t{reversibility}\n")

    print(f"   ✓ Wrote {len(reactions)} reactions")

    # Print some statistics
    print("\n📊 Statistics:")
    print(f"   Reactions: {len(reactions)}")
    print(f"   First reaction: {reactions[0][0]} - {reactions[0][1]} → {reactions[0][2]}")
    print(f"   Last reaction: {reactions[-1][0]} - {reactions[-1][1]} → {reactions[-1][2]}")

    print("\n" + "=" * 70)
    print("✓ Conversion completed successfully!")
    print("=" * 70)
    print(f"\nOutput: {output_file}")
    print("\nNext steps:")
    print("1. Review reactions.tsv for correctness")
    print("2. Adjust reversibility values (0/1) as needed")
    print("3. Extract flux values from mmc1.xlsx")
    print("4. Run analysis scripts")

    return 0


if __name__ == "__main__":
    sys.exit(main())
