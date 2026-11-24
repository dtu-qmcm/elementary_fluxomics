#!/usr/bin/env python3
"""
Parse MDV (Mass Distribution Vector) data from Supplement_4.xlsx.

This extracts experimental isotopologue measurements from parallel
labeling experiments with different glucose tracers.
"""

import sys
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET
import csv

def parse_excel_to_data(xlsx_file):
    """Parse Excel file and return raw data."""
    with zipfile.ZipFile(xlsx_file, 'r') as z:
        # Read shared strings
        strings_xml = z.read('xl/sharedStrings.xml').decode('utf-8')
        strings_root = ET.fromstring(strings_xml)
        shared_strings = []
        for si in strings_root.findall('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t'):
            shared_strings.append(si.text or '')

        # Read first sheet
        sheet_xml = z.read('xl/worksheets/sheet1.xml').decode('utf-8')
        root = ET.fromstring(sheet_xml)
        rows = root.findall('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row')

        data = []
        for row in rows:
            cells = row.findall('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c')
            row_data = []
            for cell in cells:
                v = cell.find('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v')
                t = cell.get('t')
                if v is not None:
                    if t == 's':
                        idx = int(v.text)
                        row_data.append(shared_strings[idx] if idx < len(shared_strings) else '')
                    else:
                        row_data.append(v.text)
                else:
                    row_data.append('')
            data.append(row_data)

    return data


def identify_data_structure(data):
    """Identify conditions and tracers."""
    print("\n📊 Data Structure Analysis")
    print("=" * 70)

    # Row 1: Title
    # Row 2: Conditions (merged cells - condition appears at first column)
    # Row 3: Tracers (each tracer in its own column)

    conditions_row = data[1] if len(data) > 1 else []
    tracers_row = data[2] if len(data) > 2 else []

    print(f"\nConditions (Row 2): {conditions_row[:20]}")  # Show first 20 cells
    print(f"Tracers (Row 3): {tracers_row[:20]}")

    # Map condition names to their starting columns (where they appear in Excel)
    # Based on inspection: C3, G3, K3, O3 (indices 2, 6, 10, 14)
    condition_starts = {}
    for i, cond in enumerate(conditions_row):
        if cond and cond.strip() and 'Condition' not in cond:
            condition_starts[cond.strip()] = i

    # For each condition, find its tracers (until we hit an empty column or next condition)
    tracer_info = {}
    condition_names = list(condition_starts.keys())

    for idx, cond in enumerate(condition_names):
        start_col = condition_starts[cond]
        # End is either the next condition start or end of row
        if idx < len(condition_names) - 1:
            end_col = condition_starts[condition_names[idx + 1]] - 1
        else:
            end_col = len(tracers_row) - 1

        # Collect tracers in this range (skip empty columns)
        tracers = []
        # Tracers actually start one column before the condition name
        # Based on data: Aerobic glucose at C3, tracers at B4, C4, D4
        tracer_start = start_col - 1
        tracer_end = start_col + 2  # Usually 3 tracers per condition

        for i in range(tracer_start, min(tracer_end + 1, len(tracers_row))):
            if i < len(tracers_row) and tracers_row[i] and tracers_row[i].strip():
                tracers.append((i, tracers_row[i].strip()))

        tracer_info[cond] = tracers

    print(f"\n✓ Found {len(tracer_info)} conditions:")
    for cond, tracers in tracer_info.items():
        print(f"  {cond}: {len(tracers)} tracers")
        for col, tracer in tracers:
            print(f"    Column {col}: {tracer}")

    return tracer_info


def extract_mdv_data(data, tracer_info, condition='Aerobic glucose'):
    """Extract MDV data for a specific condition."""
    print(f"\n📖 Extracting MDV data for: {condition}")
    print("=" * 70)

    if condition not in tracer_info:
        print(f"❌ Condition '{condition}' not found!")
        return {}

    tracers = tracer_info[condition]

    # Extract MDV measurements
    mdv_data = {tracer: [] for _, tracer in tracers}

    # Start from row 4 (index 3), skip empty rows
    for row in data[3:]:
        if not row or not row[0]:  # Skip empty rows
            continue

        metabolite_label = row[0].strip()
        if not metabolite_label:
            continue

        # Parse metabolite name and mass isotopomer
        # Format: "Ala232 (M0)" or "Ala260 (M1)"
        if '(' not in metabolite_label:
            continue

        parts = metabolite_label.split('(')
        metabolite = parts[0].strip()
        isotopomer = parts[1].strip().rstrip(')')

        # Extract values for each tracer
        for col_idx, tracer in tracers:
            if col_idx < len(row) and row[col_idx]:
                try:
                    value = float(row[col_idx])
                    mdv_data[tracer].append({
                        'metabolite': metabolite,
                        'fragment': metabolite,  # Could be parsed further if needed
                        'isotopomer': isotopomer,
                        'abundance': value
                    })
                except (ValueError, IndexError):
                    pass

    # Print summary
    print(f"\n✓ Extracted MDV data:")
    for tracer, measurements in mdv_data.items():
        print(f"  {tracer}: {len(measurements)} measurements")

        # Count unique metabolites
        metabolites = set(m['metabolite'] for m in measurements)
        print(f"    Metabolites: {len(metabolites)} ({', '.join(sorted(metabolites)[:5])}...)")

    return mdv_data


def save_mdv_data(mdv_data, output_dir, condition='Aerobic glucose'):
    """Save MDV data as CSV files."""
    print(f"\n💾 Saving MDV data for {condition}...")
    print("=" * 70)

    # Create condition-specific subdirectory
    safe_condition = condition.lower().replace(' ', '_')
    condition_dir = output_dir / safe_condition
    condition_dir.mkdir(parents=True, exist_ok=True)

    for tracer, measurements in mdv_data.items():
        if not measurements:
            continue

        # Create safe filename
        safe_tracer = tracer.replace('[', '').replace(']', '').replace(',', '_')
        output_file = condition_dir / f"mdv_{safe_tracer}.csv"

        # Write CSV
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['metabolite', 'fragment', 'isotopomer', 'abundance'])
            writer.writeheader()
            writer.writerows(measurements)

        print(f"  ✓ Saved: {output_file.relative_to(output_dir)} ({len(measurements)} measurements)")

    print(f"\n✓ Saved to: {condition_dir.relative_to(output_dir.parent)}/")


def main():
    """Main parsing workflow."""
    print("=" * 70)
    print("Parse Crown et al. 2015 MDV Data (Supplement 4)")
    print("=" * 70)

    # Paths
    script_dir = Path(__file__).parent
    xlsx_file = script_dir / "Supplement_4.xlsx"
    output_dir = script_dir.parent.parent / "models" / "ecoli_crown2015" / "measurements"

    if not xlsx_file.exists():
        print(f"\n❌ ERROR: {xlsx_file} not found")
        return 1

    print(f"\n✓ Found: {xlsx_file.name} ({xlsx_file.stat().st_size} bytes)")

    # Parse Excel
    data = parse_excel_to_data(xlsx_file)
    print(f"✓ Parsed: {len(data)} rows")

    # Identify structure
    tracer_info = identify_data_structure(data)

    # Extract MDV data for all conditions
    all_conditions_data = {}
    for condition in tracer_info.keys():
        mdv_data = extract_mdv_data(data, tracer_info, condition=condition)
        all_conditions_data[condition] = mdv_data
        save_mdv_data(mdv_data, output_dir, condition=condition)

    print("\n" + "=" * 70)
    print("✓ MDV Data Extraction Complete!")
    print("=" * 70)

    print(f"\n📊 Summary:")
    for condition, mdv_data in all_conditions_data.items():
        total_meas = sum(len(m) for m in mdv_data.values())
        print(f"\n  {condition}:")
        print(f"    Tracers: {len(mdv_data)}")
        print(f"    Total measurements: {total_meas}")
        for tracer, measurements in mdv_data.items():
            metabolites = set(m['metabolite'] for m in measurements)
            print(f"      {tracer}: {len(measurements)} measurements, {len(metabolites)} metabolites")

    print(f"\n🚀 Next steps:")
    print(f"  1. Use these MDV measurements for flux fitting")
    print(f"  2. Run forward simulation with fitted fluxes")
    print(f"  3. Compare predicted vs experimental MDVs")
    print(f"  4. Perform COMPLETE-MFA integrated analysis")

    return 0


if __name__ == "__main__":
    sys.exit(main())
