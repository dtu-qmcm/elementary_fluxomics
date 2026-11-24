#!/usr/bin/env python3
"""
Parse flux data from mmc1.xlsx and extract flux values for different tracers.
"""

import sys
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET
import re

def parse_excel_simple(xlsx_path):
    """Parse Excel file using zipfile and XML."""
    print(f"\n📖 Parsing {xlsx_path.name}...")

    with zipfile.ZipFile(xlsx_path, 'r') as z:
        # Read shared strings
        try:
            strings_xml = z.read('xl/sharedStrings.xml').decode('utf-8')
            strings_root = ET.fromstring(strings_xml)
            shared_strings = []
            for si in strings_root.findall('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t'):
                shared_strings.append(si.text or '')
        except:
            shared_strings = []

        # Read first sheet
        sheet_xml = z.read('xl/worksheets/sheet1.xml').decode('utf-8')
        root = ET.fromstring(sheet_xml)

        # Get all rows
        rows = root.findall('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row')

        # Parse data
        data = []
        for row in rows:
            cells = row.findall('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c')
            row_data = []
            for cell in cells:
                v = cell.find('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v')
                t = cell.get('t')
                if v is not None:
                    if t == 's':  # Shared string
                        idx = int(v.text)
                        row_data.append(shared_strings[idx] if idx < len(shared_strings) else '')
                    else:
                        row_data.append(v.text)
                else:
                    row_data.append('')
            data.append(row_data)

    return data


def identify_data_structure(data):
    """Identify where the actual data starts and what columns contain."""
    print("\n🔍 Analyzing data structure...")

    # Print first 20 rows to understand structure
    print("\nFirst 20 rows:")
    for i, row in enumerate(data[:20], 1):
        # Only show first 15 columns
        display_row = row[:15]
        print(f"Row {i}: {display_row}")

    # Try to find header row (look for "Data set" or column headers)
    header_row_idx = None
    for i, row in enumerate(data[:30]):
        row_text = ' '.join([str(c) for c in row]).lower()
        if 'data set' in row_text or 'ssr' in row_text:
            if any('glc' in str(c).lower() for c in row):
                header_row_idx = i
                break

    if header_row_idx:
        print(f"\n✓ Found header row at index {header_row_idx}")
        print(f"Headers: {data[header_row_idx][:15]}")

    # Find where numeric data starts
    data_start_idx = None
    for i in range(header_row_idx + 1 if header_row_idx else 10, len(data)):
        row = data[i]
        # Look for rows that start with 'v' (reaction IDs)
        if row and str(row[0]).strip().startswith('v'):
            data_start_idx = i
            break

    if data_start_idx:
        print(f"✓ Data starts at row {data_start_idx}")
        print(f"First data row: {data[data_start_idx][:10]}")

    return header_row_idx, data_start_idx


def extract_flux_data(data, header_idx, data_start_idx):
    """Extract flux values for different tracers."""
    print("\n📊 Extracting flux values...")

    if header_idx is None or data_start_idx is None:
        print("⚠️  Could not identify data structure")
        return {}

    # Get headers
    headers = data[header_idx]

    # Identify tracer columns (look for Glc patterns)
    tracer_cols = {}
    for i, h in enumerate(headers):
        h_str = str(h)
        if 'glc' in h_str.lower() or 'glucose' in h_str.lower():
            # Extract tracer name
            match = re.search(r'\[([\d,]+)\]', h_str)
            if match:
                tracer_name = f"[{match.group(1)}]Glc"
                tracer_cols[tracer_name] = i
            elif '[U]' in h_str or 'U-' in h_str:
                tracer_cols['[U]Glc'] = i
            else:
                tracer_cols[f'Tracer_{i}'] = i

    print(f"\n✓ Found {len(tracer_cols)} tracer columns:")
    for name, col in tracer_cols.items():
        print(f"  {name}: column {col}")

    # Extract flux values for each tracer
    flux_data = {}
    for tracer_name, col_idx in tracer_cols.items():
        fluxes = {}
        for i in range(data_start_idx, len(data)):
            row = data[i]
            if not row or len(row) <= col_idx:
                continue

            # Get reaction ID (first column)
            rxn_id = str(row[0]).strip()
            if not rxn_id.startswith('v'):
                continue

            # Get flux value
            try:
                flux_val = float(row[col_idx]) if row[col_idx] else None
                if flux_val is not None:
                    fluxes[rxn_id] = flux_val
            except (ValueError, IndexError):
                continue

        if fluxes:
            flux_data[tracer_name] = fluxes
            print(f"\n  {tracer_name}: {len(fluxes)} flux values")

    return flux_data


def save_flux_data(flux_data, output_dir):
    """Save flux data as TOML files."""
    print("\n💾 Saving flux data...")

    output_dir.mkdir(exist_ok=True)

    for tracer_name, fluxes in flux_data.items():
        # Create safe filename
        safe_name = tracer_name.replace('[', '').replace(']', '').replace(',', '_').replace(' ', '_')
        output_file = output_dir / f"fluxes_{safe_name}.toml"

        with open(output_file, 'w') as f:
            f.write(f"# Flux values for {tracer_name}\n")
            f.write(f"# Source: Crown et al. 2015 (PMID: 25596508)\n")
            f.write(f"# Units: mmol/gDCW/h (normalized to glucose uptake = 100)\n\n")
            f.write("[fluxes]\n")
            for rxn_id, flux_val in sorted(fluxes.items()):
                f.write(f'{rxn_id} = {flux_val}\n')

        print(f"  ✓ Saved {output_file.name}")


def main():
    """Main parsing workflow."""
    print("=" * 70)
    print("Parse Crown et al. 2015 Flux Data")
    print("=" * 70)

    # Paths
    script_dir = Path(__file__).parent
    xlsx_file = script_dir / "mmc1.xlsx"
    output_dir = script_dir.parent.parent / "models" / "ecoli_crown2015" / "flux_data"

    if not xlsx_file.exists():
        print(f"\n❌ ERROR: {xlsx_file} not found")
        return 1

    # Parse Excel
    data = parse_excel_simple(xlsx_file)
    print(f"   Total rows: {len(data)}")

    # Identify structure
    header_idx, data_start_idx = identify_data_structure(data)

    # Extract flux data
    flux_data = extract_flux_data(data, header_idx, data_start_idx)

    if flux_data:
        # Save
        save_flux_data(flux_data, output_dir)

        print("\n" + "=" * 70)
        print("✓ Parsing completed successfully!")
        print("=" * 70)
        print(f"\nOutputs saved to: {output_dir}/")
        return 0
    else:
        print("\n⚠️  No flux data extracted")
        return 1


if __name__ == "__main__":
    sys.exit(main())
