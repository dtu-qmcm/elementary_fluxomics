#!/usr/bin/env python3
"""
Extract tables from Crown et al. 2015 Word supplements (mmc3.docx).

This script extracts:
- Table S1: Metabolic network model (reactions with atom mappings)
- Table S2: Biomass and glucose measurements
- Table S3: Mass isotopomer distributions (MDVs)

Outputs are saved as CSV files for further processing.
"""

import sys
from pathlib import Path
import csv

# Try to import python-docx
try:
    from docx import Document
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False
    print("⚠️  python-docx not available, will use XML parsing")

def extract_with_docx(docx_path, output_dir):
    """Extract tables using python-docx library."""
    print(f"\n📖 Extracting tables from {docx_path.name} using python-docx...")

    doc = Document(docx_path)

    print(f"   Found {len(doc.tables)} tables")

    for i, table in enumerate(doc.tables, 1):
        print(f"\n   Table {i}:")
        print(f"     Rows: {len(table.rows)}, Columns: {len(table.columns)}")

        # Get first row to identify table
        first_row = [cell.text.strip() for cell in table.rows[0].cells]
        print(f"     First row: {first_row[:5]}")

        # Extract all rows
        data = []
        for row in table.rows:
            row_data = [cell.text.strip() for cell in row.cells]
            data.append(row_data)

        # Determine table type from content
        table_text = ' '.join(first_row).lower()

        if 'reaction' in table_text or 'substrate' in table_text:
            output_file = output_dir / f"table_s1_network_model.csv"
            table_name = "Table S1 (Network Model)"
        elif 'biomass' in table_text or 'glucose' in table_text:
            output_file = output_dir / f"table_s2_measurements.csv"
            table_name = "Table S2 (Measurements)"
        elif 'isotopomer' in table_text or 'amino acid' in table_text:
            output_file = output_dir / f"table_s3_mdvs.csv"
            table_name = "Table S3 (MDVs)"
        else:
            output_file = output_dir / f"table_{i}.csv"
            table_name = f"Table {i}"

        # Save to CSV
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerows(data)

        print(f"     ✓ Saved as: {output_file.name} ({table_name})")


def extract_with_xml(docx_path, output_dir):
    """Extract tables by parsing Word XML directly."""
    import zipfile
    import xml.etree.ElementTree as ET

    print(f"\n📖 Extracting tables from {docx_path.name} using XML parsing...")

    with zipfile.ZipFile(docx_path, 'r') as z:
        doc_xml = z.read('word/document.xml').decode('utf-8')

    # Parse XML
    root = ET.fromstring(doc_xml)

    # Namespace
    ns = {
        'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
    }

    # Find all tables
    tables = root.findall('.//w:tbl', ns)
    print(f"   Found {len(tables)} tables")

    for i, table_elem in enumerate(tables, 1):
        print(f"\n   Table {i}:")

        # Extract table data
        table_data = []
        rows = table_elem.findall('.//w:tr', ns)

        for row in rows:
            row_data = []
            cells = row.findall('.//w:tc', ns)
            for cell in cells:
                # Get all text elements in cell
                texts = cell.findall('.//w:t', ns)
                cell_text = ''.join([t.text or '' for t in texts])
                row_data.append(cell_text.strip())
            table_data.append(row_data)

        if not table_data:
            continue

        print(f"     Rows: {len(table_data)}, Columns: {len(table_data[0]) if table_data else 0}")
        print(f"     First row: {table_data[0][:5] if table_data else []}")

        # Determine table type
        first_row_text = ' '.join(table_data[0]).lower() if table_data else ''

        if 'reaction' in first_row_text or 'substrate' in first_row_text:
            output_file = output_dir / f"table_s1_network_model.csv"
            table_name = "Table S1 (Network Model)"
        elif 'biomass' in first_row_text or 'glucose' in first_row_text:
            output_file = output_dir / f"table_s2_measurements.csv"
            table_name = "Table S2 (Measurements)"
        elif 'isotopomer' in first_row_text or 'amino' in first_row_text:
            output_file = output_dir / f"table_s3_mdvs.csv"
            table_name = "Table S3 (MDVs)"
        else:
            output_file = output_dir / f"table_{i}.csv"
            table_name = f"Table {i}"

        # Save to CSV
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerows(table_data)

        print(f"     ✓ Saved as: {output_file.name} ({table_name})")


def main():
    """Main extraction workflow."""
    print("=" * 70)
    print("Crown et al. 2015 - Word Table Extraction")
    print("=" * 70)

    # Paths
    script_dir = Path(__file__).parent
    docx_file = script_dir / "mmc3.docx"
    output_dir = script_dir / "extracted_tables"

    # Check input file
    if not docx_file.exists():
        print(f"\n❌ ERROR: File not found: {docx_file}")
        print("Please ensure mmc3.docx is in the same directory.")
        return 1

    # Create output directory
    output_dir.mkdir(exist_ok=True)

    # Extract tables
    try:
        if HAS_DOCX:
            extract_with_docx(docx_file, output_dir)
        else:
            extract_with_xml(docx_file, output_dir)

        print("\n" + "=" * 70)
        print("✓ Table extraction completed successfully!")
        print("=" * 70)
        print(f"\nOutputs saved to: {output_dir}/")
        print("\nNext steps:")
        print("1. Review extracted CSV files")
        print("2. Run crown2015_data_import.py to convert to freeflux format")
        return 0

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
