#!/usr/bin/env python3
"""Quick inspection script for freeflux Excel files."""

import openpyxl
import sys


def inspect_excel(filename):
    """Inspect an Excel file and print its structure."""
    print(f"\n=== {filename} ===")
    try:
        wb = openpyxl.load_workbook(filename, data_only=True, read_only=True)
        print(f"Sheets: {wb.sheetnames}")

        for sheet_name in wb.sheetnames[:2]:  # First 2 sheets max
            sheet = wb[sheet_name]
            print(f"\n  Sheet: {sheet_name}")

            # Get column headers (first row)
            first_row = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True))
            print(f"  Columns ({len([c for c in first_row if c])}):")
            for i, col in enumerate(first_row[:10], 1):  # First 10 columns
                if col:
                    print(f"    {i}. {col}")

            # Print a few data rows
            print(f"\n  First 3 data rows:")
            for i, row in enumerate(sheet.iter_rows(min_row=2, max_row=4, values_only=True), 2):
                # Only print non-empty values
                row_data = [str(v)[:30] if v is not None else '' for v in row[:6]]
                print(f"    Row {i}: {row_data}")

        wb.close()
    except Exception as e:
        print(f"  Error: {e}", file=sys.stderr)


if __name__ == "__main__":
    base = "freeflux_ecoli/"

    for filename in ['reactions.xlsx', 'measured_MDVs.xlsx', 'measured_fluxes.xlsx']:
        inspect_excel(base + filename)
