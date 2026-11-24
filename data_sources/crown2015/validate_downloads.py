#!/usr/bin/env python3
"""
Validate downloaded Crown et al. 2015 supplementary materials.

Run this after manually downloading the supplement files from:
https://pmc.ncbi.nlm.nih.gov/articles/PMC5845449/

Usage:
    python validate_downloads.py
"""

import os
from pathlib import Path

def check_file(filepath, expected_type, min_size_kb=1):
    """Check if a file exists and is the expected type."""
    path = Path(filepath)

    if not path.exists():
        return False, f"NOT FOUND"

    # Check file size
    size_kb = path.stat().st_size / 1024
    if size_kb < min_size_kb:
        return False, f"TOO SMALL ({size_kb:.1f} KB)"

    # Try to determine file type
    try:
        import magic
        mime = magic.from_file(str(path), mime=True)
        is_correct = expected_type.lower() in mime.lower()
        return is_correct, f"OK ({size_kb:.1f} KB, {mime})"
    except ImportError:
        # Fallback: just check extension and size
        ext = path.suffix.lower()
        expected_ext = '.xlsx' if 'excel' in expected_type.lower() else '.docx'
        is_correct = ext == expected_ext
        status = "OK" if is_correct else f"WRONG TYPE ({ext})"
        return is_correct, f"{status} ({size_kb:.1f} KB)"

def main():
    base_dir = Path(__file__).parent

    files_to_check = [
        # Crown et al. supplements (manual download required)
        ("supplement1.xlsx", "excel", 80, "MID measurements from 14 labeling experiments"),
        ("supplement2.xlsx", "excel", 20, "E. coli model and flux values"),
        ("supplement3.docx", "word", 15, "Supplementary methods and figures"),
        ("supplement4.docx", "word", 20, "Extended results"),
        # FreeFlux files (should be present)
        ("freeflux_ecoli/reactions.xlsx", "excel", 10, "FreeFlux E. coli reaction network"),
        ("freeflux_ecoli/measured_MDVs.xlsx", "excel", 5, "FreeFlux MDV measurements"),
        ("freeflux_ecoli/measured_fluxes.xlsx", "excel", 5, "FreeFlux flux measurements"),
    ]

    print("=" * 80)
    print("Crown et al. 2015 E. coli Supplementary Materials Validation")
    print("=" * 80)
    print()

    all_ok = True
    missing_crown = []

    for filename, expected_type, min_size, description in files_to_check:
        filepath = base_dir / filename
        is_ok, status = check_file(filepath, expected_type, min_size)

        icon = "✓" if is_ok else "✗"
        print(f"{icon} {filename}")
        print(f"  {description}")
        print(f"  Status: {status}")
        print()

        if not is_ok:
            all_ok = False
            if not filename.startswith("freeflux_"):
                missing_crown.append(filename)

    print("=" * 80)

    if all_ok:
        print("SUCCESS: All files validated!")
        print()
        print("Next steps:")
        print("  1. Inspect the Excel files to understand their structure")
        print("  2. Extract the E. coli model from supplement2.xlsx")
        print("  3. Extract MID measurements from supplement1.xlsx")
        print("  4. Compare Crown et al. model with FreeFlux model")
    else:
        print("INCOMPLETE: Some files are missing or invalid")
        print()
        if missing_crown:
            print("Missing Crown et al. supplements (manual download required):")
            for f in missing_crown:
                print(f"  - {f}")
            print()
            print("Download from: https://pmc.ncbi.nlm.nih.gov/articles/PMC5845449/")
            print("See DOWNLOAD_URLS.txt for detailed instructions")

    print("=" * 80)

if __name__ == "__main__":
    main()
