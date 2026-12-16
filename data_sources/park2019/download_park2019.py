#!/usr/bin/env python3
"""
Download every data file behind Park et al. (2019), Nat Chem Biol 15:1001-1008,
"Near-equilibrium glycolysis supports metabolic homeostasis and energy yield",
doi:10.1038/s41589-019-0364-9 (PMC10184052).

Sources:
  github.com/jopark/GibbsIT   The authors' MATLAB code and model inputs: per-condition
                              labelling/flux spreadsheets (*.xlsx), FluxML networks with
                              carbon and hydrogen maps (*.xml), processed inputs and
                              published confidence intervals (*.mat). Pinned to the commit
                              that is current at download time.
  Springer ESM                Supplementary Information PDF (Supplementary Tables 1-13,
                              Figs 1-15, Notes) and the Reporting Summary.

Outputs, in data_sources/park2019/raw/ (downloaded data only, no scripts):
  GibbsIT/        the repository at the pinned commit
  nature_si/      41589_2019_364_MOESM1_ESM.pdf, 41589_2019_364_MOESM2_ESM.pdf
and data_sources/park2019/SOURCES.md (URLs, commit SHA, file sizes and SHA-256).

Run: uv run python data_sources/park2019/download_park2019.py
"""

import hashlib
import io
import json
import shutil
import tarfile
import urllib.request
from datetime import date
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
RAW_DIR = SCRIPT_DIR / "raw"
GIBBSIT_DIR = RAW_DIR / "GibbsIT"
SI_DIR = RAW_DIR / "nature_si"
SOURCES_MD = SCRIPT_DIR / "SOURCES.md"

GITHUB_REPO = "jopark/GibbsIT"
GITHUB_API_COMMIT = f"https://api.github.com/repos/{GITHUB_REPO}/commits/master"
GITHUB_TARBALL = "https://codeload.github.com/" + GITHUB_REPO + "/tar.gz/{sha}"
ESM_BASE = ("https://static-content.springer.com/esm/art%3A10.1038%2Fs41589-019-0364-9/"
            "MediaObjects/")
SI_FILES = {
    "41589_2019_364_MOESM1_ESM.pdf": "Supplementary Information (Tables 1-13, Figs 1-15, Notes)",
    "41589_2019_364_MOESM2_ESM.pdf": "Reporting Summary",
}
USER_AGENT = "Mozilla/5.0"
REDOWNLOAD = False  # True replaces files that are already present


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_tarball(blob, dest):
    """Extract a GitHub tarball into dest, dropping its top-level folder.

    Only regular files and folders are extracted, and every path must stay inside dest.
    """
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    root = dest.resolve()
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for member in tar.getmembers():
            parts = Path(member.name).parts[1:]
            if not parts:
                continue
            target = (dest / Path(*parts)).resolve()
            if root not in target.parents:
                raise ValueError(f"unsafe path in tarball: {member.name}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(member).read())
            else:
                raise ValueError(f"unexpected tar member type: {member.name}")


def main():
    RAW_DIR.mkdir(exist_ok=True)

    commit = json.loads(fetch(GITHUB_API_COMMIT))
    sha = commit["sha"]
    commit_date = commit["commit"]["committer"]["date"]
    if REDOWNLOAD or not GIBBSIT_DIR.exists():
        print(f"GibbsIT @ {sha[:10]} ({commit_date})")
        extract_tarball(fetch(GITHUB_TARBALL.format(sha=sha)), GIBBSIT_DIR)

    SI_DIR.mkdir(exist_ok=True)
    for name in SI_FILES:
        path = SI_DIR / name
        if REDOWNLOAD or not path.exists():
            print(f"downloading {name}")
            blob = fetch(ESM_BASE + name)
            if not blob.startswith(b"%PDF"):
                raise ValueError(f"{name} is not a PDF")
            path.write_bytes(blob)

    lines = [
        "# Park et al. 2019 data sources",
        "",
        "Park JO, Tanner LB, Wei MH, et al. Near-equilibrium glycolysis supports metabolic",
        "homeostasis and energy yield. Nat Chem Biol 15:1001-1008 (2019).",
        "doi:10.1038/s41589-019-0364-9, PMID 31548693, PMC10184052.",
        "",
        f"Downloaded {date.today().isoformat()} by `download_park2019.py`.",
        "",
        "## GibbsIT repository",
        "",
        f"- Repository: https://github.com/{GITHUB_REPO}",
        f"- Commit: `{sha}` ({commit_date})",
        f"- Tarball: {GITHUB_TARBALL.format(sha=sha)}",
        "- Licence: see `raw/GibbsIT/LICENSE`",
        "",
        "## Nature supplementary files",
        "",
        "| File | Contents | URL |",
        "|---|---|---|",
    ]
    for name, desc in SI_FILES.items():
        lines.append(f"| `raw/nature_si/{name}` | {desc} | {ESM_BASE + name} |")
    lines += ["", "## SHA-256", "", "| File | Bytes | SHA-256 |", "|---|---|---|"]
    for path in sorted(p for p in RAW_DIR.rglob("*") if p.is_file()):
        rel = path.relative_to(SCRIPT_DIR)
        lines.append(f"| `{rel}` | {path.stat().st_size} | `{sha256(path)}` |")
    SOURCES_MD.write_text("\n".join(lines) + "\n")
    n_files = sum(1 for p in RAW_DIR.rglob("*") if p.is_file())
    print(f"{n_files} files in {RAW_DIR.relative_to(SCRIPT_DIR.parent.parent)}; wrote {SOURCES_MD.name}")


if __name__ == "__main__":
    main()
