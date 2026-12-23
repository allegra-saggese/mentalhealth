#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
data_manifest.py -- the list of input files the pipeline starts from: size, checksum, source and the script that reads each folder (not every file in it).

Covers every file in Data/raw/ and Data/manual-inputs/, plus the county outlines in Data/clean/geo/ (downloaded once, not built by any script).
Reads:   those folders (paths from packages.py)
Writes:  code-audit/DATA_MANIFEST.tsv (committed; it holds file names and checksums, no data values)
Run:     python3 scripts/data_manifest.py --write     rebuild the list (reads every file: about 19 GB; Dropbox downloads online-only ones)
         python3 scripts/data_manifest.py --check     compare the files on this machine with the list; exit 1 if one is missing or different
         python3 scripts/data_manifest.py --check --sizes-only     the same without reading the contents
"""
import argparse
import csv
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from packages import db_data

MANIFEST = REPO / "code-audit" / "DATA_MANIFEST.tsv"
COLUMNS = ["path", "bytes", "sha256", "file_date", "source", "access", "folder_read_by"]
SKIP = {".DS_Store", "Icon\r"}

# Folder (longest match wins) -> source, how to obtain it, what reads it.
FOLDERS = {
    "raw/annual_controls/saipe": ("Census Bureau, SAIPE county poverty and income", "public; script0c downloads it", "script0c"),
    "raw/annual_controls/laus": ("Bureau of Labor Statistics, LAUS county unemployment", "public; script0c downloads it", "script0c"),
    "raw/annual_controls/sahie": ("Census Bureau, SAHIE health insurance", "public; script0c downloads it", "script0c"),
    "raw/annual_controls/pep": ("Census Bureau, Population Estimates Program", "public; script0c downloads it", "script0c"),
    "raw/annual_controls": ("Census Bureau and BLS annual county files", "public; script0c downloads it", "script0c"),
    "raw/cdc": ("CDC WONDER mortality, manual queries", "public-use, WONDER data-use restrictions apply", "script0c"),
    "raw/census2000": ("Census 2000 SF3 table P021 (Census API)", "public; script0c downloads it", "script0c"),
    "raw/crime/total-v1": ("NIBRS arrestee files, cleaned to county level in 2023. OPEN: the 2023 script and the exact source are not confirmed",
                           "to be confirmed", "script0d"),
    "raw/crime/total-raw": ("NIBRS arrestee segment by year (24 of 31 years). OPEN: exact source not confirmed", "to be confirmed", "no script"),
    "raw/cz": ("USDA Economic Research Service, 2020 commuting zones", "public, manual download", "script4g"),
    "raw/fips": ("Census Bureau FIPS code lists", "public, manual download", "script0a"),
    "raw/fsis": ("USDA FSIS establishment data, FOIA response", "NOT redistributable; request from FSIS", "script0e"),
    "raw/hud-icrps/HUD-USPS ZIP Crosswalk/ZIP-County": ("HUD-USPS ZIP Code Crosswalk, copy at DataLumos project 219325", "public, manual download", "script0e"),
    "raw/hud-icrps": ("HUD-USPS ZIP Code Crosswalk, copy at DataLumos project 219325", "public, manual download", "no script"),
    "raw/mental": ("County Health Rankings & Roadmaps, annual analytic data", "public, manual download", "script0c"),
    "raw/nchs": ("NCHS Urban-Rural Classification Scheme for Counties", "public, manual download", "script0a"),
    "raw/population": ("Census Bureau, county population estimates (four vintages)", "public, manual download", "script0a"),
    "raw/usda": ("USDA NASS Census of Agriculture (Quick Stats)", "public; script0b downloads missing years (free key)", "script0b"),
    "manual-inputs": ("made by hand or by an earlier version of the pipeline; see Data/manual-inputs/README.md", "NOT redistributable (FSIS)", "script0e"),
    "clean/geo": ("Plotly county outlines (geojson-counties-fips.json)", "public, downloaded once", "script4b, script4g, script4k"),
}
ROOTS = ["raw", "manual-inputs", "clean/geo"]


def folder_info(rel):
    """Source, access and reader of the longest listed folder that contains the file."""
    hits = [f for f in FOLDERS if rel.startswith(f + "/")]
    if not hits:
        raise SystemExit(f"{rel}: its folder is not described in FOLDERS (scripts/data_manifest.py); add it there")
    return FOLDERS[max(hits, key=len)]


def input_files():
    """Relative path (below Data/) -> absolute path of every input file."""
    found = {}
    for root in ROOTS:
        for folder, _, names in os.walk(os.path.join(db_data, root)):
            for name in names:
                if name not in SKIP:
                    path = os.path.join(folder, name)
                    found[os.path.relpath(path, db_data)] = path
    return dict(sorted(found.items()))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def checksums(files):
    """Relative path -> checksum, for a {relative path: absolute path} table."""
    with ThreadPoolExecutor(max_workers=6) as pool:
        return dict(zip(files, pool.map(sha256, files.values())))


def write():
    files = input_files()
    sums = checksums(files)
    with open(MANIFEST, "w", newline="") as handle:
        out = csv.writer(handle, delimiter="\t", lineterminator="\n")
        out.writerow(COLUMNS)
        for rel, path in files.items():
            info = os.stat(path)
            out.writerow([rel, info.st_size, sums[rel], date.fromtimestamp(info.st_mtime).isoformat(), *folder_info(rel)])
    print(f"{len(files)} files -> {MANIFEST.relative_to(REPO)}")


def check(sizes_only):
    with open(MANIFEST, newline="") as handle:
        listed = {row["path"]: row for row in csv.DictReader(handle, delimiter="\t")}
    files = input_files()
    missing = [p for p in listed if p not in files]
    extra = [p for p in files if p not in listed]
    different = [p for p in listed if p in files and os.path.getsize(files[p]) != int(listed[p]["bytes"])]
    if not sizes_only:
        same_size = {p: files[p] for p in listed if p in files and p not in different}
        sums = checksums(same_size)
        different += [p for p in same_size if sums[p] != listed[p]["sha256"]]
    needed = [p for p in missing if listed[p]["folder_read_by"] != "no script"]
    for label, paths in (("MISSING, read by a script", needed), ("missing, read by no script", [p for p in missing if p not in needed]),
                         ("DIFFERENT", different), ("not in the list", extra)):
        for p in paths[:20]:
            print(f"{label}: {p}")
        if len(paths) > 20:
            print(f"{label}: ... and {len(paths) - 20} more")
    print(f"{len(listed)} listed | {len(needed)} needed and missing | {len(different)} different | {len(extra)} not in the list"
          f"{' | contents not read' if sizes_only else ''}")
    return 1 if needed or different else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    ap.add_argument("--sizes-only", action="store_true", help="--check without reading file contents")
    args = ap.parse_args()
    if args.write:
        write()
    else:
        sys.exit(check(args.sizes_only))


if __name__ == "__main__":
    main()
