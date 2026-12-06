#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared imports and directory definitions for all project scripts.
ML/sklearn imports live in script3-ridge.py only.
"""

import sys
import os
import re
import glob
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from collections import Counter
from functools import reduce

# All other paths derive from db_base — update this one variable per machine.
db_base        = os.path.expanduser("~/Dropbox/Mental")
db_data        = os.path.join(db_base, "Data")
db_me          = os.path.join(db_base, "allegra-dropbox-copy")
interim        = os.path.join(db_me, "interim-data")
diagnostic_dir = os.path.join(db_data, "clean", "diagnostic")  # QA + intermediates
output_dir     = os.path.join(db_data, "output")

# ---------------------------------------------------------------------------
# Output layout (2026-10-26): one output folder, split only by kind of file.
#   tables/    every CSV / TXT / MD result        figures/  every PDF / PNG figure
#   maps/      HTML + PNG maps                    latex/    .tex fragments, appendix, frames, slides/assets
#   codebooks/ dated VARIABLE_REGISTER versions
# The script and section that wrote a file are in its name, not in a folder:
#   YYYY-MM-DD_<tag>_<stem>.<ext>      e.g. 2026-10-25_4a-cohorts_twfe_results.csv
# <tag> is the script number plus the --only section for stage 4 (4a-designs, 4d-estimators, ...),
# the script number alone for stages 0-1 (0f, 1a, 1b, 1c, 1d), and gets a "-quick" suffix in --quick runs.
# Build every output path with out_file() and find inputs with out_latest()/out_glob(), so the naming rule
# lives here only. (latex/ is the exception: its .tex names are fixed because LaTeX \input's them.)
# ---------------------------------------------------------------------------
tables_dir     = os.path.join(output_dir, "tables")
figs_dir       = os.path.join(output_dir, "figures")
maps_dir       = os.path.join(output_dir, "maps")
latex_dir      = os.path.join(output_dir, "latex")
codebooks_dir  = os.path.join(output_dir, "codebooks")

_DATED = re.compile(r"^(\d{4}-\d{2}-\d{2})_(.+)$")


def tagged(tag, name):
    """File name with the producing script/section tag: '<date>_<stem>' -> '<date>_<tag>_<stem>'; undated
    names get the tag as a prefix ('manifest.csv' -> '<tag>_manifest.csv')."""
    m = _DATED.match(name)
    return f"{m.group(1)}_{tag}_{m.group(2)}" if m else f"{tag}_{name}"


_CLAIMED = set()   # paths this process has already handed out; a second write to one of them is the same run's own file


def keep_previous(path):
    """Never overwrite an earlier run's output: if `path` exists and this process has not written it yet, move it (not
    delete it) to Data/output/_archive/<today>_superseded/, with the time it was moved added to its name. Returns `path`."""
    path = os.path.abspath(str(path))
    if path not in _CLAIMED and os.path.exists(path):
        from datetime import datetime
        now = datetime.now()
        arch = os.path.join(output_dir, "_archive", f"{now:%Y-%m-%d}_superseded")
        os.makedirs(arch, exist_ok=True)
        root, ext = os.path.splitext(os.path.basename(path))
        dest, k = os.path.join(arch, f"{root}_moved{now:%H%M%S}{ext}"), 1
        while os.path.exists(dest):                          # two moves in the same second
            dest, k = os.path.join(arch, f"{root}_moved{now:%H%M%S}-{k}{ext}"), k + 1
        os.replace(path, dest)
        print(f"  earlier output kept: {os.path.basename(path)} -> {dest}")
    _CLAIMED.add(path)
    return path


def out_file(folder, tag, name):
    """Full path for an output file in one of the output folders (creates the folder). An earlier run's file of the
    same name is moved to the archive first (keep_previous), so a rerun never overwrites an output."""
    os.makedirs(folder, exist_ok=True)
    return keep_previous(os.path.join(folder, tagged(tag, name)))


def out_glob(folder, tag, pattern="*"):
    """Sorted paths in `folder` written under `tag` that match `pattern`, a pattern written for the untagged
    name (e.g. '*_A6_cs_aggregated.csv' or 'manifest.csv'). Dated files sort by date, so the last is newest."""
    core = pattern[2:] if pattern.startswith("*_") else pattern
    hits = glob.glob(os.path.join(folder, f"[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]_{tag}_{core}"))
    if not pattern.startswith("*_"):
        hits += glob.glob(os.path.join(folder, f"{tag}_{core}"))
    return sorted(set(hits))


def out_latest(folder, tag, pattern="*"):
    """Newest file written under `tag` matching `pattern`; raises FileNotFoundError when there is none."""
    hits = out_glob(folder, tag, pattern)
    if not hits:
        raise FileNotFoundError(f"no output '{tagged(tag, pattern)}' in {folder}")
    return hits[-1]
