#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_all.py -- runs the pipeline in order, from raw data to tables and figures, one process per step. It estimates nothing itself.

Stages (run in this order; choose with --stage). Each stage is a folder, and reads the results of the stages above it:
  data          0_data/          raw files -> clean files -> Data/merged/*_panel.csv and *_panel_fsis.csv
  descriptives  1_descriptives/  panel checks, summary tables, figures, maps
  core          2_core/          the reported regressions with their tables and figures: county and year fixed effects, event study,
                                 Callaway-Sant'Anna (large dairies). Needs nothing from the stages below it.
  robustness    3_robustness/    every check on the core results: other fixed effects, cohorts, species, windows, census timing, spillovers, controls,
                                 pre-trends, sensitivity analysis, wild bootstrap, permutation, power, other estimators
  extensions    4_extensions/    slaughterhouses (FSIS), including the interaction with large dairies
  documents     5_documents/     the appendix, slide tables and evidence table, which put the three groups of results together

Reads:   Data/raw/, Data/manual-inputs/ (listed with checksums in docs/DATA_MANIFEST.tsv)
Writes:  Data/clean/, Data/merged/, Data/output/ (each script's own files); one log per step in quality_reports/run_logs/<start time>/
Run:     python3 run_all.py [--stage data descriptives core robustness extensions documents] [--from-panel] [--list] [--start-at STEP]
           --from-panel   start from the panel already in Data/merged/ (skips the data stage)
           --list         print the steps and stop
           --start-at     skip the steps before this one (a step name as printed by --list), e.g. after fixing a failure
Notes:   PYTHONHASHSEED=0 is set for every step (pyfixest standard errors move by about 2e-5 across hash seeds). script0c runs with
         --skip-download, so the data stage uses only the saved raw files. A failed step stops the run.
         Not included: the optional Gaussian-process check (3_robustness/script4h-gp.py, needs the R package NNRCM built by hand; its header has
         the commands), and compiling the slide decks (README).
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent
STAGES = ["data", "descriptives", "core", "robustness", "extensions", "documents"]

# (stage, step name, command). A command starting with "R/" is run with Rscript, any other with this Python.
STEPS = [
    ("data", "0a", ["0_data/script0a-identifiers.py"]),
    ("data", "0b", ["0_data/script0b-usda-raw.py"]),
    ("data", "0c", ["0_data/script0c-health-controls.py", "--skip-download"]),
    ("data", "0d", ["0_data/script0d-crime-raw.py"]),
    ("data", "0e", ["0_data/script0e-fsis-clean-all.py"]),
    ("data", "0f", ["0_data/script0f-generate-panel.py"]),

    ("descriptives", "1a", ["1_descriptives/script1a-panel-qa.py"]),
    ("descriptives", "1b", ["1_descriptives/script1b-tables.py"]),
    ("descriptives", "1c", ["1_descriptives/script1c-figures.py"]),
    ("descriptives", "1d", ["1_descriptives/script1d-maps.py"]),

    ("core", "4a-core", ["2_core/script4a-core.py"]),
    ("core", "4e-core-tables", ["2_core/script4e-core-tables.py"]),
    ("core", "4f-core-figures", ["2_core/script4f-core-figures.py"]),

    ("robustness", "4a-designs", ["3_robustness/script4a-robustness.py", "--only", "designs"]),
    ("robustness", "4a-cohorts", ["3_robustness/script4a-robustness.py", "--only", "cohorts"]),
    ("robustness", "4a-species", ["3_robustness/script4a-robustness.py", "--only", "species"]),
    ("robustness", "4a-windows", ["3_robustness/script4a-robustness.py", "--only", "windows"]),
    ("robustness", "4d-estimators", ["3_robustness/script4d-triangulation.py", "--only", "estimators"]),
    ("robustness", "4a-timing", ["3_robustness/script4a-robustness.py", "--only", "timing", "timing-types", "step2016", "timing-rw"]),
    ("robustness", "4g", ["3_robustness/script4g-spillovers.py"]),
    ("robustness", "4b-controls", ["3_robustness/script4b-diagnostics.py", "--only", "controls"]),
    ("robustness", "4b-diagnostics", ["3_robustness/script4b-diagnostics.py", "--only", "leads", "pretrends", "balance", "control-set",
                                      "species-counts", "outcome-smoothing", "honestdid", "control-groups"]),
    ("robustness", "R-honestdid", ["R/honestdid.R"]),
    ("robustness", "4c-wild", ["3_robustness/script4c-inference.py", "--only", "wild"]),
    ("robustness", "4d-treatment-by-model", ["3_robustness/script4d-triangulation.py", "--only", "treatment-by-model"]),
    ("robustness", "4c-permutation", ["3_robustness/script4c-inference.py", "--only", "permutation"]),
    ("robustness", "4c-power-state", ["3_robustness/script4c-inference.py", "--only", "power"]),
    ("robustness", "4c-power-clean", ["3_robustness/script4c-inference.py", "--only", "power", "--scheme", "clean"]),
    ("robustness", "4e-robustness-tables", ["3_robustness/script4e-robustness-tables.py"]),
    ("robustness", "4f-robustness-figures", ["3_robustness/script4f-robustness-figures.py"]),

    ("extensions", "4a-dairy-fsis", ["4_extensions/script4a-dairy-fsis.py"]),
    ("extensions", "4k", ["4_extensions/script4k-fsis.py"]),
    ("extensions", "4e-fsis-tables", ["4_extensions/script4e-fsis-tables.py"]),

    ("documents", "4e-documents", ["5_documents/script4e-documents.py"]),
]


def select_steps(args):
    """The steps to run, in order, after --stage, --from-panel and --start-at."""
    stages = args.stage or [s for s in STAGES if not (s == "data" and args.from_panel)]
    if args.from_panel and "data" in stages:
        raise SystemExit("--from-panel skips the data stage; do not ask for both")
    steps = [s for s in STEPS if s[0] in stages]
    if args.start_at:
        names = [name for _, name, _ in steps]
        if args.start_at not in names:
            raise SystemExit(f"--start-at {args.start_at}: not one of the selected steps ({', '.join(names)})")
        steps = steps[names.index(args.start_at):]
    return steps


def full_command(command):
    return (["Rscript"] if command[0].startswith("R/") else [sys.executable]) + command


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", nargs="+", choices=STAGES, help="stages to run (default: all)")
    ap.add_argument("--from-panel", action="store_true", help="skip the data stage and use the panel in Data/merged/")
    ap.add_argument("--list", action="store_true", help="print the steps and stop")
    ap.add_argument("--start-at", metavar="STEP", help="skip the steps before this one")
    args = ap.parse_args()
    steps = select_steps(args)

    if args.list:
        for stage, name, command in steps:
            print(f"{stage:<13} {name:<22} {' '.join(command)}")
        return

    env = dict(os.environ, PYTHONHASHSEED="0", MPLBACKEND=os.environ.get("MPLBACKEND", "Agg"))
    log_dir = REPO / "quality_reports" / "run_logs" / f"{datetime.now():%Y-%m-%d_%H%M%S}"
    log_dir.mkdir(parents=True)
    print(f"{len(steps)} steps; logs in {log_dir}", flush=True)
    for i, (stage, name, command) in enumerate(steps, 1):
        log = log_dir / f"{i:02d}_{name}.log"
        print(f"[{i}/{len(steps)}] {stage}: {' '.join(command)} ...", end=" ", flush=True)
        start = time.time()
        with open(log, "w") as out:
            code = subprocess.run(full_command(command), cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
        print(f"{'ok' if code == 0 else f'FAILED (exit {code})'} {time.time() - start:.0f} s", flush=True)
        if code != 0:
            print("".join(open(log, errors="replace").readlines()[-15:]))
            raise SystemExit(f"Stopped at {name}. Full log: {log}. After fixing it, continue with --start-at {name}")
    print("All steps finished.")


if __name__ == "__main__":
    main()
