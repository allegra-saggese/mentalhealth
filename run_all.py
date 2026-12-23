#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_all.py -- runs the pipeline in order, from raw data to tables and figures, one process per step. It estimates nothing itself.

Stages (run in this order; choose with --stage):
  data          script0a-script0f: raw files -> clean files -> Data/merged/*_panel.csv and *_panel_fsis.csv
  descriptives  script1a-script1d: panel checks, summary tables, figures, maps
  core          the reported regressions and their tables: county and year fixed effects, event study, Callaway-Sant'Anna (large dairies)
  robustness    every check on the core results: cohorts, species, windows, census timing, spillovers, controls, pre-trends, sensitivity
                analysis, wild bootstrap, permutation, other estimators; then the appendix, evidence table, slide tables and figures
  extensions    slaughterhouses (FSIS), including the interaction with large dairies, and the placebo power simulation the FSIS deck reads
Each stage reads the results of the stages above it. Until the estimation scripts are split, the core step (script4a `designs`) also fits some
robustness specifications (A1, A4, Conley errors, population trends, placebo outcomes), and script4e `tables` writes both kinds of table.

Reads:   Data/raw/, Data/manual-inputs/ (listed with checksums in code-audit/DATA_MANIFEST.tsv)
Writes:  Data/clean/, Data/merged/, Data/output/ (each script's own files); one log per step in quality_reports/run_logs/<start time>/
Run:     python3 run_all.py [--stage data descriptives core robustness extensions] [--from-panel] [--list] [--start-at STEP]
           --from-panel   start from the panel already in Data/merged/ (skips the data stage)
           --list         print the steps and stop
           --start-at     skip the steps before this one (a step name as printed by --list), e.g. after fixing a failure
Notes:   PYTHONHASHSEED=0 is set for every step (pyfixest standard errors move by about 2e-5 across hash seeds). script0c runs with
         --skip-download, so the data stage uses only the saved raw files. A failed step stops the run.
         Not included: the optional Gaussian-process check (script4h-gp.py, needs the R package NNRCM built by hand; its header has the commands),
         and compiling the slide decks (README).
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent
STAGES = ["data", "descriptives", "core", "robustness", "extensions"]

# (stage, step name, command). A command starting with "R/" is run with Rscript, any other with this Python.
STEPS = [
    ("data", "0a", ["script0a-identifiers.py"]),
    ("data", "0b", ["script0b-usda-raw.py"]),
    ("data", "0c", ["script0c-health-controls.py", "--skip-download"]),
    ("data", "0d", ["script0d-crime-raw.py"]),
    ("data", "0e", ["script0e-fsis-clean-all.py"]),
    ("data", "0f", ["script0f-generate-panel.py"]),

    ("descriptives", "1a", ["script1a-panel-qa.py"]),
    ("descriptives", "1b", ["script1b-tables.py"]),
    ("descriptives", "1c", ["script1c-figures.py"]),
    ("descriptives", "1d", ["script1d-maps.py"]),

    ("core", "4a-designs", ["script4a-estimates.py", "--only", "designs"]),
    ("core", "4e-tables", ["script4e-tables.py", "--only", "tables"]),

    ("robustness", "4a-cohorts", ["script4a-estimates.py", "--only", "cohorts"]),
    ("robustness", "4a-species", ["script4a-estimates.py", "--only", "species"]),
    ("robustness", "4a-windows", ["script4a-estimates.py", "--only", "windows"]),
    ("robustness", "4a-timing", ["script4a-estimates.py", "--only", "timing", "timing-types", "step2016", "timing-rw"]),
    ("robustness", "4g", ["script4g-spillovers.py"]),
    ("robustness", "4b-controls", ["script4b-diagnostics.py", "--only", "controls"]),
    ("robustness", "4b-diagnostics", ["script4b-diagnostics.py", "--only", "leads", "pretrends", "balance", "control-set", "species-counts",
                                      "outcome-smoothing", "honestdid", "control-groups"]),
    ("robustness", "R-honestdid", ["R/honestdid.R"]),
    ("robustness", "4c-wild", ["script4c-inference.py", "--only", "wild"]),
    ("robustness", "4d-estimators", ["script4d-triangulation.py", "--only", "estimators"]),
    ("robustness", "4d-treatment-by-model", ["script4d-triangulation.py", "--only", "treatment-by-model"]),
    ("robustness", "4c-permutation", ["script4c-inference.py", "--only", "permutation"]),
    ("robustness", "4e-appendix", ["script4e-tables.py"]),                               # tables again (now with the balance table), appendix, frames, slides
    ("robustness", "4e-evidence", ["script4e-tables.py", "--only", "evidence"]),
    ("robustness", "4f", ["script4f-figures.py"]),                                       # every figure section, slides included

    ("extensions", "4k", ["script4k-fsis.py"]),
    ("extensions", "4c-power-state", ["script4c-inference.py", "--only", "power"]),
    ("extensions", "4c-power-clean", ["script4c-inference.py", "--only", "power", "--scheme", "clean"]),
    ("extensions", "4e-fsis-deck", ["script4e-tables.py", "--only", "fsis-deck"]),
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
