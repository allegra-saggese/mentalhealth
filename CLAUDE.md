# CLAUDE.md -- Large-scale livestock, slaughterhouse work, and mental health in the US

**Project:** `mentalhealth` (GitHub: allegra-saggese/mentalhealth, **public**) | data root `~/Dropbox/Mental`
**Institution:** UC Santa Cruz (Economics) <!-- assumed from account email; confirm -->
**Target:** top field journal, Nature or Science. Everything reported must survive a hostile referee.
**Branch:** main

County-year panel (rural US counties, about 2000-2023; analysis window 2010-2015) linking large livestock operations (CAFOs) and slaughterhouses (FSIS) to mental-health, mortality and crime outcomes. Causal identification is the goal, not description. Pipeline detail: [README.md](README.md). Estimator equations and definitions: [METHODS.md](METHODS.md).

**Phases:** (1) QA and verify data cleaning, (2) summary visualizations, (3) ML framework for variable selection. The work spans five tasks: variable selection and causal structure; model selection against theory and data; graphics and tables; interpretation of regressions; robustness.

---

## Scope Discipline

**Do exactly what was asked, nothing adjacent.** No extra README files, helper scripts, `.gitignore` edits or tooling that were not requested. If an addition looks valuable, list it at the end as a suggestion. Before adding anything not named in the request, ask: one line is cheaper than a revert.

---

## Working Agreement

- **Plan first.** Any task that touches more than 3 files, a shared module, estimation, or a deliverable's substance gets a plan saved to `quality_reports/plans/` (local and git-ignored; survives compaction). Decisions that shape a specification are recorded in the decision register in `docs/plans/` (committed). Small, well-specified edits go straight through.
- **After approval: contractor mode.** Execute, verify by running, report. Come back only for: a design fork, any choice touching an estimand, sample, control set, inference or interpretive language, a change to a shared module, anything destructive, anything outward-facing (push, PR, email).
- **Onboarding mode (first sessions, until the user says to stop).** Also check in at plan approval, after each stage runs, and before any re-estimation, with a short "what the workflow just did and why" note.
- **Learn from corrections.** Every correction becomes a `[LEARN:category] wrong -> right` line in [MEMORY.md](MEMORY.md) in the same turn. Machine-local detail goes to native auto memory, never into this public repo.
- **Plain language.** Define terms before using them (first expansion, first entry, the control set, leads). No private shorthand. Show the equation when asking for a method choice.
- **Results before interpretation.** Show results first; flag interpretation separately and only when asked.
- **Never delete old work.** Narrowing is reporting-level (`REPORT_*` in `script4_treatment.py`); keep estimating and archive by moving.
- **Never push.** No commit, push, PR or merge without an explicit request. Show diffs before re-running estimation. Ask before changing shared files.
- **Verify before claiming.** Run it; test syntax that could silently do nothing (e.g. a pyfixest term that is ignored); rebuild checks that reproduce an earlier result exactly.
- **No fabricated citations.** Search and verify; state what could not be verified.
- **Write the answer in text before the wrap-up box.** The box ends the turn.

---

## Core Principles

- **Single source of truth.** Treatments, sample, outcomes and controls are defined once, in `lib/script4_treatment.py`; estimator math in `METHODS.md`; shared code in `lib/` (the regressions run by both core and robustness: `main_regressions.py`); figure style in `lib/figstyle.py`. Exhibit scripts read result files; they do not re-estimate.
- **Pre-commit before looking.** Specification choices are written down (decision register, D-numbered) before results are read. A choice made after seeing results is labelled as such.
- **Quality gates.** Nothing is committed below 80/100, nothing is cited below 90. See [`quality-gates.md`](.claude/rules/quality-gates.md).
- **Two documentation tracks.** Internal: data provenance, cleaning decisions, methodological choices (`docs/`). External: clean, commented, reviewer-ready scripts that pass replication checks.

**Verification and writing discipline** (copied from the upstream workflow, retargeted to Python): [`verification-ladder.md`](.claude/references/verification-ladder.md), [`research-agent-laws.md`](.claude/references/research-agent-laws.md), [`orchestrator-protocol.md`](.claude/rules/orchestrator-protocol.md), [`writing-with-ai.md`](.claude/rules/writing-with-ai.md).

---

## Folder Structure

```
mentalhealth/                      # code only; data lives on Dropbox (db_base in packages.py)
├── CLAUDE.md, MEMORY.md           # this file; lessons learned (committed)
├── .claude/                       # rules, skills, agents, hooks, settings
├── .githooks/                     # pre-commit gate (install: ./scripts/install-hooks.sh)
├── run_all.py                     # runs everything in order; one stage per numbered folder
├── 0_data/                        # script0a ... script0f: ingestion, cleaning, the panel build (script0f)
├── 1_descriptives/                # script1a ... script1d: QA, tables, figures, maps (pre-analysis; none writes the panel)
├── 2_core/                        # the reported regressions with their tables and figures; needs nothing from the folders below
├── 3_robustness/                  # every check on the core results
├── 4_extensions/                  # slaughterhouses (FSIS), including the interaction with large dairies
├── 5_documents/                   # appendix, slide tables, evidence table (combine the three groups)
├── lib/                           # shared modules: script4_treatment, packages, functions, designs, estimators, main_regressions, ...
├── R/                             # R steps (honestdid.R, dcdh.R, Gaussian-process fits)
├── METHODS.md, README.md          # estimator definitions; run order and data availability
├── tests/, scripts/               # compare_outputs.py and module tests; commit gate, data manifest
├── docs/                          # decision register, run-state notes (docs/plans/), DATA_MANIFEST.tsv
├── quality_reports/               # plans, specs, session logs (local only, git-ignored)
├── templates/                     # decision record, session log, passport, journal profile
├── archive/                       # superseded work (z-archive/, first-stage-testing/, slides/); kept, never run
└── qa-scripts/, test-dfs/
```

Naming: scripts `script{stage}{letter}-{description}.py` in the folder of their stage; outputs `Data/output/{tables,figures,maps}/YYYY-MM-DD_{tag}_{descriptor}.{ext}` with tag = script + section (`4a-cohorts`, `1c`), built only through `out_file()` / `out_latest()` in `packages.py` (tag table in README); `latex/` keeps fixed `.tex` names.

---

## Commands

```bash
export PYTHONHASHSEED=0          # required: pyfixest SEs differ ~2e-5 across hash seeds
# Reported results (run order and timings: README "Running the reported results")
python3 run_all.py --stage core              # TWFE, event study, Callaway-Sant'Anna, with their tables and figures (needs only the panel)
python3 run_all.py --list                    # every step and its command; --stage robustness | extensions | documents
# Prove a refactor changed no result
python3 tests/compare_outputs.py <baseline_root> <live_root>
# Install the commit gate (once per clone)
./scripts/install-hooks.sh
```

Credentials come from the environment only: `USDA_NASS_API_KEY`, `HUD_API_TOKEN`. Data are never committed.

---

## Non-negotiables

- **Specification (reported set):** county + year fixed effects; standard errors clustered by state; treatments T1, T3, T4, first expansion (E2); estimators TWFE and Callaway-Sant'Anna covariate-adjusted. Everything else is still estimated and appears in robustness exhibits.
- **Control set:** the 8 full-coverage controls, pre-committed (decisions D-16, D-31). Called "the control set".
- **Zero rule (D-34):** missing `cafo_*` counts are 0 from 2002; 2000-01 stay missing.
- **Paths:** only through `packages.py`. **Seeds:** `PYTHONHASHSEED=0`; `numpy.random.default_rng(seed)` once at the top of stochastic code.
- **Tolerances:** outputs equal to rtol 1e-6, atol 1e-8; across hash seeds, SEs to 1e-4.
- **Before citing any output,** check `docs/plans/2026-10-17_MODEL-RUN-STATE.md` for which script ran on which panel.
- **Figures and tables:** [`figure-and-table-standards.md`](.claude/rules/figure-and-table-standards.md).

---

## Quality Thresholds

| Score | Checkpoint | Meaning |
|-------|------------|---------|
| 80 | Commit | Good enough to save |
| 90 | PR / cite | Ready to share or quote in the paper |
| 95 | Excellence | Aspirational |

Enforced by `/commit` and by `.githooks/pre-commit` (bypass only with `SKIP_QUALITY_GATE=1` or `--no-verify`, reason in the commit message).

---

## Skills Quick Reference

- **Data and estimation:** `/data-analysis` `/diagnose` `/power-analysis` `/challenge` (specification grid) `/differential-audit` `/blast-radius` `/review-py`
- **Project-specific:** `/robustness-suite` `/spec-register` `/figure-check` `/variable-selection-protocol`
- **Reproducibility:** `/audit-reproducibility` `/replication-package` `/capture-environment` `/verify-artifact`
- **Paper and review:** `/review-paper` (`--peer`) `/seven-pass-review` `/respond-to-referees` `/verify-claims` `/credible-claims` `/submission-disclosures` `/humanize`
- **Research:** `/interview-me` `/research-ideation` `/lit-review` `/preregister`
- **Workflow:** `/commit` `/learn` `/checkpoint` `/context-status` `/issues` `/deep-audit` `/new-skill`

Full definitions are in `.claude/skills/*/SKILL.md`.

---

## Current Project State

| Item | State |
|------|-------|
| Stage 0-1 (ingestion, panel) | Run and verified; current panel `Data/merged/2026-10-25_panel.csv` (D-51 generic CAFO columns, D-53 census-year zeros); T1, T3, T4 and the species size classes changed, so everything that reads them was re-run on 2026-10-25 (see MODEL-RUN-STATE addendum); the D-51 panel is archived in `Data/merged/_archive/2026-10-25_D-51/` |
| Stage 4 (design-based estimates) | Reported set fixed 2026-10-15; run state in `docs/plans/2026-10-17_MODEL-RUN-STATE.md` |
| Refactor 2026-10-22 | Shared modules and `METHODS.md` added; output-equivalent (71 files identical under `PYTHONHASHSEED=0`) |
| Folder layout 2026-12-24 | Code split into `0_data` to `5_documents`, `lib/`, `docs/`, `archive/`; reported regressions alone in `2_core/` |
| Phase 3 (ML selection) | Specified, not built (B-series, `2026-09-27_MODEL-NAMING.md`) |
| Open blockers | Full-panel TWFE vs 2010-2020 window (A21); pre-trend failures for deaths of despair and violent crime (A22); API key in git history (6bdb09f, c1fa465) must be revoked; no LICENSE (owner decision) |
