# Large-Scale Livestock, Slaughterhouse Work, and Mental Health in the US

## Purpose
This project combines US health, crime, population, and agriculture data into one large, unbalanced county-year panel covering roughly 2000–2023 (source-dependent). The goal is causal analysis of large livestock operations (CAFOs) and slaughterhouses (FSIS-inspected establishments) against mental-health, mortality and crime outcomes, at the county (FIPS) level. Estimator definitions are in `METHODS.md`; the reported specification and the decision register are in `CLAUDE.md` and `code-audit/plans/CONTROL-DECISION-REGISTER.md`.

---

## Requirements

- **Python 3.13** (results produced on 3.13.5; macOS). Install the pinned packages with either
  `pip install -r requirements.txt` or `conda env create -f environment.yml` (the conda file installs Python and then the same pinned `requirements.txt`).
  Key packages: `pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`, `scikit-learn`, **`pyfixest`** (all estimation), `statsmodels` and `wildboottest` (multiple-testing corrections and wild cluster bootstrap), `requests`, `openpyxl`, `pyarrow`; optional `plotly` + `kaleido` for maps.
- **R 4.6** for two robustness steps: `R/honestdid.R` (Rambachan–Roth sensitivity analysis, package `HonestDiD`) and `R/dcdh.R` (de Chaisemartin–D'Haultfoeuille estimator, packages `DIDmultiplegtDYN` and `polars`; called by `script4d`). `R/cs_crosscheck.R` (package `did`) is a one-off check. Versions are pinned in `renv.lock`: `install.packages("renv"); renv::restore(lockfile = "renv.lock")`. The core regressions need no R.
- `requirements-crosscheck.txt` lists the extra Python packages used only by the cross-check of the estimators; the pipeline does not need them.
- **LaTeX (`pdflatex`)** only for compiling the table and slide fragments written by `script4e`; without it the `.tex` files are still written.
- Shared helpers: `packages.py` (imports and directory definitions) and `functions.py` (FIPS normalization, CSV fallback readers, USDA NASS API wrappers, `latest_file_glob()`, `normalize_panel_key()`, `log_per10k()`, `load_county_geojson()`).
- **Credentials are read from the environment only, never from code:** `USDA_NASS_API_KEY` (`script0b`, `qa-scripts/pull_2022_cattle_totals.py`) and `HUD_API_TOKEN` (not needed now: the HUD ZIP-county step reads local crosswalk files). Both are free to request from the agencies.
- `script0c` (Part 2) downloads SAIPE, BLS LAUS, SAHIE and Census PEP directly (no key); the BLS host `download.bls.gov` must be reachable.

### Where the data are

All paths derive from one folder, the one that holds `Data/`. It is `~/Dropbox/Mental` unless the environment variable `MENTALHEALTH_ROOT` names another:

```bash
export MENTALHEALTH_ROOT=/path/to/folder
```

---

## Directory Layout

### Repository (code only; data lives on Dropbox)

```
mentalhealth/
├── script0a … script0f-*.py   # Stage 0 — data in: ingestion, cleaning, and the panel build (script0f)
├── script1a … script1d-*.py   # Stage 1 — QA, tables, figures, maps (descriptive, before analysis)
├── script4_treatment.py, script4*-*.py   # Stage 4 — design-based estimates, tables, slides
├── packages.py, functions.py  # shared helpers; db_base path and the output-naming rules live in packages.py
├── designs.py, estimators.py, inference_tools.py, spatial.py, figstyle.py   # shared design, estimator, inference, spatial and figure code
├── METHODS.md                 # estimator equations and definitions
├── R/                         # R steps: honestdid.R, NN-RCM fits (run after the matching Python export)
├── slides/                    # Beamer decks; slides/generated is a link to the Dropbox output/latex/slides folder (git-ignored)
├── templates/                 # decision record, session log and the two hand-written covariate-exclusion LaTeX tables (latex-fragments/)
├── tests/                     # test_spatial, test_triangulation, test_inference_tools (run as scripts), test_precommit.sh, compare_outputs.py
├── run_all.py                 # runs the pipeline in order, by stage (data, descriptives, core, robustness, extensions)
├── requirements.txt, environment.yml, renv.lock, r-requirements.txt   # pinned environment (Python; R)
├── scripts/                   # repository tools: data_manifest.py (input files and checksums), commit gate, figure check
├── qa-scripts/                # one-off diagnostics (not part of the run order)
├── code-audit/plans/          # internal documentation: decision register, run state, dated notes ("Internal documentation" below)
├── first-stage-testing/       # first-phase pilots, kept for provenance, NOT run (see its README)
├── test-dfs/                  # small QA extracts
└── z-archive/                 # superseded scripts, kept for reference, not run
```

### Dropbox data tree (`db_base/Data`)

```
Data/
├── raw/
│   ├── cdc/          # CDC WONDER deaths-of-despair annual CSVs
│   │                 #   pattern: cty-level-deathsofdespair-YYYY.csv
│   ├── crime/
│   │   └── total-v1/ # Cleaned_crime_YY.csv, NIBRS arrestee data already cleaned in 2023 (~7 GB combined in memory)
│   ├── fips/         # FIPS crosswalk .txt files (foruse_*.txt)
│   ├── mental/       # County Health Rankings annual CSVs
│   ├── nchs/         # NCHSurb-rural-codes.csv (single file)
│   ├── population/   # US Census population CSVs (4 vintage files)
│   ├── usda/         # USDA NASS fallback .dta files (used if API fails)
│   ├── fsis/         # USDA FSIS FOIA inspection CSVs
│   ├── hud-icrps/    # HUD-USPS ZIP crosswalk workbooks (only ZIP-County is read)
│   ├── annual_controls/, census2000/   # files script0c downloaded (SAIPE, LAUS, SAHIE, PEP; Census 2000 P021)
│   └── cz/           # USDA ERS 2020 commuting zones (script4g)
│
├── manual-inputs/    # the one input no script can rebuild (April 2026 FSIS county codes, read by script0e) and its README
├── clean/            # Panel-ready inputs only (~8 files per run)
│   └── diagnostic/   # Intermediates + QA CSVs from all script0* runs
│
├── merged/           # Panel outputs from script0f
│
└── output/          # one folder, split only by kind of file; the producing script and section are in the file name
    ├── tables/       # every CSV / TXT / MD result, flat
    ├── figures/      # every PDF / PNG figure, flat
    ├── maps/         # HTML + PNG maps (script1d), flat
    ├── latex/        # .tex fragments, REGRESSION_TABLES, FULL_RESULTS_APPENDIX, BEAMER_FRAMES; slides/ holds the deck's
    │                 #   fragments and slides/assets/ the undated links to the newest slide figures (repo slides/generated -> here)
    ├── codebooks/    # <date>_VARIABLE_REGISTER.{xlsx,csv} from script1b --only register (every dated version kept)
    ├── _archive/     # superseded dated copies, by cleanup date, with MANIFEST.csv files (original -> new path)
    ├── _legacy/      # outputs of retired scripts (stage 2, pre-October stage 4, Sept-18 slide build); MANIFEST.csv
    └── _baseline_pre_refactor_2026-10-22/   # frozen 10-22 refactor baseline, old folder layout; do not move
```

**File names.** Every output is `YYYY-MM-DD_<tag>_<stem>.<ext>`, e.g. `tables/2026-10-25_4a-cohorts_static_twfe.csv` or
`figures/2026-10-26_4f-slides_forest_species_dairy__main.pdf`. The tag names the script and section that wrote the file:

| Tag | Written by |
|---|---|
| `0f` | `script0f-generate-panel.py` (ratio flags QA) |
| `1a` `1b` `1c` `1d` | `script1a` to `script1d` (all sections) |
| `4a-designs` `4a-cohorts` `4a-species` | `script4a-estimates.py --only <section>` |
| `4b-controls` `4b-leads` `4b-pretrends` `4b-balance` `4b-control-set` `4b-species-counts` `4b-outcome-smoothing` | `script4b-diagnostics.py --only <section>` |
| `4b-honestdid-inputs` (undated) | `script4b --only honestdid` |
| `4b-honestdid` | `R/honestdid.R` (descriptors `honestdid_results`, `honestdid_breakdown`) |
| `4c-wild` `4c-permutation` | `script4c-inference.py` |
| `4d-estimators` `4d-treatment-by-model` | `script4d-triangulation.py` |
| `4f-triangulation` `4f-treatment-by-model` `4f-permutation` `4f-pretrends` `4f-slides` | `script4f-figures.py` |
| `4g-moran` `4g-donut` `4g-conley` `4g-division-fe` `4g-durbin` `4g-cs-pretrends` | `script4g-spillovers.py` |
| `4h-gp` | `script4h-gp.py` |
| `4a-windows` | `script4a-estimates.py --only windows` (was `script4j`, tag `4j-split`) |
| `4b-control-groups` | `script4b-diagnostics.py --only control-groups` (was `script4p`, tag `4p-controls`) |
| `4c-power` | `script4c-inference.py --only power` (was `script4m`, tag `4m-power`) |
| `4e-evidence` `4e-fsis-deck` | `script4e-tables.py --only evidence` and `--only fsis-deck` (were `script4i` and `script4l`, tags `4i-headline`, `4l-deck`) |
| `4k-fsis` | `script4k-fsis.py` |

**Superseded tags (kept, not produced by the current scripts).** `4g-interaction` (section archived 2026-12-07), `4j-split`, `4p-controls`, `4m-power`, `4i-headline`, `4l-deck` (old names of the sections now tagged `4a-windows`, `4b-control-groups`, `4c-power`, `4e-evidence`, `4e-fsis-deck`; the old files stay), `4a-fsis` (the pre-D-84 FSIS entry designs; the FSIS entry/exit designs were dropped 2026-12-04), `4k-fsis-large`, `4l-fsis-cz`, `4m-fsis-clean`, `4n-fsis-ctrl` (the same dropped designs, written by the archived `z-archive/fsis-4k-4n-pre-merge/`), `4o-headline` (archived script4o), `4b-covariate-sequence` (archived), `qa-cs-crosscheck` (`qa-scripts/`). The tags `4l` and `4m` were used by older scripts with other meanings before 2026-12; files under those tags dated before then are not outputs of the current `script4l` and `script4m`. `script4l` lists the dropped tags in `SUPERSEDED_TAGS` so that it never reads them.

`--quick` runs add `-quick` to the tag (`4a-cohorts-quick`), so smoke-run files never mix with full runs. The rule lives in `packages.py` only: scripts build paths with
`out_file(folder, tag, name)` and find inputs with `out_latest(folder, tag, pattern)` / `out_glob(...)`; the files in `latex/` keep fixed
names because LaTeX `\input`s them. The 2026-10-26 move from per-script folders to this layout is recorded file by file in
`_archive/2026-10-26_layout-migration_MANIFEST.csv`.

**Archiving convention.** Nothing in `Data/output/` is deleted. `keep_previous()` in `packages.py` runs inside `out_file()`: when a script rewrites a same-named file, the earlier copy moves to `_archive/<today>_superseded/` with the time added to its name. When a newer dated copy of an output exists, the older one moves to `_archive/<date>_...` folders (cleanups: 2026-10-26, 2026-12-06 with a file-by-file manifest in `quality_reports/plans/`); `out_latest()` always finds the newest copy, which stays in place. Outputs of a retired script move to `_legacy/`. `*-quick` files can be moved to `_archive/` after a smoke run. Writers that bypass `out_file()` are the fixed-name LaTeX files in `latex/` and the `gp_input.csv` export for R.

---

## Script Execution Order

### Stage 0 — Data in: ingestion, cleaning, panel build
Each script reads from `Data/raw/` and writes panel-ready CSVs to `Data/clean/`. Intermediates and QA files go to `Data/clean/diagnostic/`.

| Script | Purpose | Key output (in `Data/clean/`) |
|--------|---------|-------------------------------|
| `script0a-identifiers.py` | County identifiers and population: FIPS crosswalk, Census population (1990–2024; a measurement, kept here because it arrives with the county key) and the NCHS urban-rural class expanded to annual | `*_fips_full.csv`, `*_population_full.csv`, `*-rural-key.csv` |
| `script0b-usda-raw.py` | USDA NASS CAFO operations by size — **census years only** (2002, 2007, 2012, 2017, 2022) via API | `*_cafo_ops_by_size_compact.csv` |
| `script0c-health-controls.py` | County Health Rankings MH survey, CDC deaths of despair (Part 1) and annual, correctly-dated county controls from SAIPE, BLS LAUS, SAHIE and Census PEP (Part 2), which replace 10 CHR controls whose release-year dating misaligned them with the data year (see `code-audit/plans/2026-09-21_CHR-YEAR-MISALIGNMENT.md`). Flags `--skip-download`, `--only health\|controls` | `*_mentalhealthrank_full.csv`, `*_cdc_county_year_deathsofdespair.csv`, `*_annual_controls_county_year.csv`; optional, only when the raw files exist: `*_cdc_behavioral_mortality_county_year.csv` (WONDER exports in `raw/cdc/behavioral_mortality/`, D-68) and `*_acs_farm_occupation_county_year.csv` (ACS C24010 via the Census API, needs `CENSUS_API_KEY`, D-67/D-70) |
| `script0d-crime-raw.py` | FBI UCR violent crime, collapsed to FIPS-year | `*_crime_fips_level_final.csv` |
| `script0e-fsis-clean-all.py` | FSIS build, one script with sections `extract` (raw FOIA to establishment-year panel), `size-panel` (type, primary activity, species, size by activity; county codes reused from the April 2026 run) and `fills` (manual ZIP, deterministic, manual county label); one county-summary builder | `*_fsis_county_year_fips_est_size_type_summary_filled.csv`; section `fsis-panel` builds the one file script0f merges: sites, six activity types (slaughter only, processing only, both, other, primary slaughter, primary processing), species, size (D-82) |
| `script0f-generate-panel.py` | **Master panel builder** (the only script that writes the panel) — builds the rural county-year panel from the newest clean file of each source, forward-fills CAFO census data to all years, applies `non_large_metro == 1` filter, derives crude rate columns, CHR count imputation, rate standardization, column cleanup | `Data/merged/*_panel*.csv` (in `Data/merged/`, not `clean/`) |

**FSIS fills** (section `fills`; each step fills blanks only and never overwrites an existing `fips_code`): manual ZIP to FIPS, deterministic completion (ZIP, Connecticut, city+state, establishment history), manual county-label to FIPS (the list is `MANUAL_COUNTY_LABELS` in the script). The earlier `script0e-slaughterhouses` / `script0i` / `script0l` files are in `z-archive/fsis-scripts-pre-combine/`.

### Stage 1 — QA and descriptive work (before analysis; none of these writes the panel)

| Script | Purpose | Output location |
|--------|---------|-----------------|
| `script1a-panel-qa.py` | Checks that can fail: key integrity and source duplication, variable inventory and coverage, CDC crude-rate sense check, correlation tables and FSIS column QA, missingness, county coverage check against the rural key, CAFO crosscheck, QA memo. `--only <section>` | `Data/output/tables/`, `Data/output/figures/` (tag `1a`) |
| `script1b-tables.py` | Numeric tables: summary statistics, CAFO concentration (HHI, Gini, entry/exit), CAFO and FSIS size-bin summaries, species overlap, the master variable register (xlsx + csv codebook: role, control-set and reported-treatment flags, decision ids, coverage, source) | `Data/output/tables/` (tag `1b`), `Data/output/codebooks/` |
| `script1c-figures.py` | All non-map graphics: binned scatters, correlations, distributions, CAFO composition and top counties, threshold and presence, ridgelines, trend sweeps, state trends and dots, species overlap, raw trends and event-time paths, and the fill-rate bar chart of the 24 candidate controls (`control-coverage`, with a `.txt` table). Figures use `figstyle.py` (183 mm, 600 dpi PNG + vector PDF). Each outcome is drawn over its own window (`designs.OUTCOME_WINDOWS`: Poor MH Days 2010–2023, Frequent Mental Distress 2016–2023, deaths of despair and crime 2002–2020; descriptive stage only) | `Data/output/figures/`, `Data/output/tables/` (tag `1c`) |
| `script1d-maps.py` | All maps (Plotly, HTML + PNG): FSIS density, outcome values, first differences, CAFO by animal and size, and one family per treatment (entry per wave, first-expansion cohort, large operations, species, the Poor MH Days estimation sample, sample coverage, FSIS entry, change between census waves) | `Data/output/maps/` (tag `1d`) |

The Hispanic-share and health explorer (`script2e-hispanic-chr-explorer.py`) is archived in `z-archive/`. Old stage-2 outputs are in `Data/output/_legacy/` (moved 2026-10-26); D-49 records the consolidation.

### Stage 3 — Pilot (moved)
The ridge/LASSO pilot (`script3-ridge.py`) and the first single-file model test (`script4-model-test.py`) now live in `first-stage-testing/` as `firststage_*.py`. They were the first phase of development, are not part of the pipeline, and are not used for any reported result. ML variable selection remains specified-only (B-series in `code-audit/plans/2026-09-27_MODEL-NAMING.md`).

### Stage 4 — Part A: design-based estimates

**What is reported.** Per the team's 2026-10-15 feedback the reported set is treatments **T1** (large-dairy presence), **T3** (per 10,000 residents), **T4** (log(1 + count)) and **E2** (first expansion: 0 until the first census wave at which the large-dairy count rises, 1 from then on), **county + year fixed effects**, **standard errors clustered by state**, and the estimators **TWFE** and **Callaway–Sant'Anna covariate-adjusted** (CS). These choices live in `REPORT_*` in `script4_treatment.py` and only decide what the exhibit scripts show: the estimation scripts still compute the other specifications (T2 count, pooled state-FE A1, unconditional CS), which appear only in the robustness exhibits. **LP-DiD is switched off** (meeting of 2026-10-26, D-57): `INCLUDE_LPDID = False` in `estimators.py`; set it to `True` to run and draw it again. The **control set** is the 8 full-coverage controls `COVARIATE_ORDER[:8]`, pre-committed before any result was read (decision D-16, revised D-31). Every `script4*` file takes its panel, treatments and controls from `script4_treatment.py`, so each variable is defined in exactly one place. Outcomes: 7 (3 mental-health / mortality, 4 crime).

| Script | Role |
|--------|------|
| `script4_treatment.py` | **Shared module** — treatment, sample, outcome and control definitions; the missing-count-is-zero rule (from 2002) is applied in `load_panel` (importable; not run) |
| `script4a-estimates.py` | **All design-based estimates**, sections `designs` (A2 TWFE headline, A4 dairy × FSIS, the appendix table; `script4k --only interaction` is the newer FSIS × CAFO interaction (D-86 draft, run to see the result), and A4 is kept until you decide between them; A5 event study, A6 Callaway–Sant'Anna; A1 pooled state-FE computed, not reported; A7 LP-DiD off, D-57), `cohorts` (first expansion and **first entry** with the pre-trend adjustments: county trends, state × year FE, baseline characteristics × time polynomial), `species` (per-species TWFE and CS, large and all-sizes counts, forest plots) (the former `fsis` section, the dropped FSIS entry designs, tag `4a-fsis`, is archived in `z-archive/script4a-fsis-section-and-exhibits_DROPPED-2026-12-04.txt` together with the `script4e` tables R0/R1-R2/R4 and the `script4f` slaughterhouse forest plot that read it; all current FSIS estimates are in `script4k`). `cohorts` and `species` check themselves against `designs` Section `windows` (was `script4j`): the headline design on 2010-2023, 2010-2015 and 2016-2023 around the 2016 CDC method break (D-62); reproduces the reported numbers on the full window; tag `4a-windows` (earlier files: `4j-split`). |
| `script4b-diagnostics.py` | Sections `controls` (coverage, causal role and pre-trends of each control; also the lag-level pre-trend coefficients, the correlation among the 8 selected controls and plain-text `.txt` versions of the VIF and control tables), `leads` (outcome pre-trends for T1, T3, T4, E2 and first entry), `pretrends` (raw pre-period paths and straight-line fits for outcomes and controls), `balance` (balance and detectable-effect tables), `control-set` (**how the control set was chosen**: add-one-in, each alone, take-one-out; documents the pre-committed set, does not choose it) and `honestdid` (writes the inputs of the Rambachan–Roth sensitivity analysis; then `Rscript R/honestdid.R`) Section `control-groups` (was `script4p`): which counties serve as controls under TWFE, Callaway–Sant'Anna and Sun–Abraham, by cohort and year (first expansion, large dairy); counts and weights only; tag `4b-control-groups` (earlier files: `4p-controls`). |
| `script4c-inference.py` | Sections `wild` (wild cluster bootstrap, Holm, Romano–Wolf within outcome, Benjamini–Hochberg; D-42, D-43) and `permutation` (within-state cohort permutation test; D-47; flags `--design`, `--quick`) Section `power` (was `script4m`; opt-in: `--only power [--scheme state|clean] [--draws N]`): placebo power simulation of the large-dairy first-expansion design for Frequent Mental Distress (D-87 draft), first-expansion years shuffled within state, real outcome kept, 1,000 draws, seed 20261206; power curve, MDE at 80%, size; tag `4c-power` (earlier files: `4m-power`). |
| `script4d-triangulation.py` | Sections `estimators` (is the Callaway–Sant'Anna result specific to it? Sun–Abraham, imputation, dCDH, stacked DiD, and LP-DiD only when `INCLUDE_LPDID` is True; D-45 as changed by D-57: 3 of 4 agree; needs R `DIDmultiplegtDYN`) and `treatment-by-model` (every treatment against every model; D-46) |
| `script4e-tables.py` | Sections `tables` (LaTeX regression tables, no estimation), `appendix` (combined appendix; needs `balance` and `tables` first), `frames` (Beamer drop-in frames) and `slides` (the table fragments of `slides/deck.tex`, plus undated links to the slide figures, in `latex/slides/`) Sections `evidence` (was `script4i`): one table of the evidence for and against the main result (large dairies, Poor MH Days; E2, E3), read from the newest result files with each row's source file, estimates nothing; and `fsis-deck` (was `script4l`): FSIS deck fragments and links to the newest 1d maps in `latex/slides`; needs the 1d PNG maps and `script4c --only power` for both schemes. Both run only when named. |
| `script4g-spillovers.py` | **Spatial spillover checks** (D-58), sections `moran` (Moran's I of the A2 residuals and the raw outcome), `donut` (TWFE and Callaway–Sant'Anna after dropping never-treated counties within 50 and 100 km of a treated county), `conley` (spatial standard errors, 100/250/500 km), `division-fe` (Census division × year fixed effects) and `durbin` (spatial Durbin panel model: direct, spillover and total effect; weights W_dist 100 km, W_cz when a commuting-zone crosswalk is in `Data/raw/cz/`). Needs the cached county outlines `Data/clean/geo/*_us_counties.geojson`; uses `spatial.py`; tests in `tests/test_spatial.py`. Sections also `cs-pretrends` (Callaway–Sant'Anna event time) (the former `interaction` section, FSIS × baseline CAFO intensity, D-60, is archived in `z-archive/script4g-interaction-section_SUPERSEDED-BY-4k_2026-12-07.py`; `script4k --only interaction` replaces it; its `4g-interaction` outputs stay in `Data/output`). Options `--cafo dairy|beef|cattle|hogs|chickens|aggregate|fsis` (fsis: slaughterhouses in the same five treatment formats, annual 2017–2023) and `--scope large|all` (default dairy / large; other pairs write `__<cafo>_<scope>` files and a failures file; results stored, not yet in the deck, D-59); `W_cz` reads the crosswalk in `Data/raw/cz/` |
| `script4h-gp.py` | **NN-RCM Gaussian-process diagnostic** (D-61): exports the A2 residuals, then summarises the R fits (`R/nnrcm_sim_check.R`, `R/nnrcm_fit.R`; needs the NNRCM package built outside the repo, `NNRCM_LIB`) into a decay length in km by outcome, series, year and division; changes no estimate |
| `script4k-fsis.py` | Every FSIS estimate (D-84). Section presence: TWFE of each outcome on FSIS slaughter presence (a county has at least one site that slaughters), 2010-2023, county and year fixed effects, the control set, state-clustered SEs, Holm over 7 outcomes; other sections `compare`, `statefe`, `spatial`, `sdm`, `migrant` (see the script docstring for each) and `interaction` (FSIS × log(1 + CAFO count) for four CAFO measures, D-86 draft, the one current FSIS × CAFO interaction). The earlier entry/exit, zone and closure designs are archived in `z-archive/fsis-4k-4n-pre-merge/` |
| `script4f-figures.py` | Sections `slides` and `slides-other` (all 15 forest plots, event studies, leads, raw paths, control pre-trends and coverage and the permutation figure redrawn at slide size, 145 x 70 mm, 8 pt; main panels are the three mental-health and mortality outcomes, backup panels the crime outcomes; `Data/output/figures/` (tag `4f-slides`)), and sections `triangulation`, `treatment-by-model` and `permutation`: forest and null-distribution figures read from the result files (the species forest plots are drawn in `script4a-estimates.py --only species`); and the pre-trend figures with dotted straight-line fits, `pretrends-leads` (five treatment formats), `pretrends-controls` (the 8 selected controls on an x-y axis), `pretrends-raw` and `pretrends-controls-raw` (raw paths, treated against never-treated counties), written to `Data/output/figures/` (tag `4f-pretrends`) |
| `z-archive/script4b-…`, `z-archive/script4c-…` | Earlier run of adding controls in a fixed order and its summary; superseded by the `control-set` section, kept unchanged as the record of the 09-23 run |
| `estimators.py` | Shared estimator code (DiD helpers, Callaway–Sant'Anna, LP-DiD, stacked, imputation, saturated, dCDH); formerly `did_tools.py` and `did_cs.py` |

**Run state.** The panel was rebuilt on 2026-09-23 to fix the CHR release-year misalignment. Outputs dated before that predate the fix and should not be cited; `code-audit/plans/2026-09-27_MODEL-RUN-STATE.md` records which script was last run on which panel — check it before citing any output. `qa-scripts/` holds one-off diagnostics (population-column comparison, 2017 .dta vs API check).

---

## Running the reported results

**One command.** `run_all.py` runs the steps in order, stops at the first failure and keeps one log per step in `quality_reports/run_logs/` (local).

```bash
python3 scripts/data_manifest.py --check     # are all input files here, and unchanged? (list: code-audit/DATA_MANIFEST.tsv)
python3 run_all.py                           # everything, from the raw files
python3 run_all.py --stage data              # only rebuild the panel (about 20 minutes)
python3 run_all.py --stage core              # only the reported regressions and their tables, from the panel already built
python3 run_all.py --list                    # print the steps
```

| Stage | What it runs |
|---|---|
| `data` | `script0a` to `script0f`: raw files to the panel; uses only saved files, no API key needed |
| `descriptives` | `script1a` to `script1d` |
| `core` | the reported regressions (`script4a --only designs`) and their tables (`script4e --only tables`). For now this step also fits some robustness specifications |
| `robustness` | every check on the core results, then the appendix, evidence table and figures |
| `extensions` | slaughterhouses (FSIS), including the interaction with large dairies |

The steps by hand, in the same order apart from the maps. After the panel exists in `Data/merged/` (stage 0), the reported results are produced in this order. Each script writes dated files to `Data/output/`; the exhibit scripts read the newest file, so run in order and archive old outputs first (convention under the Dropbox data tree above; run state in `code-audit/plans/2026-10-17_MODEL-RUN-STATE.md`).

**Set `PYTHONHASHSEED=0` before running.** `pyfixest`'s results depend on Python's per-process string-hash seed: the same script run twice can differ by about 2e-5 in the standard errors (coefficients by about 1e-8) depending on the seed. Nothing material changes, but unseeded runs are not byte-for-byte reproducible. `environment.yml` sets it automatically for the conda environment; otherwise export it.

```bash
export PYTHONHASHSEED=0
python3 script1a-panel-qa.py; python3 script1b-tables.py; python3 script1c-figures.py   # stage 1 (script1d-maps.py with PNG runs later, before the FSIS deck)
python3 script4a-estimates.py                                        # designs (~7 min), cohorts (~30 min), species (~25 min), windows (~10 min), then the census-timing checks: timing, timing-types, step2016, timing-rw
python3 script4g-spillovers.py; python3 script4k-fsis.py             # spillovers; FSIS presence, spatial and interaction
python3 script4b-diagnostics.py --only controls                      # control roster; reads script4a designs output, so it comes after 4a
python3 script4b-diagnostics.py --only leads pretrends balance control-set species-counts outcome-smoothing honestdid control-groups && Rscript R/honestdid.R   # diagnostics, sensitivity analysis
python3 script4c-inference.py --only wild                            # wild bootstrap family (~15 min)
python3 script4d-triangulation.py --only estimators                  # estimator triangulation (~20 min)
python3 script4d-triangulation.py --only treatment-by-model          # (~30 min) reads the estimators output
python3 script4c-inference.py --only permutation                     # permutation tests (~1 h) read the estimators output
python3 script4c-inference.py --only power; python3 script4c-inference.py --only power --scheme clean   # placebo power simulation; the FSIS deck needs both schemes
python3 script4h-gp.py --only export
python3 script4e-tables.py                                           # tables, then appendix, then Beamer frames, then slide fragments
python3 script4e-tables.py --only evidence                           # evidence table for the main result (needs the 4b honestdid R output)
python3 script4f-figures.py                                          # triangulation, treatment-by-model, permutation and pre-trend figures
python3 script4f-figures.py --only slides slides-other               # slide figures
python3 script1d-maps.py                                             # maps with PNG (the FSIS deck links them)
python3 script4e-tables.py --only fsis-deck                          # FSIS deck fragments; needs the 1d PNG maps and the power section (both schemes)
(cd slides && latexmk -xelatex deck.tex)                             # the deck (Gotham theme needs XeLaTeX; `slides/generated` is a link to the Dropbox folder)
```

The order above was run end to end on a copy of the 2026-12-04 panel with an empty output tree (2026-12-06 to 07); every step exited 0 except the `script4h-gp.py` R fits (NNRCM not installed; not run). `script4e-tables.py` copies the two hand-written excluded-covariate tables from `templates/latex-fragments/` into the latex output folder.

Each script takes `--only <section> ...` and keeps the flags of the script it replaced (`--quick`, `--no-cs`, `--plot-only`, `--design`, `--outcome`). Outputs carry the tag of the script and section that wrote them (table above); the old-script-to-section map, with the folder each section used before 2026-10-26, is in `code-audit/plans/2026-10-26_SCRIPT-NAME-MAP.md`.

The `cohorts` and `species` sections check themselves: for the first-expansion / dairy-large case they must reproduce the `designs` TWFE and CS estimates exactly (they assert or print the difference).

---

## Data availability and access

No raw data is stored in this repository (`*.csv` and `*.xlsx` are git-ignored); the panel is rebuilt from the sources below by stages 0–1. All are US federal public data or public-use extracts; check each source's terms of use. The one non-downloadable input is the FSIS file, which was obtained by FOIA request.

| Source | Script | Access |
|---|---|---|
| US Census population estimates and FIPS crosswalk | `script0a` | Public; four vintage CSVs plus FIPS files from the Census Bureau, placed in `raw/population` and `raw/fips` |
| USDA NASS Census of Agriculture, CAFO operations by size | `script0b` | Public, via the NASS Quick Stats API (free key; `USDA_NASS_API_KEY`); `.dta` fallbacks in `raw/usda` |
| County Health Rankings | `script0c` | Public annual CSVs from County Health Rankings & Roadmaps, manual download to `raw/mental` |
| CDC WONDER deaths of despair (county-year) | `script0c` | Public-use extracts by manual query (annual CSVs); WONDER's data-use restrictions apply, and counts below 10 are suppressed by CDC |
| NIBRS arrestee records | `script0d` | `raw/crime/total-v1` holds files **already cleaned in 2023** (`Cleaned_crime_YY.csv`), not the original download. The script that made them is not in this repository yet, and the exact source is being confirmed, so the crime outcomes can be rebuilt only from these files |
| HUD-USPS ZIP crosswalk | `script0e` | Public copy at DataLumos (project 219325), manual download to `raw/hud-icrps` |
| USDA ERS commuting zones (2020) | `script4g` | Public, manual download to `raw/cz` |
| County outlines (Plotly) | `script4b`, `script4g`, `script4k` | Public; saved once in `Data/clean/geo/` (address in its `SOURCE.txt`) |
| NCHS urban-rural classification | `script0a` | Public NCHS file, manual download to `raw/nchs` |
| USDA FSIS establishment data | `script0e` (earlier versions in `z-archive/fsis-scripts-pre-combine/`) | **FOIA response (April 2026), not redistributable**; ZIP-to-county fill reads the saved HUD crosswalk workbooks. Some county codes come from one April 2026 file in `Data/manual-inputs/`, also not redistributable |
| SAIPE, BLS LAUS, SAHIE, Census PEP | `script0c` | Public; downloaded automatically |

Replicating without the FSIS file is possible for everything except the slaughterhouse analyses (`script4k`, the `fsis-deck` section of `script4e`, the FSIS parts of `script4g` and `script1d`, and the FSIS columns of the panel).

---

## Key Design Decisions & Assumptions

### Rural Filter (primary sample restriction)
`script0f` retains only county-years where `non_large_metro == 1` per the NCHS 6-level classification (`script0a`). Large central and large fringe metro counties are dropped. All downstream analysis is on this restricted sample (2,879 counties, 65,828 county-years in the 2026-12-04 panel).

### FIPS Normalization
All sources are normalized to a 5-digit zero-padded string FIPS via `normalize_panel_key()` in `functions.py`. DC is normalized to `11001`. Non-US state codes and territories are dropped.

### CAFO Data Design
The USDA Agricultural Census runs every five years (2002, 2007, 2012, 2017, 2022). `script0b` outputs **census years only** — no inter-census duplication in the compact file. `script0f` then forward-fills each census year's values to subsequent years (2002 → 2003–2006, 2007 → 2008–2011, etc.), treating the most recent census as the best available observation until the next one supersedes it.

**CAFO zero-fill**: Counties absent from the census in a census year are confirmed to have zero operations (the agricultural census is exhaustive). Those county-years are set to 0 before forward-filling, so the confirmed zero propagates correctly to inter-census years. Only census years `{2002, 2007, 2012, 2017, 2022}` are zero-filled — non-census-year absences are left as NaN.

**Missing counts (D-34, 2026-10-16).** `script0f` zero-fills a county with no CAFO row for *any* species, and (D-53, 2026-10-25) sets any other blank species count in a census year to 0 before the forward-fill; before D-53 such a blank was filled with the previous wave's count, so a county whose last large dairy operation had closed kept it in the panel (119 county-years in 21 counties for T1, T3, T4). Because the census is exhaustive (checked against NASS for dairy in all five waves), `script4_treatment.load_panel` sets a missing `cafo_{species}_*` count to zero from 2002 on. 2000–01 stay missing: no census was taken in them, so a blank is an unmeasured year, not an absent operation.

**5 commodity types**: cattle (incl calves), beef (cows beef), dairy (cows milk), hogs (all classes), chickens (layers). Beef and dairy are subsets of cattle — aggregate totals use only cattle + hogs + chickens to avoid double-counting; since D-51 the panel's generic size columns (`small_cafo`, `medium_cafo`, `large_cafo`, `bin_sum_cafo`, `total_heads_cafo`, `any_large_cafo`, `any_medium_or_large_cafo`) follow this rule too (before D-51 they summed all five rows; `any_*` were counts of 0 to 5, now 0/1). Beef and dairy get separate `_total` columns for disaggregated analysis.

**CAFO values are operation counts, not animal head counts.** Standard transformation for scatter plots and regressions: **log(cafo_total_ops / population × 10,000 + 1)** via `log_per10k()` in `functions.py`.

### FSIS Panel Separation
FSIS slaughterhouse data covers 2007 onward (FOIA file). To avoid truncating the full time-series, the main `panel.csv` has **no FSIS columns**; a separate `panel_fsis.csv` (2007–2023, 2,768 counties, 215 columns in the 2026-12-04 build) carries them: sites, six activity types (slaughter only, processing only, both, other, primary slaughter, primary processing), species and size (D-82, D-84). Use `panel.csv` for analyses not requiring FSIS; use `panel_fsis.csv` for slaughterhouse analyses (read through `designs.fsis_designs`).

### CDC Mortality Suppression
CDC suppresses crude rates when deaths < 10 per cell. This causes ~85–93% missingness in `crude_rate_*` for rural counties — **this is expected, not a bug**. Raw death counts are always retained. The derived `cdc_in_query` flag distinguishes counties absent from the CDC WONDER download from those explicitly returning Deaths = 0.

### CHR Variable Handling
- Rate-only CHR variables get back-calculated `*_count_imputed` columns using census population
- Variables with num/denom pairs are ratio-checked; flags archived to `output/tables/*_0f_ratio_flags_qa.csv` then dropped from the panel
- All CHR variables converted to per-100,000 scale where applicable; redundant raw_value columns dropped

### Analytical Panel Window
Based on coverage audits (`script1a`):
- `poor_mental_health_days` (CHR): usable from 2010 onward (~90% fill)
- `frequent_mental_distress` (CHR): 2016+ only — not suitable for pre-2016 panels
- FSIS establishments: 2007+ only (use `panel_fsis.csv`)
- Estimation windows are stated in each design script's docstring; `designs.OUTCOME_WINDOWS` is for the descriptive figures and maps only. `script4a --only windows` compares 2010–2023, 2010–2015 and 2016–2023 around the 2016 CDC method break (D-62). Which window is reported is an open item in `CLAUDE.md` (A21).

---

## Panel Output Files (`Data/merged/`)

| File | Description |
|------|-------------|
| `YYYY-MM-DD_panel.csv` | Full rural panel, all years, **no FSIS columns** — primary analysis file (155 cols, 65,828 rows, 2000–2023, 2,879 counties, 2026-12-04 build) |
| `YYYY-MM-DD_panel_05_10.csv` | Year slice 2005–2010 |
| `YYYY-MM-DD_panel_10_20.csv` | Year slice 2010–2020 |
| `YYYY-MM-DD_panel_census_years.csv` | USDA census years only: 2002, 2007, 2012, 2017, 2022 |
| `YYYY-MM-DD_panel_fsis.csv` | 2007+ with FSIS columns (215 cols, 46,129 rows in the 2026-12-04 build) |

### Which panel the results use

`packages.py` names the panel version (`PANEL_VERSION`, 2026-12-04) and the checksum of both panel files. Every script finds the panel through `pinned_panel()`, which takes the newest file and stops if its contents are not that version. After an approved rebuild, update those lines; to try a new build once, set `MENTALHEALTH_ANY_PANEL=1`.

```python
from packages import pinned_panel
from functions import normalize_panel_key
import pandas as pd

df = normalize_panel_key(pd.read_csv(pinned_panel("panel"), low_memory=False), dropna=True)      # or "panel_fsis"
```

---

## Internal documentation

`code-audit/plans/` holds dated decision logs and status notes — not reviewer-facing. Start with `CONTROL-DECISION-REGISTER.md` (every decision, D-numbered), `2026-09-27_MODEL-NAMING.md` (A/B model IDs), `2026-10-17_MODEL-RUN-STATE.md` (what was run on which panel) and `2026-10-26_SCRIPT-NAME-MAP.md` (old script names to current sections). Run-order and rerun checks are written up under `quality_reports/plans/` (local, git-ignored). `code-audit/code-audit/` has the data explainer and an HTML code review.
