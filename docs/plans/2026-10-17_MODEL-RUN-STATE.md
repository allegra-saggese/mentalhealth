# Model run state — what has been run, on which panel
**2026-10-17** · supersedes `2026-09-27_MODEL-RUN-STATE.md`. Decisions referenced as D-nn are in
`CONTROL-DECISION-REGISTER.md` (D-31 to D-38 are new).

---

## THE CONTROLLING FACT

The code changed after the last estimation run. **Outputs dated 2026-10-12 were produced before
the missing-as-zero rule (D-34) and the reporting layer (D-32), so every number in them predates
the current `load_panel`.** Current panel on disk: `Data/merged/2026-10-12_panel.csv`
(65,828 rows, 2,879 rural counties, 2000–2023). The panel file itself is unchanged by D-34;
the rule is applied when the panel is loaded.

| Script | Last output found | State against current code |
|---|---|---|
| `script4a-design-estimates.py` | 2026-10-12 (run log) | **STALE** — predates D-34 |
| `script4r-fsis-treatment.py` | 2026-10-12 | **STALE** — predates D-34 |
| `script4b-covariate-sequence.py` | 2026-09-23 | Robustness; run on the 09-23 panel and the earlier step-8 membership (D-31). Not re-run. |
| `script4c-covariate-stability.py` | 2026-09-27 | Same as 4b |
| `script4s-species-overlap.py` | 2026-10-17 | **CURRENT** (new; descriptive; census years 2002–2022) |
| `qa-scripts/pull_2022_cattle_totals.py` | 2026-10-16 | **CURRENT** (D-35) |
| `script4n`, `4p`, `4q` | none found in the configured `LATEX_OUT` (`latex-outputs-run2`) on 10-17 | Rewritten 10-12 and edited 10-16 (reported vs robustness split). Not verified as run; treat as **NOT RUN**. |
| `script4j`, `4d-balance-panel`, `4k` | output dates not checked in this note | Verify before citing |
| `script4e`, `4g`, `4h`, `4d-power-balance` | 2026-09-18 | **LEGACY / STALE** — still read the retired `A1_A2` and `script4f` filenames; archive rather than patch |

---

## WHAT CHANGED SINCE 09-27 (one line each; detail in the register)

- D-31 Run 2 (10-12): A3 dropped; step-8 membership revised; A4/A5/A6 additions; LP-DiD, Conley, `script4r`.
- D-32 Team feedback 10-15: T1, T3, T4, E2 / county FE / state SE / TWFE + CS-adjusted are the
  **reported** set (`REPORT_*`); everything is still estimated; cut specs go to robustness exhibits.
- D-33 CS reported arm = covariate-adjusted (0 fallback cells; same signs as unconditional).
- D-34 Blank CAFO count → 0 from 2002 on, 2000–01 left missing (17,804 dairy values recoded).
  Headline A2 effect: 0 sign flips, 2 of 28 significance changes.
- D-35 2022 NASS totals pulled: bins = totals in every county; 2022 verified.
- D-36 Species set = dairy, beef, hogs, chickens; `script4s` overlap descriptives.
- D-37 API key removed from code (history still holds it — revoke).
- D-38 Caches / editor files untracked; `.gitignore` extended.

---

## RE-RUN ORDER (after D-34)

1. `script4j` — control diagnostics *(inputs to the control choices)*
2. `script4a` — A2, A4, A5, A6 (+ A1 / A7 / Conley, computed but not reported)
3. `script4r` — slaughterhouse treatment
4. `script4d-balance-panel`
5. `script4n` → `script4p` → `script4q` — tables, appendix, slides *(last; no estimation)*

`script4b` / `4c` need re-running only if `COVARIATE_ORDER` changes. If they are re-run, they now
still compute A1, T2 and all three SEs (D-32).

---

## NOT BUILT

| | Status |
|---|---|
| **Per-species runs** (dairy, beef, hogs, chickens) of A2 and CS-adjusted | not built — `load_panel(animal=...)` exists; needs a loop and the E2 cohort per species |
| **Forest plots**: T1, T3, T4, E2 (TWFE) + CS-adjusted × 7 outcomes, one plot per species | not built (team request 10-15) |
| Joint multi-species model | undecided — see D-36 for the evidence |
| Named sensitivity: step-8 + uninsured + obesity (D-29) | not run |
| CS cohort-definition sensitivity (D-30) | not tested |
| B-series (B1–B14), incl. B13 window justification and B14 event-study control group | specified only; B13/B14 still flagged blocking for the deck |

---

## OPEN ITEMS

**Data / pipeline**
- `script0b` does not read the 2022 totals file (D-35); a re-run labels 2022 "dark". Append the file
  and add 2022 to `VERIFIED_WAVES`.
- Move the missing-as-zero logic into `script1b`, species-aware, at the next panel rebuild (D-34).
  `script1b` line ~359 still says the 2022 file "has not been added".
- Carried from 09-27, status **unverified**: `access_to_healthy_foods_per100k` position in
  `COVARIATE_ORDER` vs D-05; `%_rural` removal (D-03) marked pending.

**Security**
- **Revoke and replace the NASS API key** (D-37).

**Release readiness (reviewer-style audit, 2026-10-17)**
- No `environment.yml` / `requirements.txt`; README package list is wrong (omits `pyfixest`,
  `doubleml`, `scipy`, `requests`; lists `linearmodels`, `differences`, which no script imports).
- No LICENSE; no data-availability statement (which sources are public, which need manual steps:
  CDC WONDER, FBI bulk files, FSIS FOIA).
- README still names the retired `script4l`; omits `script4r`, `script4s` and the QA scripts.
- Two `script4d-*` files; letters f, i, l, m, o skipped; legacy files at root
  (`script4-model-test.py`, `script3-ridge.py`, `script4e/g/h`, `script4d-power-balance`).
- No single run-order driver; "latest file" lookups make results depend on what is on disk.
- Hard-coded result numbers inside slide and appendix prose (e.g. switcher counts) go stale on re-run.
- 16 files use `from packages import *`; `functions.py` "used in" comments name deleted scripts.
- Internal notes (`code-audit/`) live in the same repo as the public code; decide what ships.

---

## Addendum 2026-10-25: new panel file, stage-4 inputs unchanged
`Data/merged/2026-10-25_panel*.csv` (written by `script0f-generate-panel.py`, which replaced `script1b-generate-panel.py`) is now the newest panel. It differs from `2026-10-12_panel.csv` only in seven generic CAFO columns
(`small_cafo`, `medium_cafo`, `large_cafo`, `bin_sum_cafo`, `total_heads_cafo`, `any_large_cafo`, `any_medium_or_large_cafo`; D-51). `script4_treatment.load_panel()` returns 184 columns that are identical on the old and the new panel
outside those seven, and no stage-4 script reads them (`git grep`), so **no estimation output needs re-running because of this change**; the table above still describes which script ran on which treatment values.
Not changed, still open: forward-fill carries an earlier census wave's species counts into a later wave that has no row (T1, T3, T4 differ in 119 county-years across 21 counties if census-year blanks are set to 0 first; E2 and E3 do not change).
Stage 1 (`script1a` to `script1d`) was run on the new panel on 2026-10-25; its outputs are in `Data/output/{tables,figs,maps}/script1*/`.

---

## Addendum 2026-10-25 (later): D-53 panel, re-run state
**Correction to the addendum above:** its statement that no estimation output needs re-running holds for D-51 only. D-53 (census-year blanks are 0 before the forward-fill; `script0f` rebuilt the panel the same day, the D-51 files are in `Data/merged/_archive/2026-10-25_D-51/`) changes T1, T3, T4, `tr_c*`, `cond_log_*` and the species size classes, so everything that reads them was re-run on `Data/merged/2026-10-25_panel.csv` and **those 2026-10-25 outputs are the current ones**; earlier outputs of the same scripts are superseded.
| Script | Run on 2026-10-25 | Result vs previous |
|---|---|---|
| `script4a` (A1/A2, A4, A5, A6, A7, VIF) | yes | A2 T1, T2, T3, T4 rows change; E2 rows, A6, A7, HEADLINE identical |
| `script4j`, `4d`, `4t`, `4y` | yes | leads and control-set tables change |
| `script4x` (species) | yes | hogs, chickens, dairy, beef rows change (193 of 280) |
| `script4z` (inference) | yes | T1, T3, T4 p-values move; E2 estimate and wild p identical, Romano-Wolf p moves slightly |
| `script4zc`, `4zd` | yes | TWFE and dCDH T1, T3, T4 rows change (42 of 140); E2/E3 rows identical |
| `script4n`, `4p`, `4q` | yes | tables, appendix and frames rebuilt from the new files |
| `script1b`, `1c`, `1d` | yes | stage-1 outputs rebuilt on the new panel |
| `script4u`, `4w`, `4za`, `4zb`, `4ze`, `4zf`, `4r` | **no** | read none of the changed columns (first-expansion/first-entry dairy cohorts, outcomes and controls identical); their earlier outputs stand |
Before/after numbers: `2026-10-25_D53-BEFORE-AFTER.md`. Not changed and still open: 68 county-years (dairy) stay blank because the county was not rural in the census year (D-53).

**Addendum 2026-10-26 (`script4a --only fsis`, i.e. the old `script4r`):** re-run on the 2026-10-25 panel, `PYTHONHASHSEED=0`, about 20 seconds. The R1/R2 TWFE results (14 rows) equal the 2026-10-22 values to 1e-12 (coefficient, state-clustered standard error, p) with identical N, counties and switchers; the earlier outputs stood, as the table above says, and the new dated files (`2026-10-26_4a-fsis_*`) are the ones the slaughterhouse forest now reads. The R3 event study and R4 LP-DiD files were rewritten by the same run and were not compared.

**Addendum 2026-10-29 (`script4g-spillovers.py`, new, D-58):** all five sections run on the 2026-10-25 panel with `PYTHONHASHSEED=0` (`4g-moran`, `4g-donut` 300 bootstrap draws, `4g-conley`, `4g-division-fe`, `4g-durbin` 499 bootstrap draws on the confirmatory family); files dated 2026-10-29. `W_cz` not run (no crosswalk). No existing result file was changed. The 15 counties without an outline are excluded from every `4g` result.

**Addendum 2026-10-30 (`script4g-spillovers.py --cafo/--scope`, D-59):** twelve runs on the 2026-10-25 panel, `PYTHONHASHSEED=0`, finished in about 1 hour of wall time (four workers, 10:35 to 11:36): dairy/large (moran and durbin only, now with `W_cz` from `commuting-zones-2020.csv`), and beef, cattle, hogs, chickens, aggregate x large, all, plus dairy/all, all five sections. Files `2026-10-30_4g-<section>_<stem>__<cafo>_<scope>.csv` (dairy/large: the usual names) and `..._failures__...csv`. Eight donut cells failed with an IndexError (first entry, four crime outcomes, cattle/all and aggregate/all, 28 or fewer treated counties) and are listed in those failures files; every other cell ran. Quick test outputs were moved to `Data/output/_archive/2026-10-30_quick-test-outputs/`. Nothing is in the deck. `script4b --only outcome-smoothing` ran the same day (`4b-outcome-smoothing`).

**Addendum 2026-10-30 (D-60):** `script4b --only leads` for aggregate/large and cattle/large; `script4g --only cs-pretrends` for aggregate/large, cattle/large and dairy/large; `script4g --cafo fsis --only moran donut conley division-fe durbin` (suffix `__fsis_slaughter`); `script4g --only interaction` for the six types (large). All on the 2026-10-25 panel, `PYTHONHASHSEED=0`, no failed cells; files dated 2026-10-30 (`4b-leads_*__<cafo>_<scope>`, `4g-cs-pretrends_*`, `4g-interaction_*`, `4g-*__fsis_slaughter`). The FSIS runs use 2017-2023, so the Poor MH Days and Frequent Mental Distress samples span the 2021 CDC method change and the carried-forward 2019 year (see 2026-10-30_OUTCOME-SMOOTHING.md). Nothing is in the deck.

**Addendum 2026-11-22 (D-61):** `script4h-gp.py --only export`, `R/nnrcm_sim_check.R`, `R/nnrcm_fit.R` (seven outcomes, `NNRCM_LIB` = scratch build), `script4h-gp.py --only summary`. 2026-10-25 panel, `PYTHONHASHSEED=0`, seeds 20261122; files `4h-gp_sim_check`, `4h-gp_fits__<outcome>`, `4h-gp_fits_with_range`, `4h-gp_range_summary` dated 2026-11-22. 91 of 825 fits did not converge (listed in the fits files, `error` column). Nothing is in the deck; no estimate changed.

**Addendum 2026-11-23 (D-62 to D-65, plan `2026-11-23_headline-designs-and-fsis`):** all on the 2026-10-25 panel and panel_fsis, `PYTHONHASHSEED=0`, files dated 2026-11-23. `script4i` (reads existing results, estimates nothing; `4i-headline_evidence`); `script4j` (full-window rows reproduce A2 0.104, Callaway-Sant'Anna 0.037 and 0.026; `4j-split_split_results`); `script4k` (`4k-fsis-large_*`: entry 97 counties, exit 42, exit not estimable by Callaway-Sant'Anna); `script4l` (`4l-fsis-cz_*`: 35 entering zones); `script4m` (`4m-fsis-clean_*`: 404 of 1,456 FSIS-panel counties have a closure; 12 entering zones after dropping closure zones; many 91 counties vs none 1,296-1,423). Results read against the pre-stated rules: the closure-clean county entry design fails pre-trends (4 of 5 pre-period estimates significant), many-vs-none fails the lead test for every outcome that has leads, so neither is read as a finding. HonestDiD (2026-10-22) and the earlier 4d estimator files (2026-10-24) were not re-run (their inputs did not change, see the 2026-10-25 addendum). Nothing is in the deck.

**Addendum 2026-11-23 (later, D-66):** `script4n-fsis-closure-control.py` on the 2026-10-25 panel and panel_fsis, `PYTHONHASHSEED=0`, files `2026-11-23_4n-fsis-ctrl_{overall,event_time}.csv`. Controlling for closure leaves the Poor MH Days entry estimate near -0.05 and does not reproduce the sign flip of the D-65 closure-clean Callaway-Sant'Anna result; see the correction under D-66.

**Addendum 2026-11-23 (deck):** `slides/deck_headline.tex` (31 frames plus 6 section pages; compiled with XeLaTeX, no overfull boxes) reads `generated/headline__*.tex` from `script4o-headline-deck.py` (newest 4a, 4b, 4c, 4g, 4h, 4i, 4j, 4k, 4l, 4m, 4n result files) and the existing slide assets of `script4f-figures.py` (2026-10-25/26 runs; the first-expansion and first-entry estimator forests, the TWFE and Callaway-Sant'Anna event studies, the lead tests, the species and donut forests). Numbers quoted in frame text (TWFE 0.104, CS 0.037, leads p 0.43 and 0.61, 6 of 11 pre-periods, T4 lead p 0.027, split estimates, +0.124) were checked against those files on 2026-11-23. HonestDiD (2026-10-22) is not shown in the deck.


**Addendum 2026-12-04 (D-84):** `script4k-fsis.py --only presence` (new; replaces the archived FSIS entry/exit, zone and closure scripts) on `2026-12-04_panel.csv` (equal to `2026-10-25_panel.csv` cell for cell) and `2026-12-04_panel_fsis.csv`, `PYTHONHASHSEED=0`. TWFE of each outcome on FSIS slaughter presence, 2010-2023, county-years with unknown-activity sites set missing. File `2026-12-04_4k-fsis_presence_twfe.csv`. All FSIS result files dated before 2026-12-04 (`4a-fsis`, `4k`, `4l`, `4m`, `4n`, `4g-*__fsis_slaughter`, `4g-interaction`, `4a-designs` A4) predate the FSIS rebuild and are not citable. `script4a --only fsis` and A4 still use their own 2017-2023 FSIS code and were not run.
**Addendum 2026-12-04 (later):** after the owner's unknown-activity change (counted as slaughter, D-84), `script4k-fsis.py` re-ran both sections; `2026-12-04_4k-fsis_presence_twfe.csv` was overwritten (the run under the missing rule is not kept; its Poor MH Days estimate was 0.031, SE 0.025) and `2026-12-04_4k-fsis_compare_yearfe.csv` is new.
**Addendum 2026-12-05:** `script4k-fsis.py --only statefe` (new section: state and year fixed effects, the control set of 8, SEs clustered by state, 2010-2023, unknown-activity sites counted as slaughter) on `2026-12-04_panel.csv` and `2026-12-04_panel_fsis.csv`, `PYTHONHASHSEED=0`. File `2026-12-05_4k-fsis_statefe.csv`. From this date `packages.out_file` and `figstyle.save_figure` move an earlier run's same-name output to `Data/output/_archive/<date>_superseded/` before writing; no rerun overwrites an output.
**Addendum 2026-12-05 (spatial):** `script4k-fsis.py --only spatial` on the same panel files, `PYTHONHASHSEED=0`. State and year fixed effects with (A) Conley SEs at 100/250/500 km, (B) donut at 50/100 km (no-plant counties near a plant county in any U.S. county dropped), (C) spatial lag of the treatment (share of counties within 100 km with a plant). Plant presence from the clean FSIS county-year file matched S on all 37,954 panel county-years. File `2026-12-05_4k-fsis_spatial.csv`. The full spatial Durbin model with the neighbours' outcome (rho W y, `spatial.sdm_fit`) was not run: it is coded with county fixed effects only.
**Addendum 2026-12-05 (spatial Durbin):** `script4k-fsis.py --only sdm` on the same panel files, `PYTHONHASHSEED=0`, seed 20261205. Spatial Durbin model with state and year effects (new `spatial.sdm_fit(state=...)`; the county-effects default is unchanged and script4g's Durbin results are unaffected), balanced panel per outcome, W = panel counties within 100 km, state-block wild bootstrap (499 draws). File `2026-12-05_4k-fsis_sdm_statefe.csv`.
**Addendum 2026-12-05 (maps):** `script1d-maps.py` (all sections) on `2026-12-04_panel.csv` and `2026-12-04_panel_fsis.csv`, `PYTHONHASHSEED=0`: 29 maps (HTML + PNG) and the first-difference summary CSV, dated 2026-12-05. The FSIS maps (fsis_density, first_diff, fsis_entry) now use the D-84 window 2010-2023 and count sites that slaughter as primary slaughter + unknown activity (the rule in designs.fsis_designs); before, 2017-2023 and primary slaughter only. Map writes go through `packages.keep_previous`. `script1c`'s FSIS figures (2026-12-04) still use 2017-2023 and primary slaughter only.
**Addendum 2026-12-05 (FSIS figures):** `script1c-figures.py --only binned-scatter threshold-presence fsis-size-bins` on the same panel files, `PYTHONHASHSEED=0`. FSIS figures now use 2010-2023 (D-84), count sites that slaughter as primary + unknown activity, and treat a county-year with no FSIS record as 0 (before: 2017-2023, primary only, no record = missing, so the 'No FSIS' groups were empty). The 2017 size-bin figure is unchanged in content (size codes exist from 2017). binned-scatter also redraws its CAFO panels (same data). `script1c` tables now go through `packages.keep_previous`.
**Addendum 2026-12-05 (FSIS count figures):** `script1c-figures.py --only binned-scatter` rerun: FSIS binned figures now plot the number of sites in levels (means at 0-4 and 5+, OLS on the uncapped count), not log sites per 10,000; new figure `binned_fsis_slaughter_vs_outcomes` (sites that slaughter, D-84 count).
**Addendum 2026-12-05 (migrant controls, D-85 draft):** `script4k-fsis.py --only migrant` on `2026-12-04_panel.csv` / `2026-12-04_panel_fsis.csv`, `PYTHONHASHSEED=0`. Files `2026-12-05_4k-fsis_migrant_controls.csv`, `2026-12-05_4k-fsis_migrant_correlations.csv`. Column (1) reproduces the statefe estimate where the sample is unchanged (Frequent Mental Distress 24.6704).

**Addendum 2026-12-06 (base-year migrant share, D-85 draft):** `script4k-fsis.py --only migrant` on `2026-12-04_panel.csv` / `2026-12-04_panel_fsis.csv`, `PYTHONHASHSEED=0`, adds columns (4) and (5): 2000 % Hispanic x year. Files `2026-12-06_4k-fsis_migrant_controls.csv`, `2026-12-06_4k-fsis_migrant_correlations.csv`; they supersede the 2026-12-05 pair (sample now excludes the 5 counties without a 2000 value, 124 county-years on the crime outcomes). Re-run the same day with columns (6)-(7), 2000 foreign-born share x year from `Data/clean/2026-12-06_census2000_foreign_born_county.csv` (`script0c-health-controls.py --only base2000`, 3,219 counties); the earlier same-day file was moved to `Data/output/_archive/2026-12-06_superseded/`. Samples unchanged.

**Addendum 2026-12-06 (D-86 draft, research-talk deck):** `script4k-fsis.py --only interaction` on `2026-12-04_panel.csv` / `2026-12-04_panel_fsis.csv`, `PYTHONHASHSEED=0`: state + year FE, S + log(1 + C) + S x log(1 + C), C = any CAFO (`bin_sum_cafo`), large CAFO (`large_cafo`), large dairy, large beef; 28 regressions, 0 failed; samples equal the statefe samples outcome by outcome. File `2026-12-06_4k-fsis_interaction_cafo.csv`. `script1d-maps.py --only species_years`: all operations by species (cattle, hogs, chickens), 2007 and 2012, file `2026-12-06_1d_cafo_species_2007_2012.png/.html` (a first proportional-symbol version, `..._cafo_species_symbols_2007_2012`, was not used). `script4l-fsis-deck.py` writes the `narr__*` fragments for `slides/deck_research_talk.tex`, plus `2026-12-06_4l-deck_analysis_inventory.csv` and `2026-12-06_4l-deck_fsis2017_sites.csv` (counts only). The CAFO numbers in that deck come from the 2026-10-25 runs of script4a (species), script4c (wild, Holm), script4g (Conley, donut) and script4b (leads), on the 2026-10-25 panel, which equals the 2026-12-04 panel cell for cell.

## Addendum 2026-12-06 (b): power simulation, deck table changes
- `script4m-power.py` (new, D-87 draft) on the 2026-10-25 panel via `load_panel()`, `PYTHONHASHSEED=0`, seed 20261206, 1,000 draws per scheme. Reproduces the large-dairy E2 Frequent Mental Distress regression exactly (147.987, SE 70.973, N 21,554, 146 switchers). Outputs `<date>_4m-power_{draws,curve,summary}[_clean].csv`, figure `<date>_4m-power_curve[_clean].pdf/.png`.
- Placebo estimates are centred on +66 (within-state shuffle) and +93 (never-expanded counties only), not 0; power is computed on centred draws (addendum to D-87, after seeing results).
- `script4l-fsis-deck.py`: new fragments `narr__data_sources`, `narr__switchers`, `narr__migrant`; research-talk tables re-written (column order, highlight, dependent-variable row, external notes). No estimate changed.

**Addendum 2026-12-07 (script consolidation, no estimate changed):** `script4p` is now `script4b --only control-groups`, `script4m` is `script4c --only power`, `script4j` is `script4a --only windows`, `script4i` is `script4e --only headline`, `script4l` is `script4e --only fsis-deck`; output tags are unchanged (`4p-controls`, `4m-power`, `4j-split`, `4i-headline`, `4l-deck`). Each merged section reproduced the earlier clean-room output byte for byte on the 2026-12-04 panel (control-groups 5 of 5 tables, power 7 of 7, windows 1 of 1, fsis-deck and headline 42 of 42 tables and slide fragments). The old files are in `z-archive/` with the suffix `_MERGED-INTO-...`. The 4a `fsis` section and the 4g `interaction` section are archived (`z-archive/`); `script4e` no longer builds tab_R0, tab_R1_R2, tab_R4 and `script4f` no longer draws forest_slaughterhouse.

**Addendum 2026-12-07 (tag renames):** the merged sections now write under their new homes: `4a-windows` (was `4j-split`), `4b-control-groups` (was `4p-controls`), `4c-power` (was `4m-power`), `4e-evidence` (was `4i-headline`; file `table.csv`, was `evidence.csv`), `4e-fsis-deck` (was `4l-deck`). The earlier files keep their old tags. Each renamed section reproduced its previous output byte for byte (17 of 17 tables; the deck's file-count inventory differs because it counts files).

**Addendum 2026-12-18 (D-88, D-89):** `script4a-estimates.py --only timing` (new section) and `script4k-fsis.py --only interaction-fe` (new section) on `2026-12-04_panel.csv` / `2026-12-04_panel_fsis.csv`, `PYTHONHASHSEED=0`, Callaway-Sant'Anna seed 20260928, 300 state bootstrap draws. Files `2026-12-18_4a-timing_{results,cs_event_time,paths_ref_minus5}.csv`, `2026-12-18_4k-fsis_interaction_fe.csv`, `2026-12-18_4k-fsis_interaction_fe_switchers.csv`. `estimators.att_gt_table` / `run_cs` gained `anticipation=0`; at the default the stored Poor MH Days first-expansion result is reproduced (overall 0.0371822515715, 23 event-time cells, largest difference 9e-16; TWFE 0.0962736516528). 24 timing rows and 56 interaction regressions, 0 failed; the stacked DiD rows have no N column. No stored output was changed and nothing is in a deck. The by-cohort ATT(g,t) table for Poor MH Days (base year g-5) was computed in the session from the same functions and is not saved to a file.

**Addendum 2026-12-18 (D-90):** `script4a-estimates.py --only timing-types` (new section) on `2026-12-04_panel.csv`, `PYTHONHASHSEED=0`, seed 20260928, 300 draws, 5 worker processes: the D-88 designs for dairy, beef, cattle, hogs, all CAFOs x large, large + medium, all sizes (`designs.cafo_designs` gained the scope `large_medium`). Files `2026-12-18_4a-timing_by_type_{results,cs_event_time,cohort_year}.csv`; 360 estimates, 0 failed. Run twice: the first run overlapped a branch switch in the working folder (13:09), so it was repeated on main; the two runs are identical (360 rows, estimate and SE differences 0.0; first-run files in `Data/output/_archive/2026-12-18_superseded/`). The dairy / large rows equal the D-88 file exactly (24 rows). Branch state the same day: main fast-forwarded to `cleanup-consolidation-2026-12-07` (1ca654c) and pushed; the D-88 to D-90 code and notes are uncommitted on main.
**Addendum 2026-12-18 (D-91):** `script4a-estimates.py --only step2016` (new section) on `2026-12-04_panel.csv`, `PYTHONHASHSEED=0`, seed 20260928, 300 state bootstrap draws; file `2026-12-18_4a-timing_step2016.csv` (dairy and hogs, large; five groups each; every year against 2015). The comparison group is counties with no large operation of the type in any census year, which is narrower than the never-expanded comparison group of D-88, so the R rows are close to, not equal to, the D-88 by-cohort numbers. Run on main; uncommitted.

**Addendum 2026-12-18 (D-90 addendum, chickens):** `script4a-estimates.py --only timing-types` re-run with six types (dairy, beef, cattle, hogs, chickens, all CAFOs) x three size scopes = 18 cells, on `2026-12-04_panel.csv`, `PYTHONHASHSEED=0`, seed 20260928, 300 draws; 432 estimates, 0 failed. Files `2026-12-18_4a-timing_by_type_{results,cs_event_time,cohort_year}.csv` are the 18-cell versions; the 15-cell files of the same day are in `Data/output/_archive/2026-12-18_superseded/`. Dairy / large equals `2026-12-18_4a-timing_results.csv` exactly (24 rows).
**Addendum 2026-12-18 (D-92):** `script4a-estimates.py --only step2016` (re-run; SEs now from 999 state draws with repeated states kept, seed 20261218; adds `2026-12-18_4a-timing_step2016_differences.csv`; the earlier same-day step file is in `_archive/2026-12-18_superseded/`) and `--only timing-rw` (new; `2026-12-18_4a-timing_by_type_romano_wolf.csv`, 72 rows; every estimate equals the by-type results file to 1e-8). On main, `2026-12-04_panel.csv`, `PYTHONHASHSEED=0`. **Known defect, not fixed:** `estimators.run_cs` standard errors are too small (each drawn county kept once); all Callaway-Sant'Anna SEs and p-values in files written by `run_cs` (4a-designs, 4a-cohorts, 4a-species, 4a-windows, 4d-estimators, 4g-cs-pretrends, 4a-timing results and by_type_results) are affected; point estimates are not.

**Addendum 2026-12-21 (D-93): Callaway-Sant'Anna bootstrap corrected, all Callaway-Sant'Anna outputs re-run.** Panel `2026-12-04_panel.csv`, `PYTHONHASHSEED=0`, branch main (uncommitted working tree on 1ca654c), all exit 0. Files dated 2026-12-21 supersede the earlier ones for every Callaway-Sant'Anna SE, p-value and interval; earlier files stay as the record. The "Known defect, not fixed" note of the D-92 addendum is closed by this run.
- `script4a-estimates.py --only designs cohorts species windows timing timing-types` -> tags `4a-designs`, `4a-cohorts`, `4a-species`, `4a-windows`, `4a-timing` (results, cs_event_time, paths, by_type_*).
- `script4d-triangulation.py --only estimators`, then `--only treatment-by-model` -> `4d-estimators`, `4d-treatment-by-model`.
- `script4g-spillovers.py --only donut cs-pretrends` for dairy, cattle and aggregate / large; `--only donut` for beef, hogs, chickens / large and all six types / all sizes -> `4g-donut`, `4g-cs-pretrends`.
- `script4e-tables.py`, `script4e-tables.py --only evidence`, `script4f-figures.py`, `script4f-figures.py --only slides slides-other` (exhibits rebuilt from the files above).
- Verified: point estimates identical to the previous files in every Callaway-Sant'Anna table; non-Callaway-Sant'Anna rows identical (exceptions listed in D-93 addendum: A4 FSIS interaction, did2s fifth digit, LP-DiD rows absent).
- Not re-run: `script4a --only timing-rw` and `step2016` (already on the corrected bootstrap, files of 2026-12-18); `script4c` (wild bootstrap and permutation do not use `run_cs`; permutation reads the point estimate only); `script4b` (uses point estimates only); `R/honestdid.R`; the deck PDF; FSIS files of `script4g` (not citable, D-84).

**Addendum 2026-12-21 (D-94): A4 on the FSIS window 2010-2023, crime outcomes added to the A4 tables.** `script4a-estimates.py --only designs` then `script4e-tables.py` and `--only evidence`, `PYTHONHASHSEED=0`, 2026-12-04 panel and FSIS panel, main (uncommitted). `2026-12-21_4a-designs_A4_fsis_interaction.csv` supersedes the earlier same-day file (archived `_moved170542`) and the 2026-10-25 file. Other designs files identical to the same-day D-93 run. Deaths of despair is estimated in A4 and not shown.

**Addendum 2026-12-24 (D-96): new panel; every result file from before it is out of date.** (Status at the time; the full re-run below replaces "only the core stage".) `PANEL_VERSION` is now `2026-12-24` (four data errors corrected: livestock counts of 20 counties in 2012 and 2017, income 2000-2002, arrests with blank ethnicity, missing `xlrd`). Only the core stage has been re-run (next entry): every other file in `Data/output/` dated before this uses the 2026-12-04 panel and must not be cited. What can move: every estimate through the livestock counts, crime estimates also through the arrest counts and the larger sample, crime and mortality estimates also through income in 2000-2002. The outcome values themselves change for crime only.

**Addendum 2026-12-24 (D-96): core stage re-run on `2026-12-24_panel.csv`.** `run_all.py --stage core` (`script4a-core.py`, `script4e-core-tables.py`, `script4f-core-figures.py`), `PYTHONHASHSEED=0`, code as committed in 22b763d, all exit 0. Run in an empty output folder, so nothing from the old panel is mixed in, then copied to `Data/output/`: 6 result files `2026-12-24_4a-designs_*`, 17 figure files `2026-12-24_*`, `tab_A2*`, `tab_A5_pretrend_baseline`, `tab_A6`, `tab_vif_A2`, `tab_vif_A5`, `REGRESSION_TABLES.pdf`. The replaced LaTeX files are in `_archive/2026-12-24_superseded/latex_panel-2026-12-04/`.
- `REGRESSION_TABLES.pdf` now holds the core tables only. The robustness and slaughterhouse tables next to them (`tab_A1*`, `tab_A2_all_treatments`, `tab_A4*`, `tab_A5_pretrend`, `tab_A6_both_arms`, `tab_A7_lpdid`, `tab_R*`, `tab_vif_A1`, `tab_vif_A4`) are from the old panel. Running `script4e-core-tables.py` in this folder before the robustness stage is re-run would pick them up again.
- Not re-run: descriptives, robustness, extensions, documents, slides.
- **D-97, later the same day:** "Assault, all severities" now includes intimidation. The core files above still hold the earlier definition for that one outcome, and `tab_A2`, `tab_A6` still show the violence index; both are replaced by the next core run.

**Addendum 2026-12-24 (D-96, D-97): every stage after the data stage re-run on `2026-12-24_panel.csv` / `2026-12-24_panel_fsis.csv`.** All 28 steps of `run_all.py` from `1a` to `4e-documents`, `PYTHONHASHSEED=0`, one processor thread per step, in an empty output folder, on the working tree on 22b763d (D-97 not committed at the time), all exit 0. 1,047 files dated 2026-12-24 (LaTeX files keep fixed names) are in `Data/output/`; every file of the last full run on the old panel has a new version. **These are the citable files.** They supersede the core files placed earlier the same day.
- The 1,227 files they replace (all earlier dates of the same name) are in `_archive/2026-12-24_superseded/full-rerun_D-96_D-97/`; `MANIFEST.csv` there lists old name, archive place and replacement.
- **Two script changes during the run, no estimate affected.** `script4a-robustness.py --only timing` stopped at first: its self-check compared with two estimates typed in from the old panel (0.0963, 0.0372). It now compares with the saved `4d-estimators` file (0.0955, 0.0370, equal to 1e-8). The title page of `FULL_RESULTS_APPENDIX` names the panel in use instead of a typed date.
- **Still from older panels, do not cite:** 294 files in `Data/output/` that `run_all.py` does not produce. Main ones: `4g-*` for beef, hogs, chickens, cattle, all CAFOs and all sizes (2026-10-30, 2026-12-21), `4h-gp` (2026-11-22), `qa-cs-crosscheck` (2026-10-25), and files under retired names (`4i`, `4j`, `4l`, `4m`, `4n`, `4o`, `4p`).
- **Typed text not updated:** the introduction and control-set section of `FULL_RESULTS_APPENDIX`, and sample figures in the document frames, describe the 2026-10-12 run. Known to be wrong now: "none survives Callaway-Sant'Anna" (the violence index does at 5%, the NIBRS total at 10%), the control list (names % female and % Asian; the set has % Asian/AIAN/NHPI and % Black), "553 specifications, maximum VIF 3.96" (6.70, in A4), switchers 253 / 707 (257 / 703).
- Decks not recompiled; `slides/generated` already points to the new figures and table fragments.
- **What moved, old panel -> new.** Large dairies: poor mental health days by 0.001 days or less (every treatment and both estimators); deaths of despair by 0.03 per 100,000 or less; frequent mental distress by less than 5 per 100,000. Crime up in fixed effects, first expansion: aggravated assault 6.55 -> 8.31, assault all severities (new definition) 30.79 -> 37.14, NIBRS total 31.00 -> 37.73; still not significant with state-by-year effects or county trends, and permutation p-values are 0.25 to 0.59 (coefficient) and 0.08 to 0.51 (t statistic). A4, dairy x plant, deaths of despair (estimated, not shown, D-94): T3 -1.47 (p 0.15) -> -1.99 (p 0.04), T4 -0.67 (0.15) -> -0.90 (0.03); the only large-dairy change in that sample is one county (24011), so it is fragile.
- 13 of 432 by-type timing cells (first entry, all sizes) are no longer estimable: the counties that "entered" in 2022 did so only through the false zeros of 2012-2017 (D-96), and fewer than 10 are left. The Romano-Wolf family file has 65 rows instead of 72 for the same reason.
