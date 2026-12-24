# Regression inventory (every regression estimated in Stage 4)

Compiled 2026-12-21 at commit 2b49b1c, from the code and from the newest output file of each section in `~/Dropbox/Mental/Data/output/tables/`. Nothing was re-estimated to build this list. Sample sizes were read from the output files; a sample of them was checked by hand against the files (A1, A2, A5, A4, 4c wild, 4b leads, 4d samples, 4g Conley, 4k presence, 4a timing). "Not stored" means the output file does not record the number.

**How to read the N and Years columns.** Unless stated otherwise, N is county-years, listed as four numbers in this order:
**Poor mental health days / Frequent mental distress / Deaths of despair / each crime outcome** Years use the same order. (The four crime outcomes — aggravated assault, assault all severities, violence index (partial), NIBRS curated total — always share one sample.)

---

## 0. Definitions shared by every regression

**Unit of observation.** County-year, rural US counties only (2,879 counties in the panel, 2000-2023; panel `Data/merged/2026-12-04_panel.csv`, identical cell for cell to `2026-10-25_panel.csv`). Exceptions are flagged (cross-sections by year, balanced panels, county counts only).

**Years actually used in estimation** (set by where the data exist, not by a window, unless a row says otherwise):

| Outcome | Regressions on a treatment variable (treatment must be non-missing) | Event studies (only event time needed) |
|---|---|---|
| Poor mental health days | 2010-2023 | 2010-2023 |
| Frequent mental distress | 2016-2023 | 2016-2023 |
| Deaths of despair | 2002-2020 | 2000-2020 |
| Four crime outcomes | 2002-2021 | 2000-2021 |

The 2000-01 difference arises because treatment counts are missing before 2002 (D-34 zero rule applies from 2002).

**Treatments** (large dairy = 500+ milk cows unless a row names another type or size; counts come from the five-yearly Census of Agriculture, 2002/2007/2012/2017/2022, carried forward between censuses):

| ID | Variable | Meaning |
|---|---|---|
| T1 | `tr_e1_lg_bin` | 1 if the county has at least one large dairy that year (can switch off) |
| T2 | `tr_i3_lg_count` | Number of large dairies (estimated, not reported; enters with `log_pop`) |
| T3 | `tr_i4_lg_p10k` | Large dairies per 10,000 residents |
| T4 | `tr_c3_log_lg` | log(1 + number of large dairies) (enters with `log_pop`) |
| E2 | `tr_e2_add_absorb` | First expansion: 1 from the first census wave at which the count rises, and every year after. Cohorts 2007 (288 counties), 2012 (141), 2017 (102), 2022 (45) |
| E3 | `tr_e3_entry_absorb` | First entry: 1 from the first wave at which the count goes from 0 to 1 or more. Cohorts 2007 (115), 2012 (73), 2017 (66), 2022 (29). Estimated on "clean controls": entering counties plus counties never with a large dairy |
| S | `n_type_primary_slaughter_fsis > 0` | FSIS slaughterhouse presence: at least one USDA-inspected site that slaughters (D-84) |
| F | `n_sites_fsis > 0` | Any FSIS-registered site, slaughter or processing (A4 only; D-94 leaves alignment with S open) |

`log_pop` = log county population that year.

**The control set** (pre-committed, D-16, D-31): median household income, unemployment per 100k, % aged 65+, % Hispanic, % under 18, children in poverty per 100k, % Asian/American Indian/Pacific Islander, % Black. "Controls: the 8" below means this set.

**Standard errors** are clustered by state (CRV1, 46-48 states depending on outcome) unless the row says otherwise. Stars: * p<0.10, ** p<0.05, *** p<0.01.

**Callaway-Sant'Anna (CS)** in every row: ATT(g,t) = change in the outcome from base year g-1 to year t for cohort g, minus the same change in comparison counties (never treated or not yet treated); covariate-adjusted by regressing that change on the 8 controls (measured in min(t, g-1)) among comparison counties; overall estimate = average of post-period cells weighted by treated counties. SEs from a state cluster bootstrap, 300 draws, seed 20260928, a state drawn k times entering k times (corrected 2026-12-21, D-93). CS files store treated counties, not county-years.

**Three ways N is counted** (why the same regression shows slightly different N in different files): (1) rows before pyfixest drops single-observation counties (e.g. 35,934 for Poor MH days); (2) rows after that drop (35,918); (3) the cohort-design "usable sample", which also drops treated counties with no year observed before treatment (32,034).

**Reported set** (D-32, `REPORT_*` in `script4_treatment.py`): A2 (county + year FE) with T1, T3, T4, E2; state-clustered SEs; CS covariate-adjusted arm (A6). Everything else is robustness, diagnostic or exploratory.

---

## 1. Main design-based estimates — `script4a-estimates.py --only designs` (files dated 2026-12-21)

| # | Regression | Equation | Treatment | Controls | N | Years | FE | SEs / inference | Status |
|---|---|---|---|---|---|---|---|---|---|
| A1 | Pooled TWFE | y = b·D + X'g + FE | T1, T2, T3, T4, E2 | the 8 (+ log_pop for T2, T4) | 35,934 / 21,577 / 12,021 / 23,615 | 2010-23 / 2016-23 / 2002-20 / 2002-21 | state + year | state (reported column), county cluster, heteroskedastic | robustness, not reported |
| **A2** | **Headline TWFE** | same | T1, T2, T3, T4, E2 | the 8 (+ log_pop for T2, T4) | **35,918 / 21,554 / 11,850 / 23,357**; counties 2,745 / 2,722 / 1,163 / 2,233; switchers E2 283 / 146 / 231 / 205, T1 259 / 176 / 137 / 132, T3 703 / 656 / 352 / 474, T4 604 / 494 / 302 / 288 | 2010-23 / 2016-23 / 2002-20 / 2002-21 | **county + year** | state (reported), county, heteroskedastic | **reported** (T1, T3, T4, E2) |
| A4 | Large dairy × FSIS plant | y = b1·D + b2·F + b3·D×F + X'g + FE | D = T1-T4; F = any FSIS site | the 8 (+ log_pop for T2, T4) | 35,918 / 21,554 / 7,500 / 15,936; dairy switchers 604 / 494 / 242 / 242 | 2010-2023 (FSIS window, D-94): crime 2010-21, despair 2010-20 | county + year | state, county, heteroskedastic | exploratory; in tables for mental health and crime (D-94); despair estimated, not shown |
| A5 | TWFE event study | y = Σ_{e≠-1} b_e·1[t-g=e] + X'g + FE; event time binned at ±8; never-treated in the reference group | E2 | the 8 | 35,918 / 21,554 / 12,773 / 24,698 | 2010-23 / 2016-23 / 2000-20 / 2000-21 | county + year | state | figure F2; read by 4e/4f |
| A5-pop | Event study + population trend | A5 + log population in 2000 × year | E2 | the 8 | 35,593 / 21,361 / 12,522 / 24,514 | 2010-23 / 2016-23 / 2000-20 / 2000-21 | county + year | state | robustness |
| A5-placebo | Depopulation placebo | log population on E2 event dummies | E2 | none | 65,715 | 2000-2023 | county + year | state | placebo |
| **A6** | **Callaway-Sant'Anna** | ATT(g,t), base g-1; two arms: unadjusted and covariate-adjusted | E2 | the 8 (adjusted arm) | treated counties 283 / 146 / ~156 / 205; cohorts: mental health 2012, 2017, 2022 (FMD 2017, 2022); despair 2007-2017; crime 2007-2022 | 2010-23 / 2016-23 / 2000-20 / 2000-21 | none (differences) | bootstrap 300 draws, state | **reported** (adjusted arm) |
| A7 | LP-DiD | Y_{t+h} - Y_{t-1} on newly-treated dummy, stacked | E2 | none / the 8 at t-1 | stale file only | — | event-year | state | **switched off** (D-57); 2026-10-25 file is stale |
| — | A2 Conley block in 4a | — | — | — | — | — | — | — | **never wrote a file** (gazetteer folder missing); Conley SEs come from 4g (row G3) |

`HEADLINE_twfe_vs_cs.csv` and the VIF audit are comparisons and diagnostics, not new regressions.

---

## 2. Cohort designs — `script4a-estimates.py --only cohorts` (2026-12-21)

Two designs: **first expansion** (E2, all counties) and **first entry** (E3, clean controls). Each estimated four ways.

| # | Regression | Specification | Controls | N first expansion | N first entry | FE | SEs | Status |
|---|---|---|---|---|---|---|---|---|
| C1a | Static TWFE, baseline | y = b·D + X'g + FE | the 8 | 35,918 / 21,554 / 11,850 / 23,357 (= A2) | 29,752 / 17,967 / 8,686 / 19,737 | county + year | state | E2 baseline = A2; rest robustness |
| C1b | State × year FE | same | the 8 | 35,918 / 21,554 / 11,849 / 23,324 | 29,752 / 17,967 / 8,655 / 19,698 | county + state×year | state | robustness |
| C1c | Baseline × time polynomial | + 7 baseline (2002) characteristics × (t, t²): log pop, income, % Hispanic, % 65+, unemployment, total dairies, large dairies | the 8 + 14 terms | 35,593 / 21,361 / 11,599 / 23,173 | 29,505 / 17,813 / 8,496 / 19,595 | county + year | state | robustness |
| C1d | County linear trends | + a linear trend per county | the 8 | 35,934 / 21,577 / 12,021 / 23,615 | 29,760 / 17,980 / 8,834 / 19,954 | county + year + county trends | state (own small-sample factor) | robustness |
| C2a-d | Event studies, same 4 specs | Σ_{e≠-1} b_e·1[t-g=e], binned ±8 | as C1 | baseline 35,918 / 21,554 / 12,773 / 24,698 | baseline 29,752 / 17,967 / 9,356 / 20,881 | as C1 | state; joint Wald test of leads (5-7 leads) | E2 baseline = A5; rest robustness |
| C3a | CS, controls | as A6 | the 8 | treated 283 / 146 / ~156 / 205 | 165 / 95 / 95 / 107 | none | bootstrap 300 | E2 = A6 |
| C3b | CS, controls + past outcomes | as A6 + outcome level in base year and year before | the 8 + 2 lags | as C3a | as C3a | none | bootstrap 300 | robustness |

Switchers (static): first expansion 283 / 146 / 231 / 205; first entry 165 / 95 / 95 / 107.

---

## 3. Other species — `script4a-estimates.py --only species` (2026-12-21)

| # | Regression | Treatment | Controls | N | FE | SEs | Status |
|---|---|---|---|---|---|---|---|
| SP1 | TWFE by species | T1, T3, T4 (+ log_pop), E2 rebuilt for dairy, beef, hogs, chickens × large / all sizes (small+medium+large) | the 8 | same as A2 in every cell: 35,918 / 21,554 / 11,850 / 23,357; switchers 16 (beef all sizes, T1) to 2,683 | county + year | state | robustness / other species |
| SP2 | CS by species | E2 for each species × size | the 8 | treated counties only (sum over cells) | none | bootstrap 300 | robustness |

---

## 4. Window split — `script4a-estimates.py --only windows` (D-62; 2026-12-21)

Poor mental health days only. Windows 2010-2023, 2010-2015, 2016-2023 (the 2016 County Health Rankings method change).

| # | Regression | Treatment | Controls | N (usable sample) | FE | SEs |
|---|---|---|---|---|---|---|
| W1 | TWFE on design sample | E2 / E3 | the 8 | E2: 32,034 / 12,759 / 18,218 (treated 283 / 137 / 146); E3: 28,199 / 11,155 / 16,499 (165 / 70 / 95) | county + year | state |
| W2 | CS on same sample | E2 / E3 | the 8 | as W1 | none | bootstrap 300 |
| W3 | A2 inside each window | E2 | the 8 | 35,906 / 14,339 / 21,542 | county + year | state |

The 2007 cohort drops out of every window (no pre-period year after 2010).

---

## 5. Census-timing robustness — `script4a-estimates.py --only timing, timing-types, step2016, timing-rw` (D-88 to D-93)

Outcomes: Poor mental health days and Frequent mental distress only. Controls: the 8 in every row. Status: robustness; all chosen after seeing earlier results (labelled post hoc in the register).

**5a. Large dairy, six designs** (2026-12-21). N columns here are: n_obs / counties / switchers.

| # | Design | Equation and sample | FE | SEs | Poor MH days, E2 | Poor MH days, E3 | FMD, E2 | FMD, E3 |
|---|---|---|---|---|---|---|---|---|
| T-0 | TWFE, yearly panel | y = b·D + X'g + FE | county + year | state | 32,018 / 2,453 / 283 | 28,191 / 2,158 / 165 | 18,197 / 2,300 / 146 | 16,487 / 2,077 / 95 |
| T-CS1 | CS, base g-1 | as A6 | none | bootstrap 300 | 32,034 / 2,453 / 283 | 28,199 / 2,158 / 165 | 18,218 / 2,300 / 146 | 16,499 / 2,077 / 95 |
| T-a | TWFE, census years only | rows in 2012, 2017, 2022 (FMD 2017, 2022) | county + year | state | 6,633 / 2,294 / 140 | 5,994 / 2,074 / 89 | 4,342 / 2,178 / 45 | 3,984 / 1,999 / 29 |
| T-b | CS, base g-5 | base year = previous census; comparison never treated or first treated after max(t,g)+4 | none | bootstrap 300 | 30,193 / 2,316 / 146 | 27,255 / 2,088 / 95 | 17,412 / 2,199 / 45 | 15,973 / 2,011 / 29 |
| T-c1 | TWFE, years g-4..g-1 dropped | yearly panel without the four years before treatment | county + year | state | 29,584 / 2,310 / 140 | 26,854 / 2,082 / 89 | 17,211 / 2,199 / 45 | 15,845 / 2,011 / 29 |
| T-c2 | Stacked DiD, same sample | one stack per cohort, years c-8..c+8, clean controls, weighted | county×stack + year×stack | state | n_obs not stored / 2,310 / 140 | — / 2,082 / 89 | — / 2,199 / 45 | — / 2,011 / 29 |

Cohorts: Poor MH days 2017 and 2022 in T-a, T-b, T-c (2012 also in T-0, T-CS1); FMD 2022 only in T-a, T-b, T-c.

**5b. Every type and size** (`timing-types`, D-90): the six designs above for 6 types (dairy, beef, cattle = dairy+beef, hogs, chickens, all CAFOs) × 3 sizes (large, large+medium, all) = 18 cells × 2 outcomes × 2 designs = 432 estimates. N ranges across cells: Poor MH days E2 TWFE 7,414-35,341 (switchers 101-1,457), CS g-5 1,649-34,852 (64-765); FMD E2 TWFE 1,082-20,930 (64-765); E3 cells as small as 522 county-years. Holm adjustment across the 18 cells.

**5c. 2016 step placebo test** (`step2016`, D-91; 2026-12-18). Poor mental health days, years 2015 and 2016 only. Statistic: covariate-adjusted difference in (2016 − 2015) change between a group and counties never with a large operation of that type (CS cell ATT(2016,2016)). Groups: R (first expansion dated 2017), P1 (expanded by 2012, no rise 2012-17), P2 (expanded by 2012, rose again), P3 (never expanded, present 2012 and 2017), P4 (first expansion 2022). Counties with both years — large dairy: R 88, P1 257, P2 116, P3 82, P4 39, comparison 1,547; large hogs: R 129, P1 300, P2 128, P3 110, P4 82, comparison 1,279. No FE (first difference). SEs: state bootstrap, 999 draws, seed 20261218; R − P differences from paired draws.

**5d. Romano-Wolf** (`timing-rw`, D-92; 2026-12-18). CS base g-5 for the 18 cells; 4 families (outcome × design) of 18; joint state bootstrap 999 draws, seed 20261218; Romano-Wolf step-down and Holm. Usable draws: 997 / 740 / 836 / 738.

---

## 6. Diagnostics — `script4b-diagnostics.py` (mostly 2026-10-25 runs; inputs unchanged since)

| # | Regression | Dependent variable | Treatment | Controls | N | FE | SEs / test | Status |
|---|---|---|---|---|---|---|---|---|
| B1 | Covariate pre-trends | each of 17 candidate controls, and log population | E2 event time, ±6 | none | not stored | county + year | state; count of significant leads (no joint test) | diagnostic; 5 of 18 fail |
| B2a | Outcome event studies | 7 outcomes | E2 and E3 event time, ±8 (E3 on the full panel, not clean controls) | the 8 | 35,918 / 21,554 / 12,773 / 24,698 | county + year | state; joint Wald test of 5-7 leads | diagnostic |
| B2b | Lead tests | 7 outcomes | T1, T3, T4 plus their values 1-4 years ahead | the 8 (+ log_pop T4) | 25,025 / 10,759 / 11,092 / 19,601 (sample ends 2019) | county + year | state; joint Wald test of 4 leads | diagnostic; also run for all CAFOs / cattle, large |
| B4 | Balance and minimum detectable effect | 7 outcomes | T1-T4, E2 | the 8 (+ log_pop T2, T4) | 35,934 / 21,577 / 12,021 / 23,615 (before singleton drop) | county + year | state; MDE = 2.8 × SE / within SD | appendix |
| B5 | Control-set sweep | 7 outcomes | T1, T3, T4, E2 | 84 sets per cell: cumulative 0-14, each alone, drop one of the 8, drop one of the 14 | 2,352 regressions; with the 8: = A2; on common-14 sample 33,294 / 21,459 / 6,854 / 14,777 | county + year | state | robustness |
| B6 | Mechanical channel | child poverty, income, unemployment (each a control) | T1, T3, T4, E2 | the other 7 controls | 59,917 | county + year | state | diagnostic |
| B7 | HonestDiD (Rambachan-Roth) | 7 outcomes | E2 and E3 event studies, ±8 | the 8 | expansion 35,918 / 21,554 / 12,773 / 24,698; entry 29,752 / 17,967 / 9,356 / 20,881 | county + year | state; relative magnitudes M̄ 0-2 and smoothness bounds for e=0 and average of e=0..4 | robustness (run 2026-10-22) |
| B8 | Control-group weights | — | E2 | the 8 | counties 2,453 / 2,300 / 1,084 / 1,981 | county + year | no SEs (weights and counts) | diagnostic; files only under old tag `4p-controls` |

---

## 7. Inference checks — `script4c-inference.py`

| # | Regression | Treatment | Controls | N | FE | Inference | Status |
|---|---|---|---|---|---|---|---|
| C1 | Wild cluster bootstrap | T1, T3, T4, E2 on Poor MH days and FMD (8 tests) | the 8 (+ log_pop T4) | 35,918 / 21,554 | county + year | wild cluster bootstrap-t, Webb weights, 9,999 draws, seed 20261022; Holm over 8; Romano-Wolf within outcome; Benjamini-Hochberg over 28 (all outcomes) | reported inference robustness (2026-10-25) |
| C2 | Permutation test | E2 and E3, 7 outcomes | the 8 | counties: expansion 2,453 / 2,300 / 1,084 / 1,981 (treated 283 / 146 / 242 / 206); entry 2,158 / 2,077 / 854 / 1,739 (165 / 95 / 100 / 107) | county + year | treatment years reshuffled among treated counties within state, 2,000 draws | robustness (2026-10-24) |
| C3 | Power simulation (D-87, draft) | E2, FMD | the 8 | 21,554; 146 switchers | county + year | 1,000 placebo draws, two schemes | diagnostic; files under old tag `4m-power` (2026-12-06) |

---

## 8. Estimator triangulation — `script4d-triangulation.py` (D-45, D-46, D-57; 2026-12-21)

Large dairy. One shared usable sample per design and outcome. Controls: the 8 in every estimator.

**N (usable sample):** first expansion 32,034 / 18,218 / 11,683 / 22,186 (counties 2,453 / 2,300 / 1,084 / 1,981; treated 283 / 146 / 242 / 206); first entry 28,199 / 16,499 / 8,646 / 19,252 (counties 2,158 / 2,077 / 854 / 1,739; treated 165 / 95 / 100 / 107).

| # | Estimator | Treatment | FE | SEs | Notes |
|---|---|---|---|---|---|
| D1 | Callaway-Sant'Anna (benchmark) | E2, E3 | none | bootstrap 300 | as A6 |
| D2 | TWFE static | E2, E3 | county + year | state | on the usable sample (differs from A2 N) |
| D3 | Sun-Abraham | E2, E3 | county + year (saturated cohort × event time) | state | |
| D4 | Imputation (did2s, Gardner) | E2, E3 | county + year first stage | state | drops counties with fewer than 2 untreated years (Poor MH days 2,433 counties) |
| D5 | de Chaisemartin-D'Haultfœuille | E2, E3 | package internal | state | 9 effects, 7 placebos |
| D6 | Stacked DiD | E2, E3 | county×stack + year×stack | state | stacked N not stored |
| D7 | Treatment-by-model: TWFE | T1, T3, T4 | county + year | state | = A2 cells |
| D8 | Treatment-by-model: dCDH | T1, T3, T4 | package | state | T4 has **no controls** (package fails with them, D-46) |

LP-DiD switched off (D-57). Agreement rule: an estimator agrees if it has the same sign as CS and lies inside the CS 95% interval.

---

## 9. Spatial checks — `script4g-spillovers.py` (D-58 to D-60)

Run for large dairy and for 11 other type × size variants (beef, cattle, hogs, chickens, all CAFOs × large / all sizes, plus dairy all sizes); file suffix `__<type>_<size>`. Counties without a map outline (15) are dropped from every 4g result.

| # | Regression | Treatment | Controls | N (large dairy) | FE | SEs / inference | Run |
|---|---|---|---|---|---|---|---|
| G1 | Moran's I of A2 residuals and of raw outcome, by year | E2 (residual model) | the 8 | counties per year: 2,129-2,644 / 2,638-2,644 / 396-699 / 751-1,853 | county + year (residual model) | permutation, 499 draws; weights: within 100 km, same commuting zone | 2026-10-30 |
| G2 | Donut | E2, E3 (TWFE and CS); T1, T3, T4 (TWFE) | the 8 | counties only: e.g. Poor MH days E2 2,451 / 1,999 / 1,191 at 0 / 50 / 100 km | county + year | state; CS bootstrap 300 | 2026-12-21 |
| G3 | Conley spatial SEs on A2 | T1, T3, T4, E2 | the 8 | 35,922 / 21,565 / 12,021 / 23,615 (singletons kept) | county + year | Conley, Bartlett kernel, 100 / 250 / 500 km within year + within-county serial | 2026-10-29 |
| G4 | Division × year FE | T1, T3, T4, E2 | the 8 | 35,906 / 21,542 / 11,850 / 23,357 | county + Census division × year | state | 2026-10-29 |
| G5 | Spatial Durbin (balanced panel) | T1, T3, T4, E2 | the 8 | counties × years: 2,062 × 14 / 2,615 × 8 / 220 × 19 / 499 × 19 (crime 2002-2020) | county + year (within transform) | Hessian; effects by 2,000 simulations; Poor MH days and FMD also state-block wild bootstrap 499 | 2026-10-30 |
| G6 | CS pre-trends | E2, E3 | the 8 | as D1 | none | bootstrap 300; count of significant leads | 2026-12-21; dairy, cattle, all CAFOs (large) |

Every `__fsis_slaughter` file (2026-10-30) used the old 2017-2023 FSIS rule and is **not citable** (D-84).

---

## 10. Residual spatial dependence — `script4h-gp.py` + `R/nnrcm_fit.R` (D-61; 2026-11-22)

Not a treatment regression. First stage: A2 with E2 (the 8 controls, county + year FE); its residuals and the raw outcomes are fitted year by year with a nearest-neighbour Gaussian process (Matérn, 10 neighbours). Counties per national fit: 2,159-2,666 / 2,665-2,666 / 468-754 / 763-1,878; 825 fits, 91 did not converge.

---

## 11. Slaughterhouses — `script4k-fsis.py` (D-84 to D-89)

Treatment S (slaughterhouse presence), window 2010-2023: Poor MH days 2010-23, FMD 2016-23, despair 2010-20, crime 2010-21. Controls: the 8 unless stated. None of these is in the reported set.

| # | Regression | Equation | N | FE | SEs / inference | Status |
|---|---|---|---|---|---|---|
| K1 | Presence, county FE | y = b·S + X'g + FE | 35,918 / 21,554 / 7,500 / 15,936; switchers 583 / 294 / 213 / 260 | county + year | state; Holm over 7; MDE | exploratory (2026-12-04) |
| K2 | Presence, year FE only | same | 35,934 / 21,577 / 7,672 / 16,212 | year | state; Holm 7 | exploratory |
| K3 | Presence, state FE (shown in the deck) | same | 35,934 / 21,577 / 7,672 / 16,212 | state + year | state; Holm 7 | exploratory |
| K4a | K3 with Conley SEs | same | 35,922 / 21,565 / 7,672 / 16,212 | state + year | Conley 100 / 250 / 500 km | exploratory |
| K4b | K3, donut | never-plant counties within 50 / 100 km of a plant dropped | 50 km: 22,332 / 12,147 / 5,586 / 9,470; 100 km: 16,467 / 8,170 / 4,795 / 6,441 | state + year | state | exploratory |
| K4c | K3 + spatial lag of S | + share of counties within 100 km with a plant | 35,277 / 21,183 / 7,454 / 16,149 | state + year | state | exploratory |
| K5 | Spatial Durbin | y = ρWy + bS + θWS + X'g + FE, balanced panel | 28,868 / 20,920 / 3,575 / 8,998 (crime 2010-2020) | state + year | state-block wild bootstrap 499 | exploratory |
| K6 | Migrant controls (D-85, draft) | K3 with 7 control variants (English proficiency; 2000 % Hispanic × year; 2000 % foreign born × year) | 33,134 / 21,374 / 6,871 / 14,954 (2011-2023) | state + year | state; joint F tests | draft |
| K7 | S × CAFO count (D-86, draft) | y = b1·S + b2·log(1+C) + b3·S×log(1+C) + X'g + FE; C = any CAFO, large CAFO, large dairy, large beef | as K3 | state + year | state; Holm 7 within measure | draft |
| K8 | S × baseline CAFO count (D-89) | y = b1·S + b3·S×log(1+C at 2007 or 2012) + X'g + FE | 35,754 / 21,415 / 7,496 / 15,869 | county + year | state; Holm 7; joint test of 3 leads of S and of S×C | exploratory |

**Dropped** (D-84, 2026-12-04): slaughterhouse entry and exit designs and their variants (old tags `4a-fsis`, `4k-fsis-large`, `4l-fsis-cz`, `4m-fsis-clean`, `4n-fsis-ctrl`). Superseded: `4g-interaction` (2017-2023 rule).

---

## 12. Inconsistencies found while compiling (no action taken)

1. **Outputs older than today's fixes.** 4b, 4c, 4h and the 4g Moran, Conley, division and Durbin files are from October/November runs. Their inputs are reported unchanged and none uses the Callaway-Sant'Anna bootstrap, but they predate the 2026-12-04 panel label.
2. **The Romano-Wolf file** (5d) carries a column of "stored" CS SEs from before the D-93 fix; its own bootstrap SEs are correct.
3. **B2a first-entry event study** uses the full panel, not the clean-controls sample used by B7 HonestDiD and C2 permutation, so the first-entry pre-trend tests are not on the same sample.
4. **Crime end year** is 2021 in most sections but 2020 in the spatial Durbin models (G5, K5).
5. **A4 counts any FSIS site**, while every `script4k` regression counts sites that slaughter (D-94 leaves this open).
6. **K8 lead test** jointly tests 6 coefficients (3 leads of S and 3 of S × C); D-89's text describes 3.
7. **Not stored anywhere:** stacked DiD N, dCDH switcher counts for E2/E3, donut county-years, county-years in CS files, B1 N.
8. **did2s crime estimates** differ from the October file in the fifth digit (cause not traced; D-93 addendum).
