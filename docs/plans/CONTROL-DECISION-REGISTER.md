# Control variable decision register
**Living document — every include/exclude decision, with its justification.**
Started 2026-09-21. Update whenever a control enters or leaves a specification.

Purpose: each inclusion and exclusion must be defensible to a referee. This file is
the record. Cite the decision ID in the paper's data appendix.

---

## CURRENTLY INCLUDED — `CONTROL_PRETREAT` (18 as of 2026-09-27)

| # | Variable | v-code | Why included | Risk flags |
|---|---|---|---|---|
| 1 | `%_65_and_older` | v053 | Age structure predicts both agricultural land use and mental-health reporting. Predetermined. | pre-trend flat |
| 2 | `%_asian` | v081 | Predetermined demographic composition. | near-zero in non-metro; adds little |
| 3 | `%_below_18_years_of_age` | v052 | Age structure. Predetermined. | pre-trend flat |
| 4 | `%_female` | v057 | Predetermined. | pre-trend flat |
| 5 | `%_hispanic` | v056 | Strong confounder for agricultural county composition. | labelled mediator on labour-recruitment grounds, but pre-trend is FLAT (0.006 SD) — the mediation concern is not supported by the data |
| 6 | `%_native_hawaiian/other_pacific_islander` | v080 | Predetermined. | negligible in non-metro; adds little |
| 7 | `%_not_proficient_in_english_per100k` | v059 | Tracks immigrant labour composition. | labelled mediator; pre-trend FLAT |
| 9 | `access_to_healthy_foods_per100k` | v030→v083 | Food environment. | **MEASURE BREAK** v030→v083 at release 2013 — two different measures spliced. See D-05 |
| 10 | `adult_obesity_per100k` | v011 | Health stock, slow-moving. | pre-trend flat |
| 11 | `adult_smoking_per100k` | v009/v095 | Behavioural health stock. | labelled COLLIDER; FAILS pre-trend (2 sig); also a one-year code blip in 2011. See D-04 |
| 12 | `children_in_poverty_per100k` | v024 | Local economic conditions. | mediator; pre-trend flat; lag −2 confirmed |
| 13 | `children_in_single-parent_households_per100k` | v082 | Family structure, slow-moving. | FAILS pre-trend (2 sig) despite confounder label |
| 14 | `driving_alone_to_work_per100k` | v067 | Commuting pattern, proxies labour-market geography. | labelled confounder but 4 SIGNIFICANT POST coefficients — empirically a mediator |
| 15 | `median_household_income` | v063 | Income level drives both CAFO siting and mental health. | BOTH confounder and mediator: 2 sig pre AND 3 sig post, rising to +0.13 SD by t+6. Lag −2 confirmed |
| 16 | `some_college_per100k` | v069 | Education stock, predetermined. | 1 sig post |
| 17 | `teen_births_per100k` | v014 | Social conditions. | labelled COLLIDER; 4 sig pre AND 4 sig post. See D-04 |
| 18 | `unemployment_per100k` | v023 | Local labour market. | mediator; pre-trend flat; lag −2 confirmed |
| 19 | `uninsured_adults_per100k` | v003 | Healthcare access. | labelled mediator but signature is confounder (2 pre, 1 post) |

---

## EXCLUDED — with reasons

### D-01 · Excluded as plausible MEDIATORS (7) — `CONTROL_MEDIATORS`
`poor_physical_health_days`, `premature_death`, `preventable_hospital_stays`,
`low_birthweight_per100k`, `diabetes_prevalence_per100k`,
`physical_inactivity_per100k`, `poor_or_fair_health_per100k`

**Why:** all are health outcomes a CAFO could plausibly move. Conditioning on a mediator
blocks part of the causal path and biases toward zero.
**Retained in** `CONTROL_COMPREHENSIVE` (26) so the two can be compared as a robustness arm.
**Caveat on this reasoning:** the treatment explains <1% of within-county variation in the
full control set (treatment VIF 1.010, R² 0.0096), so the mediation channel is empirically
weak. This exclusion is precautionary, not evidence-driven.

### D-02 · Excluded on COVERAGE (<92% on outcome rows) (6)
`income_inequality` (73.0%), `social_associations` (66.1%),
`%_non-hispanic_african_american` (63.0%), `air_pollution_particulate_matter` (78.0%),
`mental_health_providers` (79.1%), `primary_care_physicians` (89.1%)

**Why:** listwise deletion. The legacy 25-variable set cut the Poor MH Days sample from
~34,000 rows / 284 switching counties to ~10,500 / 96 — two-thirds of the identifying
variation — for covariates county FE largely absorbs anyway.

### D-03 · REMOVED — `%_rural`  (decided 2026-09-27)
**Why:** 93.7% of county-year values are identical to the prior year (decennial census,
carried forward; median 2 distinct values per county across 13 years). Within-county SD is
7.5% of raw SD, so county FE absorbs ~92.5% of it and it contributes almost nothing to beta.
**Additional:** the sample is filtered on NCHS codes 3–6 (`non_large_metro`), which INCLUDES
530 metropolitan counties (326 medium metro, 204 small metro = 18.6%). `%_rural` is a
different concept — population share in census-defined rural blocks — so it is not a
consistency check on the filter either.
**Status:** agreed in principle 2026-09-21, not yet removed.

### D-04 · CANDIDATES FOR REMOVAL — the two COLLIDERS (decision pending)
`adult_smoking_per100k`, `teen_births_per100k`
**Why:** both are plausibly caused by treatment AND by the outcome; conditioning on a
collider induces spurious association. Both also FAIL the covariate pre-trend test.
**Counter-argument that must be recorded:** `adult_smoking` has a measure-code break
(v009→v095→v009 around 2011), which would produce a spurious pre-trend on its own. So its
failed pre-trend is not independent evidence. Decide on the causal argument, not the test.

### D-05 · DROP `access_to_healthy_foods` — decided 2026-09-21
Three independent reasons:
1. **Measure break**: v030 (releases 2010–2012) → v083 (2013+) are different CHR measures
   merged into one column. Pre-2013 and post-2013 values are not the same quantity.
2. **No annual source exists.** Confirmed against the USDA Food Access Research Atlas
   download page — published roughly every 5 years only. The 2025 CHR release uses 2019 data
   (a 6-year lag).
3. **Its within-county variation is almost certainly artificial.** It has the HIGHEST
   within-SD share of any control (0.898) despite coming from an irregularly-published
   source. A variable updated every 5 years cannot legitimately be the most
   annually-variable control in the set — that movement is the v030/v083 splice.

---

## STANDING DATA-INTEGRITY ISSUE AFFECTING ALL OF THE ABOVE
CHR variables are dated by RELEASE year, not data year. Confirmed lags: −2 for
`median_household_income`, `children_in_poverty`, `unemployment`; −3 for
`poor_mental_health_days`. See `2026-09-21_CHR-YEAR-MISALIGNMENT.md`. Until the panel is
re-dated, every control is misaligned with treatment, and the outcome is misaligned with
the controls by one further year.

---

## OUTCOME DECISIONS

### D-06 · DROP `violent_crime` (CHR v043) as an outcome — agreed 2026-09-21
**Why:** CHR pools it across multiple years — 46.7% of county-year values are identical to
the prior year — so it cannot support annual event-study timing. Also release-year dated,
and discontinued after the 2022 release.
**Consequence:** the UCR violent-crime definition (homicide + rape + robbery + aggravated
assault) cannot be reconstructed from the panel, because ROBBERY is not present in the
NIBRS block. Check the raw UCR files before accepting this limitation.

### D-07 · RENAME / re-scope the NIBRS outcomes — DONE 2026-09-21
- `crime_assault` renamed to **`assault_total_per100k`**, labelled "Assault, all severities".
  It is 79% simple assault, which UCR excludes from violent crime, so it must never be
  presented as a violent-crime measure.
- `aggravated_assault_per100k` promoted to its own outcome **`crime_agg_assault`**
  ("Aggravated Assault") — the largest genuine UCR violent offence available, annually
  dated, no pooling.
- New **`violence_index_partial`** ("Violence index (partial)") = aggravated assault +
  rape + intimidation. Explicitly NON-UCR. Mean 85.6 per 100k.

### D-08 · CORRECTION — what `total_incidents_per100k` actually is
I previously described it as "all NIBRS incidents including property crime". **That was
wrong.** `script0d` sums a CURATED list of 12 offence types chosen with the research team:
aggravated assault, simple assault, intimidation, rape, statutory rape, incest, fondling,
sexual assault with an object, kidnapping/abduction, DUI, and two human-trafficking codes.
Property and drug offences are NOT included. It is dominated by assault — simple assault
alone is 68% of it; simple + aggravated is 86%. Renamed in the outcome list to
"NIBRS curated total" so the label does not overstate its scope. It remains close to a
rescaling of `assault_total_per100k` and adds little independent information.

### D-09 · MAJOR CAVEAT — the NIBRS data are ARRESTS, not offences
The raw files are `nibrs_arrestee_segment_YYYY.csv`. Every NIBRS variable in the panel is
an **arrest** count, not an offence known to police. Arrest rates confound crime incidence
with policing intensity, staffing and clearance. Published crime rates are offence-based
and are therefore **not comparable** to these. This must be stated wherever the crime
outcomes are reported. Not previously flagged anywhere.

### D-10 · ROBBERY is available but not extracted (decision pending)
Robbery IS present in the raw `nibrs_arrestee_segment` files already in the repo
(29,310 arrests in 2021 alone; 64 distinct offence codes are available). It is absent from
the panel only because `script0d`'s `crime_cols` list does not select it. Adding it would
complete three of the four UCR violent components (aggravated assault, rape, robbery —
homicide would still be missing from NIBRS). **Requires re-running stage 0**, which
regenerates the panel. Not done.


---

# OUTCOME SET — FINAL (decided 2026-09-21)

**Seven outcomes, all run separately as Y_it. No composites dropped.**

| # | Label | Variable | Coverage | Years |
|---|---|---|---|---|
| 1 | Poor MH Days | `poor_mental_health_days` | 54.7% | 2010–2023 |
| 2 | Frequent Mental Distress | `frequent_mental_distress_per100k` | 32.9% | 2016–2023 |
| 3 | Deaths of Despair | `crude_rate_from_census_pop` | 19.8% | 2000–2020 |
| 4 | Aggravated Assault | `crime_agg_assault` | 38.1% | 2000–2021 |
| 5 | Assault, all severities | `assault_total_per100k` | 38.1% | 2000–2021 |
| 6 | Violence index (partial) | `violence_index_partial` | 38.1% | 2000–2021 |
| 7 | NIBRS curated total | `total_incidents_per100k` | 38.1% | 2000–2021 |

### D-11 · KEEP all four crime outcomes — decided 2026-09-21
I recommended dropping the composites (`assault_total`, `violence_index_partial`,
`total_incidents`) on redundancy grounds and replacing them with simple assault and
intimidation as separate components. **Team decision: keep all four and run them
separately.** Rationale: reporting every measure is more transparent than pre-selecting,
and the reader can see for themselves which move together.

**Redundancy must be disclosed when reporting, not used to drop:**
- `assault_total_per100k` vs `total_incidents_per100k`: **r = 0.989** (raw). These are
  close to the same variable; do not present them as independent corroboration.
- `violence_index_partial` vs `crime_agg_assault`: **r = 0.916** (raw). The index is 67%
  aggravated assault by construction.
- Within-county (what the FE estimator uses), the underlying components are genuinely
  distinct: aggravated vs simple assault r = 0.372, aggravated vs intimidation r = 0.264,
  simple vs intimidation r = 0.317.

**Not added** (were offered as replacements, not taken): `simple_assault_per100k` and
`intimidation_per100k` as standalone outcomes.
**Excluded as too sparse**: `rape_per100k` (44.6% non-zero), `driving_under_the_influence`
(32.0% non-zero).

### Standing caveats on all four crime outcomes
- **D-09**: these are ARREST counts (`nibrs_arrestee_segment`), not offences known to
  police. Confounds crime with policing intensity. Not comparable to published UCR rates.
- NIBRS coverage rises from 21% of counties (2000) to 70% (2021); **76.4% of counties
  switch in and out of reporting** and only 43 report every year. No county-year ever
  reports zero, so "missing" and "no crime" are indistinguishable.
- Despite that, 45.3% of treated counties are observable both pre- and post-treatment in
  the crime sample, against 49.7% for Poor MH Days — comparable, not disqualifying.
- Crime data ends 2021, so the 2022 entry cohort contributes no post-period.


---

# SOURCE TIERING — decided 2026-09-21

Following the CHR 2025 "Select and additional measures, data sources and years" PDF.
Every control is now assigned to a tier that determines how it may be used and reported.

### TIER A · Re-source at true annual data year (9 variables) — TO DO
The underlying source IS annual AND IS published for every county regardless of population.
CHR's lag here is an avoidable error.

| Variable | Correct source | CHR lag (2025 release) |
|---|---|---|
| `median_household_income` | SAIPE | −2 |
| `children_in_poverty_per100k` | SAIPE | −2 |
| `unemployment_per100k` | BLS LAUS | −2 |
| `uninsured_adults_per100k` | SAHIE | −3 |
| `%_65_and_older` | Census PEP | −2 |
| `%_female` | Census PEP | −2 |
| `%_hispanic` | Census PEP | −2 |
| `%_asian` | Census PEP | −2 |
| `%_below_18_years_of_age` | Census PEP | −2 |
| `%_native_hawaiian/other_pacific_islander` | Census PEP | −2 |

(That is 10 rows; the 6 demographics come from one PEP pull.)

### TIER B · Keep as ACS 5-year estimates (4 variables) — KEEP, with restrictions
`some_college_per100k`, `driving_alone_to_work_per100k`,
`%_not_proficient_in_english_per100k`, `children_in_single-parent_households_per100k`,
**`teen_births_per100k`** (CHR pooled 7-year — added to this tier 2026-09-21)

**No annual alternative exists.** ACS 1-year estimates are published only for areas with
population ≥ 65,000, and **80.4% of our counties fall below that** (median county
population 21,568). The 5-year estimate is the correct and only data.

**RESTRICTIONS — these must be observed:**
- Report them explicitly as 5-year rolling estimates, not annual values.
- **Do NOT test or interpret pre-trends on these variables.** Consecutive releases share
  four of five years of underlying data, so the series is mechanically smoothed and cannot
  show a differential trend regardless of the truth.
- **This invalidates my earlier covariate pre-trend result for `driving_alone_to_work`**
  (4 significant post-treatment coefficients, read as a mediator signature). That reading
  is unsafe for a 5-year rolling estimate and is withdrawn.
- Their within-SD share (0.31–0.49) reflects the rolling window sliding forward, not real
  annual change.

### TIER C · Drop
- `%_rural` — decennial only, within-SD share 0.069, and the sample is NCHS 3–6
  (non-large-metro), not rural, so it is not a consistency check either. See D-03.
- `access_to_healthy_foods_per100k` — see D-05.

### D-12 · `teen_births_per100k` — no better source exists
CHR pools NCHS Natality over 7 years (2017–2023 in the 2025 release). Alternatives assessed:
- **CDC WONDER Natality, annual**: county teen births fall below CDC's <10 suppression
  threshold in an estimated **48.6%** of our counties, and below the <20 "unreliable" flag
  in **70.1%**. For scale, Deaths of Despair — which already lives under this rule — has
  only 22.6% coverage. Annual sourcing would cost roughly half the sample.
- **Restricted-use NCHS natality files**: full counts, but require a data use agreement.
  Out of scope.

**DECIDED 2026-09-21: KEEP the CHR pooled measure.** It moves to TIER B — usable as a
control, but it **cannot be assessed for pre-trends**, for the same reason as the four ACS
5-year measures: the series is pooled/smoothed and cannot show a differential trend
regardless of the truth.

**NCHS annual alternative assessed and rejected** (data.cdc.gov `3h58-x6cd`, hierarchical
Bayesian space-time model, county-level, 2003–2020, no suppression). Three reasons:
1. **It ends in 2020.** Our outcomes run to 2023 (mental health) and 2021 (crime).
   Swapping costs 6,289 rows and 78 switching counties on Poor MH Days, and 6,640 rows /
   135 switchers on Frequent Mental Distress. Coverage within 2003–2020 is better
   (99.7% vs 57.4%) but the endpoint more than cancels it.
2. **It is MORE smoothed than the measure it would replace.** AR(1) of within-county
   deviations: NCHS +0.984 vs CHR pooled +0.953. Bayesian borrowing across years makes a
   nominally annual series behave more smoothly than a 7-year pooled average.
3. **Spatial borrowing is a specific hazard for this design.** The model borrows strength
   from NEIGHBOURING counties. Dairy CAFO counties cluster geographically, so treated and
   control counties would borrow from each other, attenuating the very contrast being
   estimated.

`teen_births` remains independently flagged as a COLLIDER under D-04. That question is
separate from sourcing and is still open.

---

## COVARIATE-PATH STABILITY (script4b → script4c)

### D-13 · The covariate sequence is a SAMPLE experiment after step 8, not a confounding experiment
**Established 2026-09-27.** Source: `Data/output/tables/script4c/2026-09-27_path_stability.csv`
(56 paths = 4 treatments × 7 outcomes × 2 FE specs, built from the 840 regressions in
`script4b/2026-09-23_covariate_sequence.csv`). Headline vcov = county-clustered.

`COVARIATE_ORDER` puts the eight full-coverage covariates first, so **through step 8 the
sample is intact**. Step 9 adds SAHIE (2008 start) and steps 12–14 add the ACS 5-year
block; by step 14 the panel has lost a **median 35.7% of rows (max 42.0%)**.

Decomposing where β actually moves:

| | median \|move\| |
|---|---|
| step 0 → step 8 (sample intact) | **13.8%** |
| step 8 → step 14 (sample falls) | **22.8%** |

Of the 32 paths that move more than 25% in total, **11 are stable through step 8 and only
break afterwards**. For those, the movement is a statement about *which counties remain*,
not about confounding.

**Consequence:** step-8 and step-14 estimates answer different questions and must be
reported as two columns, never as one path. A covariate entering after step 8 cannot be
credited with "controlling for" anything until the same regression is re-run on the
step-14 subsample with the step-8 covariate set (not yet built — see D-15).

### D-14 · Deaths of Despair is not usable as a headline outcome
**Established 2026-09-27.** Most fragile outcome by a wide margin: median \|total change\|
**109.0%**, both of the study's two sign flips, 75% of its paths fragile.

| Treatment | β step 0 | β step 8 | β step 14 | move to step 8 | total move |
|---|---|---|---|---|---|
| T1 | −0.343 | −0.360 | −0.867 | **−5.1%** | −153% |
| T4 | −0.292 | −0.333 | −1.112 | **−14.0%** | −280% |
| T2 | +0.018 | +0.009 | −0.034 | −52.7% | −287% (sign flip) |
| T3 | +0.416 | +0.094 | −1.325 | −77.4% | −418% (sign flip) |

For T1 and T4 the coefficient is **essentially flat through step 8** and then triples or
quadruples once the sample drops. Both "gain significance" over the path. That is the
signature of a subsample effect, not of confounder adjustment.

This compounds a known limitation: Deaths of Despair has only **22.6% county coverage**
(CDC suppression at counts <10, see D-12), so the step-14 subsample is a small, selected,
and systematically larger-county group.

**DECIDED: Deaths of Despair is reported as exploratory only.** It does not carry a
headline claim and any result for it is shown with the full step-0 / step-8 / step-14
path attached, not as a point estimate. Assault (all severities) is the most stable
outcome (median 18.3%, 12.5% fragile) and Poor MH Days remains the headline (D-16).

### D-15 · OPEN — sample-vs-covariate decomposition not yet built
The step-8/step-14 comparison confounds two changes at once. The clean test re-runs the
**step-8 covariate set on the step-14 subsample**: any remaining gap between that and the
step-8 full-sample estimate is pure sample composition. Not yet run.

### D-16 · Pre-committed specification = step 8
**DECIDED 2026-09-27.** The reported specification is the **eight full-coverage covariates**
(`COVARIATE_ORDER[:8]`), county + year FE, county-clustered SEs. Reasons:
1. The sample is intact (N ≈ 65,578, no truncation of the 2008-pre window).
2. All eight are annually measured and can be tested for pre-trends. The step 9–14 block
   cannot be (ACS 5-year rolling, SAHIE start date) — see D-12 and the TIER B note.
3. It is fixed in advance of seeing the stability table, which is what keeps the reported
   p-values valid. Step 14 is reported alongside as a robustness column, not as a choice.

**This is a pre-commitment, not a selection.** script4c must never be used to pick the
reported step; it exists to disclose how much the answer moves.

### D-03 CLOSED · `%_rural` removed 2026-09-27
Removed from `CONTROL_COMPREHENSIVE` in `script4_treatment.py`. It had already been absent
from `COVARIATE_ORDER` and documented in `COVARIATE_EXCLUDED`, so the two definitions of the
control pool disagreed. They now agree.

`CONTROL_COMPREHENSIVE` 26 → **25**; `CONTROL_PRETREAT` (derived) 19 → **18**.

No re-run of script4b/4c is required — `%_rural` was never in `COVARIATE_ORDER`, so the 840
regressions are unaffected. The stale scripts that DO use `CONTROL_PRETREAT` (4a, 4f, 4i, 4j)
will pick up the change when re-run.

---

## MODEL A3 — dairy conditional on other large CAFO presence

### D-17 · T6 retired; the conditioning is a MODEL, not a treatment
**Decided 2026-09-28.** T6 ("log(1+large dairy) given the baseline number of SMALL dairy
CAFOs") is removed from `script4_treatment.py`. Two separate decisions closed it:
1. The conditioning we want is on **other CAFO TYPES**, not small dairy. That is a
   conditioning set applied to T1–T4, not a fifth treatment. It is now model **A3**.
2. **Small-dairy conditioning is dropped entirely** — the consolidation question is not
   being pursued.

`CORE_TREATMENTS` is now exactly T1–T4, with no gaps and no unrun members.

### D-18 · A3 conditions on PRESENCE, DISAGGREGATED, and excludes beef
**Decided 2026-09-28.** Pool = `any_lg_cattle`, `any_lg_hogs`, `any_lg_chickens`.

- **Presence, not counts.** A binary indicator means the same thing against a binary (T1),
  count (T2), per-capita (T3) or logged (T4) treatment. A count control against a binary
  treatment would change what the coefficient reads as.
- **Disaggregated, never a pooled "any other large CAFO."** On the 09-23 panel, **0 counties**
  have a large dairy and no other large CAFO (14 county-years, 4 counties, all of which have
  other CAFOs in other years). A pooled indicator has no counterfactual cell and only 39 of
  759 dairy counties ever switch it. By type it is thin but estimable — switchers among
  dairy-ever counties: hogs 119, chickens 79, cattle 58.
- **`cafo_beef_large` excluded.** Strict subset of `cafo_cattle_large`: `beef>0 & cattle==0`
  in **0.0%** of rows, `cattle>0 & beef==0` in 31.2%. Entering both double-counts the same
  operations. *Reverses if the substantive interest is beef feedlots specifically.*

### D-19 · A3 RESULT — the within estimate is not "any CAFO"
**Run 2026-09-28**, `script4l-a3-horserace.py`, 448 regressions (4 × 7 × 2 × 8 subsets),
zero failures, covariates held at the D-16 step-8 set. Output:
`Data/output/tables/script4l/2026-09-28_A3_horserace.csv`.

**The prediction was registered in the script before the run**: within-county correlation
between dairy presence and the three indicators is +0.084 / −0.001 / −0.024, so A2 should
barely move; levels correlations are +0.277 / +0.117 / +0.176, so A1 should move.

| | median \|move\| vs unconditioned | max |
|---|---|---|
| **A2 within** | **3.03%** | 13.63% |
| **A1 pooled** | 18.02% | 454.50% |

**A2 confirmed the prediction.** Conditioning on all three other animal types moves the
dairy coefficient by a median 3% and never more than 14%. This is the substantive finding:
**the within-county dairy estimate is not picking up "this county has a large CAFO."**

Three checks that the A2 null is real and not an artifact:
- **Not a sample effect.** N 22,137 → 21,968; switchers unchanged at 286.
- **Not dead controls.** The conditioning coefficients are themselves non-trivial
  (median β: cattle −0.159, hogs −1.626, chickens −1.806).
- **Not collinearity.** Max VIF 3.35 across all 448.

**The A1 movement is not a real reversal.** All 12 A1 specs moving >25% are
**insignificant after conditioning** (p = 0.20–0.73), and the two "sign flips" (T1 and T4
on Poor MH Days) are near-zero coefficients crossing zero with p = 0.40 and p = 0.67. The
454% and 411% figures are small-denominator artifacts (β goes −0.0045 → +0.0140), not
evidence of a dairy effect being explained away. **Percentage change is the wrong statistic
when the reference β is indistinguishable from zero**, and these should be reported as
levels with CIs, not as percentages.

Of the single types, **cattle** moves β most under A2 (median \|move\| 2.13%), hogs least
(0.44%) — consistent with cattle being the only one with meaningful within-county
co-movement (+0.084).

### D-20 · A3 is a probe, not a better-identified model
Other-animal presence is **not clearly pre-determined** with respect to dairy. If large
dairy expansion displaces or attracts other livestock, these indicators are post-treatment
and conditioning on them is a bad control. A3 answers *what does the dairy coefficient
contain*; A2 remains the headline specification.

---

## PART A RE-RUN ON THE CORRECTED PANEL (script4a, 2026-09-28)

`script4a-twfe-eventstudy.py` was archived to `z-archive/` and rebuilt as
`script4a-design-estimates.py`. Changes: treatment grid is now CORE T1–T4 (not the legacy 12);
7 outcomes (not 6); headline control set is the **D-16 step-8 pre-committed set**, with
`CONTROL_PRETREAT` (18) reported alongside as a robustness arm; model IDs follow
`2026-09-27_MODEL-NAMING.md` (old A6→A4, A7→A5, A18→A6).

### D-21 · The headline result does NOT survive Callaway–Sant'Anna
**Poor MH Days, T1, county+year FE, step-8 controls:**

| Estimator | β | SE (state) | significant |
|---|---|---|---|
| **A2 TWFE** | **+0.0795** | 0.0360 | **yes** (p = 0.032) |
| **A6 Callaway–Sant'Anna** | **+0.0416** | 0.0263 | **no** (t = 1.58) |

The CS estimate is **roughly half** the TWFE estimate and not distinguishable from zero.
Verdict recorded in the output as *"TWFE-only (likely forbidden comparisons)"*.

Under staggered adoption with heterogeneous effects, TWFE uses already-treated counties as
controls for later-treated ones, and those comparisons can carry negative weights. A6 removes
them by construction. **The gap is the expected signature of that problem.**

This is the single most important result of the re-run and must not be buried: the headline
number is an artifact of the estimator at least in part. It does not mean the effect is zero —
CS is less precise (3 cohorts, 39 cells, unconditional parallel trends) — but the TWFE result
cannot be reported on its own.

Across all 7 outcomes: 1 TWFE-only, 1 CS-only, **5 null in both**.

### D-22 · A4 (dairy × FSIS) is NOT IDENTIFIED for five of seven outcomes
Within-county switchers in the 2017–2023 estimating sample:

| Outcome | N | dairy switchers | interaction switchers |
|---|---|---|---|
| Poor MH Days | 17,989 | 89 | 105 |
| Frequent Mental Distress | 17,989 | 89 | 105 |
| Deaths of Despair | 2,946 | **0** | 7 |
| Aggravated Assault | 7,279 | **0** | 19 |
| Assault, all severities | 7,279 | **0** | 19 |
| Violence index (partial) | 7,279 | **0** | 19 |
| NIBRS curated total | 7,279 | **0** | 19 |

**Zero dairy switchers** means the dairy main effect is fully absorbed by county FE; the
interaction is then identified off 7–19 counties. The coefficients printed for those five
outcomes (e.g. Aggravated Assault β = +8.87, SE = 9.78) are **not interpretable** and must not
be reported as nulls — a null requires power the design does not have here.

**DECIDED: A4 is reported for the two mental-health outcomes only**, flagged exploratory, and
the crime rows are suppressed with this reason stated. The crime outcomes end in 2021, leaving
5 years against an FSIS window that starts in 2017.

### D-23 · Three of four crime outcomes FAIL the event-study pre-trend test
A5, significant pre-period coefficients (p < 0.05, state-clustered):

| Outcome | sig. pre-period coefs |
|---|---|
| Poor MH Days | 0 — flat |
| Frequent Mental Distress | 0 — flat |
| Deaths of Despair | 0 — flat |
| **Aggravated Assault** | **2 — FAILS** |
| **Assault, all severities** | **3 — FAILS** |
| Violence index (partial) | 0 — flat |
| **NIBRS curated total** | **3 — FAILS** |

Counties that later gain a large dairy were already on a different crime trajectory
beforehand. **Those three outcomes cannot be read causally from the event study.** The mental
health outcomes pass.

Note this cuts the other way from D-14: the mental-health outcomes have clean pre-trends but
fail the estimator test (D-21); the crime outcomes fail the pre-trend test.

### D-24 · Collinearity is not a problem anywhere in Part A
119 specs audited. Max VIF **6.54** in levels (`children_in_poverty_per100k`), **2.39**
within-transformed. **Zero specs above 10, zero regressors absorbed by the FE.** The
within-transformed figure is the relevant one for A2. This closes the collinearity question
for the A-series: every instability found so far is about sample, estimator or pre-trends,
never about collinearity.

---

## CORRECTIONS TO THE 2026-09-28 PART A RUN (same day, before any reporting)

### D-25 · SUPERSEDES D-21 · the TWFE-vs-CS table was comparing two different treatments
The first version of the comparison put **A2 on T1** (`tr_e1_lg_bin`, contemporaneous
presence) against **A6 on the cohort definition** (`add_year` = first wave with a positive
change in the large-dairy count, which is binary and **absorbing**). Those are not the same
treatment:

| | T1 presence | CS cohort (`tr_e2_add_absorb`) |
|---|---|---|
| counties ever treated | 759 | 572 |
| switchers | 365 | 572 |
| disagreement | — | 10.6% of rows |

A gap between the two could not be attributed to the estimator, because the treatment moved
too. **The TWFE side is now estimated on `tr_e2_add_absorb`**, so the only thing that changes
between the columns is the estimator. `E2` is added to the grid for this purpose only.

### D-26 · CORRECTED RESULT — CS attenuates the estimate on 5 of 7 outcomes

| Outcome | TWFE β | CS ATT | CS/TWFE | verdict |
|---|---|---|---|---|
| Poor MH Days | 0.1043* | 0.0416 | 0.40 | TWFE-only |
| **Frequent Mental Distress** | 163.15* | **142.93*** | 0.88 | **survives CS** |
| Deaths of Despair | −0.255 | +0.027 | — | null in both |
| Aggravated Assault | 7.54* | 3.05 | 0.40 | TWFE-only |
| Assault, all severities | 35.05* | 14.02 | 0.40 | TWFE-only |
| Violence index (partial) | 8.71* | 6.56 | 0.75 | TWFE-only |
| NIBRS curated total | 36.39* | 17.09 | 0.47 | TWFE-only |

\* significant at 5%, state-clustered.

**Five of seven outcomes are significant under TWFE and lose significance under CS**, with the
CS estimate landing at roughly **40–50% of the TWFE estimate** in four of them. That ratio is
consistent across unrelated outcomes, which is the signature of a systematic estimator
problem (forbidden comparisons) rather than seven separate substantive findings.

**Only Frequent Mental Distress survives** — and its CS estimate rests on just 2 cohorts and
14 cells (the outcome starts in 2016), so it is the least well-powered of the seven. A lone
survivor on the thinnest data is not a result to lead with.

This replaces the earlier reading ("5 null in both"), which was an artifact of the treatment
mismatch in D-25.

### D-27 · T3 (per-capita) manufactures false identifying variation
Found while fixing A4. In the 2017–2021 window the **raw large-dairy count changes in 0
counties** — there is no ag-census wave transition inside it. Yet:

| Treatment | "switchers" 2017–2021 |
|---|---|
| T1 presence | 0 |
| T2 count | 0 |
| T4 log(1+count) | 0 |
| **T3 per 10k** | **603** |

T3 is count ÷ population. Population moves every year in 2,705 counties, so **T3 varies
within county even when no CAFO ever opens or closes.** A coefficient identified off that
variation is a population effect wearing a treatment's name.

**Consequence — NARROWER THAN FIRST WRITTEN (corrected same day).** Measured over the full
panel the contamination is negligible:

| | |
|---|---|
| corr(within-county T3, within-county 1/pop) | **+0.003** |
| counties whose CAFO count never changes | 2,048 of 2,733 (75%) |
| ...of those, counties where T3 still varies | **74** |
| share of all within-county T3 variance from those counties | **1.0%** |

The reason is that most constant-count counties have count = 0, so T3 = 0 and does not drift.
Only counties with a positive, unchanging count drift, and there are 74.

So this is **NOT a panel-wide problem**. It bites in exactly one situation: a window
containing **no ag-census wave transition**, where the raw count cannot change at all and so
100% of T3's apparent variation is population drift. That is precisely the A4 2017–2021 case.
Any short-window or sub-period analysis must therefore check the raw count; the full-panel
A1/A2/S1 results do not need revisiting on this ground.

**Fixed in A4:** the identification test now runs on `cafo_dairy_large` (the numerator), which
catches this for every functional form at once. A4 went from 13 "reportable" specs to **8** —
the five T3 crime/despair rows it had wrongly admitted are now correctly suppressed.

**Not an issue for** the full-panel A1/A2 grid, script4b's 840 regressions, or the 56
stability paths — all span multiple wave transitions, and the 1.0% figure above bounds the
contamination there.

### D-28 · A4 now runs all four treatments
Previously hard-coded to T1, which made it the only Part A model not estimated over the
decided treatment set. Now T1–T4 × 7 outcomes = 28 specs, of which **8 are identified** (four
treatments × the two mental-health outcomes). Deaths of Despair and all four crime outcomes
are suppressed: their year ranges end in 2020/2021, so no wave transition falls inside the
2017–2023 FSIS window.

---

### D-29 · ONE control set. `CONTROL_PRETREAT` dropped as a robustness arm — 2026-09-29
The step-8 set is now the only control set estimated. Reason: **the ten extra members of
`CONTROL_PRETREAT` are each excluded for a stated substantive reason.** Running that set as a
"robustness check" would present known colliders as a legitimate alternative and imply the
exclusions were arbitrary.

**The coverage argument does NOT carry, and should not be used.** On the headline sample
(Poor MH Days + treatment non-missing, 34,199 rows) the joint listwise cost is:

| set | rows kept |
|---|---|
| step-8 | 34,098 (**99.7%**) |
| pretreat-18 | 29,046 (84.9%) |

That is a **15% loss, not the 40% quoted earlier** — the 40% was a median across all seven
outcomes, dominated by the crime outcomes' own coverage. The individual coverage figures
previously cited (53.4% / 57.6% / 65.9%) are **full-panel 2000–2023 figures** and are
misleading for outcomes that begin in 2010 or later; on the MH sample these variables run
93–100%. Two of them cost zero rows.

#### Why each of the ten is out

**Excluded for cause (5):**

| Variable | Reason | Ref |
|---|---|---|
| `adult_smoking_per100k` | **COLLIDER** — responds to distress and to local economic shocks, so caused by both outcome and treatment. Also fails pre-trend (2 sig). | D-04 |
| `teen_births_per100k` | **COLLIDER** — same reasoning. Pooled over 7 years, so untestable anyway. | D-04, D-12 |
| `access_to_healthy_foods_per100k` | **MEASURE BREAK** — v030→v083 spliced at the 2013 release; two different measures in one series. | D-05 |
| `driving_alone_to_work_per100k` | No consistent series across the window (2011–2023 only). | — |
| `%_native_hawaiian/other_pacific_islander` | Negligible in non-metro counties; contributes no usable variation. | — |

**Excluded because pre-trends cannot be tested (5):**

| Variable | Why untestable | Row cost on MH sample |
|---|---|---|
| `some_college_per100k` | ACS 5-year rolling | 2,336 |
| `children_in_single-parent_households_per100k` | ACS 5-year rolling | 2,336 |
| `%_not_proficient_in_english_per100k` | ACS 5-year rolling | 2,336 |
| `adult_obesity_per100k` | BRFSS model-based, 3-year lag — smoothed | **0** |
| `uninsured_adults_per100k` | SAHIE, begins 2008 | **0** |

A rolling or model-smoothed series cannot show a differential pre-trend *regardless of the
truth*, so including it buys adjustment that cannot be validated. The ACS block additionally
shares one window — whichever enters first pays the whole 2,336-row cost and the other two
then look free.

#### Honest weak point
**`uninsured_adults_per100k` has the weakest exclusion case.** SAHIE is genuinely annual, it
begins in 2008 (before the 2010 outcome start, so testable within the window), and it costs
zero rows. Its exclusion rests on a mediator argument — CAFO employment plausibly changes
insurance coverage — which is an argument, not a demonstration. `adult_obesity_per100k` is
similar: the pre-trend objection is sound, but it is also plausibly a mediator, and the two
justifications should not be blurred.

**If challenged on the control set, these two are where the challenge will land.** Worth
running as a named sensitivity (step-8 + uninsured + obesity) rather than leaving it to a
referee. Not yet run.

### D-30 · `script4f` and `script4i` retired — 2026-09-29
**`script4i-cs-covariates.py` → MERGED into `script4a` A6.** The covariate-adjusted
Callaway–Sant'Anna arm now runs beside the unconditional one, on the same cells and the same
bootstrap draws, so the two differ only in the conditioning. The headline TWFE-vs-CS table now
uses the **adjusted** arm, which conditions on the same step-8 set as the TWFE side — the
comparison therefore isolates the estimator instead of confounding it with the control set.
Cells too thin to fit the adjustment fall back to unconditional and are counted in
`n_fallback_cells` (currently **0** everywhere).

**`script4f-core-models.py` → ARCHIVED, nothing salvaged.** It was already **broken**: it
unpacks `CORE_TREATMENTS` as 3-tuples, which raises `ValueError` against the current
str→str dict. Everything it did is replicated: TWFE → A2, event study → A5,
Callaway–Sant'Anna → A6. Its three control sets (19/26/9) are retired under D-29 and its
6-outcome, 3-treatment grid predates D-11 and D-17.

**One thing was lost and is recorded here rather than silently dropped:** 4f defined a
*different cohort per treatment* (`coh_T1` = first year of any presence, `coh_T2` = `add_year`,
`coh_T3` = `entry_year`). `script4a` uses `add_year` only. Whether the CS result is sensitive
to the cohort definition is a legitimate robustness question and is **not currently tested**.

**Downstream:** `script4g-slides.py` and `script4h-result-tables.py` still read
`tables_dir/script4f`. Both are stale and must be repointed when rebuilt.


---

### D-31 · Run 2 (2026-10-12): changes made on the Sept 30 feedback
Recorded retroactively; these changes were made in code on 10-12 without an entry here.
- **A3 (other-animal horse race) dropped.** `script4l-a3-horserace.py` retired to `z-archive/`.
- **Step-8 control set revised** in `script4_treatment`: `%_female` removed, the Asian / AIAN /
  NHPI shares combined into one, `%_black` added. The *pre-commitment logic of D-16 is unchanged*
  (the set is fixed before any coefficient is read), but the membership differs from the set
  that D-16 originally named, so the stability results in `script4b`/`4c` (run 09-23/09-27) were
  computed on the earlier membership.
- **A4** now saves SEs for every term (dairy, FSIS, interaction).
- **A5** also run (a) with 2000 log population × year and (b) with log population as the outcome
  (depopulation placebo).
- **A6** event-time ATTs carry bootstrap SEs (aggregated inside each draw).
- **Added:** A7 LP-DiD (`estimators.lpdid`), Conley spatial SEs on the A2 grid, and
  `script4r-fsis-treatment.py` (slaughterhouses as a treatment in their own right).

### D-32 · Team feedback (2026-10-15): what is REPORTED vs what is ESTIMATED
The team asked for **T1, T3, T4 and E2** (T2 removed), **county FE only**, **state-clustered SEs
only**, **TWFE and Callaway–Sant'Anna (covariate-adjusted) only**, and **no LP-DiD**.

**Decision: these are choices about reporting, not about estimation.** The estimation scripts
still compute everything (T2, A1 state-FE, county and heteroskedastic SEs, CS-unconditional,
LP-DiD, Conley) so no work is lost and the full set stays available as robustness. Implemented
as `REPORT_TREATMENTS / REPORT_FE / REPORT_SE / REPORT_CS_ARM` in `script4_treatment`, read by:
- `script4n` — main tables show the reported set; the rest are written as separate tables
  collected in `_BODY_robustness.tex` (A2 with T2, A1, A4 with T2, both CS arms, LP-DiD, Conley).
- `script4q` — main frames show the reported set; A1 frames go to `BEAMER_FRAMES_robustness.tex`.
- `script4a` — figure F1 shows the reported treatments only.

Treatment IDs are **not renumbered** (T3 and T4 keep their names, so D-27 and earlier output still
refer to the same variable). **Naming:** the team's "E2 (T5)" is `tr_e2_add_absorb`; it is called
**E2** everywhere, because T5 was previously the dropped log-per-capita treatment (2026-09-23).
`script4b`/`4c` are deliberately left as they were (robustness; the step-8 pre-commitment stands).
**T3 is kept at the team's request despite D-27** (per-capita variation partly reflects
population-denominator drift); it should carry that caveat wherever it appears.

### D-33 · CS-unconditional vs CS-adjusted: report the adjusted arm
Answer to the team's question. **Unconditional:** ATT(g,t) is a raw difference of long
differences; parallel trends assumed with no covariates. **Adjusted:** outcome regression on the
step-8 set measured at base period g−1, fitted on clean controls only; parallel trends assumed
*conditional on X*, the same assumption TWFE makes, so the TWFE-vs-CS comparison isolates the
estimator. On the 10-12 run: **0 fallback cells** and the **same sign on all 7 outcomes**;
magnitudes differ (overall ATT, unconditional → adjusted: Poor MH Days 0.042 → 0.039; Frequent
Mental Distress 143 → 51; Deaths of Despair 0.027 → 0.057; Aggravated Assault 3.05 → 2.56;
Assault, all severities 14.0 → 20.6; Violence index 6.6 → 7.3; NIBRS total 17.1 → 26.6).

### D-34 · Missing CAFO count = zero from 2002 on; 2000–01 stay missing — 2026-10-16
**Rule** (in `script4_treatment.load_panel`, no panel rebuild): a blank `cafo_{species}_*` count in
a census-covered year is set to 0. **Why blanks arise:** the panel is every rural county-year
(65,828 rows, not subset to dairy). `script1b` zero-fills a census-year county only when it has no
CAFO row for *any* species (lines 373–383), so a county with a hog row but no dairy row keeps blank
dairy columns. The ag census is exhaustive, so no dairy row means no dairy operations.

**Evidence that these are zeros, not suppression** (dairy, all five census waves):
- The raw NASS operations pulls contain **no "(D)" values at all** (601,720 rows); suppression of
  operations is by omission. "(D)" appears only in head counts.
- A head-count row (number or "(D)") exists for **100%** of counties with milk-cow operations in
  every wave, including 2022 (2,362 of 2,362). The converse holds for the blanks: **none of the
  947 blank census cells has any NASS milk-cow record** (no total, no head-count row).
- 2002–2017: in all 10,110 dairy rows the size bins sum **exactly** to NASS's county total.
- 2022: see D-35.

**2000–01 are not filled.** No census is taken in them in this pipeline; a blank is an unmeasured
year. Filling them would code **158 counties** (266 county-years in the Deaths of Despair sample)
that had a large dairy in 2002 as untreated, then switching on in 2002 — spurious timing.

**Effect on the data:** treatment non-missing rows 55,719 → 60,170; E2-treated counties
572 → 576 (cohorts 2007/2012/2017/2022: 284/142/101/45 → 288/141/102/45); estimating samples
+3.3% to +5.5%; 17,804 `cafo_dairy_*` values recoded. **Effect on the headline A2 estimates**
(T1, T3, T4, E2 × 7 outcomes, county + year FE, step-8, state SE): **0 sign changes, 2 of 28
significance changes** (E2 on Poor MH Days p<0.01 → p<0.05; E2 on Violence index p<0.05 →
p<0.10); T1/T3/T4 coefficients move typically 1–6%, E2 by 1–10%. CS not re-estimated.
**Open:** the logic belongs in `script1b` (species-aware) and should move there at the next panel
rebuild; until then `load_panel` is the single place it is applied.

### D-35 · 2022 verification: NASS totals were never pulled, not unavailable — 2026-10-16
The 2022 raw cache (dated 2026-05-06) predates `script0b`'s total-operations request, and
`script0b` never re-pulls a cached year, so 2022 had bins but no cattle TOTAL rows and was labelled
"dark". Re-pulled with `qa-scripts/pull_2022_cattle_totals.py` (file
`2026-10-16_usda_2022_api_cafo_ops_totals_raw.csv`, 16,432 rows). **Result, 2022:** milk cows
2,362 of 2,362 counties bins = total (national 36,024 on both sides); beef cows 3,053 of 3,053
(622,162); incl. calves 3,060 of 3,060 (732,123); **0 suppressed, 0 bins above total, 0 total-only,
0 bins-only.** A head-count cross-check (bins vs numeric 2022 head counts, 1,512 counties) finds
0 over-counts and 0 under-counts, as in every earlier wave. **2022 is therefore verified and
needs no exception in D-34.** *Not yet done:* `script0b` does not read the new totals file, so a
re-run would label 2022 "dark" again, and `VERIFIED_WAVES` in `script4_treatment` still lists
2002–2017 only.

### D-36 · Species set for overlap and per-species runs — 2026-10-16
**Dairy, beef, hogs, chickens.** `cattle` is excluded as a species: the USDA cattle inventory
contains the dairy and beef herds (dairy without cattle: 0–2 county-years per wave; beef without
cattle: 0), so counting it makes nearly every dairy county look multi-species. `script4s` writes
the descriptives. **Results (census waves 2002–2022, 2002 on, blank = 0):** 27–29% of rural
counties have large CAFOs of 2+ species; of large-dairy counties, 43–48% also have hogs, 41–46%
beef, 14–21% chickens; 633 of 759 counties that ever have a large dairy share a wave with another
species; 884 counties have 2+ species in at least two waves. Dairy alone is the single most common
dairy-containing cell (≈110–150 counties per wave); the 3- and 4-species cells are thin.
**Caveat for E2 by species:** 70–75% of positive changes in large-dairy counts occur while the
county's total dairy operations fall (consolidation); check hogs and beef before interpreting E2.
**Caveat on power:** chickens have large operations in ≈6.5% of county-years; expect CS to be
underpowered there. Joint modelling of species has not been decided.

### D-37 · Credentials removed from code — 2026-10-16
A NASS API key was hard-coded in `script0b` (line 56), `qa-scripts/qa_2017_dta_vs_api.py`,
`z-archive/script0p-usda-2022-api-only.py` and, briefly, `qa-scripts/pull_2022_cattle_totals.py`.
It is in git history (commit `6bdb09f`) and in the pushed commit `c1fa465`. **Removed from the
working files; all four now read `USDA_NASS_API_KEY` from the environment only.** Removing it
from the files does not remove it from history: **the key must be revoked and replaced at NASS.**

### D-38 · Repository hygiene — 2026-10-17
`__pycache__/` (three Python versions), `.spyproject/` and `.DS_Store` files (71 files) were
tracked and are now untracked; Python and editor rules added to `.gitignore`. Remaining packaging
gaps for a public release are listed in `2026-10-17_MODEL-RUN-STATE.md`.

### D-39 · OPEN (drafted 2026-10-22, awaiting decision) · Multiple-testing family and correction
**Finding** (`2026-10-22_ANALYSIS-ASSESSMENT.md`): of the 28 reported A2 cells (T1, T3, T4, E2 × 7
outcomes) 13 are significant at 5% unadjusted, 3 survive Holm or Benjamini–Hochberg; for E2 across the
7 outcomes none survive. **Not decided:** which family is confirmatory. Options to choose from before any
new result is read: (a) Poor MH Days only, with E2 as the single primary test (D-16 already names it the
headline); (b) the two mental-health outcomes × the reported treatments; (c) all 28 cells. Correction
candidates: Holm (family-wise error), Romano–Wolf step-down using the joint bootstrap draws, Benjamini–Hochberg
for exploratory families. Report unadjusted and adjusted values. Plan: `2026-10-22_PLAN_inference-upgrade.md`.

### D-40 · OPEN (drafted 2026-10-22, awaiting decision) · Timing resolution of treatment
Treatment can change only at the five census waves, so the true change falls in the five years before the
wave at which it is observed (METHODS.md §2). Event-time paths therefore mix real timing with measurement
error, and annual leads and lags overstate the timing precision. **Not decided:** whether to add a design on
a census-wave panel (outcomes averaged in the windows around 2002/07/12/17/22) as a robustness arm, and
whether annual event-study figures carry a note on this. No result depends on the choice yet.

### D-41 · 2026-10-22 · A22 (event-study control group) is answered by the CS arm; write it down
`did_cs.py` uses never-treated and not-yet-treated counties as comparisons at `max(t, g)` and never an
already-treated county (METHODS.md §2). The implicit comparison group of the TWFE event
study is not stated anywhere (this is A22). A22 should be closed by stating this in the paper's design section and by reporting the CS
event study as the primary event-study exhibit; the TWFE event study stays as a robustness exhibit
(it is still estimated, not deleted). A21 (full-panel vs 2010–2020 window) remains open.

### D-42 · DECIDED 2026-10-22 · Confirmatory family for multiple testing (closes D-39)
**Decision (the owner's):** the confirmatory family is the **two mental-health outcomes (Poor MH Days, Frequent
Mental Distress) across the four reported treatments T1, T3, T4 and E2: 8 tests.** Correction: Holm (family-wise
error) and Romano–Wolf step-down on the joint wild-bootstrap draws; unadjusted and adjusted values reported side
by side. All 28 reported A2 cells form an **exploratory** family, corrected with Benjamini–Hochberg and labelled
exploratory. The crime outcomes and deaths of despair are not part of the confirmatory claim (D-14, D-23).
**Made after seeing results, and recorded as such:** when the choice was made the 2026-10-22 review had already
shown this family's unadjusted count (6 of 8 cells significant at 5%) and its Holm and Benjamini–Hochberg count
(1 of 8). The family was not fixed blind; any adjusted value reported later for it carries that label.
Implementation: `2026-10-22_PLAN_inference-upgrade.md`, Part 3.

### D-43 · DECIDED 2026-10-22 · Romano–Wolf is applied within each outcome; Holm across the family (refines D-42)
**Decision (the owner's):** Romano–Wolf step-down needs every test to use the same resampling weights in each bootstrap
draw. The four treatments of one outcome share one sample and the same 48 states, so one seed gives them identical state
weights (check: the bootstrap t-statistics correlate at 0.42 or more across treatments). The two outcomes have different
samples, so no valid joint draws exist across outcomes. Therefore: **Romano–Wolf within each outcome (4 tests each)**, and
**Holm over all 8 wild-bootstrap p-values** for the cross-outcome family-wise correction. A single Romano–Wolf over all 8 is
not reported. Implemented in `script4z-inference.py` (9,999 draws, Webb weights, seed 20261022); the script first reproduces
script4a's A2 coefficient and p-value for each cell and stops if they differ. Exploratory family F2 (28 cells):
Benjamini–Hochberg on the analytic state-clustered p-values (a wild bootstrap of all 28 was not run).

### D-44 · DECIDED 2026-10-23 · Callaway–Sant'Anna covariates are measured at the earlier of year t and the base year g−1
**Decision (the owner's):** adopt the convention of R `did`, `csdid` and `moderndid`. In the covariate-adjusted arm the covariates for
cell (g,t) are measured in year `min(t, g−1)`: the base year g−1 for every post-treatment cell (unchanged), year t for a pre-treatment cell
before the base year (changed; previously g−1). **Alternative not taken:** keep covariates at g−1 for every cell.
**Reason:** `did_cs.py` then reproduces all three independent implementations in every cell, not only the post-treatment ones.
**Evidence:** `2026-10-23_CS-CROSSCHECK.md`. Before the change 17 of 44 pre-treatment cells differed (largest gap 0.0116 days for
Poor MH Days; 16.2 for Frequent Mental Distress); after it every cell agrees (largest gap 0.0) for both mental-health outcomes.
**Pre-committed or after seeing results:** after seeing the size of the pre-period differences, before seeing the re-estimated
pre-period results. **Effect:** pre-treatment cells and their significance change in `script4a` (A6, both CS arms), `script4u` (CS arms) and
`script4x` (CS rows); post-treatment cells and the overall ATT are unchanged by construction and were checked against the
2026-10-22 outputs. **Code:** `did_cs.att_gt_table` and `base_period_covariates`; `METHODS.md` section 2 updated.

### D-45 · DECIDED 2026-10-23 · Rule for calling the mental-health result estimator-robust (fixed before the triangulation is run)
**Decision (the owner's):** in `script4za-estimator-triangulation.py` an estimator **agrees** with Callaway–Sant'Anna (covariate-adjusted, same sample) if its
overall post-treatment ATT has the same sign and lies inside CS's 95% interval. The Poor MH Days result (first expansion) is called **estimator-robust** if at
least **4 of the 5** other estimators agree (LP-DiD, Sun–Abraham, imputation, de Chaisemartin–D'Haultfœuille, stacked DiD). **Alternatives not taken:** all 5 must
agree (too fragile with 2–3 cohorts); a magnitude test (ratio 0.5 to 2), which a wide CS interval makes almost impossible to fail. All results are reported whatever the verdict.
**Pre-committed or after seeing results:** before any of the five estimators has been run on the real panel; the CS result for Poor MH Days (0.0372, not significant) was
already known when the rule was set. Plan: `2026-10-22_PLAN_estimator-triangulation.md`.

### D-46 · DECIDED 2026-10-24 (scaling by the owner; T3/T4 details drafted for the owner's confirmation) · Presence and dose treatments under de Chaisemartin–D'Haultfœuille (dCDH)
**Decision:** treatments T1 (presence 0/1), T3 (per 10,000 residents) and T4 (log(1 + count)) are run through dCDH (R `DIDmultiplegtDYN`, 9 effects, no placebos,
state-clustered) **not normalized**: the estimate is the effect of the treatment change counties actually experienced, not per unit of treatment. The average first
change (T1 +0.42, T3 +0.17, T4 +0.27) is stored beside each estimate (`note` column) and printed on the figure. **Alternative not taken:** `normalized`, which divides
by cumulative treatment over the horizon (per unit of treatment-period) and so shrinks with the horizon; chosen against because it is not comparable to the TWFE coefficient except at event time 0 (pinned in `tests/test_triangulation.py`).
**Drafted details (made after a Poor MH Days trial run, not pre-committed):** T3 uses the package's default matching on the period-one value (`continuous=1` rejected: standard error ten times larger, 0.420 vs 0.040);
T4 runs **without** time-varying controls for every outcome because with them 6 of 7 outcomes fail inside the package ("all observations are fixed-effects singletons"), T1 and T3 keep the 8 controls; T2 (raw count) stays out (D-32).
**Caveats:** T3 variation is partly population drift (D-27); T3 rests on about 665 switchers; the units of T1, T3, T4, E2, E3 differ, so line-to-line magnitudes are not comparable.
**Evidence:** `script4zc-treatment-by-model.py` (140 rows, 0 failures; TWFE rows re-fitted and equal to the script4a A2 grid to 1e-6); figures `script4zd-treatment-by-model-figures.py`.
**Code:** `estimators.dcdh_estimates(normalized=...)`, `script4za-dcdh.R`.

### D-47 · DECIDED 2026-10-24 · Permutation inference for the cohort designs: within-state shuffle of first-treated years
**Decision (plan approved by the owner):** for first expansion (E2, primary) and first entry (E3, secondary), all 7 outcomes, the TWFE coefficient (county + year FE, the 8 controls) is
compared with its distribution when each state's first-treated years are shuffled among that state's ever-treated counties (never-treated counties fixed, dummy rebuilt as year >= cohort).
2,000 draws, seed 20261023 (one stream per cell), p = (1 + #{|null| >= |observed|}) / (1 + 2,000); the clustered t-statistic gives a secondary p-value. Samples are `designs.usable_sample` (moved out of `script4za`; its outputs were re-run and are identical).
**Scope limits fixed in advance:** T1, T3, T4 are not cohort-based and are not permuted; the test is of the sharp null, conditional on each state's number of treated counties and its set of cohorts; only states with two or more different cohorts can be shuffled (29 of 40 for E2 Poor MH Days);
no new multiple-testing family: p-values are reported unadjusted beside the wild-bootstrap p-values of `script4z` (D-42, D-43). **Alternatives not taken:** shuffling across all counties (ignores state shocks); permuting event-study pre-trends (placebo question set aside by the owner).
**Pre-committed or after seeing results:** design fixed before any permuted result was read; the wild-bootstrap results for E2 were already known. **Code and tests:** `script4ze-permutation-inference.py`, `script4zf-permutation-figure.py`, `tests/test_inference_tools.py` (size 0.10 over 40 null panels, power 1.00 over 15, reproducible).

### D-48 · DECIDED 2026-10-24 · Stage 0 is consolidated; every reader finds its input by a fixed file-name descriptor
**Decision (the owner's):** (a) `script0a-pop-fips-raw-merge` and `script0e-nchs-urban` become `script0a-identifiers.py` (FIPS key, population, NCHS urban-rural class); (b) `script0g-annual-controls` becomes Part 2 of
`script0c-health-controls.py`, beside the CHR data it replaces (flags `--skip-download`, `--only health|controls`); (c) FSIS `script0l`, `0m`, `0n` become one script, `fsis-scripts/script0l-fsis-manual-and-deterministic-fill.py`,
which runs manual ZIP fill, the four deterministic passes and the manual county-label fill in memory in that order and writes once (the three scripts all wrote `*_hudbulk_manualzip.csv` and each read the newest copy, so each overwrote the last);
(d) the FSIS orchestrator is `script0e-fsis-clean-all.py`. **File-name contract (readers depend on these descriptors, not on script names):** `fips_full` (`script0b`, FSIS fill), `population_full`, `rural-key`, `mentalhealthrank_full`, `cdc_county_year_deathsofdespair`,
`annual_controls_county_year`, `fsis_county_year_fips_est_size_type_summary_hudbulk_manualzip`. `script0a` had been writing `_FIPS_key.csv` and `_population.csv` since commit fd25218 (2026-06-08), so a re-run would have left the panel on the stale June population file; the names are restored.
**Evidence:** the six clean files written by the merged scripts are byte-identical to the previous files; the FSIS script reproduces the old three-script chain byte for byte (interim, county and 11 QA files) on the 2026-03-08 inputs (1,170 missing FIPS to 277); the panel rebuilt from the new clean files equals `2026-10-12_panel.csv` (65,828 x 155, 0 differing cells).
**Pre-committed or after seeing results:** structure decided before the equivalence tests; naming restored after finding the mismatch.

### D-49 · DECIDED 2026-10-24 · The panel has one writer; stage 1 is QA and descriptive work only
**Decision (the owner's):** the panel builder moves to stage 0 as `script0f-generate-panel.py` and is the only script that writes `Data/merged/*_panel*.csv`. `script2a-panel-qa.py` no longer re-writes the four panel files (it appended CDC diagnostic columns under the same date, so the panel depended on whether `2a` had run;
the current panel has none of those columns and nothing reads them). Stage 1 becomes `script1a-panel-qa.py`, `script1b-tables.py`, `script1c-figures.py`, `script1d-maps.py`; stage 2 is retired; `script2e-hispanic-chr-explorer.py` goes to `z-archive/`;
the descriptive stage-4 scripts `4s`, `4v`, `4k` move into stage 1 (`4d`, `4j`, `4t` stay: they run regressions). A disaggregated (ethnicity x race x gender) panel script is planned for stage 0 (`script0g`) and is not yet specified.
**Evidence:** `git grep` shows `script0f-generate-panel.py` as the only writer into `Data/merged`; plan `quality_reports/plans/compressed-chasing-kahan.md` (local). **Pre-committed or after seeing results:** before any consolidated stage-1 script exists.

### D-50 · DECIDED 2026-10-25 · KNOWN LIMITATION: the old "canonical class" filter is kept in the stage-1 CAFO figures and concentration tables
**What it is:** `script2a` filtered the compact CAFO file (`*_cafo_ops_by_size_compact.csv`) to one canonical class per animal (cattle "incl calves", hogs "all classes", chickens "layers"). That file has no `class_desc` column (`script0b` already keeps only the five canonical commodity/class pairs and drops the column; `script0f` notes the same), so the code filled `class_desc` with "unknown" and the test failed for every cattle, hog and chicken row. Only beef and dairy rows survive (the file holds cattle 15,233, beef 15,203, chickens 15,063, hogs 14,499, dairy 12,472 rows). The filter is redundant for the data as built and drops three of the five commodities.
**Decision (the owner's):** keep the old behaviour in the consolidated scripts for now so every number equals the old output; do not fix yet. Each script prints a warning naming the dropped rows. **Alternative not taken:** skip the filter when the file has no `class_desc` (restores cattle, hogs, chickens; changes the outputs below).
**Affected outputs (descriptive only):** `script1b-tables.py` section `concentration` (HHI, Gini, top-10 share, state transitions, large entry/exit); `script1c-figures.py` sections `cafo-class-size`, `cafo-concentration`, `trend-sweep`, `binned-by-size`, `state-trends` (which read `cafo_compact()` or `cafo_counts()`); the same outputs of the retired `script2a` (sections 7 to 10). In the old `script2a` the trend, binned-by-size and state-trend sections produced no figures on the current data because their loops run over the filtered commodities.
**Not affected (checked by `git grep` and reading):** the panel (`script0f` uses its own five-commodity logic), every stage-4 estimate, and the maps (they read the panel). Not checked: whether any manuscript text quotes numbers from the affected outputs; check before citing them.
**Pre-committed or after seeing results:** after seeing the finding in the figures build. Status: open; fix to be scheduled when the owner decides.

### D-51 · DECIDED 2026-10-25 · The panel's generic CAFO columns count cattle, hogs and chickens only (no double counting)
**Decision (the owner's):** `small_cafo`, `medium_cafo`, `large_cafo`, `bin_sum_cafo`, `total_heads_cafo`, `any_large_cafo` and `any_medium_or_large_cafo` are built in `script0f-generate-panel.py` from the cattle, hogs and chickens rows of the compact file, the rule `cafo_total_ops_all_animals` already used.
Cattle contains beef and dairy (D-36), and beef and dairy rows carry the total cattle heads, so summing all five rows counted dairy and beef operations two or three times and cattle heads three times. The two `any_*` columns were counts from 0 to 5; they are now 0/1.
Species columns `cafo_{cattle,beef,dairy,hogs,chickens}_*` are unchanged and use all five rows; beef and dairy are shown only as separate species, never added to cattle.
**Evidence:** 2017 `large_cafo` total 46,051 to 37,234 (the 8,834 removed equal the beef plus dairy large counts, 5,689 + 3,145); 2022 47,103 to 37,251. Every other column of the panel is identical to `2026-10-12_panel.csv` (0 differing cells); `load_panel()` returns 184 columns identical outside the seven; no stage-4 script reads the seven columns.
The build checks each generic size column against the sum of the three species blocks on 13,693 census rows. **Pre-committed or after seeing results:** after seeing the finding in the stage-1 build; no estimate depends on it.

### D-52 · DECIDED 2026-10-25 · Descriptive windows are outcome-specific; the one-county-per-state device is dropped
**Decision (the owner's):** `designs.OUTCOME_WINDOWS` fixes the years each outcome is drawn over in the descriptive stage (`script1c`, `script1d`): Poor MH Days 2010 to 2023, Frequent Mental Distress 2016 to 2023, deaths of despair 2002 to 2020, the four crime outcomes 2002 to 2020 (crime stops at 2020 although 2021 exists).
Figures not tied to an outcome use all panel years, so descriptive work uses as much data as possible. This is for the descriptive stage only: the stage-4 estimation samples stay data-defined (Poor MH Days 2010-2023, Frequent Mental Distress 2016-2023, deaths of despair 2002-2020, crime 2002-2021 in `script4za`) and the estimation window (A21) is a separate, still-open decision.
Removed because it served no analytical purpose: the county-series figure (one county per state chosen by a tercile-then-median rule) and the selected-counties map; no `representative_counties()` helper exists. Map 6 `treatment_status`, which needed a window, is replaced by `estimation_sample`
(counties in the Poor MH Days estimation sample for first expansion and first entry, from `designs.usable_sample`; counts 283 treated and 2,170 comparison, 165 treated and 1,993 comparison, equal to `script4za`). Descriptive maps follow D-34 (a missing count is 0; no FSIS record is 0).
**Pre-committed or after seeing results:** before the wider-window outputs were produced.

### D-53 · DECIDED 2026-10-25 · A census-year blank CAFO count is zero before the forward-fill
**Decision (the owner's):** in `script0f-generate-panel.py`, a blank CAFO count in a census year (2002, 2007, 2012, 2017, 2022) is set to 0 BEFORE the inter-census forward-fill; 2000-01 stay blank. **Reason:** the census is exhaustive, so a county with no row for a species in a wave had no such operations (D-34), and an operation can have shut down.
**The defect it removes:** the fill ran column by column, so a census-year blank was replaced by the previous wave's count. Example: county 48501 had 1 large dairy operation in 2002 and no dairy row in 2007, 2012, 2017, 2022, but the panel showed 1 in every year to 2023, so T1 (large dairy present) was 1 when it should be 0 from 2007. The D-34 zero rule in `load_panel` never reached these cells because they were not blank.
**Effect measured before any re-estimation (scratch build, nothing real written):** 30 of 184 `load_panel()` columns change, all CAFO counts or variables built from them. Reported treatments T1, T3, T4: 119 county-years in 21 counties, every one 1 to 0 (the panel overstated presence, never understated it). E2 and E3 for dairy: no change (they track rises between waves). Per-species treatments for large operations: hogs 102 county-years (first-expansion wave changes in 24 county-years, E2 in 2), chickens 2, beef 0, cattle 0; the "all sizes" scope changes more (dairy small 5,760 county-years). Controls, outcomes and the E2/E3 dairy cohorts are unchanged.
**Not changed (open):** 68 county-years in 50 counties stay blank (dairy; 2006, 2013-2016, 2023) because the county was not rural in the census year, so the census-year row is outside the panel; `load_panel` sets them to 0 (D-34).
**Pre-committed or after seeing results:** decided after seeing the effect size, before any re-estimation. **Re-estimated:** everything that reads T1, T3, T4 or the species size classes (plan in `quality_reports/plans/`); E2/E3-only scripts are shown unchanged by comparing their input frames.

### D-54 · DECIDED 2026-10-26 · Stage 4 is six scripts; shared estimator code is one module
**Decision (the owner's):** the 22 stage-4 scripts become six (`script4a-estimates`, `4b-diagnostics`, `4c-inference`, `4d-triangulation`, `4e-tables`, `4f-figures`) plus `script4_treatment.py`; `did_tools.py` and `did_cs.py` become sections of `estimators.py`; superseded `script4b`, `script4c` and two one-off QA scripts are archived; R helpers live in `R/`. Each merge moved the old code unchanged into sections and every output was compared with the old scripts' (name map: `2026-10-26_SCRIPT-NAME-MAP.md`).
No estimate, specification, sample or control changed. **Pre-committed or after seeing results:** structure decided before the equality tests. Open: full-length equality runs for the slow sections (listed in the name map).

### D-55 · DECIDED 2026-10-26 · Pre-trend figures carry a dotted straight-line fit; controls get type clusters; tables also as text
**Decision (the owner's request, details mine):** (1) every pre-trend figure (outcome leads for T1, T3, T4, E2, E3; the 8 selected controls as dependent variables; raw pre-period paths) draws an ordinary least-squares straight line through the plotted pre-period points; slope and intercept are saved (`script4b` section `pretrends`, `pretrend_fits.csv`). The line is descriptive and is not a new test; the joint pre-trend tests stay in `leads_joint_tests.csv` and `control_pretrends.csv`. (2) A lead k years ahead of T1, T3, T4 is plotted at minus k, so all treatment formats share one axis. (3) `designs.CONTROL_TYPE` assigns each of the 24 candidate controls to health, demographic, economic or social-and-education, with colours (`CONTROL_TYPE_COLOUR`); the assignment is my first draft and is changed in that one place. (4) `designs.FILL_THRESHOLD_PCT = 80` is the average-fill cutoff of `script0c-health-controls.py`. (5) Tables that accompany these figures are also written as aligned plain text (`figstyle.save_text_table`).
**Choices made:** control coefficients are divided by the control's overall standard deviation (the scale of `max_pre_in_sd`), not the within-county one; the correlation among the 8 controls is on county- and year-demeaned values, the same transformation as the within VIF; the raw paths use the comparison groups of the event-time figures in `script1c` (E2: counties that never add or enter; E3: counties that never had a large dairy), cohort-years with fewer than 10 treated or comparison counties dropped.
**Finding (descriptive, from the coverage chart):** over rural county-years 2015-2020 all 24 candidate controls are at least 95.4% filled; the 8 selected are 99.7-99.9%, but four health candidates and four non-selected economic, social and education candidates reach 99.8-99.9% as well. Coverage therefore does not separate the selected set from the other candidates; the dotted 80% cutoff is cleared by all.
**Maps:** `script1d-maps.py` draws the US national border on every map (`outline_country`, called from `write_map`; Plotly's built-in country boundary, no new data). A scratch full run reproduced every plotted value of the previous script; the real map folder has not been re-written yet.
**Pre-committed or after seeing results:** the figure and fit design was fixed before the new figures were produced; the type assignment likewise. No estimate, sample or control changed.

### D-56 · DECIDED 2026-10-26 · Slide deck: slide-size figure profile and the repo's E labels (presentation only)
**Decision (the owner's request, details mine):** (1) `figstyle.apply_style("slide")` and `figstyle.new_slide()` draw figures on a 145 x 70 mm canvas with 8 pt text (7 pt for the dense 2 x 4 control grids), placed at 1:1 scale in `slides/deck.tex`; the print profile is unchanged. (2) All 15 forest plots are redrawn at slide size by `script4f-figures.py --only slides` from the same result files as the print versions; one frame each; main panels are Poor MH Days, Frequent Mental Distress and deaths of despair, the four crime outcomes are in the backup section. (3) The deck uses the repo labels E2 (first expansion) and E3 (first entry), not the outline's E1/E2 with `ent_1`/`ent_2`, which are not panel columns. (4) Table fragments are written by `script4e-tables.py --only slides` from result files; notes under figures are neutral and carry the panel date.
**Layout deviations from the outline (two lines, marked in `deck.tex`):** the theme's repeated agenda page after each section divider is switched off because with seven sections the seventh entry ran under the footer; the backup section follows the last section without `\appendix` (the theme turns that command into four extra divider pages) and is a starred section so it is not listed in the agenda.
**Regression tables on slides (added 2026-10-26, owner's request):** `results__a2_twfe` and `results__cs` use the journal layout (outcomes as columns, coefficient with stars, standard error below; * p<0.10, ** p<0.05, *** p<0.01). Stars come from the state-clustered p-values; for Callaway-Sant'Anna, which has bootstrap standard errors only, from a normal approximation. The paper tables (`script4n`) are unchanged and still follow the no-stars default of `figure-and-table-standards.md` until the owner decides.
**Forest layout (added 2026-10-26, owner's request):** every outcome panel has the same specifications, so the slide forests carry no row labels; one shared key gives the colour of each specification (shape = size class in the species plots), rows are packed tighter and the canvas height follows the number of rows. The all-models plot keeps its model labels (rows are models, colours are treatments). Slaughterhouses on their own (`forest_slaughterhouse`: F1 count, F2 entry) are drawn in the same layout from the `4a-fsis` results. Those were re-run on 2026-10-26 on the 2026-10-25 panel (D-51/D-53) because the 10-22 run predated it; all 14 coefficients, standard errors and p-values equal the 10-22 values to 1e-12 and N, counties and switchers are identical (the slaughterhouse treatments and the 8 controls do not use the CAFO columns that D-51/D-53 changed). Print versions are unchanged.
**Not shown on slides:** leads for T1, T3, T4 (only E2 and E3 leads are drawn); the HonestDiD frame uses the 2026-10-22 output (the R run was not repeated for the D-51/D-53 panels).
**Pre-committed or after seeing results:** fixed before the figures were drawn. No estimate, sample, control set or inference changed.

### D-57 · DECIDED 2026-10-26 · LP-DiD is switched off; the estimator-robust rule becomes 3 of 4 (made after seeing results)
**Decision (the team's, meeting of 2026-10-26; threshold and mechanism chosen by the owner):** LP-DiD is dropped from every exhibit. `INCLUDE_LPDID = False` in `estimators.py` guards every call: `script4a-estimates.py` (A7, R4), `script4d-triangulation.py` (the estimator list and the `runs` dictionary), `script4e-tables.py` (A7 and R4 tables, the agreement fragment, the asset links) and `script4f-figures.py` (`ROWS`, `MODELS`). The estimator code is unchanged; set the constant to `True` to run and draw LP-DiD again (checked: the figure code then lists all seven rows). `slides/deck.tex` keeps the two LP-DiD frames as comments.
**Rule change:** D-45's "at least 4 of the 5 other estimators agree with Callaway-Sant'Anna" becomes "at least 3 of the 4" (Sun-Abraham, imputation, dCDH, stacked DiD): `AGREE_MIN = len(FIVE) - 1` in `script4d-triangulation.py`. Each estimator's agree flag is against Callaway-Sant'Anna alone, so dropping one estimator changes only the count. Poor MH Days: 4 of 5 (not Stacked DiD) before, 3 of 4 (not Stacked DiD) now, for both first expansion and first entry.
**D-32 is superseded** on LP-DiD: "no LP-DiD" is now enforced in the estimation scripts too, not only in reporting.
**Pre-committed or after seeing results:** after seeing results. The threshold was chosen once the estimates were known; the 3-of-4 share (75%) is close to the original 4-of-5 (80%). Existing result files (2026-10-23/24/25) still contain LP-DiD rows and were not edited; figures and tables filter them. No estimate was re-run; the next `script4d` run will write files without LP-DiD.

### D-58 · DECIDED 2026-10-29 · Spatial spillover checks: donut comparison group, Conley errors, division x year effects, Moran's I, spatial Durbin model
**Decision (the owner's: the checks, the weights, all seven outcomes, the county outlines as the geometry source; the details below are mine):** `script4g-spillovers.py` (new) runs five robustness checks on the reported set; none changes a reported number. The plan (`quality_reports/plans`, 2026-10-29) fixed the specifications before the first full run; test runs on Poor MH Days were read first to verify the code.
**Weights.** `W_dist`: counties whose outline centroids are within 100 km, row-standardised, panel counties only. `W_cz` (same commuting zone) is implemented but **not run**: there is no county-to-commuting-zone crosswalk in `Data/raw/cz` or `Data/clean/cz`. County outlines: the public plotly county file, fetched once to `Data/clean/geo/` (Data/raw is write-protected); 2,864 of 2,879 panel counties have an outline (9 Connecticut planning regions and 6 Alaska units do not) and the other 15 are left out.
**Checks.** (1) Moran's I by year on the A2 residual (E2) and the raw outcome, 499 permutations. (2) Donut: never-treated counties within 50 and 100 km of a treated county are dropped, then TWFE and covariate-adjusted Callaway-Sant'Anna (E2, E3) and TWFE (T1, T3, T4). (3) Conley errors, 100/250/500 km, on the 28 reported A2 cells. (4) Census division x year fixed effects replace year effects in the A2 cells. (5) Spatial Durbin panel model with county and year effects (restricted: the neighbour average enters for the treatment only), maximum likelihood, direct / indirect / total effects, simulation standard errors; state-block wild bootstrap (499 draws, Webb weights) for the confirmatory family (D-42).
**Departures from the plan, labelled:** the donut drops **never-treated counties only** (the plan said never- and not-yet-treated; `estimators.att_gt_table` fixes the not-yet-treated comparison group, so those counties stay in the Callaway-Sant'Anna comparison group); Moran's I uses 499 permutations (plan 999) and the Durbin bootstrap 499 draws (plan 200); the Durbin model needs a **balanced panel**, so it uses the counties observed in every year of the outcome's descriptive window (`designs.OUTCOME_WINDOWS`), with a neighbour within 100 km: 2,062 counties (Poor MH Days), 2,615 (Frequent Mental Distress), 220 (Deaths of Despair), 499 (each crime outcome).
**Verification:** `tests/test_spatial.py` (centroids, distances, weights, Moran's I on noise and on a smooth field, the Durbin model recovers a known rho, beta and theta on a simulated panel, effects equal the explicit matrix); the Conley code at a 0.001 km cut-off equals the county-clustered standard error; the A2 baseline reproduces the reported cells exactly except where counties lack an outline (Frequent Mental Distress, 12 rows, coefficient 0.7% away; Poor MH Days 0.02%); donut radius 0 equals the `4d` Callaway-Sant'Anna benchmark to 8 digits for 10 of 14 design-outcome cells and to 3e-4 (relative) for the four cells that contain those counties. The simulation test was lengthened from T = 12 to T = 30 years after the first run, because the sampling spread of rho at T = 12 (0.12) was larger than the tolerance; the tolerance (0.06 on the mean of eight fits) was not loosened.
**Not run / not verified:** `W_cz`; whether the CHR county outcomes are themselves spatially smoothed (a high rho or Moran's I would then be partly mechanical); no citation for the Durbin effects decomposition or the Conley estimator has been checked against the source.
**Pre-committed or after seeing results:** specifications before the full run; the departures above were decided while building and are labelled. Run state: `2026-10-17_MODEL-RUN-STATE.md` addendum 2026-10-29.

### D-59 · DECIDED 2026-10-30 · The spillover checks run for every CAFO type and the aggregate; commuting-zone weights; an outcome-smoothing assessment
**Decision (the owner's: types, aggregate, store-not-present, commuting zones, the smoothing question; the details are mine):** `script4g-spillovers.py` takes `--cafo` (dairy, beef, cattle, hogs, chickens, aggregate) and `--scope` (large; all = small + medium + large). Types are the panel's species columns; `aggregate` is the generic `small/medium/large_cafo` columns (cattle, hogs and chickens only, no double counting, D-51). Treatments are built by `designs.species_treatments` (T1, T3, T4, E2) and the same wave rule for E3; the dairy/large rebuild equals the panel's own columns (checked on every dairy/large run). Results are written with `__<cafo>_<scope>` in the file name and are **not** put in the deck or any exhibit until the owner decides how to present them. A cell that cannot be estimated goes to a `failures` file.
**Commuting zones:** the file placed in `Data/raw/cz/` is `commuting-zones-2020.csv` (county column `FIPStxt`, zone column `CZ2020`; 3,222 counties, 598 zones); `W_cz` = same zone, row-standardised, panel counties only; Moran's I and the Durbin model run under `W_dist_100km` and `W_cz`.
**Outcome smoothing:** `script4b-diagnostics.py --only outcome-smoothing`; findings in `2026-10-30_OUTCOME-SMOOTHING.md`. Documentation says both CHR mental-health series are CDC model estimates (since 2016; PLACES since 2021), with a method break in each.
**Pre-committed or after seeing results:** the types, scopes and aggregate definition were fixed in the plan before the new runs; the smoothing tests were chosen before they were run, but the 2016 and 2021 break years come from the CHR pages. Run state: `2026-10-17_MODEL-RUN-STATE.md` addendum 2026-10-30.

### D-60 · DECIDED 2026-10-30 · Pre-trends for the aggregate and cattle assault signal; slaughterhouses (FSIS) in the CAFO treatment formats; FSIS x baseline CAFO interaction
**Decision (the owner's: the pre-trend checks, FSIS alone in the CAFO formats, baseline CAFO x yearly FSIS, all six large-operation types, the spatial checks; the details are mine).** (1) `script4b --only leads --cafo/--scope` and `script4g --only cs-pretrends` give the TWFE leads and Callaway-Sant'Anna event-time effects for any CAFO type (`designs.cafo_designs`, moved from script4g). (2) `designs.fsis_designs` builds the five CAFO treatment formats for slaughterhouses (FSIS plants with slaughter present; T1 presence, T3 per 10,000 residents, T4 log count, E2 first year the count rises, E3 first year above zero after zero), annual 2017-2023, NaN outside the window; `script4g --cafo fsis` runs the five spatial sections on them. The R-series F_cohort and the count are reproduced exactly (347 counties). Departure from the R2 design: R2 codes 2012-2016 as untreated although FSIS is unobserved before 2017; here the window is 2017-2023. (3) `script4g --only interaction`: y = county + year + b*S + g*(S x B) + controls, S yearly FSIS (plant present; plant count), B the type's large-operation count at the 2017 census (any-operation flag; log(1 + count)); county effects absorb B, g is identified from FSIS year-to-year changes, so it covers the crime outcomes (2017-2021); Conley errors and division x year effects for b and g. The census-wave version (A4) is not repeated: only the 2022 wave lies in the FSIS window (D-22).
**Result of the pre-trend step (the plan's condition for adding the aggregate to the exploratory family was "if they pass"):** they do not pass for the outcomes where the effect is significant. Aggregate-large: TWFE event-study joint p 0.001 (assault, all severities), 0.000 (NIBRS total), and 0.000 (violence index, E2 and E3); T1 lead tests p 0.001-0.002; CS E2 pre-periods significant in 5 of 7 for assault and NIBRS total (dairy: 5 and 3). Cattle-large: E2 event study p 0.000-0.001 for assault and NIBRS total; CS 4 and 3 of 7. Where the CS pre-periods are clean (aggravated assault, violence index, first entry) the CS overall ATT is not significant. The aggregate is therefore **not** promoted: its assault results stay exploratory and non-causal (as dairy, A22), and this entry is the record of that decision, made after seeing the numbers.
**Pre-committed or after seeing results:** the plan and the specifications were fixed before the runs; the decision not to promote the aggregate follows from the numbers above. Self-checks: Conley at 0.001 km equals the county-clustered error for g in every run; shuffling B across counties rejected the interaction at 5% in 3.0% (cattle), 4.5% (aggregate), 5.5% (beef), 6.5% (hogs), 9.0% (chickens) and 9.5% (dairy) of 200 draws (the last two are over-rejecting; B is positive in 6% and 22% of counties there).

### D-61 · DECIDED 2026-11-22 · NN-RCM Gaussian-process fits to the A2 residuals (spatial-dependence diagnostic)
**Choice:** the owner asked for the NN-RCM package (github.com/igrenier/NNRCM; a nearest-neighbour Gaussian process with a random covariance matrix, one spatial cross-section at a time, no panel, fixed-effects or treatment-timing support) as a robustness check. Option chosen: a diagnostic only, no estimate changes. For each year and outcome, fit `NNRCM.marginal.infer` (Matern smoothness 0.5; 1.5 as a sensitivity on the national residual fit) to (i) the residuals of the reported A2 regression (county + year fixed effects, control set, E2 of large dairies, the sample of the Moran section) and (ii) the raw outcome, nationally and by Census division (at least 250 counties). Coordinates: county centroids in Albers km (Alaska, Hawaii out; planar to great-circle distance ratio 0.991-1.009). Each series is centred and scaled before fitting because the package's priors on its variances have fixed scale. Fitted decay is converted to km by interpolating a simulation on the same county geometry (known exponential range 50-1000 km, nugget sd 0.5, 3 draws each).
**Not chosen:** a GP-adjusted long-difference treatment coefficient (new estimand, a cross-section without the staggered timing) and a GP prediction of the outcome as a control; neither has a clean identification argument.
**Build note:** the package was built from a scratch copy outside the repo (Homebrew gfortran; DESCRIPTION imports trimmed to Rcpp, spNNGP, RcppArmadillo, RcppParallel, fields; RcppParallel link flag added); its code is unchanged. Rebuilt predictions equal exact kriging with the true parameters on a 30x30 test grid (error 0.644 vs 0.645). The paper behind the package was not read (an Environmetrics article by Grenier, Sanso and Matthews is the likely reference: unverified).
**Calibration finding:** fitted decay tracks the true range up to about 250 km and then underestimates it (true 500 km reads as about 290 km; 1000 km as about 500 km), with the spatial sd biased down (0.6 vs 1) and the nugget up at long ranges. Ranges above about 300 km are therefore lower bounds on the ordering, not point estimates; ranges at the 50 km floor mean "50 km or less".
**Pre-committed or after seeing results:** specification fixed before the fits were read; the interpolation calibration was chosen after seeing the simulation (a single km-per-unit factor did not fit).
**Reading:** `script4h-gp.py`, `R/nnrcm_sim_check.R`, `R/nnrcm_fit.R`; results `Data/output/tables/2026-11-22_4h-gp_*`. 825 fits, 91 not converged or failed (48 at smoothness 0.5, excluded from the summaries; 43 at smoothness 1.5, mostly the national residual fit).
**Correction after reading the source (2026-11-22, dissertation: Grenier, UC Santa Cruz, 2021, escholarship.org/uc/item/27q2c03f, Ch. 3-4):** the covariance is C = sigma^2 (Matern(d; nu, kappa) + xi^2 I); the package's phi is nu, the Matern length scale, so for smoothness 0.5 the correlation is exp(-d/nu): the number reported as "range_km" is this e-folding distance (correlation 0.37 at that distance; about 0.05 at three times it), not the practical range. `xi` is the nugget variance as a multiple of the spatial variance sigma^2, so the spatial share of the residual variance is 1/(1+xi), not the "nugget variance" the first read-out called it. `alpha` is the inverse-Wishart degrees of freedom: alpha -> infinity is an ordinary stationary GP, smaller alpha lets the covariance adapt to the data. Fitted alpha sits at its lower bound (n+2) in nearly every real fit (median 1.01-1.04 x n) but at about 2 x n in the stationary simulations. The paper's own example also fits near the bound (alpha 1100 for n = 1000). The marginal version returns one global (alpha, theta); spatial variation of the range is recovered only by the hierarchical (MCMC) version, so the by-division fits are this project's device, not the paper's.

### D-62 · DECIDED 2026-11-23 · Poor MH Days split at the 2016 measurement break (robustness; before any result was read)
**Choice:** the headline design (large dairies, first expansion E2 and first entry E3, Poor MH Days) is re-estimated on three windows: the full reported window 2010-2023 (must reproduce the reported numbers), 2010-2015 (before the CDC model-based estimates enter the county series) and 2016-2023. Estimators: Callaway-Sant'Anna covariate-adjusted (control set of 8, not-yet-treated comparison, state bootstrap, 300 draws, seed 20260928) and static TWFE on the same usable sample (county + year effects, control set, state-clustered); for E2 also the A2 reported-specification TWFE on the full panel. Counties already treated before a window starts have no pre-period and drop out of that window's Callaway-Sant'Anna estimate (usable_sample rule); they are absorbed by the county effect in TWFE. Counties whose cohort lies after a window's last year are untreated throughout that window and are kept as comparison counties (cohort set to missing inside the window); the shared usable_sample rule would drop them, which would waste comparison units in the 2010-2015 window. This detail was fixed before any split result was read.
**Why:** the CHR county mental-health series changed method in 2016 and again in 2021 (OUTCOME-SMOOTHING note); a result that exists on only one side of the break is a measurement artefact until shown otherwise.
**What each outcome will be read as, fixed now:** same sign and similar size on both sides: the estimate does not depend on the measurement regime. Opposite sign, or significant on one side only: reported as such with the number of events on each side; the split does not select the window. The 2010-2015 window contains the 2012 census wave only (one cohort); 2016-2023 the 2017 and 2022 waves; the split therefore also compares cohorts, and the two cannot be separated here.
**Not done:** the 2021 break is not split out (too few years and cohorts left); Frequent Mental Distress starts in 2016, so it has no pre-break window.
**Reading:** `script4j-measurement-split.py` (since 2026-12-07 `script4a-estimates.py --only windows`); results `Data/output/tables/<date>_4a-windows_*` (earlier runs `<date>_4j-split_*`).

### D-63 · DECIDED 2026-11-23 · Slaughterhouse (FSIS) large-plant entry and exit event studies (before any result was read)
**Choice:** a county has a **large plant** in a year when at least one FSIS establishment there has size code 4 or 5 (large, very large; codes 1-5 run from very small to very large, script0e); the code is the slaughter-volume category where present, else the processing-volume category, so a large processing-only plant counts. Counties absent from the FSIS panel inside 2017-2023 are 0; years outside the window are missing. Event counts quoted at the time of choosing were plant-county-years (126 entries, 77 exits, repeats included); the designs' first events, counted by the script before the full run, are 97 entering counties (2,235 at risk) and 42 exiting counties (472 at risk). A quick test run (one outcome, 20 bootstrap draws) had printed Poor MH Days estimates when this correction was made; no specification was changed after seeing it.
- **Entry design:** counties with no large plant in 2017; treated from the first year a large plant appears (2018-2023, absorbing, so a later exit is ignored); comparison = counties that never have one in the window and not-yet-treated counties.
- **Exit design:** counties with a large plant in 2017; treated from the first year without one (absorbing); comparison = counties that keep one throughout and not-yet-exited counties. The estimate is the effect of losing a large plant; if large plants raise Poor MH Days, its sign is negative.
- **Estimators and sample:** Callaway-Sant'Anna covariate-adjusted (control set of 8, not-yet-treated, state bootstrap 300 draws, seed 20260928) and TWFE on the same usable sample (county + year effects, state-clustered); all seven outcomes, Poor MH Days is the pre-specified primary outcome; Holm over the 7 outcomes within a design, reported next to the unadjusted p. Event-time estimates with the count of significant pre-periods.
- **Sensitivity fixed now:** drop counties whose cohort is 2020 or 2021 (the COVID years; 2020 is the largest entry cohort in the any-plant design).
- **Reversal check, fixed now:** "reversal-consistent" only if the entry and exit estimates have opposite signs and the exit estimate's 95% confidence interval contains minus the entry estimate; otherwise reported as not reversal-consistent. A larger exit effect than entry effect is reported, not explained away.
**Limits stated in advance:** the window is 2017-2023 (one to six pre-years; most cohorts have 1-3), it crosses the 2020 COVID shock and the 2021 CDC method change, crime ends in 2020-2021, and with 126 entries the design cannot detect effects below roughly 0.1 SD within. Spatial checks (Conley, division x year, donut) are not run on these designs yet.
**Reading:** `script4k-fsis-large-plants.py`; results `Data/output/tables/<date>_4k-fsis-large_*`.

### D-64 · DECIDED 2026-11-23 · Slaughterhouse (FSIS) large-plant entry measured at the commuting-zone level (before any result was read)
**Choice:** workers live in neighbouring counties, so exposure to a plant is defined by the commuting zone (2020 zones; the county-to-zone crosswalk of D-58), not the host county. The large-plant rule, the 2017-2023 window, the estimators (Callaway-Sant'Anna covariate-adjusted, TWFE on the same sample), the seven outcomes with Poor MH Days primary, Holm over 7 outcomes within a version, and the COVID-cohort sensitivity (drop zone cohorts 2020-21) are those of D-63.
- **Zone entry:** zones with no large plant in any panel county in 2017 are at risk; a zone's cohort is the first year (2018-2023) any county in it has one (absorbing). Comparison: zones that never have one, and not-yet-entered zones.
- **Version A, all counties in the zone:** every panel county of an at-risk zone is treated from the zone's cohort (hosts and neighbours).
- **Version B, non-host counties only:** as A, but a county that itself ever has a large plant in the window is dropped from the sample, so treated counties are neighbours of a host and never hosts; this isolates exposure through commuting.
- **Inference:** state-clustered (as everywhere); TWFE also reports a zone-clustered p-value because treatment varies by zone and zones cross state lines. Counties without a crosswalk match are left out and counted.
**Limits stated in advance:** the panel holds rural counties only, so a plant in an urban county of the zone is invisible and that zone can look untreated; the same short 2017-2023 window, COVID and 2021 method break as D-63; zone clusters are few for version B.
**Reading rule:** version B is the cleaner test of exposure through commuting; if B and A disagree in sign the disagreement is reported, not resolved.
**Reading:** `script4l-fsis-cz-exposure.py`; results `Data/output/tables/<date>_4l-fsis-cz_*`.

### D-65 · DECIDED 2026-11-23 · Plant closures: closure-clean entry designs, and many plants versus none (owner's request; before these results were read)
**Why:** plant consolidation means some areas lost plants and jobs, and a closure could itself raise poor mental health days. The entry designs of D-63 and D-64 leave such areas in the comparison group (FSIS panel 2017-2023: 207 of 2,162 counties that never have a large plant lose smaller plants; 29 of the 105 entering counties also lose one). The exit design of D-63 was not estimable.
**Closure, defined once:** a county has a closure when its count of FSIS establishments (any type or size) falls year on year in 2018-2023, or its large-plant indicator goes from 1 to 0. A zone has a closure when any of its panel counties does.
**Design 1, closure-clean entry:** the D-63 county entry design and the D-64 zone designs (A all counties in the zone, B non-host counties) with every county (county design) or whole zone (zone designs) that has a closure dropped, in treated and comparison groups alike; treatment is first entry of a large plant (size code 4 or 5); estimators, outcomes, Holm over 7 outcomes, COVID-cohort sensitivity as D-63. Closures are ignored as a treatment, not studied.
**Design 2, many plants versus none:** counties with at least 2 large plants in 2017 and no closure in the window ("many") against counties with no FSIS establishment in any year 2017-2023 ("none"; includes counties absent from the FSIS panel); counties in between are left out. TWFE with county and year effects and the control set, state-clustered: an event study of Many x year with 2016 as the reference (the leads 2010-2015 are the pre-trend test, joint Wald), and a static Many x (year >= 2017) coefficient; all seven outcomes over each outcome's available years; Holm over 7. **Reading rule fixed now:** the static contrast is read only if the joint test of the leads has p > 0.10; it is descriptive, not an event: plant status is measured in 2017 and assumed to describe the earlier years, selection into having plants is not removed, and 2017 coincides with the 2016 CDC method change, which can differ between plant-heavy rural counties and others.
**Not done:** a time-varying closure covariate (Callaway-Sant'Anna cannot take one); treating closures as an outcome of consolidation (a separate question).
**Reading:** `script4m-fsis-closure-clean.py`; results `Data/output/tables/<date>_4m-fsis-clean_*`.

### D-66 · DECIDED 2026-11-23 · Plant closure as its own control variable in the entry designs (owner's request; before these results were read)
**Why:** D-65 dropped every county or zone with a closure (404 of 1,456 FSIS-panel counties, 28%), which is a large cut and leaves the entry designs with 53 treated counties and 12 treated zones. Keeping those areas and controlling for the closure is the less costly alternative.
**Control:** `ClosePost` = 1 from the first closure year onward and 0 before (absorbing, like the treatments); a closure is as defined in D-65 (the count of FSIS establishments falls year on year in 2018-2023, or the large-plant indicator goes 1 to 0). County designs use the county's own closure; zone designs (D-64 versions A and B) use the zone's (any panel county in it).
**Estimators, on the full D-63 county entry sample and the D-64 zone samples (no closure area dropped):** (i) TWFE with county and year effects, the control set of 8 and ClosePost, state-clustered; (ii) the imputation estimator (Borusyak-Jaravel-Spiess, via did2s) with ClosePost in the first-stage regression, state-clustered, overall effect and event-time effects for Poor MH Days. Each is also run without ClosePost on the same sample so the change is visible. Callaway-Sant'Anna cannot take a time-varying control (its covariates are fixed at the base period); its closure-clean result (D-65) is the comparison. Seven outcomes, Poor MH Days primary, Holm over 7 within an estimator and version.
**Reading rule fixed now:** the control result is read only if the imputation event study shows no significant pre-period estimate in a joint sense (Wald p > 0.10 on the leads it reports). Caveat stated in advance: if entry of a large plant causes other plants to close, ClosePost is a post-treatment variable and controlling for it removes that channel, so the estimate is the effect of entry holding closures fixed, not the total effect; the closure-clean design (D-65) has the same limit.
**Not done:** a closure-size or closure-count version; the CAFO designs (a closure of a slaughterhouse near dairies is not controlled there).
**Reading:** `script4n-fsis-closure-control.py`; results `Data/output/tables/<date>_4n-fsis-ctrl_*`.
**Result (read after the rule above was written; 2026-11-23, 84 rows, 0 failed fits):** controlling for ClosePost barely moves the county entry estimate for Poor MH Days: TWFE -0.067 to -0.054 (p 0.037), imputation -0.067 to -0.053 (p 0.033, Holm over 7 outcomes 0.20); the closure coefficient itself is -0.055 (p 0.006), i.e. counties after a closure have fewer poor mental health days, not more. Zone versions A and B: estimates -0.055 to -0.073 (p 0.06-0.22), closure coefficient not distinguishable from zero (p 0.76 and 0.31). The imputation event study for county entry has individually significant leads (e.g. +0.113 at -6, p 0.009; +0.067 at -4, p 0.004); a joint test was not computed (the covariance is not returned), so the reading rule is applied by inspection: not passed. **Correction to the D-65 reading:** the sign flip of the closure-clean Callaway-Sant'Anna estimate (+0.124) is not reproduced when closures are kept and controlled for; it came from dropping 28% of the counties (which changes who is compared) together with a failed pre-trend, so it is not evidence that closure contamination explains the negative entry estimate.

### D-67 · DECIDED 2026-11-23 (owner, in chat; no results read) · County agricultural-employment share added as a 9th control
**Decision:** add `ag_worker_share` (agricultural workers, male plus female, divided by employed civilians aged 16 and over; ACS 5-year table B24010; year = release year, the last year of the five-year window) to the control set of 8 (D-16, D-31). **Alternatives considered:** a heterogeneity split by ag share; a descriptive variable only. **Reason:** farm-occupation share plausibly drives both CAFO/slaughterhouse siting and mental-health and mortality outcomes. **Stated in advance:** (i) ACS 5-year county estimates start with the 2010 release (2006-2010), so the variable has no values before 2010 and the "full-coverage" property of the control set (D-16) no longer holds for the full panel; it can be used only in the 2010-onward window (A21 is the open question of window versus full panel); (ii) adjacent windows overlap four years, so within-county year-to-year variation is smoothed and noisy (margins of error are kept in the clean file); (iii) it measures where residents work, not farm establishments or labour demand. The control set of 8 stays the reported baseline until the owner confirms the 9-control version after the coverage and within-county-variation checks in the clean file. **Pre-committed.** Implemented in `script0c-health-controls.py`, `script0f-generate-panel.py`; `script4_treatment.py` is not changed until the diff is approved.

### D-68 · DECIDED 2026-11-23 (owner, in chat; no results read) · Grouped CDC mortality outcomes added alongside the legacy deaths-of-despair series
**Decision:** four new county-year outcomes from CDC WONDER queries run separately so suppression applies to each combined query: `union` (alcohol-induced, all suicide and all drug-overdose deaths, overlapping codes counted once), `suicide`, `drug_overdose`, `alcohol_induced` (the 100%-attributable causes only). The legacy series stays in the reported set; the union and components are robustness outcomes. **Alternatives considered:** replace the legacy series now; sum already-suppressed code-level counts (rejected: suppression of 1-9 deaths makes sums biased). **Reason:** the legacy files hold one aggregate `Deaths` count whose query definition is not verified. **Not decided:** whether the union replaces the legacy outcome; that waits for the overlap check (levels, correlation, county coverage) and is a new D-number. Suppressed counts stay missing, not zero; "Unreliable" rates (fewer than 20 deaths) are flagged, not dropped. **Pre-committed.**

### D-69 · DRAFT 2026-11-23 (proposed, owner to confirm) · ACS B24010 agricultural rows resolved by label per release year
**Decision:** the numerator rows are found by their label in each vintage's variable list ("Agricultural workers" under the male and female occupation branches), not by fixed row numbers (the earlier code used B24010_115 and _266, unverified across vintages; the table was restructured with the 2018 occupation codes). The row numbers used for each year are written to the clean-file QA output. **Reason:** a wrong row would silently misstate the share. **Pre-committed.**

### D-70 · DRAFT 2026-11-23 (proposed by Claude, owner to confirm; before any ACS values were read) · Farm-occupation share from table C24010, not B24010 "agricultural workers"; supersedes the construction in D-67 and D-69
**Found by checking the Census API variable lists (2010 and 2020 vintages, and all 15 release years 2009-2023 for C24010):** table B24010 does not exist in the API, and no county-level table carries a separate "agricultural workers" row (the detailed tables B24121-B24126 only list "Miscellaneous agricultural workers" and are not a sex-by-occupation count; their county availability was not checked). The county-level counts by sex are in table C24010 (sex by occupation, civilian employed 16+), whose finest farm row is **"Farming, fishing, and forestry occupations"** (male and female).
**Decision proposed:** `farm_occ_share` = (male + female workers in farming, fishing, and forestry occupations) / (employed civilians 16+), from C24010, rows found by label per release year (the rows are 029 and 066 in the 2009 release and 031 and 067 from 2010 on, so fixed numbers would have been wrong in one vintage). Everything else in D-67 stands (9th control, release year = last year of the five-year window, margins of error kept). **Alternatives:** state-level detailed tables (wrong geography); USDA Census of Agriculture (five-year census, not annual). **Interpretation, stated in advance:** the measure is where residents work by occupation group, it includes fishing and forestry workers (small in most rural counties), and it excludes farm owners and managers, who are counted under management occupations, so it is hired-farm-labour-type work more than farm ownership.
**Coverage correction to D-67 (i):** ACS 5-year county files exist from the 2009 release (2005-2009), not only from 2010, so the variable covers 2009-2023. The 2009-2010 releases overlap the pre-2010 survey years, so the first usable year in the analysis window is checked after the data are downloaded. **Pre-committed.**


### D-71 · DECIDED 2026-12-04 (owner, in chat; no estimates read) · FSIS volume categories: legacy (2017-2023) and current (2024-2025) scales kept side by side
**Assumption.** FSIS reports each plant's slaughter and processing volume as a code 1-5, not a quantity. We use the codes as categories only; we do not treat them as measured volumes. The codes are used as given within 2017-2023 (the "legacy" scale) and within 2024-2025 (the "current" scale); `size_scale` in the interim file marks which. Small / medium / large = codes 1-2 / 3 / 4-5 on whichever scale the year is on.
**Why two scales.** The reference snapshots before and after the March 2024 format change (the 4 Mar 2024 file, 30 columns, and the 11 Mar 2024 file, 253 columns) list the same plants, yet most plants change code: processing code 2 becomes 3 for 1,631 of about 1,956 plants, and slaughter codes mostly fall by one. FSIS announced a redesign of these files in January 2024 (The National Provisioner, 8 Jan 2024; docket FSIS-2014-0032).
**What is known and not known.** The cutoffs of the current scale are documented (FSIS demographic documentation, 2026): slaughter, head over the prior 360 days, under 1,000 / 1,000 to under 10,000 / 10,000 to under 100,000 / 100,000 to under 10 million / 10 million or more; processing, pounds per month, under 10,000 / 10,000 to under 100,000 / 100,000 to under 1 million / 1 million to under 10 million / 10 million or more. The draft documentation FSIS posted for comment on 5 January 2024 (docket FSIS-2014-0032-0087, MPI Supplement) gives the same cutoffs, so the current scale is unchanged since that draft; it says nothing about earlier definitions. The 2016 FSIS documentation of the earlier files (docket FSIS-2014-0032-0025, MPI Directory Supplement) defines both fields only as five categories by aggregated volume (processing) or aggregated head slaughtered (slaughter), "One is the smallest. Five is the largest", with no cutoffs and no units, and a 12-month lookback for the species flags. The legacy cutoffs and units were not published there and are not in any documentation we hold. That FSIS redefined the cutoffs is an inference from the plant-level shifts; a change in what is measured (for example the lookback window) would look the same. Not verified.
**Shares by category, observed (2026-12-04, plants with a code, from `*_interim_filled.csv`).** Legacy years are stable and far from 20% each: processing 21 / 35 / 21 / 14 / 8% (2017) and 18 / 34 / 23 / 16 / 9% (2023); slaughter 24 / 28 / 15 / 18 / 15% (2017) and 32 / 26 / 13 / 16 / 14% (2023). So the legacy codes are not yearly quintiles, and look internally consistent within 2017-2023; whether they rest on fixed unpublished cutoffs is not known. Current years: processing 5 / 12 / 34 / 23 / 26% and slaughter 51 / 14 / 10 / 13 / 12% (2024); processing old codes 1, 2, 3, 4-5 (21 / 35 / 21 / 22%) line up with new 1-2, 3, 4, 5 (17 / 34 / 23 / 26%), as if plants moved up about one category. Observation, not a finding: 26% of processing plants fall in current code 5, documented as 10 million lb or more a month, which looks too high, so the documented units may not describe the codes in practice.
**Not adopted (sensitivity, not used).** Applying the current cutoffs to 2017-2023 changes the mix of outcomes for plants that do both: "about equal" is 80-86% of such plants in 2017-2023 and 46% in 2024-2025, and "processing clearly larger" is 3-6% against about 46%.
**Also available 2017-2023 only:** FSIS's employee-based `Size` field (Large 500 or more employees, Small 10-499, Very Small fewer than 10 employees or under $2.5 million sales; "does not correlate highly with production volume" per FSIS). Blank in the 2024-2025 files.
**Reading:** `script0e-fsis-clean-all.py`, section size-panel (`size_scale`, `size_slaughter_cat`, `size_processing_cat`, `size_*_group`).

### D-72 · DECIDED 2026-12-04 (owner, in chat; no estimates read) · Primary activity of plants that do both: pounds comparison with a threshold
**Rule.** For a plant that slaughters and processes, both volumes are put on one scale, pounds of product per year, from the volume codes of the current scale. Slaughter pounds = head range of the slaughter code times product weight per head; processing pounds = 12 times the monthly range of the processing code. Product weight per head comes from the species flags: cattle 878 lb, hog 215 lb, other meat 61 lb, chicken 5.01 lb, other poultry 23.08 lb (USDA NASS 2025 summaries; to be re-checked against the source before citing). With several species the lightest and the heaviest weight bound the range. Open bins are closed at one decade (slaughter code 1 = 100 to 1,000 head; code 5 = 10 million to 100 million; processing code 1 = 1,000 to 10,000 lb a month; code 5 = 10 million to 100 million).
**Threshold.** The plant is primarily the activity whose pound range lies entirely above the other's. If the two ranges overlap the plants are "about equal" (`primary_ambiguous = 1`). The point comparison (geometric midpoints) is kept as `primary_slaughter_midpoint`.
**Applies to:** 2024-2025 only (the current scale). Combined types `type_primary_slaughter` / `type_primary_processing` = slaughter-only or primary slaughter; processing-only or primary processing. Interim columns (slaughter-only, processing-only, both) are always kept.
**Reading:** `script0e-fsis-clean-all.py`, `_primary_activity`.

### D-73 · DECIDED 2026-12-04 (owner, in chat; no estimates read) · Plants that do both and cannot be ranked count as slaughter
**Rule.** A plant that does both is primarily processing, or primarily slaughter by the pound comparison, only when the comparison is possible and the ranges do not overlap. In every other case it counts as primarily slaughter: ranges overlap (about equal), the plant is on the legacy scale (all of 2017-2023), it has no species flag (no product weight), or it has no slaughter or processing size code. `primary_basis` records the reason: `ok`, `overlap_tie_to_slaughter`, `legacy_scale_tie_to_slaughter`, `no_species_flag_tie_to_slaughter`, `missing_size_tie_to_slaughter`.
**Consequence stated plainly.** Every 2017-2023 plant that does both is primary slaughter by construction (6,933 species-flagged plant-years plus 781 with no species flag), so any series split by primary activity has a step at 2024 that is a rule, not a change in the world. Strict comparison decides 1,199 plant-years in 2024-2025.
**Reading:** `script0e-fsis-clean-all.py`, `_primary_activity`; counts in `qa-fsis/<date>_fsis_size_type_panel_metrics.csv`.

### D-74 · DECIDED 2026-12-04 (owner, in chat; no estimates read) · FSIS plant presence, types, snapshots, and missing data
**Presence (union rule).** A plant slaughters if any species flag is set, or the slaughter flag or slaughter volume code is positive, or its Activities text mentions slaughter; it processes if a product flag, the processing flag or a processing volume code is set, or (when not slaughtering) its Activities text mentions processing. The same rule in every year. Activities for the March 2024 and later files come from the same-month MPI directory (the new demographic files have no Activities column).
**Types (mutually exclusive):** slaughter only, processing only, both, other (warehousing, storage, import, export certification, identification; neither activity).
**Species groups:** cattle (beef, veal, dairy), hog, chicken, other poultry (turkey, duck, goose and others), other meat (sheep, goat, lamb, rabbit, bison and everything else).
**Snapshots.** One reference file per year, the demographic file nearest 1 October (2017 Oct, 2018 Sep, 2019 Oct, 2020 5 Oct, 2021 4 Oct, 2022 3 Oct, 2023 2 Oct, 2024 30 Sep, 2025 Oct). A single snapshot finds 96-97% of the plants seen in five snapshots. 2016 and 2007-2015 are not in this build (2007-2015 has directory files only: separate plan). No usable 2026 snapshot (one undated January 2026 file, last edit September 2025).
**Missing data are left missing.** Blank county code after the fills: 175 plant-years (342 before the manual and rule-based fills; the HUD local-file step is pending). About 105-136 slaughter plants a year have no size code and no species flag (slaughter known only from the Activities text). They are kept as slaughter plants, with size and species missing. A manual review of these plants by name and address is a possible later step.
**County codes** are reused from the April 2026 filled run by plant number when that run gives exactly one code, the state prefix agrees and the ZIP is unchanged (4,860 rows); fill method is recorded per row.
**Reading:** `script0e-fsis-clean-all.py`; plan `quality_reports/plans/2026-12-03_fsis-establishment-rebuild.md` (local).

### D-75 · DECIDED 2026-12-04 (owner, in chat; no estimates read) · Legacy volume cutoffs not found: the 1-5 categories are kept as given
**Decision.** The search for the pre-2024 definition of the volume codes is closed. Neither the 2016 FSIS documentation (docket FSIS-2014-0032-0025) nor any other source we could locate gives the legacy cutoffs or units. We keep the codes as FSIS published them: the 1-5 categorization is not recoded, rescaled or remapped in any year. 2017-2023 codes are used as given on the legacy scale and 2024-2025 codes as given on the current scale (`size_scale` marks which), as set in D-71.
**What this does not do.** It does not assume that a legacy code and a current code with the same number cover the same volumes. D-71 (two scales side by side, small / medium / large = codes 1-2 / 3 / 4-5) and D-73 (legacy plants that do both count as slaughter) stand unchanged.
**Limit to carry into any exhibit.** Counts or shares by size category across the 2023/2024 boundary compare codes, not volumes; a step at 2024 may reflect the change of scale, not a change in plants.
**Alternative not adopted:** treat legacy codes as having the current cutoffs (see "Not adopted" in D-71).
**Reading:** `script0e-fsis-clean-all.py`, section size-panel.

### D-76 · DECIDED 2026-12-04 (owner, in chat; no estimates read) · Panel scope: US states only, no territories
**Rule.** The county-year panel covers US states (the 50 states and DC, `US_STATE_CODES` in `functions.py`). Territories (Puerto Rico, Guam, US Virgin Islands, American Samoa, Northern Mariana Islands) are out of scope, for FSIS and for every other source.
**Why.** The agricultural series used in the panel are not kept for territories, and the rural county key the panel is built on contains no territory county.
**FSIS implementation.** `build_county_summary` in `script0e-fsis-clean-all.py` keeps only county codes whose state prefix is in `US_STATE_CODES`. Territory plant-years stay in the interim plant-year files (nothing deleted): 1,035 of 60,392 plant-years in the 2026-12-04 run (1,006 with a county code, 29 with none, including the 28 Puerto Rico rows that had no county code). No county-code fill is attempted for them.
**How the rest of the pipeline already treats them (read 2026-12-04).** `script0f-generate-panel.py` inner-joins every source to the rural county-year key (`non_large_metro == 1`), so a territory row cannot enter the panel; `script0a-identifiers.py` filters the 2024 population file to `US_STATE_CODES`. The panel `2026-10-25_panel.csv` contains 0 territory rows and 0 DC rows (DC is not in the rural key). Not verified: whether each raw agricultural source covers territories before the join.
**Reading:** `script0e-fsis-clean-all.py`, `build_county_summary`.

### D-77 · DECIDED 2026-12-04 (owner, in chat; no estimates read) · HUD ZIP-county crosswalk is the only ZIP source for FSIS county codes
**Rule.** A plant-year with no county code gets one from the HUD-USPS ZIP-County crosswalk (local workbooks from DataLumos project 219325): the December file of the same year (2025 uses December 2024, labelled `stand_in_dec_2024`), and within it the county holding the largest share of the ZIP's addresses (`tot_ratio`, then `res_ratio`, `bus_ratio`, `oth_ratio`). Ties break on county code. A plant-year with no ZIP of its own borrows the ZIP of the same plant's nearest other year (`zip_source = zip_from_other_year`). The county's share and the number of counties the ZIP spans are kept (`zip_hud_ratio_score`, `zip_hud_n_counties`). Top counties holding under 90% of a ZIP are used as they are (no top county falls below 50%).
**Removed as ZIP sources:** the manual ZIP workbook, HUD "stable across years" and our own coded rows ("known stable"); on the blank rows they added nothing beyond HUD. Moved to `z-archive/fsis-scripts-pre-combine/` (`step_manual_zip-removed-2026-12-04.py`). The API-based HUD lookup of 8 March 2026 is superseded by the local-file lookup (same format; the two agree on all 3,100 shared year-ZIP pairs).
**Non-ZIP fills unchanged:** Connecticut county names, unique city and state, plant-ID history, manual county labels. Territories are out of scope (D-76).
**Result (2026-12-04 run):** blank county codes 342 before fills, 25 after (24 mainland, 1 territory). HUD filled 290 rows (84 in ZIPs spanning more than one county; 10 where the top county holds under 90%); city-state 20; plant-ID history 7. Against the earlier filled file, 31 plant-years (7 ZIPs) now get a different county: 9 formerly filled from the manual workbook and 22 from the older ZIP fallback; all agree on the state. Open: which county is right for those 7 ZIPs.
**Limit.** HUD's top county agrees with the 58,521 codes we already hold on 96.3% of rows (98.2% for ZIPs inside one county, 92.2% for split ZIPs).
**Reading:** `script0e-fsis-clean-all.py`, sections `hud-lookup` and `fills`; `fips_fill_method = hud_zip_year`.

### D-78 · DECIDED 2026-12-04 (owner, in chat; no estimates read) · Manual ZIP-to-county decisions where HUD has no entry
**Rule.** Where the HUD crosswalk (D-77) has no county for a ZIP, a county found by hand may be entered. The single source is the `MANUAL_ZIP_DECISIONS` block in `script0e-fsis-clean-all.py` (ZIP, county FIPS, county and state, how it was found). It is applied only to plant-years still blank after the HUD fill and only when the FIPS state prefix matches the plant's state; rows it fills carry `fips_fill_method = manual_zip_research` and `zip_source = manual_research`. Each new entry is added to the table below in the same change.
| ZIP | County (FIPS) | How found | Date |
|---|---|---|---|
| 36702 | Dallas County, AL (01047) | ZIP is Selma, AL, county seat of Dallas County (owner's check, Wikipedia: Selma, Alabama) | 2026-12-04 |
**Result (2026-12-04 run):** 6 plant-years filled (ZIP 36702, 2017-2022); blank county codes 25 to 19. Still open: ZIP 38200 (TN, 6 rows) and ZIP 45241 (WI, 7 rows), plus 5 mainland rows with no ZIP and 1 territory row (out of scope).
**Reading:** `script0e-fsis-clean-all.py`, `MANUAL_ZIP_DECISIONS`, `step_deterministic`.

### D-79 · DECIDED 2026-12-04 (owner, in chat; no estimates read) · City-keyed manual decisions, and plant-years with no county code are dropped
**City-keyed manual decisions (extends D-78).** `MANUAL_CITY_DECISIONS` in `script0e-fsis-clean-all.py` maps (state, city) to a county for plants whose ZIP looks mistyped; applied only to rows still blank after the HUD and manual-ZIP fills, with the same state check. `fips_fill_method = manual_city_research`. Entries: Two Rivers, WI to Manitowoc County (55071), because the ZIP in the file (45241) is an Ohio ZIP; Obion, TN to Obion County (47131), because the ZIP in the file (38200) is not a listed ZIP. Both are "ZIP appears mistyped; county from the city in the file" (a ZIP typo in the source data is possible; not verified at source). 13 plant-years filled. Not changed: other rows of the Two Rivers plant that HUD assigned to another county through ZIP 54136 (possible ZIP and city conflict, open).
**Drop rule.** Plant-years still without a county code after all fills are not in the county-year summary (county-year counts need a county). They stay in the interim plant-year file, with `fips_code` blank. 6 plant-years of 60,392 (5 plants, 2017-2018, no usable ZIP or state, 1 of them a territory row).
**Result (2026-12-04 run):** blank county codes 342 before fills, 6 after; county-year summary 14,591 rows, 0 blank county codes, 0 territory codes.
**Reading:** `script0e-fsis-clean-all.py`, `MANUAL_CITY_DECISIONS`, `build_county_summary`.

### D-80 · DRAFT 2026-12-04 (proposed by Claude, owner to confirm; September 2012 snapshot is the owner's instruction; no estimates read) · FSIS plants 2007-2025: activities-only presence, one plant key, one snapshot per year
**Rule.** One establishment-year table covers 2007-2025 (`script0e-fsis-clean-all.py`, section `directory-years`). 2007-2016 come from the FSIS meat, poultry and egg inspection directory files (activities text, city, state, ZIP, grant date; no size, species, type or primary activity); 2017-2025 are the `interim_filled` rows exactly as built under D-71 to D-79 (60,392 plant-years, unchanged). Size, species, type and primary-activity columns are blank before 2017.
**Presence definition (the same in every year).** Flags are computed from the activities text only, after lower-casing and collapsing white space: `act_slaughter` (text contains "slaughter"), `act_processing` ("processing"), `act_both`, `act_slaughter_only`, `act_processing_only`, `act_other` (neither word), `act_meat_slaughter` ("meat slaughter"), `act_poultry_slaughter` ("poultry slaughter"). A blank text gives missing flags, not zero (20-57 plants a year in 2017-2025; 300-1,200 a year in 2007-2015). In 2013-2015 54% of the blank-text plants carry voluntary-inspection (V) numbers and 7% grant-type (G), 36% meat (M) numbers; the M-number plants may be slaughter or processing plants that the flags miss, which is unmeasured. The meat and poultry split is missing before 2016: the 2007-2015 directories say only "Slaughter". The 2017-2025 flags can differ from `slaughterhouse_present_year` (D-74, union rule with species flags); the activities-only flag is the one comparable across the 2016/2017 break.
**Snapshot rule (extends D-74).** One directory file per year, the one nearest 1 October (month from the file-name prefix, dated the 15th; ties to the later date). October is available as .xls in every year 2007-2016. The PDF-only months and 2006 (all PDF) are not read. The one exception: 2012 uses the September file, not October, because the October 2012 file lists about 650 fewer plants (6,133 after collapsing, against 6,641 for September and 6,761 for October 2013); owner's instruction in chat, 2026-12-04. 2016 comes from the directory (the 2016 demographic file stays out, D-74).
**Plant key.** 2017-2025 plants are `ID:<establishment_id>`. Directory files carry only an establishment number, in three spellings (`19821-P19821`, `M19821-P19821`, `M19821+P19821`, plus a "13561  M-13561  P" form in 2011). Numbers are rewritten to one spelling (typed parts M, P, V, I, G with leading zeros dropped, joined by "+"; a bare number is a meat number). A directory number takes the 2017-2025 id when the full number belongs to exactly one id (`id_number_exact`), else when its known parts all point to one id (`id_token`, for plants that added or dropped a number); otherwise the key is `NUM:<number>` (plant absent from 2017-2025, or conflicting links, 16 plant-years). Two directory rows reaching one key in a year are collapsed to one plant-year (activities joined). Limits: a plant outside 2017-2025 whose number changes within 2007-2016 gets two keys; two plants sharing a number part would be merged.
**Continuity check (plants present in both years, 2026-12-04 run).** 2016 to 2017: 96.2% of 2016 plants are found in 2017 and 94.1% of 2017 plants in 2016 (6,033 plants), against 94-97% for other adjacent years inside 2017-2025. With September 2012, 2011 to 2012 is 92.3% (2012 plants found in 2011: 87.0%). The lowest share is 2015-2016 (88% of 2015 plants found in 2016; 2016 lists 6,271 plants against 6,746 in 2015, cause not examined).
**County codes for 2007-2016 (order; each step fills blanks only and passes the state-prefix guard of D-77).** (1) the same plant's code in its nearest 2017-2025 year (49,536 plant-years); (2) HUD ZIP-county, December file of the plant's year (D-77 rule), available 2010-2016 only (8,200); (3) the same plant's code in its nearest year from any source, which picks up years just coded by HUD (4,660; a step added to the order of the brief); (4) the one county of the plant's city and state among coded rows (904). **HUD gap 2007-2009:** no HUD workbook exists for those years and no later file is used as a stand-in, so those plant-years rely on steps 1, 3 and 4. Plant-years still without a county: 340 (2007), 215 (2008), 112 (2009), at most 3 a year from 2010 (of the 2007-2009 counts, 11, 7 and 3 are territory plants, out of scope under D-76). No manual entries are added for 2007-2016. Plant-years without a county stay in the establishment table and are left out of the county summary (D-79).
**Plant tracking.** `first_year_seen`, `last_year_seen`, `n_years_seen`, `gap_before_year` (1 if the plant was seen earlier and is absent the previous year; 1,059 plant-years). A plant missing from one snapshot and back the next year is indistinguishable from a closure and reopening, and a changed number that no rule links looks like exit plus entry.
**County-year summary.** `n_<flag>` (plants) and `any_<flag>` (0/1) for each flag, plus `n_unique_establishments` and `n_activity_text_missing`, keyed by `fips` and `year`, 2007-2025, 50 states and DC (D-76), 29,769 county-years. Counts and dummies are missing where the flag is undefined (meat and poultry split before 2016); plants with a blank text are counted in `n_unique_establishments` only. For 2017-2025 `n_unique_establishments` equals the existing filled county summary in all 14,591 county-years. This file is the descriptor script0f could later merge; script0f is not changed.
**Alternatives not adopted:** stand in the 2010 HUD file for 2007-2009; link plants by name and address (not used: identifying fields stay out of the new table).
**Reading:** `script0e-fsis-clean-all.py`, section `directory-years`; QA tables `*_fsis_directory_years_*.csv` in the qa-fsis folder.
**Approved by the owner in chat, 2026-12-04 ("approve D80").** Status DRAFT above is kept as written; this line supersedes it. Analysis use starts in 2010 (D-84).

### D-81 · DECIDED 2026-12-04 (owner, in chat; no estimates read) · Activity dummies: derivation and which sets are mutually exclusive
**Source of every column below:** the plant's activities text (lower-cased, whitespace collapsed); a blank text gives a missing value, not 0. Plant level, then county level: `n_<name>` counts plants, `any_<name>` = 1 if `n_<name>` > 0.
| Column stem | Rule on the activities text | Set |
|---|---|---|
| `slaughter` | contains "slaughter" | overlapping |
| `processing` | contains "processing" | overlapping |
| `both` | contains both words | overlapping (equals slaughter x processing) |
| `slaughter_only` | slaughter, no processing | exclusive set A |
| `processing_only` | processing, no slaughter | exclusive set A |
| `both` | as above | exclusive set A |
| `other` | neither word | exclusive set A |
| `meat_slaughter`, `poultry_slaughter` | contains "meat slaughter" / "poultry slaughter" (blank before 2016) | subsets of `slaughter`, can both be 1 |
**For regressions.** Set A (`slaughter_only`, `processing_only`, `both`, `other`) is exclusive and exhaustive for a plant: use three of the four with one left out, or drop the intercept. Never enter `slaughter`, `processing` and `both` together (collinear). At the county level the `any_` versions of set A are not exclusive across plants, so a county-level set needs a rule (for example, a county's category by its plants' combination) before use. The simplest reasonable choice is a single `any_slaughter` (or `any_processing`) versus none.

### D-82 | 2026-12-04 | One FSIS county-year file, with "site" naming | DECIDED by the user in chat (naming and file structure only; no estimand, sample or specification changes)
- **What.** `script0e` section `fsis-panel` joins the 2017-2025 size/species/type counts and the 2007-2025 activity counts and dummies on (fips, year) into one file, `clean/<date>_fsis_county_year_sites_2007_2025.csv`. `script0f` merges only that file. Counties with no listed site stay absent (merged with the County Health Rankings data later).
- **Naming.** County-level FSIS columns say "site" (a listed FSIS plant), never "establishment", so no FSIS column can collide with a CAFO column. `n_sites` is one column for 2007-2025 (the two earlier copies agree on all 14,591 shared county-years). Union-rule counts (D-74) end in `_union`: `n_slaughter_union`, `n_processing_union`, `n_meat_slaughter_union`, `n_poultry_slaughter_union`. Activities-only counts (D-80) keep `n_<activity>` and `any_<activity>`. The panel suffix `_fsis` is unchanged.
- **Renames in readers.** `n_unique_establishments_fsis` to `n_sites_fsis`; `n_slaughterhouse_present_establishments_fsis` to `n_slaughter_union_fsis` (this is `FSIS_COLUMN` in `designs.py`); `n_processing_present_establishments_fsis` to `n_processing_union_fsis`; `n_meat_slaughter_establishments_fsis` to `n_meat_slaughter_union_fsis`; `n_poultry_slaughter_establishments_fsis` to `n_poultry_slaughter_union_fsis`. Plant-year (raw-field) names such as `establishment_id` are unchanged.
- **Evidence.** Rebuilt `panel_fsis` (46,129 rows, 54 `_fsis` columns): every renamed column equals its earlier value; `n_sites_fsis` is now filled from 2007, where `n_unique_establishments_fsis` was blank before 2017. Both definitions of presence (union and activities-only) are kept side by side; which one feeds the designs is still open.
- **Update, same day (user: "keep it simple").** The combined file keeps only: `n_sites`; the four exclusive activity boxes `n_type_slaughter_only`, `n_type_processing_only`, `n_type_both`, `n_type_other`; `n_type_primary_slaughter` (slaughter only plus "both") and `n_type_primary_processing` (processing only), each with an `any_type_*` 0/1 version; `n_type_missing` (sites with a blank Activities text, 2007-2016); species and size counts (2017+). A "both" site is primary slaughter in every year before 2024 (D-73 extended to 2007-2016 by the user, because volume codes do not exist or cannot be compared); 2024+ keeps the pound comparison (D-72), which the panel (to 2023) does not reach. 2007-2016 boxes come from the Activities text alone; 2017+ from the all-signals rule (D-74), so the rule changes at 2017 (they differ in 11 of 18,951 county-years for slaughter). Dropped from the file: the text-only `n_`/`any_` set (`n_slaughter`, `n_processing`, `n_both`, `n_meat_slaughter`, `n_poultry_slaughter` and the rest), the `*_union` counts, `n_primary_*`, `n_activity_text_missing`. `FSIS_COLUMN` in `designs.py` is now `n_type_primary_slaughter_fsis` (equal to the old slaughter count in 2017-2023 before D-83). Species and size each have a count and a 0/1 `any_` version (2017+, blank before): species `cattle`, `hog`, `chicken`, `other_poultry`, `other_meat` (overlapping, a site can have several; the broad meat and poultry columns are dropped as duplicates of these); size by activity, codes 1-5, missing, small/medium/large.

### D-83 | 2026-12-04 | FSIS Connecticut plants: county code in the geography the rural key uses that year | DECIDED by the user in chat ("can we fix connecticut"); data-linkage fix, no estimand or specification change, no estimates read
- **Problem.** The rural key (and County Health Rankings) use Connecticut's 8 old counties (09001-09015) through 2022 and the 9 planning regions (09110-09190) from 2023. About 500 FSIS plant-years in 2007-2022 carried planning-region codes from the prior run, so 731 Connecticut plant-years found no key row and were dropped by the `script0f` inner join.
- **Rule.** `script0e` function `harmonise_ct_county_era`: a Connecticut plant-year whose code is from the other geography is reassigned from the HUD December ZIP-County file of that year (2010 file for 2007-09, 2024 file for 2025), keeping only codes of the right geography and taking the county with the largest `tot_ratio`; failing that, the same plant's code in the nearest year of the right geography; failing that, blank. The old code is kept in `fips_code_before_ct_era`; `fips_fill_method` is `ct_era_hud_zip`, `ct_era_est_history` or `ct_era_unresolved`.
- **Evidence.** 313 wrong-geography plant-years in 2017-2025 (312 reassigned by ZIP, 1 blank in the first pass), plus 1 in 2007-2016. After the rerun all 965 Connecticut plant-years in 2007-2023 match a rural-key row; the only plant-years without a key row are territories.
- **Not covered.** Plants whose true location was in a different county than the ZIP's largest-share county (split ZIPs) are assigned by the largest-share rule, as elsewhere (D-77).

### D-84 | 2026-12-04 | FSIS designs: window 2010-2023, treatment = any site that slaughters, presence only | DECIDED by the owner in chat; no outcome estimates read (cohort sizes were counted, see below)
- **Window.** FSIS designs use 2010-2023 (owner: "keep 2010- forward only"). 2007-2009 stay in `panel_fsis` but are not used: no HUD county file exists for those years (D-80). Replaces the 2017-2023 window of D-60 and D-63 to D-66 (`FSIS_WINDOW` in `designs.py`).
- **Treatment.** A county is exposed in a year when it has at least one site that slaughters: `any_type_primary_slaughter_fsis` (slaughter only, or both). Through 2023 every "both" site ranks slaughter (D-73, D-82), so this equals any slaughter activity. Comparable across the 2016/2017 source change (D-80).
- **Presence, not size.** Entry and exit designs use presence only. Size codes 4-5 (D-63) exist only from 2017 and give 2-6 entering counties a cohort, so they stay for description and visuals. One FSIS treatment builder (`designs.fsis_designs`) feeds every FSIS script.
- **Cohort sizes under this rule (counted 2026-12-04, before any estimate), entry = no slaughter site in 2010:** 2,096 counties at risk; cohorts 2011-2023 of 28, 37, 9, 28, 6, 50, 32, 12, 14, 19, 26, 27, 47 counties. Exit (slaughter site in 2010): 629 at risk; cohorts of 3-18. The 2016 entry cohort (50) is inflated: 25 of those counties had sites with unknown activity in 2010-2015.
- **Open, for the owner:** (a) the rule for county-years with unknown-activity sites (2010-2016: 1,419 county-years); (b) what happens to cohorts below the 10-county minimum of `estimators.att_gt_table`.
- **Update, same day (owner).** FSIS entry and exit designs are no longer used; the cohort counts above are kept as the record only, and open item (b) is closed. FSIS enters the analysis as a yearly presence measure (2010-2023) and through the CAFO x FSIS interaction. Size and species stay blank before 2017; no fill.
- **Update, same day (owner: "Set to missing").** Unknown activity: a county-year in which any listed site has a blank Activities text has FSIS presence and count set to missing (not 0), so it drops from FSIS estimates for that year. 1,419 county-years in 2010-2016; none from 2017.
- **Update, same day, supersedes "Set to missing" (owner: "put in slaughter if it reports a facility but we don't know what it does").** A listed site with unknown activity (blank Activities text, 2010-2016) counts as a slaughter site: count = sites that slaughter + unknown-activity sites; presence = count > 0. No county-year is set missing for this reason. Affects 1,419 county-years in 2010-2016.
- **Update, same day (owner, supersedes the "Set to missing" line above).** A listed site whose activity is unknown (blank Activities text, 2010-2016) counts as a slaughter site; the county-years are kept (owner's edit to `designs.fsis_designs`). Presence = 1 in 10,398 of 37,954 county-years in 2010-2023 (8,979 of 36,535 under the missing rule). Owner also asked for the simple comparison with year effects only (`script4k-fsis.py --only compare`): y = year + c S + controls, no county effects, state-clustered; a with-versus-without comparison, not a causal design.

### D-85 | 2026-12-05 | FSIS state + year FE model: migrant-composition controls as a robustness check | DRAFT; requested by the owner AFTER seeing the state + year FE results
- **Specification.** y_it = a_s + l_t + b S_it + d_H %Hispanic_it + d_E %NotProficientEnglish_it + X_it'g + e_it, SEs clustered by state, on the common sample 2011-2023 (English proficiency starts in 2011). Columns: (1) the control set of 8 (includes %Hispanic); (2) %Hispanic replaced by %not proficient in English; (3) both. Joint test of d_H = d_E = 0 (F(2, G-1)) and lincom d_H + d_E, both in percentage points. `script4k-fsis.py --only migrant`.
- **Why.** Owner's concern: omitted migrant composition (migrants may commit less crime) could bias the slaughter coefficient. %not proficient in English is candidate #7 (register table above), labelled a possible mediator (plants recruit immigrant labour); its pre-trend was flat.
- **Status.** Robustness only; the reported specification and the control set of 8 (D-16, D-31) are unchanged. Owner to decide whether a non-mediator migrant measure (a predetermined or shift-share share) is added.
- **Addendum 2026-12-06 (owner request): base-year share.** H0_i = %Hispanic in 2000 (panel `%_hispanic`, ten years before the FSIS window, so 2010-2023 plants cannot have caused it), entered as H0_i x year: (4) the control set of 8 + sum_y g_y H0_i 1[t=y]; (5) the same with the yearly %Hispanic dropped (no contemporaneous migrant term, so no mediator). Joint F(k, G-1) on the g_y. Counties without a 2000 value (5) are dropped from all five columns, so (1)-(3) shift slightly from the 2026-12-05 run. Caveat: H0 can itself reflect plants that existed before 2010 (FSIS data start in 2007). Still a draft; the owner decides.
- **Addendum 2026-12-06 (owner request): 2000 foreign-born share.** F0_i = foreign born / total population, Census 2000 SF3 P021 (P021013 / P021001), pulled by `script0c-health-controls.py --only base2000` (Census API key from the environment). Columns (6) control set of 8 + F0_i x year and (7) F0_i x year in place of the yearly %Hispanic; same sample as (1)-(5). Corr(F0, H0) = 0.71 across counties. Same caveat as H0. Still a draft; the owner decides.

### D-86 | 2026-12-06 | FSIS slaughter presence x log CAFO count, four CAFO measures, state + year FE | DRAFT; requested by the owner in chat (four measures named by the owner; FE, window and the rest of the specification are mine, copied from the D-84 state + year FE model); written before any estimate was run
- **Specification.** y_it = a_s + l_t + b1 S_it + b2 log(1 + C_it) + b3 S_it x log(1 + C_it) + X_it'g + e_it; S = FSIS slaughter presence (D-84); X = the control set of 8 (D-16, D-31); state and year fixed effects; SEs clustered by state; 2010-2023, each outcome over its available years; the same samples as `script4k-fsis.py --only statefe`. Four regressions per outcome, one per C (owner): (1) any CAFO = operations of every size, cattle + hogs + chickens (`bin_sum_cafo`, D-51); (2) large CAFO = large operations, cattle + hogs + chickens (`large_cafo`); (3) large dairy (`cafo_dairy_large`); (4) large beef (`cafo_beef_large`). Counts are census-wave values carried forward to the inter-census years (as in the panel); a missing count from 2002 on is 0 (D-34). 7 outcomes x 4 measures = 28 regressions. `script4k-fsis.py --only interaction`.
- **Reading.** b3 is the difference in the slaughter-site gap per unit of log(1 + C): whether the gap between counties with and without a slaughter site is larger where there are more CAFOs. Same caveat as D-84 state + year FE: a comparison within state and year, not a causal effect. Holm over the 7 outcomes for b3 within each measure.
- **Why these FE.** The owner asked for the same specification as the FSIS presence model shown in the deck (state + year FE). With county FE, log(1 + C) is identified only by census-wave changes, which the FSIS window (2010-2023) crosses at 2012, 2017 and 2022.
- **Status.** Draft; the owner decides whether it is reported. Not in the reported set.

### D-87 | 2026-12-06 | Power of the large-dairy first-expansion design for Frequent Mental Distress, by placebo simulation | DRAFT; requested by the owner in chat after seeing the estimate (148 per 100,000, p = 0.043); method written here before any simulated result was read
- **Design simulated.** The reported regression: Frequent Mental Distress per 100,000 on E2 (first expansion of large dairies, absorbing), the control set of 8 (D-16, D-31), county + year FE, SE clustered by state; 21,554 county-years, 146 counties switch inside 2016-2023.
- **Method.** Within each state, the observed county first-expansion years (including never) are shuffled across that state's sample counties, so each state keeps its count of counties per cohort (the cluster structure of treatment); the real outcome is kept. One TWFE fit per draw gives b0 and the clustered SE; a constant effect delta added to treated post-period county-years shifts the estimate by exactly delta and leaves the SE unchanged. Power(delta) = share of draws with p < 0.05 (t with G-1 df); size-corrected power uses the 95th percentile of |b0/SE0| as the critical value. 1,000 draws, seed 20261206.
- **Alternatives not taken.** The D-47 permutation scheme (shuffle among ever-treated counties only): there the placebo treated set is the real treated set reshuffled, so a real effect leaks into the null; for power a placebo set of untreated counties is needed. Analytic MDE from the reported SE (2.8 x SE): kept as a cross-check only, it treats the SE as known.
- **Limits.** Constant, immediate effect; placebo counties are random rural counties in the same state, not dairy counties.
- **Code.** `script4c-inference.py --only power` (was `script4m-power.py`). Status: draft; diagnostic, not a reported estimate.
- **Addendum 2026-12-06, AFTER reading the first run.** The placebo estimates were not centred on zero: mean +66 per 100,000 (SD 47, 93% positive) under the within-state shuffle. To separate leakage of a real effect from state-level trends, a second scheme was added (`--scheme clean`): each state's real cohort years go to random never-expanded counties of that state and the sample is never-expanded counties only. Its placebo mean is +93 (SD 54, 96% positive), so the positive placebo effect is not leakage: never-expanded counties in the same states with the same timing show it too. Consequences, both labelled as decided after seeing results: (1) power is computed on the centred draws (b0 - mean b0) and the mean is reported as a placebo bias; (2) the estimate's position in the raw placebo distribution (one-sided share of b0 >= 148) is reported. Whether the design needs state x year effects or state trends is the owner's decision; nothing in the reported specification changed.

### D-88 | 2026-12-18 | Census-timing designs for the large-dairy first expansion and first entry | DECIDED by the owner in chat ("approve plan"); requested AFTER seeing the gap between the static estimate (0.096) and the event-time estimates (0.037) and the event-time paths; the three designs, their samples and the reading rule are written here before any of their results is read
- **Why.** CAFO counts exist only in census years (2002, 2007, 2012, 2017, 2022) and are carried forward, so an event dated at census year g happened somewhere in (g-5, g]. Callaway-Sant'Anna compares each year with year g-1 (`estimators.att_gt_table`), which may already be treated. On one sample (32,034 county-years, 283 switchers) TWFE is 0.096 and Callaway-Sant'Anna 0.037; already-treated comparisons are 0-7% of the TWFE pool with no negative weights and static stacked DiD is 0.093, so the gap is the baseline period, not sample size or forbidden comparisons.
- **Designs (all three reported, none selected on results).** Outcomes Poor MH Days and Frequent Mental Distress; treatments E2 (first expansion) and E3 (first entry), large dairy; the control set of 8 (D-16, D-31); SEs clustered by state.
  - **(a) Census-wave panel.** Census years only: y_iw = a_i + d_w + b D_iw + X_iw'g + e_iw. Poor MH Days: waves 2012, 2017, 2022; Frequent Mental Distress: 2017, 2022. Low power, stated in advance.
  - **(b) Base year g-5.** Callaway-Sant'Anna, covariate-adjusted, with 4 years of anticipation: ATT(g,t) = E[y_t - y_{g-5} | G = g] - E[y_t - y_{g-5} | never treated, or first treated after max(t, g) + 4]. A cohort whose year g-5 has no outcome is dropped (Poor MH Days: the 2012 cohort; Frequent Mental Distress: the 2017 cohort). The overall effect averages t >= g; years g-4..g-1 are reported separately.
  - **(c) Window dropped.** TWFE and stacked DiD on the yearly panel without each treated county's years g-4..g-1.
- **Reading rule, fixed now.** If the estimates for years g-5 and earlier are flat among themselves and (a)-(c) agree, the rise inside the census window is read as mis-dated treatment; if those earlier years trend, it is read as a pre-trend. Either way the result is reported.
- **Also.** The stored event-time paths re-expressed relative to year -5 (re-normalisation of point estimates only, no new estimation, no SEs).
- **Code.** `estimators.att_gt_table(..., anticipation=0)` and `run_cs(..., anticipation=0)` (default reproduces every stored result); `script4a-estimates.py --only timing`. Robustness; the reported set (D-32) is unchanged until the owner decides.

### D-89 | 2026-12-18 | FSIS slaughter presence x baseline CAFO count, county + year FE | DECIDED by the owner in chat (baseline years 2007 and 2012, "just run both"); written before any estimate is run
- **Specification.** y_it = a_i + l_t + b1 S_it + b3 S_it x log(1 + C_i,b) + X_it'g + e_it; S = FSIS slaughter presence (D-84), yearly; C_i,b = the county's CAFO count in census year b, b = 2007 and b = 2012, run separately; C in {any CAFO, large CAFO, large dairy, large beef} (as D-86); county and year FE (the main effect of C_i,b is absorbed); the control set of 8; SEs clustered by state; 2010-2023. 7 outcomes x 4 measures x 2 base years = 56 regressions.
- **Why.** Only S varies within county, and S is observed yearly, so no carried-forward census value identifies b1 or b3 (the owner's timing concern). b = 2007 is before the window; b = 2012 is nearer but inside it, so S in 2010-2012 can have affected it (stated in advance).
- **Reported with it.** The number of counties whose S changes inside the window, by tercile of log(1 + C_i,b) among counties with C > 0 and for C = 0; Holm over the 7 outcomes for b3 within each measure and base year; a joint test of 3 leads of S (pre-trend check).
- **Status.** Exploratory; not in the reported set. The D-86 state + year FE table stays as the descriptive comparison. `script4k-fsis.py --only interaction-fe`.
- **D-88 addendum 2026-12-18, AFTER reading the results.** Poor MH Days, first expansion: (a) 0.142 (SE 0.068), (b) 0.186 (0.058), (c) 0.149 (0.072) TWFE and 0.148 (0.069) stacked, against 0.096 TWFE and 0.037 Callaway-Sant'Anna with base year g-1; years g-7 and g-6 are 0.00 to -0.02. By the rule written above this reads as mis-dated treatment. A by-cohort look, made after seeing these numbers and not part of the pre-stated rule, qualifies it: for the 2017 cohort (95 counties) the estimates relative to 2012 are 0.01 to 0.05 in 2013-2015 and 0.18 in 2016, then 0.17 to 0.23 through 2023, so the whole rise is one step in 2016, the year the County Health Rankings measure changed method (D-62); the 2022 cohort (45 counties, base 2017) is -0.02 to 0.01 in 2018-2021 and 0.05, 0.13 in 2022, 2023. The designs cannot tell an effect that arrived in 2016 from a measurement step that differs for expanding counties. Frequent Mental Distress rests on the 2022 cohort only (45 counties): 38 to 152 per 100,000, SEs 130 to 146. Not resolved; the owner decides the next check.
- **D-89 addendum 2026-12-18, results.** No interaction term survives Holm in any of the 8 measure-by-base-year families (smallest adjusted p 0.28). Smallest unadjusted: Frequent Mental Distress, large beef, base 2012, -130 per 100,000 per unit of log count (SE 62, p 0.040), the opposite sign to the D-86 state + year FE estimate (+70). The joint lead test rejects at 5% in 9 of 56 cells (crime and deaths of despair). Counties whose slaughter presence changes: 583 (Poor MH Days sample), 294 (Frequent Mental Distress).

### D-90 | 2026-12-18 | The D-88 timing designs for every livestock type and three size scopes | DECIDED by the owner in chat, after seeing the D-88 large-dairy results (few switching counties for Frequent Mental Distress); the grid, samples and correction are written here before any of these results is read
- **Grid (owner).** Type: dairy, beef, cattle (dairy + beef), hogs, all CAFOs (the panel's generic columns: cattle + hogs + chickens, D-51). Size scope: large; large + medium; all sizes (small + medium + large). 15 cells. Chickens alone are not run (not in the owner's list); they enter through "all CAFOs".
- **Per cell.** Exactly D-88: outcomes Poor MH Days and Frequent Mental Distress; first expansion (E2) and first entry (E3), defined on the cell's count by the same census-wave rule (`designs.cafo_designs`); the stored yearly TWFE and Callaway-Sant'Anna (base g-1), and designs (a) census years only, (b) Callaway-Sant'Anna with base year g-5, (c) years g-4..g-1 dropped (TWFE, stacked DiD); the control set of 8; SEs by state; seed and draws as D-88.
- **Stated in advance.** (i) The cells overlap (cattle contains dairy and beef; all CAFOs contains everything; wider scopes contain narrower ones), so they are not 15 independent tests. (ii) With small operations counted, most counties have a count above zero in every wave, so first entry has few events and first expansion means "the count of operations rose", which is a weaker event than a new large operation. (iii) Holm across the 15 cells within each outcome x design x estimator row. (iv) The Poor MH Days caveat of the D-88 addendum (the 2017 cohort's step in 2016) applies to every cell; the by-cohort table is written for every cell. (v) Exploratory; the reported set (D-32) is unchanged.
- **Code.** `designs.cafo_designs(scope="large_medium")` (new scope value; "large" and "all" unchanged); `script4a-estimates.py --only timing-types`; files `<date>_4a-timing_by_type_{results,cs_event_time,cohort_year}.csv`.
- **D-90 addendum 2026-12-18, results.** 360 estimates, 0 failed. Poor MH Days, first expansion, design (b): dairy / large 0.186 is the only cell that survives Holm across the 15 cells; hogs / large 0.112 and hogs / large + medium 0.091 are significant unadjusted; hogs / all sizes is negative in every timing design (-0.11 to -0.15); beef, cattle and all-CAFO cells are between -0.02 and 0.12 and not significant. Widening dairy to large + medium or all sizes gives about zero (0.004, -0.010). Frequent Mental Distress: switching counties rise from 45 (dairy / large) to as many as 261, but no cell is significant after Holm in design (b), signs are mixed, and hogs / large and large + medium are negative (-299, -282, unadjusted p < 0.05). By cohort (2017 cohort, base 2012, Poor MH Days): in every cell where the estimate moves, it moves between 2015 and 2016 (dairy / large 0.05 to 0.18; hogs / large 0.02 to 0.18; hogs / large + medium 0.05 to 0.16; beef / large + medium 0.06 to 0.14; hogs / all 0.04 to -0.12) and is flat afterwards; 2014 and 2015 are equal in every cell (the carried-forward County Health Rankings year). The question left by the D-88 addendum (effect arriving in 2016, or a measurement step) is therefore not specific to dairy.
- **D-90 addendum 2026-12-18 (owner: "add chickens"), written before any chicken result is read.** Chickens (layers; `cafo_chickens_*`) are added as a sixth type, so the grid is 18 cells and the whole section is re-run so that Holm covers all 18; the 15-cell files of the same day are moved to `Data/output/_archive/2026-12-18_superseded/` by `out_file`. The 15-cell results existed when this was requested. Everything else in D-90 is unchanged.
- **D-90 addendum 2026-12-18, results of the 18-cell run (chickens added).** 432 estimates, 0 failed; the dairy / large rows equal the D-88 file exactly (24 of 24). Holm p-values are now over 18 cells and replace the 15-cell ones. Chickens, large and large + medium: no estimate distinguishable from zero under any design (Poor MH Days base g-5: -0.082, SE 0.084, and -0.002, SE 0.073). Chickens, all sizes: Poor MH Days negative with years g-4..g-1 dropped (first expansion -0.45, SE 0.14, Holm 0.06; first entry stacked -0.38, Holm 0.05) on 68 and 39 switching counties; Callaway-Sant'Anna on the same cell has SEs of 0.7 to 1.7, so that cell is not stable. Across all 18 cells, the only Callaway-Sant'Anna base g-5 estimate with Holm below 0.05 is large dairy, Poor MH Days, first expansion (0.186, Holm 0.022).

### D-91 | 2026-12-18 | Falsification check of the 2016 step in Poor MH Days: counties whose large-operation count did not newly expand in 2013-2017 | DECIDED by the owner in chat ("Run the check"), AFTER seeing the D-88 and D-90 by-cohort tables; groups, statistic and reading rule are written here before any result of the check is read
- **Question.** The 2017 cohort's Poor MH Days estimate rises in one step between 2015 and 2016, the year the County Health Rankings measure changed method. Is that step tied to a new expansion, or do counties with no new expansion in 2013-2017 show it too?
- **Statistic.** step_G = E[y_2016 - y_2015 | G] - E[y_2016 - y_2015 | comparison], covariate-adjusted as in `estimators.att_gt_table` (the control set of 8 measured in 2015), SE from 300 state bootstrap draws (seed 20260928). The same difference is reported for every year against 2015.
- **Comparison group, the same for every G.** Counties with no large operation of the type in any census year 2002-2022.
- **Groups G (large operations; run for dairy and, because D-90 showed the same step, hogs).** R: first expansion dated 2017 (the real cohort). P1: first expansion dated 2012 or earlier and the count did not rise between the 2012 and 2017 censuses (already treated, no new expansion). P2: first expansion dated 2012 or earlier and the count rose again 2012 to 2017 (repeat expansion). P3: never an expansion, large operations present in both 2012 and 2017 (stable presence). P4: first expansion dated 2022 (the expansion comes after 2017).
- **Reading rule, fixed now.** If P1, P3 and P4 show a step near zero and R shows the step, the step is tied to a new expansion in 2013-2017 (P2 is then expected to be positive too). If P1 or P3 show a step of similar size to R (their 95% intervals include R's estimate and exclude zero), the step belongs to counties that have large operations, whatever the timing of expansion, and is read as a measurement step; the base-year g-5 estimates of D-88 are then not evidence of an effect. Anything between is reported as unresolved.
- **Limits stated in advance.** Small groups (P1, P3 sizes are reported); an effect that grows with time since expansion would give P1 a positive slope but not a single-year step; the check does not use Frequent Mental Distress (no 2015 value).
- **Code.** `script4a-estimates.py --only step2016`; file `<date>_4a-timing_step2016.csv`.
- **D-91 addendum 2026-12-18, results.** Change in Poor MH Days from 2015 to 2016, group minus never-present counties (SE): **dairy** R 0.148 (0.054), 88 counties; P1 0.007 (0.061), 257; P2 0.081 (0.101), 116; P3 0.041 (0.059), 82; P4 0.080 (0.109), 39. **hogs** R 0.223 (0.067), 129; P1 0.158 (0.052), 300; P2 0.321 (0.091), 128; P3 0.190 (0.070), 110; P4 0.159 (0.065), 82. By the rule above: for hogs every group, including the three with no new expansion in 2013-2017, shows a step whose interval excludes zero and includes R's, so the hog step is a measurement step and the D-90 hog estimates with base year g-5 are not evidence of an effect. For dairy no placebo group meets the measurement condition (P1 is 0.007 and its interval, -0.11 to 0.13, does not reach R's 0.148; P3 and P4 are positive, not significant, with intervals that include both zero and 0.148), so the dairy step is not shown to be a measurement step; it is also not shown to be an effect: P3 and P4 are too imprecise to call "near zero", the R minus P1 difference was not tested formally, and the hog result shows that the 2016 method change does move some groups of livestock counties relative to others. Status: dairy unresolved, leaning to a step specific to the counties that expanded in 2013-2017.

### D-92 | 2026-12-18 | Romano-Wolf adjustment across the 18 type-by-size cells, on a state bootstrap that keeps repeated states | DECIDED by the owner in chat ("can we use romano-wolf please"), AFTER seeing the D-90 results with Holm; the method is written here before any Romano-Wolf result is read
- **Defect found while preparing it (authenticated 2026-12-18, before any new result).** `estimators.run_cs` draws states with replacement but then keeps each drawn county once (`pd.unique`), so a state drawn twice counts once. That is a subsample of about 63% of the states, not a bootstrap, and its spread understates the standard error. Check on Poor MH Days, large dairy, first expansion, 300 draws, same seed: base year g-1, SE 0.0278 as stored against 0.0347 with repeated states kept; base year g-5, 0.0576 against 0.0721. **Every stored Callaway-Sant'Anna standard error and p-value in the project is affected (too small by roughly one fifth); point estimates are not.** `run_cs` is not changed here: changing it changes reported numbers and is the owner's decision (open item).
- **Method.** For each outcome (Poor MH Days, Frequent Mental Distress) and design (E2, E3), the family is the 18 cells' Callaway-Sant'Anna estimates with base year g-5 (D-88 b, D-90). One set of 999 state draws (states drawn with replacement from all states in the panel, seed 20261218) is used for every cell, and a state drawn k times enters k times. SE_k = SD of the bootstrap estimates; t_k = estimate_k / SE_k; null-centred bootstrap statistics (estimate*_kb - estimate_k) / SE_k; step-down adjusted p-values from `inference_tools.romano_wolf`. Reported with it: the unadjusted p (normal, from SE_k), Holm over the same 18, and the stored SE for comparison.
- **Why Romano-Wolf rather than Holm.** Both control the chance of any false rejection in the family; Romano-Wolf uses the joint bootstrap distribution, so overlapping cells (cattle contains dairy and beef) are not penalised as if independent.
- **D-91 step check.** Re-computed on the same kind of bootstrap (999 draws, repeated states kept), with one addition: the difference between the real cohort R and each placebo group, from the same draws. This replaces the D-91 SEs; the D-91 point estimates do not change.
- **Code.** `script4a-estimates.py --only timing-rw` and `--only step2016`; files `<date>_4a-timing_by_type_romano_wolf.csv`, `<date>_4a-timing_step2016.csv`, `<date>_4a-timing_step2016_differences.csv`.
- **D-92 addendum 2026-12-18, results. Correction first:** the D-90 statement that large dairy "survives Holm" (adjusted p 0.022) rested on the too-small stored SEs and is withdrawn. With the bootstrap that keeps repeated states (999 draws): Poor MH Days, first expansion, large dairy, base year g-5: 0.186, SE 0.071, p 0.009, Romano-Wolf p 0.152, Holm p 0.155 across the 18 cells. No cell survives Romano-Wolf at 10% in any of the four outcome-by-design families (smallest: 0.152). Stored SE / corrected SE averages 0.84 over the 72 estimates. Draws in which all 18 cells were estimable: 836, 738, 997, 740 by family (chickens / all sizes is unstable, SE 1.9). D-91 step check on the same bootstrap: dairy R 0.148 (SE 0.066, p 0.024), P1 0.007 (0.078), P3 0.041 (0.070), P4 0.080 (0.126); R minus P1 0.142 (0.087, p 0.105). Hogs: R 0.223 (0.081), P1 0.158 (0.065), P3 0.190 (0.086), P4 0.159 (0.088); R minus P1 0.065 (0.073). Summary note: `2026-12-18_TIMING-ROBUSTNESS.md`. Open, owner: whether `run_cs` is corrected and every Callaway-Sant'Anna output re-run.

### D-93 | 2026-12-21 | The Callaway-Sant'Anna state bootstrap keeps repeated states; every output that used the old bootstrap is re-run | DECIDED by the owner in chat ("Fix and re-run"), after the defect was shown in D-92
- **Defect (D-92).** `estimators.run_cs` and the A6 loop of `script4a-estimates.py --only designs` drew states with replacement and then kept each drawn county once (`pd.unique`), so the bootstrap spread, and with it every Callaway-Sant'Anna SE, p-value and confidence interval, was too small (stored SE about 0.84 of the corrected SE on the 72 estimates of D-92).
- **Fix.** A county enters a draw as many times as its state was drawn (`estimators.bootstrap_resampler`). Seeds, number of draws (300), the order of the random draws, the SE definition (SD of the bootstrap estimates) and the normal p-value are unchanged. **Point estimates do not change**; this is checked file by file after the re-run.
- **Re-run (files dated 2026-12-21 supersede the earlier ones, which stay in place as the record).** `script4a-estimates.py` (designs, cohorts, species, windows, timing, timing-types); `script4d-triangulation.py` (estimators, treatment-by-model); `script4g-spillovers.py --only donut` (dairy / large and the eleven type-by-scope runs of D-59) and `--only cs-pretrends` (dairy, cattle, aggregate / large, D-60); then `script4e-tables.py` and `script4f-figures.py`, which read them. Not re-run: the FSIS files of script4g (not citable since D-84); `script4a --only timing-rw` and `step2016` (already on the corrected bootstrap, D-92); `script4c` permutation (reads only the point estimate).
- **What can change in the reported results.** Callaway-Sant'Anna SEs, p-values and intervals; the count of significant pre-period estimates; the estimator-agreement rule of D-45/D-57 (other estimators inside the Callaway-Sant'Anna 95% interval), since the interval widens. Whatever changes is reported in a before-and-after table; no specification is changed.
- **Addendum 2026-12-21, results (D-93).** Checked before the full re-run: poor mental health days, first expansion, large dairy: estimates 0.0371822516 (base g-1) and 0.1860922119 (base g-5), equal to the stored ones; SE 0.0347 (was 0.0278) and 0.0721 (was 0.0576), equal to the independent check of D-92. All sections exited 0 under `PYTHONHASHSEED=0` on the 2026-12-04 panel. Compared file by file with the previous dated file: Callaway-Sant'Anna point estimates identical everywhere; TWFE, event-study, Sun-Abraham, stacked and de Chaisemartin-D'Haultfoeuille rows identical; only Callaway-Sant'Anna SEs, p-values and intervals differ.
  - *Reported set (first expansion, large dairy; `4a-designs`).* Poor mental health days 0.037, SE 0.026 -> 0.035 (p 0.28). Assault all severities 20.5, SE 10.5 -> 12.2; violence index 7.2, SE 3.6 -> 4.3; NIBRS total 26.4, SE 12.0 -> 14.1: each moves from p < 0.05 to p < 0.10. Callaway-Sant'Anna outcomes with p < 0.05: 3 of 7 -> 0 of 7.
  - *Pre-period estimates with p < 0.05 (`A6_cs_aggregated`, covariate-adjusted).* Poor mental health days 6 of 11 -> 2 of 11; deaths of despair 3 of 16 -> 1 of 16; aggravated assault 5 -> 2, assault all severities 6 -> 5, NIBRS total 5 -> 3, violence index 3 -> 1 (of 20 each).
  - *Estimator agreement (D-45/D-57; `4d-estimators`).* Callaway-Sant'Anna SEs 1.18 times the old ones on average (0.94 to 1.33). Two flags flip: stacked DiD for poor mental health days is now inside the Callaway-Sant'Anna 95% interval (-0.031, 0.105) in both designs, so 4 of 4 estimators agree where 3 of 4 did. Two rows lose p < 0.05 (first expansion: assault all severities p 0.050 -> 0.102; NIBRS total 0.029 -> 0.067).
  - *Species (`4a-species`).* 56 Callaway-Sant'Anna rows; p < 0.05 in 5 -> 3. Chickens at all sizes: SEs up to 36 times larger (few treated counties per state draw); those cells are not readable.
  - *Timing designs (`4a-timing`, D-88/D-90).* Large dairy base g-5: first expansion 0.186, SE 0.072, p 0.010; first entry 0.213, SE 0.095, p 0.025. In the 18 cells, estimates with p < 0.05 fall from 13 to 7 of 144.
  - *Not from the fix, noted.* (1) `4a-designs_A4_fsis_interaction` differs from the 2026-10-25 file in coefficients too: it reads the FSIS panel rebuilt on 2026-12-04 (D-84); it was already not citable. (2) Imputation (did2s) crime estimates in `4d-estimators` differ from the 2026-10-24 file in the fifth significant digit (largest 3.4e-4 in absolute terms), above the 1e-6 tolerance; that estimator has no bootstrap; cause not traced. (3) `4d-estimators` no longer has LP-DiD rows (14 fewer), as set by `INCLUDE_LPDID` since the October run.

### D-94 | 2026-12-21 | A4 (large dairy x FSIS plant) uses the FSIS window 2010-2023 instead of 2017-2023 | DECIDED by the owner in chat ("Yes, draft it"), AFTER seeing the diagnostic decomposition below; supersedes the A4 window of D-22 (D-22 kept as the record)
- **Change.** A4 sample years go from 2017-2023 to `designs.FSIS_WINDOW` (2010-2023, D-84), each outcome over its own available years inside it. Nothing else changes: same equation y = b1 D + b2 F + b3 D x F + X'g + county FE + year FE, the control set of 8 (D-16, D-31), SEs clustered by state, the four dairy measures T1-T4, the identification test on the raw large-dairy count (D-22), and the plant indicator F = any FSIS-registered site (`n_sites_fsis > 0`, slaughter or processing).
- **Why.** The 2017-2023 window was the FSIS coverage when A4 was written. Since D-84 the FSIS panel covers 2010-2023, so the window only discarded data: it leaves a single census transition (2022; 93 large-dairy switching counties for poor mental health days) and none for the crime outcomes and deaths of despair (D-22). With 2010-2023 the transitions of 2012, 2017 and 2022 are inside the window for every outcome.
- **Seen before deciding (diagnostic, 2026-12-21; scratchpad scripts, nothing written to outputs).** Poor mental health days, presence T1: reported A2 0.079 (SE 0.036); 2017-2023 + F + D x F (current A4) b1 = 0.008; 2010-2023 + F + D x F b1 = 0.064 (0.043), b3 = +0.025 (p 0.51). First expansion E2: 0.104 -> 0.087 (b3 +0.028). The drop in the current A4 comes from the window (2017-2023 without FSIS terms: 0.026), not from the FSIS terms. Because these numbers were seen, the change is labelled post hoc.
- **Consequences.** The crime outcomes and deaths of despair now have switchers and will be written with `identified = True`; the A4 table in `script4e-tables.py` shows poor mental health days and frequent mental distress only, as before, and its notes, the appendix text and the Beamer frames stop hard-coding "2017-2023", "one transition", "89 switchers" and "five outcomes not identified": those now come from the A4 file.
- **Not changed, owner's call.** (1) F is any FSIS site (A4's definition since D-22), while the FSIS designs of D-84 use sites that slaughter (`n_type_primary_slaughter_fsis`); aligning A4 with D-84 is a separate decision. (2) Whether the crime and mortality columns are added to the A4 table.
- **Code.** `script4a-estimates.py --only designs` (A4 block); `script4e-tables.py` (A4 captions, appendix bullet, A4 frames, `robust__a4_fsis` fragment).
- **Addendum 2026-12-21, owner ("yes add the crime data, ignore deaths of despair").** The four crime outcomes are reported in A4: a new table `tab_A4_crime.tex` (main, reported treatments T1, T3, T4) and `tab_A4_crime_all_treatments.tex` (robustness, T1-T4), same layout as `tab_A4.tex`. Deaths of despair is still estimated and written to the A4 file but is not shown in any A4 table, frame or fragment (reporting-level narrowing). Decided before the re-run was read; the D-94 diagnostic did not estimate the crime outcomes.
- **Addendum 2026-12-21, results (D-94).** `script4a-estimates.py --only designs` re-run (exit 0); every other designs file identical to the same-day run (A2 grid, A5, A6, headline); A4 and the VIF audit (which has A4 rows) changed. All seven outcomes now identified (raw large-dairy count switches in 604 counties for poor mental health days, 494 for frequent mental distress, 242 for crime and deaths of despair). Reported treatments, b1 = dairy where there is no FSIS plant, b3 = D x F, SE by state:
  - Poor mental health days: T1 b1 0.064 (0.043), b3 0.025 (0.038); T3 b1 0.035* (0.020), b3 0.018; T4 b1 0.142*** (0.044), b3 0.006. Equal to the D-94 diagnostic.
  - Frequent mental distress: T1 b1 109.4 (74.3), b3 -29.0 (63.8); T4 b1 178.7** (86.1), b3 -11.4.
  - Crime (T1 / T4, b1): aggravated assault 5.5 / 4.9; assault all severities 21.1 / 36.7**; violence index 5.6 / 6.5; NIBRS total 23.2 / 41.5**. Every b3 for crime is negative or near zero and none has p < 0.10.
  - No D x F coefficient has p < 0.10 in any outcome or treatment (28 estimates; smallest p 0.14).
  - `script4e-tables.py` rebuilt: `tab_A4.tex`, `tab_A4_crime.tex` (new), robustness versions, frames, fragment; REGRESSION_TABLES.pdf compiled.

### D-95 | 2026-12-21 | IHME county estimates of frequent mental distress, 1995-2012, added as a raw source | DRAFT (proposed by Claude at the owner's request "Add and draft record"; owner to confirm); written after the file's coverage and smoothness were read, before any estimate uses it
- **Why.** County Health Rankings (CHR) dates the two mental-health outcomes by release year, not survey year (read from CHR's Analytic Data Documentation for each release, 2010-2023): releases 2010-2015 pool seven BRFSS years (2002-2008 to 2006-2012; 2015 repeats 2014), releases 2016-2023 are single-year model estimates for survey years 2014, 2015, 2016, 2016 (repeat), 2017, 2018, 2019, 2020, with method changes at the 2016 and 2021 releases. Frequent Mental Distress therefore covers survey years 2014-2020 only and no agricultural census year before 2017.
- **Source.** Dwyer-Lindgren, Mackenbach, van Lenthe, Mokdad (2017), "Self-reported general health, physical distress, mental distress, and activity limitation by US county, 1995-2012", Population Health Metrics 15:16, doi 10.1186/s12963-017-0133-5, Additional file 1 (`12963_2017_133_MOESM1_ESM.xlsx`, 31,688,039 bytes, sha256 d9c34f36cf340686abc829e23fff02dea289afd41ac7e0c622f66bca01a595dc, downloaded 2026-12-18 from static-content.springer.com). Open access. Sheet "Mental distress": percent of adults with 14 or more poor mental health days in the past 30, mean and 95% uncertainty bounds, annual 1995-2012, 3,142 counties, by sex, crude and age-standardised.
- **Proposed use.** A second, separate outcome series for the survey years 2003-2012 (it covers the 2007 and 2012 census years; 2002 is in the file but the paper reports that the 2002 survey was not used for this question, not re-read by us). Version: both sexes, age-standardised. It is NOT joined to the CHR series: different model, different years, no overlap (IHME ends 2012, CHR single-year values start with survey year 2014). Robustness only; the reported set (D-32) is unchanged.
- **Coverage (checked 2026-12-18 against `2026-12-04_panel.csv`).** 2,863 of 2,879 panel counties match, no missing values in any year. The 16 unmatched panel counties are code differences: seven Connecticut planning regions (09120-09190), six Alaska areas (02063, 02066, 02201, 02232, 02270, 02280), Shannon County SD (46113), and Bedford city (51515) and Clifton Forge (51560) VA. A crosswalk is a separate decision.
- **Known limits, stated before any estimate.** (i) Model output: the small-area model uses county percent in poverty, unemployment rate and percent of households rural as covariates, with spatial and temporal smoothing, so the outcome contains variables that livestock expansion may move (paper, Methods). (ii) Smooth: in the panel's counties the sd of one-year changes is 0.17-0.33 percentage points, the median 95% interval is 3.1-3.6 points wide, and a county's deviation from its own 2003-2012 mean correlates 0.91 with the next year's; a change at a census year would be spread over neighbouring years and counties. (iii) The 2011 BRFSS redesign is handled inside the authors' model; CDC advises against comparing data up to 2010 with 2011 onward. (iv) Public BRFSS county codes exclude counties with fewer than 50 respondents or 10,000 or fewer adults, so small rural counties are mostly model, not data.
- **Alternatives considered.** CDC PLACES (survey years 2018 on; CDC says not for tracking local change); restricted BRFSS county identifiers with our own model (cost and timeline unknown); restricted NCHS all-county mortality (a different outcome; the only one spanning all five census years); Gallup Daily 2008-2017 (licence). Research note: `quality_reports/reports/County mental distress data sources.md` (local).
- **Not decided (owner).** Whether the series enters any estimation; the crosswalk for the 16 counties; whether CHR outcomes are re-dated to survey year in `script0f` (a separate D-number, it changes every mental-health sample).
- **Files.** Raw file to be placed by the owner at `Data/raw/ihme/12963_2017_133_MOESM1_ESM.xlsx` (not yet in Dropbox: writes to `Data/raw` are blocked for Claude). No script reads it yet; ingestion would be a new section of `script0c-health-controls.py`.

### D-96 | 2026-12-24 | Four data errors corrected; the panel is rebuilt | DECIDED by the owner in chat ("Fix all four"); written before the corrected panel was built and before any estimate was run on it
- **How they were found.** A referee-style review of the code (2026-12-24), each point checked against the raw files. The counts below were read in that review. No estimate was computed with corrected data.
- **1. Livestock counts were zero by mistake in 2012 and 2017.** *What happened:* the Census county list for 2010-2019 is a comma-separated file with one line per town, and 359 town names contain a comma ("District 1, Orleans"). `script0a` skipped those lines. Counties where every line has such a name vanished from the list: 31 (20 in Maryland, 9 in North Carolina, 1 in Nebraska, 1 in Virginia). `script0b` groups the USDA counts by county code AND county name, and pandas drops groups with a blank name, so the USDA records of those counties were dropped (they were written to `*_ag_fips_missing_key.csv`, which nobody read). `script0f` then applied the zero rule (D-34: no USDA record in a census year means no operations). *Status of the zero rule:* unchanged. It is right only if every USDA record reaches the panel, which is now enforced. *Reach:* 20 rural counties in 2012 and 2017, and the years filled forward from them (2012-2021); Oglala Lakota County SD (46102) in 2002-2017 for the same reason (USDA uses the new code in all years, the county lists use the old one until 2019).
  *Correction:* `script0a` reads those lines (keeps the first 7 fields) and stops if any year lists fewer than 3,141 or more than 3,144 counties; `script0b` keeps the USDA name when the list has none, and stops if any county-year with USDA counts is missing from its table.
- **2. Median household income 2000-2002 was the upper bound of its 90% confidence interval.** Census SAIPE files before 2003 have two fields fewer than the later ones; `script0c` read field 22 instead of 20 (Adair County IA, 2000: 40,363 instead of 37,428). All counties. *Correction:* field 20, and a check that income lies between its own bounds.
- **3. Arrests with blank ethnicity were dropped.** `script0d` first summed arrests by sex, race and ethnicity; pandas drops blank groups. 1.4-1.6% of arrest records a year in 2000-2002, 5.5% (2015) to 10.1% (2008) from 2003 on; sex and race are never blank. *Correction:* counts are summed directly by county and year, and the script stops if a record is lost. An arrest is an arrest whether or not the officer recorded ethnicity, and the share left blank differs between agencies and years, so dropping them is not neutral.
- **4. `xlrd` was missing from `requirements.txt`, and `script0c` continued after a failed read.** On a new machine income and child poverty from 2003 on would be blank without an error. The current panel is not affected. *Correction:* package added; a failed read stops the script.
- **Expected in the new panel, stated before the build.** Changes only in: livestock columns (the counties above, 2002-2021), `median_household_income` 2000-2002, crime columns (counts can only rise), and columns computed from these. Rows, columns, health, mortality, population and slaughterhouse columns unchanged. Anything else is an error to be explained.
- **Not changed, listed so they are not forgotten.** Oglala Lakota County SD is in the panel under two codes (46113 until 2012, 46102 before 2006 and from 2013), so its history is split and the 46113 rows still have no livestock. 57 rural county-equivalents have no USDA record in any census year: 25 Virginia independent cities, 29 Alaska areas, San Juan County CO, Kalawao County HI and the old Oglala Lakota code. USDA has separate records for only 3 Virginia cities and 5 Alaska areas, so for the other 54 a blank means "not reported separately", which is weaker than "no operations" (that USDA counts their farms with a neighbour is our understanding, not checked). The zero rule stays for them; whether to set them to missing instead is open for the owner. Ten more counties have no record in some waves (12087, 13053, 25019, 26083, 28125, 32029, 35028, 36041, 37055, 55078); not looked into.
- **Consequence.** Every result file made before this date uses the 2026-12-04 panel and is out of date. Estimates are re-run once, after the owner's go-ahead.
- **Addendum 2026-12-24, the rebuilt panel (data only, no estimate).** `2026-12-24_panel.csv`: same 65,828 rows and 155 columns; 99 columns unchanged, 56 changed, all of them named above. Health, mortality, population and slaughterhouse columns identical.
  - Livestock: 213 county-years in 21 counties (the 20 above and Oglala Lakota). Large operations of all species in county 37103 (Jones, NC): 31, 42, 28, 32, 23 in the five censuses (before: 31, 42, 0, 0, 23). Large dairies: two counties, 24011 and 24029, 2012-2021.
  - Income: 8,478 county-years; mean of 2000-2002 falls from 36,902 to 34,365 dollars.
  - Crime: no count fell. 1,010 county-years that were blank now have a value (all their arrests had blank ethnicity), so the crime samples grow from 25,061 to 26,071 county-years; mean aggravated assault per 100,000 in the county-years already there goes from 57.05 to 58.07.
  - The data stage gives this panel from the raw files (scratch run of `script0a` to `script0f`, all exit 0). Changed clean files: `fips_full`, `cafo_ops_by_size_compact`, `annual_controls_county_year`, `crime_fips_level_final`; the other eight are byte-identical to the earlier ones.
- **Addendum 2026-12-24, core results on the corrected panel** (old panel -> corrected panel, same code; first expansion, SE by state).
  - Poor mental health days: fixed effects 0.104 (0.043) -> 0.103 (0.043); Callaway-Sant'Anna 0.037 (0.035), unchanged. Frequent mental distress: 148.0 (71.0) -> 149.7 (71.1); 50.7 (75.9) -> 46.8 (75.6). Deaths of despair: unchanged to three decimals.
  - Crime, fixed effects: aggravated assault 6.55 (2.66) -> 8.31 (2.73); assault all severities 30.79 (13.61) -> 32.40 (12.62); violence index 7.01 (3.52) -> 13.26 (5.02); NIBRS total 31.00 (15.15) -> 37.73 (13.82). Callaway-Sant'Anna: 2.57 -> 4.26; 20.52 -> 17.11; 7.23 -> 10.01; 26.38 -> 24.60.
  - Crime sample 23,357 -> 24,329 county-years, 2,233 -> 2,270 counties. The new county-years are mostly in Ohio (597), Michigan (232) and Indiana (121); they are 47% of Ohio's and 44% of Indiana's county-years with crime data. For the violence index they carry most of the change: on the old county-years with corrected counts it is 8.12 (3.77).
  - Pre-treatment years significant at 5%, fixed effects: assault all severities 3 -> 4 of 7, other outcomes unchanged (aggravated assault 2 of 7, NIBRS total 3 of 7, the rest 0).

### D-97 | 2026-12-24 | "Assault, all severities" includes intimidation; the violence index moves to the robustness exhibits | DECIDED by the owner in chat ("Redefine assault"), AFTER reading the core results on the corrected panel

- **The added county-years are real records.** The 976 county-years that are new to the estimation sample come from arrest records in the source files whose ethnicity is blank throughout. Ohio left ethnicity blank on every arrest through 2009, on 99% in 2010 and on 40-75% a year after; the old code dropped them, so Ohio arrests appeared to grow from near zero as agencies began to fill the field in. The corrected panel removes that artefact.
- **What they expose.** Between 2010 and 2012 Ohio agencies moved arrests from simple assault to intimidation. All Ohio counties: intimidation 2,891 -> 6,779 -> 8,337 arrests, simple assault 23,375 -> 19,980 -> 17,411, the two together 26,266 -> 26,759 -> 25,748. The unprocessed FBI files show the same switch, also among agencies that report in every year 2008-2013. It is the largest one-year move of any state with at least 1,000 such arrests in both years (share of intimidation in the two offences, same agencies: 0.11 -> 0.25; the largest move of another state is 0.07). Why Ohio changed is not established.
- **Which outcomes it affects.** The violence index (aggravated assault + rape + intimidation) counts intimidation but not simple assault, so it jumps in Ohio. "Assault, all severities" (aggravated + simple) falls for the same reason. Aggravated assault and the NIBRS total, which holds both offences, are not affected by the switch.
- **Size, first expansion, county and year fixed effects, SE by state.** Violence index 13.26 (5.02); without Ohio 8.62 (3.95); with a step for Ohio from 2011 on 7.82 (3.63). Intimidation alone 4.74 (3.91), without Ohio 0.24 (1.28). Aggravated assault 8.31 (2.73), without Ohio 8.24 (3.06); assault all severities 32.40 (12.62), without Ohio 34.33 (14.17); NIBRS total 37.73 (13.82), without Ohio 34.67 (15.76). Callaway-Sant'Anna, violence index 10.01 (4.29), without Ohio 9.21 (5.14).
- **Thin reporting.** 99% of the added Indiana county-years, 38% of Michigan's and 10% of Ohio's have 5 arrests or fewer (all other county-years 13%). Leaving out every county-year with 5 or fewer changes the four estimates little (8.04, 30.92, 13.49, 36.14).
- **State-by-year effects** (comparison inside the same state and year; an existing robustness check, METHODS.md section 3): 2.51 (2.36), 15.85 (11.10), 2.20 (3.01), 15.74 (11.83) in the order aggravated assault, assault all severities, violence index, NIBRS total. None is significant at 10%; on the earlier panel one was (assault all severities, p = 0.0999). Without Ohio, Michigan and Indiana together the fixed-effects estimates are 6.44 (3.10), 27.09 (15.63), 6.42 (4.10), 26.46 (17.41).
- **Options.** (a) Define "assault, all severities" as aggravated + simple + intimidation, which the switch cannot move (37.14, SE 13.26; without Ohio 34.57, SE 15.06), and move the violence index to the robustness exhibits. (b) Keep both and leave Ohio out of these two outcomes. (c) Keep both and footnote. Proposed: (a), because the reason is a recording change and not the size of an estimate. **Decided: (a).**
- **Code.** `assault_total_per100k` = aggravated assault + simple assault + intimidation (same column and label as before, so result files dated before this hold the old definition). `REPORT_OUTCOMES` in `script4_treatment.py` is the seven outcomes without the violence index: the core tables and figures, the pre-trend table, the reported slaughterhouse crime table (`tab_A4_crime`) and the A2 and A6 document frames show six outcomes. Everything is still estimated for all seven, and the robustness exhibits show all seven. Outcome families for multiple testing are not changed.
- **Effect on the core results** (test run in scratch, `2026-12-24_panel.csv`, `PYTHONHASHSEED=0`): only the assault rows change. T1 21.47 (12.75) -> 26.81 (13.58); T3 10.47 (3.12) -> 10.65 (3.37); T4 38.66 (16.49) -> 43.46 (16.46); first expansion 32.40 (12.62) -> 37.14 (13.26); Callaway-Sant'Anna 17.11 (11.86) -> 21.87 (12.69). Pre-treatment years significant at 5%: fixed effects 4 -> 5 of 7, Callaway-Sant'Anna 4 of 7 (unchanged).
- **To know when reading it.** The new measure is 94% of the NIBRS total and moves almost one for one with it (r = 0.998; 0.988 before), so the two columns are one piece of evidence, not two.
- **Addendum 2026-12-24, full re-run with this definition:** all stages, files in `Data/output/` dated 2026-12-24; the core rows equal the test run above. Run state in `2026-10-17_MODEL-RUN-STATE.md`.
