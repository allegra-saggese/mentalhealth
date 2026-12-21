# Robustness check: the baseline year when events are dated by a five-year census (g-1 versus g-5)
**2026-12-18** · decisions D-88, D-90, D-91, D-92 · panel `2026-12-04_panel.csv`, `PYTHONHASHSEED=0` · code `script4a-estimates.py --only timing | timing-types | timing-rw | step2016` · all files `Data/output/tables/2026-12-18_4a-timing_*`.
Stars: * p < 0.10, ** p < 0.05, *** p < 0.01. Standard errors in this note are from a state bootstrap that keeps repeated states (999 draws, D-92), unless a row says "stored".

## 1. The problem
Livestock operation counts come from the Census of Agriculture (2002, 2007, 2012, 2017, 2022) and are carried forward between censuses. A county's **first expansion** (the first census in which its count of large operations rises) is therefore dated at census year g, but happened at an unknown time in the five years up to g. Callaway-Sant'Anna compares every year with year g-1, which may already be treated.

## 2. The designs
All use the control set of 8, never-treated and not-yet-treated comparison counties, and standard errors clustered by state.

| Label | Design | Baseline for a cohort first treated at census g |
|---|---|---|
| Stored TWFE | y_it = a_i + d_t + b D_it + X_it'g + e_it, yearly | all years before g |
| Stored Callaway-Sant'Anna | ATT(g,t) from y_t - y_{g-1} | year g-1 |
| (a) Census years only | the TWFE equation on census years | the previous census (g-5) |
| (b) Callaway-Sant'Anna, base g-5 | ATT(g,t) from y_t - y_{g-5}; a county is a comparison for year t only if never treated or first treated after max(t, g) + 4 | year g-5 |
| (c) Window dropped | TWFE and stacked DiD on the yearly panel without each treated county's years g-4 to g-1 | years up to g-5 |

Designs (a) to (c) need the outcome at or before g-5. Poor mental health days starts in 2010, so they rest on the 2017 and 2022 cohorts; frequent mental distress starts in 2016, so they rest on the 2022 cohort only.

## 3. Result for large dairy (file `_results.csv`)
Poor mental health days per month. Callaway-Sant'Anna SEs are from the corrected bootstrap (D-93; files dated 2026-12-21, 300 state draws).

| Design | First expansion | First entry |
|---|---|---|
| Stored TWFE | 0.096** (0.043) | 0.105* (0.059) |
| Callaway-Sant'Anna, base g-1 | 0.037 (0.035) | 0.026 (0.046) |
| (a) Census years only | 0.142** (0.068) | 0.149 (0.091) |
| (b) Callaway-Sant'Anna, base g-5 | 0.186*** (0.072) | 0.213** (0.095) |
| (c) Window dropped, TWFE | 0.149** (0.072) | 0.166* (0.094) |
| (c) Window dropped, stacked DiD | 0.148** (0.069) | 0.176* (0.093) |

Switching counties in (b): 146 (first expansion), 95 (first entry). Estimates for years g-7 and g-6 relative to g-5 are between -0.02 and 0.01.
Frequent mental distress, (b): 152 per 100,000 (SE 154), 45 switching counties: not informative.

## 4. Every type and size, design (b), with the adjustment for 18 tests (file `_by_type_romano_wolf.csv`)
Poor mental health days, first expansion. "Romano-Wolf p" is the p-value adjusted for having tested 18 cells, using the joint bootstrap so that overlapping cells are not treated as independent; Holm is shown for comparison.

| Type | Size | Estimate | SE | p | Romano-Wolf p | Holm p | Switchers |
|---|---|---|---|---|---|---|---|
| Dairy | large | 0.186*** | 0.071 | 0.009 | 0.152 | 0.155 | 146 |
| Dairy | large + medium | 0.004 | 0.060 | 0.948 | 1.000 | 1.000 | 234 |
| Dairy | all | -0.010 | 0.059 | 0.860 | 1.000 | 1.000 | 674 |
| Beef | large | -0.012 | 0.066 | 0.850 | 1.000 | 1.000 | 454 |
| Beef | large + medium | 0.075 | 0.062 | 0.226 | 0.883 | 1.000 | 655 |
| Beef | all | 0.044 | 0.056 | 0.429 | 0.985 | 1.000 | 703 |
| Cattle | large | 0.060 | 0.083 | 0.473 | 0.985 | 1.000 | 545 |
| Cattle | large + medium | -0.001 | 0.069 | 0.989 | 1.000 | 1.000 | 673 |
| Cattle | all | 0.050 | 0.060 | 0.402 | 0.981 | 1.000 | 669 |
| Hogs | large | 0.112* | 0.060 | 0.062 | 0.551 | 1.000 | 255 |
| Hogs | large + medium | 0.091 | 0.059 | 0.121 | 0.734 | 1.000 | 362 |
| Hogs | all | -0.120* | 0.070 | 0.085 | 0.642 | 1.000 | 765 |
| Chickens | large | -0.082 | 0.117 | 0.484 | 0.985 | 1.000 | 64 |
| Chickens | large + medium | -0.002 | 0.084 | 0.980 | 1.000 | 1.000 | 237 |
| Chickens | all | -0.009 | 1.911 | 0.996 | 1.000 | 1.000 | 89 |
| All CAFOs | large | 0.043 | 0.089 | 0.629 | 0.997 | 1.000 | 607 |
| All CAFOs | large + medium | 0.022 | 0.065 | 0.737 | 0.997 | 1.000 | 740 |
| All CAFOs | all | 0.123 | 0.085 | 0.145 | 0.777 | 1.000 | 586 |

**Large dairy is significant on its own (p = 0.009) and does not survive the adjustment for 18 tests (Romano-Wolf 0.152).** No cell survives in any of the four outcome-by-design families. The earlier statement that large dairy survived Holm (adjusted p 0.022) used the stored standard errors, which are too small (section 6); it is withdrawn.
All six estimators for all 18 cells, both outcomes and both designs: `_by_type_results.csv` (432 rows; its SE column for the Callaway-Sant'Anna rows is the stored, too-small one).

## 5. The 2016 step and the placebo-group check (files `_step2016.csv`, `_step2016_differences.csv`)
**What was seen.** In design (b) the 2017 cohort's estimate does not build up over 2013-2016. It is 0.01 to 0.05 through 2015, 0.18 in 2016, and flat after. 2016 is the year County Health Rankings changed how poor mental health days is produced. So the question is whether the step is an effect of expansion or a change in measurement that shifts livestock counties.

**The test.** For a group of counties G: step_G = (mean change in poor mental health days from 2015 to 2016 in G) - (the same change in counties that never had a large operation of that type), adjusted for the control set measured in 2015. A **placebo group** is a group with no new expansion in 2013-2017: a real expansion effect predicts a step of zero for it; a measurement change predicts the same step as the real cohort.

| Group | New expansion 2013-2017? | Large dairy: step (SE), counties | Large hogs: step (SE), counties |
|---|---|---|---|
| R: first expansion dated 2017 | yes (the real cohort) | 0.148** (0.066), 88 | 0.223*** (0.081), 129 |
| P1: expanded by 2012, no rise 2012-2017 | no (placebo) | 0.007 (0.078), 257 | 0.158** (0.065), 300 |
| P2: expanded by 2012, rose again 2012-2017 | yes (repeat) | 0.081 (0.116), 116 | 0.321*** (0.110), 128 |
| P3: never expanded, present 2012 and 2017 | no (placebo) | 0.041 (0.070), 82 | 0.190** (0.086), 110 |
| P4: first expansion dated 2022 | no (placebo) | 0.080 (0.126), 39 | 0.159* (0.088), 82 |

Direct comparison, real cohort minus placebo (same bootstrap draws): dairy R - P1 = 0.142 (SE 0.087, p = 0.105); R - P3 = 0.108 (0.084, p = 0.20); R - P4 = 0.069 (0.145, p = 0.64). Hogs R - P1 = 0.065 (0.073, p = 0.38).

**Reading (rule written in D-91 before the run).** Hogs: every placebo group steps up, so the hog step is measurement and the hog estimates in section 4 are not evidence of an effect. Dairy: the largest placebo group (P1) has no step, which is what an expansion effect predicts, but the difference between the real cohort and P1 is not significant at 10%, and P3 and P4 are too imprecise to distinguish from either zero or the real cohort. The dairy step is not shown to be measurement and not shown to be an effect.

## 6. Standard-error correction found on the way (D-92)
`estimators.run_cs` draws states with replacement and then keeps each drawn county once, so a state drawn twice counts once. Its standard errors are too small: across the 72 base-g-5 estimates the stored SE is on average 0.84 of the bootstrap SE with repeated states kept. Point estimates are unaffected. Every Callaway-Sant'Anna SE and p-value written before 2026-12-21 has this problem.

**Fixed 2026-12-21 (D-93).** `run_cs` and the designs A6 loop keep repeated states; every Callaway-Sant'Anna output was re-run. Point estimates are identical in every file; in the 18-cell file 144 Callaway-Sant'Anna SEs changed (median ratio new/old 1.21), and estimates with p < 0.05 fell from 13 to 7. Large dairy at base g-5 stays at p = 0.010 (first expansion) and 0.025 (first entry).

## 7. What this supports in the paper
- **Can be said.** Dating events by census creates a baseline problem; with the baseline moved to the previous census the large-dairy estimate is 0.14 to 0.19 days a month and agrees across three designs and with TWFE; it is specific to large dairy among 18 type-by-size cells; one placebo group with no new expansion shows no step.
- **Cannot be said.** That the result survives adjustment for the 18 cells (Romano-Wolf p = 0.152). That the 2016 step is an effect rather than measurement (R - P1 p = 0.105; the hog placebo shows the measurement change does move livestock counties). Anything for frequent mental distress under these designs.
- **Where the 18-cell adjustment bites.** The 18 cells were added after seeing the dairy result (D-90). If the paper's pre-committed family is large dairy alone (the reported set, D-32), the unadjusted p = 0.009 is the relevant one for that claim and the 18-cell table is a specificity exhibit; that framing is the owner's choice and must be stated as such.
- **Suggested exhibits.** Table of section 3 (main robustness table); table of section 4 (appendix, specificity, with Romano-Wolf p); table of section 5 (appendix, with the equation and the definition of each group).

## 8. Open
1. Done 2026-12-21 (D-93): `run_cs` corrected and every Callaway-Sant'Anna output re-run.
2. How County Health Rankings changed the measure in 2016: not checked against a source.
3. Not run: the same placebo check for the other types; a Romano-Wolf family other than the 18 cells.
