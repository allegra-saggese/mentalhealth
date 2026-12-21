# Pre-writing check-in: core outputs, narrative options, analysis still needed
**2026-12-18** · read-only review at commit 5b4d3ff (branch `cleanup-consolidation-2026-12-07`, not merged to main). Nothing was re-run.
Run state: CAFO estimates on `2026-10-25_panel.csv` (equals `2026-12-04_panel.csv` cell for cell); FSIS on `2026-12-04_panel_fsis.csv`. `PYTHONHASHSEED=0` throughout.

Terms: **first expansion (E2)** = 1 from the first census wave in which a county's count of large dairies rises; **first entry (E3)** = 0 to 1 or more large dairies; **the control set** = the 8 pre-committed full-coverage controls (D-16, D-31); **PMHD** = poor mental health days per month; **FMD** = frequent mental distress per 100,000.

**Correction and update, 2026-12-18 (later; owner's review).**
- *Correction to section 4, item 2.* A Goodman-Bacon decomposition is not the missing piece. Existing outputs already show the gap is neither sample size (same 32,034 county-years: TWFE 0.096, Callaway-Sant'Anna 0.037) nor already-treated comparisons (0-7% of the pool, no negative weights; static stacked DiD 0.093). The gap is the baseline: static estimators compare with the whole pre-period, event-time estimators with year -1, and the pre-period coefficients sit at about -0.05 to -0.13 relative to year -1 under every estimator.
- *Census timing.* Regressions are yearly, but CAFO counts are census values carried forward, so an event dated at census year g happened somewhere in (g-5, g] and year -1 may already be treated. Plan (draft, not run): `quality_reports/plans/2026-12-18_census-timing-gap-interaction.md` (D-88 timing designs, D-89 interaction with county effects and the 2007 CAFO count).
- *Research question (owner).* County level: does the expansion of large livestock operations and slaughter sites change mental-health, mortality and crime outcomes in the rural counties that host them? Section 2 item 5 and section 4 item 4 are closed by this; employment data become an optional mechanism check.

---

## 1. Core outputs and their state

| Block | Result (file) | Current? |
|---|---|---|
| Headline, PMHD, E2 | TWFE 0.104 (SE 0.043, p 0.019), 283 switchers; Callaway-Sant'Anna 0.037 (SE 0.028, p 0.18); Sun-Abraham 0.038; dCDH 0.034; imputation 0.073; stacked 0.093 (`2026-11-23_4i-headline_evidence.csv`) | yes |
| Headline, PMHD, E3 | TWFE 0.105 (p 0.08); Callaway-Sant'Anna 0.026 (p 0.46) | yes |
| Pre-trends, PMHD | TWFE leads flat (E2 p 0.43; E3 0.61; robust to state x year, county trends); Callaway-Sant'Anna pre-periods: 5-6 of 11 significant | yes |
| 2016 measurement split, PMHD E2 | 2010-2015: TWFE 0.031 (p 0.50); 2016-2023: TWFE 0.064 (p 0.002), Callaway-Sant'Anna 0.028 (p 0.14) (`2026-11-23_4j-split`) | yes |
| FMD, E2, large dairy | 148 (SE 71, p 0.043), 146 switchers; division x year 148 (p 0.015); wild bootstrap p ~0.06; Holm 0.27; Callaway-Sant'Anna 51 (n.s.) | yes |
| Power, FMD E2 | MDE at 80% ~203; power at 148 ~0.5; **placebo estimates centred at +66 (within-state shuffle) and +93 (never-expanded counties only), not 0** (D-87 draft) | yes |
| Species | Signal is dairy only; beef, hogs, chickens null | yes |
| Spatial | Conley, donut, Durbin, NN-RCM: dairy PMHD survives | yes |
| Crime outcomes | Fail pre-trends; arrests, not offences | yes |
| Deaths of despair | Null for CAFOs; pre-trend failure (A22) | yes |
| FSIS presence | State + year FE only: 6 of 7 outcomes null; deaths of despair -1.6 (p < 0.001, survives Holm) (`2026-12-05_4k-fsis_statefe.csv`) | yes; comparison within state-year, not a design |
| FSIS x CAFO interaction | Large beef +70 (p 0.014), large dairy negative; none survives Holm (D-86 draft) | yes |
| FSIS files dated before 2026-12-04 | predate the FSIS rebuild | **not citable** |

## 2. Problems a referee will find first

1. **Estimator gap.** TWFE ~0.10; the three heterogeneity-robust estimators ~0.035 and not significant. Stacked and imputation sit between. This gap is the paper's central fact; the narrative must explain it, not route around it.
2. **Focal outcome moved after results.** The 2026-11-23 decision fixed PMHD as the headline. The December research-talk deck leads with FMD. Either revert to PMHD or record the switch as made after seeing results (open item D3 in the deck plan).
3. **Placebo bias.** Random never-expanded counties in the same states, given the real timing, show +93 on FMD. Division x year leaves the FMD estimate at 148, so it is not a division trend; it may be a state-level or reporting artifact of the model-based County Health Rankings measures. Unexplained.
4. **Effect lives after 2016.** Pre-2016 estimates are near zero; post-2016 TWFE is significant. 2016 is when CHR's measurement changed. Could be timing (2017 cohort) or measurement.
5. **Research question vs data.** The deck asks whether *working* in industrial agriculture lowers *individual* well-being. The panel has county aggregates and no worker or employment measure. As written, the question cannot be answered with these data.
6. **FSIS arm has no design.** Entry and exit designs were dropped (D-84); what remains is a state + year FE comparison.

## 3. Narrative options (owner's choice)

- **A. Fragile positive.** "Large-dairy expansion is associated with worse county mental health; dairy-specific, spatially robust, but not robust to heterogeneity-robust estimators." Honest, but a Nature/Science referee reads it as a null with a TWFE artefact.
- **B. Bounds / informative null.** Lead with the robust estimators and state what can be ruled out: Callaway-Sant'Anna upper 95% bound for PMHD E2 ~0.09 days a month (0.037 + 1.96 x 0.028). The contribution becomes "the community-level mental-health cost of livestock industrialisation is small, despite strong worker-level evidence", with the TWFE result and dairy specificity as secondary findings. Fits the data best; journal target likely field (JAERE, AJAE, JHE) rather than Nature/Science.
- **C. Data contribution plus descriptive.** The FSIS 2007-2025 site census and the species-by-size CAFO panel as a public resource, with A or B as the application.

## 4. Analysis still needed before writing

**Must (each needs a D-number before it is run):**
1. Decide the focal outcome (PMHD vs FMD) and the narrative (A/B/C). Decision only.
2. Explain the TWFE vs robust gap: Goodman-Bacon-style weights for E2 (which 2x2 comparisons, and how much weight on already-treated controls, drive 0.10). Only control-group counts exist (`script4b --only control-groups`), not the weights.
3. Placebo bias: rerun the D-87 placebo with state x year FE, and the same placebo for PMHD. If the bias disappears, the reported FMD design needs state x year FE (owner's call; the 2026-12-06 decision was no state x year FE).
4. A first stage for any worker story: county employment in dairy farming (NAICS 112120) and animal slaughtering (3116) from QCEW or County Business Patterns. Does a first expansion change local agricultural employment? Without it, reframe the question to community-level exposure.
5. HonestDiD for the focal outcome under Callaway-Sant'Anna (current run is 2026-10-22, PMHD under TWFE inputs).

**Should:**
6. Build the two items already decided but never ingested: farm-occupation share control (D-67/D-70; no ACS file in `Data/clean`) and grouped CDC mortality (D-68; only the legacy deaths-of-despair file exists).
7. Close A21 (window) in writing: the evidence table uses 2010-2023.
8. Run `/verify-claims` on the motivation citations before they go into the paper.

**Not needed:** more crime specifications; more FSIS designs on presence alone; more spatial checks.

## 5. Housekeeping before drafting
Merge `cleanup-consolidation-2026-12-07` to main; D-85, D-86, D-87, D-69, D-70 still DRAFT; NASS API key in git history still to revoke; no LICENSE.
