# FSIS build, step by step (as of 2026-12-04)

How the slaughterhouse (FSIS) data go from raw files to the panel. Code read at commit `428a554` plus the uncommitted changes of 2026-12-04.
"Site" = one FSIS-listed plant. Decisions are cited by number; full text is in `CONTROL-DECISION-REGISTER.md`.

Run the whole build: `PYTHONHASHSEED=0 python3 script0e-fsis-clean-all.py` (all sections in order), then `python3 script0f-generate-panel.py`.

---

## A. Plant-year table, 2017-2025 (`script0e`, sections `extract`, `size-panel`)

| Step | What happens | Code | Decision |
|---|---|---|---|
| A1 | One FSIS demographic file per year, the one nearest 1 October. | `section_extract` → `_select_reference_files` | D-74 |
| A2 | 2024-2025 files have no Activities text; it is copied in from the same-month MPI directory. | `_inject_mpi_activities` | D-74 |
| A3 | **Slaughter** = any species flag, or a slaughter column or volume code, or Activities text says "slaughter". **Processing** = a product flag or processing column; for non-slaughter plants also a processing volume code or "process" in the text. | `_build_slaughter_flags` | D-74 |
| A4 | **Activity box** (one per site): slaughter only, processing only, both, other (neither). | `_build_slaughter_flags` (`operation_category_row`), `section_size_panel` (`type_*`) | D-74 |
| A5 | **Primary activity.** Slaughter only → primary slaughter. Processing only → primary processing. Other → neither. Both → primary slaughter in every year before 2024; from 2024, compare pounds and use slaughter if they tie. | `_primary_activity` | D-72, D-73 |
| A6 | **Species** (0/1 each, can overlap): cattle, hog, chicken, other poultry, other meat. Taken from the species flags. | `SPECIES_GROUPS`, `_build_slaughter_flags` | D-74 |
| A7 | **Size**, separately for slaughter and processing: volume code 1-5 as published. Small = 1-2, medium = 3, large = 4-5. The scale changes in 2024 (`size_scale`); codes are categories, not quantities. | `_size_category`, `SIZE_GROUP` | D-71, D-75 |

## B. County codes (sections `size-panel`, `hud-lookup`, `fills`)

| Step | What happens | Code | Decision |
|---|---|---|---|
| B1 | Reuse the county code from the April 2026 run when it is unique and the state and ZIP agree. | `_reuse_prior_fips` | D-74 |
| B2 | Blank codes: HUD ZIP-county file (December of the same year; the county holding the largest share of the ZIP's addresses). This is the only ZIP source. | `section_hud_lookup`, `step_deterministic` | D-77 |
| B3 | Still blank: manual ZIP or city decisions (three entries), then Connecticut names, unique city-state, the same plant's code in another year. | `MANUAL_ZIP_DECISIONS`, `MANUAL_CITY_DECISIONS`, `step_deterministic` | D-78, D-79 |
| B4 | Connecticut: old counties through 2022, planning regions from 2023, to match the rural key. | `harmonise_ct_county_era` | D-83 |
| B5 | Drop territories, and plant-years still without a county (6). They stay in the plant-year file. | `build_county_summary` | D-76, D-79 |
| → | Output: `clean/<date>_fsis_county_year_fips_est_size_type_summary_filled.csv` (2017-2025). | `section_fills` | |

## C. Years 2007-2016 (section `directory-years`)

| Step | What happens | Code | Decision |
|---|---|---|---|
| C1 | One MPI directory file per year, nearest 1 October (September for 2012). | `list_directory_snapshots` | D-80 (draft) |
| C2 | Link plants across 2016/2017 by establishment number. | `canonical_est_number`, `assign_est_keys` | D-80 |
| C3 | **Activity from the text only** (the only field before 2017): "slaughter" / "processing" → the same four boxes. A blank text gives an unknown box (`n_type_missing`). | `add_activity_flags` | D-80, D-81 |
| C4 | County codes: the plant's own 2017+ code, then HUD (2010-2016 only), then the plant's own code in a nearby year, then a unique city-state. No HUD exists for 2007-2009, so 340, 215 and 112 plant-years stay blank there. | `fill_pre2017_county_codes` | D-80 |
| → | Output: `clean/<date>_fsis_county_year_activity_dummies_2007_2025.csv`. | `section_directory_years` | |

## D. One FSIS county-year file (section `fsis-panel`)

| Step | What happens | Code | Decision |
|---|---|---|---|
| D1 | Join C (2007-2016 activity) and B (2017+ activity, species and size) on (fips, year). Check that `n_sites` agrees wherever both files have the county-year. | `section_fsis_panel` | D-82 |
| D2 | Activity columns: `n_type_{slaughter_only, processing_only, both, other}`, `n_type_primary_slaughter` and `n_type_primary_processing`: slaughter only and processing only always count; a "both" site is ranked by D-72 (pound comparison, 2024+) and D-73 (tie, legacy scale or no data → slaughter), so through 2023 every "both" site is slaughter, and `n_type_missing`. Asserts: the four boxes + missing = `n_sites`; primary slaughter + primary processing = slaughter only + processing only + both. | `section_fsis_panel` | D-82 |
| D3 | A 0/1 `any_` version of every count. An activity dummy is missing when no site in the county-year has a known activity. Species and size counts and dummies are blank before 2017. | `section_fsis_panel` | D-82 |
| → | Output: `clean/<date>_fsis_county_year_sites_2007_2025.csv`, 29,664 rows, 62 columns. | | |

## E. Merge (`script0f-generate-panel.py`)

| Step | What happens | Code |
|---|---|---|
| E1 | The FSIS file is the only FSIS input (`MERGE_DESCRIPTORS`). It is inner-joined to the rural county-year key, and the suffix becomes `_fsis` (`_strip_source_suffixes`). | `script0f` |
| E2 | The main panel (`<date>_panel.csv`) has **no** FSIS columns. `<date>_panel_fsis.csv` is the main panel plus the FSIS columns, years 2007+. A county with no listed site has blank FSIS columns; readers set these to 0 inside their window. | `script0f`, `designs.fsis_designs` |
| → | 2026-12-04 run: `panel_fsis` has 46,129 rows (2007-2023) and 60 `_fsis` columns. `2026-12-04_panel.csv` equals `2026-10-25_panel.csv` (155 columns, 0 cells differ). | |

## F. The columns, in one line each

- `n_sites_fsis`: number of listed sites (2007-2023).
- `n_type_{slaughter_only, processing_only, both, other}_fsis`: four exclusive boxes.
- `n_type_primary_slaughter_fsis`: slaughter only + "both" sites ranked slaughter (D-72, D-73). Through 2023 every "both" site ranks slaughter, so this is every site that slaughters. It is `FSIS_COLUMN` in `designs.py`.
- `n_type_primary_processing_fsis`: processing only + "both" sites ranked processing by the pound comparison (2024+ only). Through 2023 it is processing only.
- `n_type_missing_fsis`: sites with unknown activity (2007-2016 only; 145-574 a year in 2007-2015).
- `n_slaughter_{cattle, hog, chicken, other_poultry, other_meat}_fsis`: species (2017+, can overlap).
- `n_size_{slaughter, processing}_{1..5, missing, small, medium, large}_fsis`: size by activity (2017+).
- Each count also has an `any_..._fsis` 0/1 version.

## G. Known breaks and limits (carry into any exhibit)

1. **The source changes at 2016/2017.** Before 2017 activity comes from the text alone; from 2017 it comes from all signals. `primary_slaughter` is comparable across the break. The slaughter-only versus both split is not, because from 2017 a slaughter site counts as "both" only through product flags.
2. **Unknown activity in 2012-2015** (419-574 sites a year), and 7 in 2016. A county whose sites are unclassified in 2015 and classified in 2016 looks like a new slaughter county. There are 62 apparent entries in 2016, against 12-38 in the other years.
3. **Size scale break at 2024** (D-71, D-75). The panel ends in 2023, so estimation is not affected.
4. **The 2007-2009 county codes** have no HUD fill, so a few counties are wrongly 0 in those years.
5. **Open:** the county file has 96 fewer rows than an earlier run on the same day (29,760 → 29,664). The Connecticut fix (D-83) explains part of this, not all of it. D-80 is still a draft and needs owner approval.
