#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script0f-generate-panel.py -- builds the county-year panel from the newest clean file of each source.

Frame:   rural counties (NCHS non_large_metro == 1); every other source is left-joined onto it.
Reads:   Data/clean/*.csv (script0a-0e outputs)
Writes:  Data/merged/<date>_{panel, panel_05_10, panel_10_20, panel_census_years, panel_fsis}.csv
Run:     python3 0_data/script0f-generate-panel.py
Notes:   CAFO census values are forward-filled between census years; a county with no CAFO row for any species is zero-filled in census years
         (a census-year blank species count is set to 0 before the forward-fill, D-53; 2000-01 stay blank); FSIS columns live only in panel_fsis.csv (2007+; size, species and type from 2017).
         CDC missingness flags and CHR count imputation are explained in README.md, "Key Design Decisions".
         The generic CAFO columns (small_cafo, medium_cafo, large_cafo, bin_sum_cafo, total_heads_cafo, any_large_cafo,
         any_medium_or_large_cafo, n_rows) use the cattle, hogs and chickens rows only, because cattle contains beef and dairy
         (D-36, D-51); the species columns cafo_{cattle,beef,dairy,hogs,chickens}_* use all five rows. any_* are 0/1.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))    # the shared modules
from packages import *
from functions import *
import re


# set directories
clean_dir = os.path.join(db_data, "clean")
merged_dir = os.path.join(db_data, "merged")

# Merge configuration
BASE_DESCRIPTOR = "cafo_ops_by_size_compact"
MERGE_DESCRIPTORS = {
    "annual_controls_county_year",
    "cdc_county_year_deathsofdespair",
    "crime_fips_level_final",
    "fsis_county_year_sites_2007_2025",   # the one FSIS county-year file (script0e section fsis-panel; D-74, D-80, D-81)
    "mentalhealthrank_full",
    "population_full",
}
OPTIONAL_MERGE_DESCRIPTORS = {
    # Added sources are merged when script0c has produced their clean files;
    # keeping them optional preserves the established build before raw exports arrive.
    "cdc_behavioral_mortality_county_year",
    "acs_farm_occupation_county_year",
}
RURAL_DESCRIPTOR_HINT = "rural-key"

# --- CHR columns replaced by correctly-dated annual sources (script0c) --------
# County Health Rankings dates every measure by its RELEASE year, not the year
# the data describes: median household income, children in poverty and
# unemployment are lagged 2 years, uninsured adults 3. A row labelled 2020 held
# 2018 income and 2017 uninsured rates, while CAFO treatment is dated by the
# actual ag-census year -- so treatment and controls were measured in different
# years.
#
# These four are dropped from the CHR block BEFORE it is merged, and the
# script0c series take over the SAME column names with the SAME units
# (`*_per100k` = percent x 1000). Downstream code needs no changes.
#
# Replaced by: SAIPE (income, child poverty), BLS LAUS (unemployment),
# SAHIE (uninsured adults) -- all annual, all counties, no population floor.
CHR_DESCRIPTOR = "mentalhealthrank_full"
CHR_REPLACED_COLS = [
    # economic -- replaced by SAIPE / BLS LAUS / SAHIE
    "median_household_income",
    "children_in_poverty",
    "unemployment",
    "uninsured_adults",
    # demographics -- replaced by Census PEP county characteristics
    "%_female",
    "%_hispanic",
    "%_asian",
    "%_native_hawaiian/other_pacific_islander",
    "%_65_and_older",
    "%_below_18_years_of_age",
]
# Non-overlapping types used for aggregate totals (beef/dairy are subsets of cattle).
CAFO_COMMODITIES_TOTAL = ("cattle", "hogs", "chickens")
# Full 5-type set from script0b compact output.
CAFO_COMMODITIES_ALL   = ("cattle", "beef", "dairy", "hogs", "chickens")


def _ensure_key(df):
    """
    Ensure df has normalized fips/year key columns.
    """
    try:
        df = normalize_panel_key(df, dropna=True)
    except KeyError:
        return None
    return df


def _safe_descriptor_name(descriptor):
    return re.sub(r"[^a-z0-9]+", "_", descriptor.lower()).strip("_")


def _reduce_to_county_year(df, descriptor):
    """
    Collapse to one row per (fips, year):
      - numeric-like columns: sum
      - text columns: first observed value
      - add n_rows source count
    """
    non_key = [c for c in df.columns if c not in ("fips", "year")]
    if not non_key:
        out = df[["fips", "year"]].drop_duplicates().copy()
        out["n_rows"] = 1
        non_key = ["n_rows"]
    else:
        work = df[["fips", "year"]].copy()
        numeric_cols = []
        text_cols = []

        for c in non_key:
            s = df[c]
            if pd.api.types.is_numeric_dtype(s):
                work[c] = s
                numeric_cols.append(c)
                continue

            s_str = s.astype("string").str.replace(",", "", regex=False).str.strip()
            s_num = pd.to_numeric(s_str, errors="coerce")
            non_null = s_str.notna().sum()
            parse_rate = (s_num.notna().sum() / non_null) if non_null else 0

            if parse_rate >= 0.8 and s_num.notna().any():
                work[c] = s_num
                numeric_cols.append(c)
            else:
                work[c] = s.astype("string")
                text_cols.append(c)

        # Preserve all-missing groups as NA instead of coercing to 0.
        agg = {c: (lambda s: s.sum(min_count=1)) for c in numeric_cols}
        agg.update({c: "first" for c in text_cols})
        out = (
            work.groupby(["fips", "year"], as_index=False)
            .agg(agg)
        )
        n_rows = df.groupby(["fips", "year"]).size().rename("n_rows").reset_index()
        out = out.merge(n_rows, on=["fips", "year"], how="left")
        non_key = [c for c in out.columns if c not in ("fips", "year")]

    tag = _safe_descriptor_name(descriptor)
    out = out.rename(columns={c: f"{c}_{tag}" for c in non_key})
    return out


def _read_filter_reduce(path, descriptor, allowed_keys):
    try:
        df = read_and_prepare(path)
    except Exception as e:
        print(f"Skip {descriptor}: failed to read ({e})")
        return None

    df = _ensure_key(df)
    if df is None:
        print(f"Skip {descriptor}: no fips/year key columns")
        return None

    # runtime reduction: filter to rural key immediately
    df = df.merge(allowed_keys, on=["fips", "year"], how="inner")

    # Drop the CHR columns superseded by script0c's correctly-dated series so the
    # new values can take the same names without a suffix collision at merge time.
    if descriptor == CHR_DESCRIPTOR:
        _drop = [c for c in df.columns
                 if any(c == b or c.startswith(b + "_") for b in CHR_REPLACED_COLS)]
        if _drop:
            df = df.drop(columns=_drop)
            print(f"  {descriptor}: dropped {len(_drop)} CHR columns superseded by script0c "
                  f"({', '.join(sorted(CHR_REPLACED_COLS))})")

    if df.empty:
        print(f"Skip {descriptor}: no rows after rural-key filter")
        return None

    # Generic CAFO size columns (small/medium/large/bin_sum/total_heads/any_*): sum only the non-overlapping commodity rows.
    # Cattle already contains beef and dairy (D-36), and beef and dairy rows carry the total cattle heads, so summing all five
    # rows counted them two or three times. Same rule as cafo_total_ops_all_animals (D-51). Species columns use all five rows.
    if descriptor == BASE_DESCRIPTOR:
        n_before = len(df)
        keep = df["commodity_desc"].astype("string").str.strip().str.lower().isin(CAFO_COMMODITIES_TOTAL)
        df = df[keep].copy()
        print(f"  {descriptor}: generic CAFO columns use cattle/hogs/chickens rows only ({len(df):,} of {n_before:,} rows)")

    out = _reduce_to_county_year(df, descriptor)
    if descriptor == BASE_DESCRIPTOR:
        # the per-row 0/1 flags were summed by the reduction; make them true indicators again (blank stays blank)
        tag = _safe_descriptor_name(descriptor)
        lg = pd.to_numeric(out[f"large_{tag}"], errors="coerce")
        md = pd.to_numeric(out[f"medium_{tag}"], errors="coerce")
        out[f"any_large_cafo_{tag}"] = (lg > 0).astype(float).where(lg.notna())
        out[f"any_medium_or_large_cafo_{tag}"] = ((lg.fillna(0) + md.fillna(0)) > 0).astype(float).where(lg.notna() | md.notna())
    print(f"Use {descriptor}: {out.shape}")
    return out


def _build_cafo_commodity_size_panel(path, allowed_keys):
    """
    Build county-year CAFO commodity × size columns from the compact CAFO file.
    The compact (script0b) outputs one row per (fips, year, commodity_desc) with
    commodity_desc already remapped to one of: cattle, beef, dairy, hogs, chickens.
    No class_desc column exists — the remap encodes it into commodity_desc.

    Totals use only cattle/hogs/chickens to avoid double-counting (beef and dairy
    are disjoint subsets of cattle incl calves).
    """
    try:
        df = read_and_prepare(path)
    except Exception as e:
        print(f"Skip CAFO commodity-size block: failed to read base file ({e})")
        return None

    df = _ensure_key(df)
    if df is None:
        print("Skip CAFO commodity-size block: missing fips/year")
        return None

    needed = {"commodity_desc", "small", "medium", "large"}
    missing_needed = sorted(needed - set(df.columns))
    if missing_needed:
        print(f"Skip CAFO commodity-size block: missing required columns {missing_needed}")
        return None

    df["commodity_desc"] = df["commodity_desc"].astype("string").str.strip().str.lower()
    df = df[df["commodity_desc"].isin(CAFO_COMMODITIES_ALL)].copy()
    if df.empty:
        print("Skip CAFO animal-size block: no rows after commodity filter")
        return None

    for size_col in ("small", "medium", "large"):
        df[size_col] = pd.to_numeric(df[size_col], errors="coerce")

    df = df.merge(allowed_keys, on=["fips", "year"], how="inner")
    if df.empty:
        print("Skip CAFO animal-size block: no rows after rural-key filter")
        return None

    grouped = (
        df.groupby(["fips", "year", "commodity_desc"], as_index=False)[["small", "medium", "large"]]
        .sum(min_count=1)
    )

    wide = grouped.pivot_table(
        index=["fips", "year"],
        columns="commodity_desc",
        values=["small", "medium", "large"],
        aggfunc="sum",
    )
    wide.columns = [f"cafo_{commodity}_{size}" for size, commodity in wide.columns]
    wide = wide.reset_index()

    # Ensure stable column set even if a commodity is absent in a given run.
    all_animal_size_cols = [
        f"cafo_{c}_{s}" for c in CAFO_COMMODITIES_ALL for s in ("small", "medium", "large")
    ]
    for col in all_animal_size_cols:
        if col not in wide.columns:
            wide[col] = pd.NA
    wide[all_animal_size_cols] = wide[all_animal_size_cols].apply(pd.to_numeric, errors="coerce")

    # Aggregate totals: cattle + hogs + chickens only (beef/dairy are subsets of cattle).
    total_size_cols = [f"cafo_{c}_{s}" for c in CAFO_COMMODITIES_TOTAL for s in ("small", "medium", "large")]
    wide["cafo_total_ops_all_animals"] = wide[total_size_cols].sum(axis=1, min_count=1)
    wide["cafo_total_ops_chickens"] = (
        wide[[f"cafo_chickens_{s}" for s in ("small", "medium", "large")]].sum(axis=1, min_count=1)
    )

    # Per-type totals for beef and dairy.
    for animal in ("beef", "dairy"):
        wide[f"cafo_{animal}_total"] = (
            wide[[f"cafo_{animal}_{s}" for s in ("small", "medium", "large")]].sum(axis=1, min_count=1)
        )

    keep_cols = [
        "fips", "year",
        *all_animal_size_cols,
        "cafo_total_ops_all_animals", "cafo_total_ops_chickens",
        "cafo_beef_total", "cafo_dairy_total",
    ]
    wide = wide[[c for c in keep_cols if c in wide.columns]].copy()
    print(f"Use CAFO commodity-size block: {wide.shape}")
    return wide


latest = latest_files_by_descriptor(clean_dir)
if not latest:
    raise RuntimeError(f"No supported files found in {clean_dir}")

print("Latest clean files by descriptor:")
for desc, p in sorted(latest.items()):
    print(f" - {desc}: {os.path.basename(p)}")


# Rural-key filter source
rural_candidates = [d for d in latest if RURAL_DESCRIPTOR_HINT in d]
if not rural_candidates:
    raise RuntimeError("Could not find rural-key file in clean folder.")
rural_desc = sorted(rural_candidates)[-1]
rural_path = latest[rural_desc]

rural_df = _ensure_key(read_and_prepare(rural_path))
if rural_df is None:
    raise RuntimeError(f"Rural-key file missing fips/year: {rural_path}")
if "non_large_metro" not in rural_df.columns:
    raise KeyError(f"'non_large_metro' not found in rural-key file: {rural_path}")

rural_df["non_large_metro"] = pd.to_numeric(rural_df["non_large_metro"], errors="coerce").astype("Int64")
allowed_keys = (
    rural_df.loc[rural_df["non_large_metro"] == 1, ["fips", "year"]]
    .drop_duplicates()
    .reset_index(drop=True)
)

if allowed_keys.empty:
    raise RuntimeError("No (fips, year) rows with non_large_metro == 1 in rural-key data.")

print(f"Rural-key filter rows kept (non_large_metro == 1): {len(allowed_keys):,}")


# Target files for this merge run
target_descriptors = {BASE_DESCRIPTOR, *MERGE_DESCRIPTORS}
missing = sorted([d for d in target_descriptors if d not in latest])
if missing:
    raise RuntimeError(f"Missing required clean descriptors: {missing}")
active_optional_descriptors = OPTIONAL_MERGE_DESCRIPTORS.intersection(latest)
target_descriptors.update(active_optional_descriptors)
skipped_optional_descriptors = OPTIONAL_MERGE_DESCRIPTORS - active_optional_descriptors
for d in sorted(skipped_optional_descriptors):
    print(f"Optional source not present; panel will omit it: {d}")

print("Descriptors included in merge:")
for d in sorted(target_descriptors):
    print(f" - {d}: {os.path.basename(latest[d])}")

# Base panel: CAFO compact reduced to one row per fips-year
base = _read_filter_reduce(latest[BASE_DESCRIPTOR], BASE_DESCRIPTOR, allowed_keys)
if base is None or base.empty:
    raise RuntimeError(f"Base dataset {BASE_DESCRIPTOR} is empty after rural-key filter.")

merged_all = allowed_keys.copy()
merged_all["non_large_metro"] = 1
merged_all = merged_all.merge(base, on=["fips", "year"], how="left")

# Add CAFO commodity x size block (in addition to legacy total-size columns).
cafo_commodity_size = _build_cafo_commodity_size_panel(latest[BASE_DESCRIPTOR], allowed_keys)
if cafo_commodity_size is not None and not cafo_commodity_size.empty:
    merged_all = merged_all.merge(cafo_commodity_size, on=["fips", "year"], how="left")

# --- CAFO zero-fill for rural counties absent from USDA Census file ---
# The USDA Agricultural Census is comprehensive: a rural county that does not
# appear in the CAFO file for a census-covered year genuinely had zero animal
# feeding operations — the absence is structural, not a missing observation.
# We fill all numeric CAFO count columns with 0 for those county-years.
#
# Only years where the CAFO file contributed ≥1 observation are treated this
# way. Years 2022+ currently have no coverage because 2022.dta has not been
# added to raw/usda/ yet — those rows remain NaN until the file is added.
#
# Text/metadata columns (commodity descriptor, county name, class) are left
# as NaN: there is no meaningful string value for a zero-operations county.
# USDA Agricultural Census years — the only years where county-level absence
# is a confirmed zero (not a missing observation). Non-census years have NaN.
_CAFO_CENSUS_YEARS = {2002, 2007, 2012, 2017, 2022}

_CAFO_TEXT_COLS = {
    f"county_fips_name_{BASE_DESCRIPTOR}",
    f"commodity_desc_{BASE_DESCRIPTOR}",
    f"class_desc_{BASE_DESCRIPTOR}",
}
_cafo_covered_years = _CAFO_CENSUS_YEARS
_cafo_fill_cols = [
    c for c in merged_all.columns
    if (BASE_DESCRIPTOR in c or c.startswith("cafo_"))
    and c not in _CAFO_TEXT_COLS
    and pd.api.types.is_numeric_dtype(merged_all[c])
]
_in_cafo_year = merged_all["year"].isin(_cafo_covered_years)
_all_cafo_null = merged_all[_cafo_fill_cols].isna().all(axis=1)
_zero_fill_mask = _in_cafo_year & _all_cafo_null
merged_all.loc[_zero_fill_mask, _cafo_fill_cols] = 0

print(
    f"CAFO zero-fill: {int(_zero_fill_mask.sum()):,} county-years → 0 "
    f"(rural counties absent from USDA Census = confirmed no operations). "
    f"Census years: {sorted(_CAFO_CENSUS_YEARS)}."
)

# Self-check (D-51), per census wave, before any forward-fill: each generic size column equals the sum of the cattle, hogs and chickens
# species blocks built from the same rows.
_tag = _safe_descriptor_name(BASE_DESCRIPTOR)
for _s in ("small", "medium", "large"):
    _gc = f"{_s}_{_tag}"
    _parts = merged_all[[f"cafo_{c}_{_s}" for c in CAFO_COMMODITIES_TOTAL]].sum(axis=1, min_count=1)
    _ok = merged_all[_gc].notna() & _parts.notna() & merged_all["year"].isin(_CAFO_CENSUS_YEARS)
    _bad = int((~np.isclose(merged_all.loc[_ok, _gc].astype(float), _parts[_ok].astype(float))).sum())
    assert _bad == 0, f"{_gc} differs from cattle + hogs + chickens in {_bad} census rows"
    print(f"  check: {_gc} == cattle + hogs + chickens on {int(_ok.sum()):,} census rows")

# D-53: a blank CAFO count in a census year means no row for that species, i.e. zero operations (the census is exhaustive, D-34).
# Set it to 0 BEFORE the forward-fill; otherwise the fill replaces it with the previous wave's count and a county that has lost its
# operations keeps them. 2000-01 (before the first census) stay blank.
_cen_zero = merged_all["year"].isin(_CAFO_CENSUS_YEARS) & (merged_all["year"] >= 2002)
_n_blank = int(merged_all.loc[_cen_zero, _cafo_fill_cols].isna().sum().sum())
merged_all.loc[_cen_zero, _cafo_fill_cols] = merged_all.loc[_cen_zero, _cafo_fill_cols].fillna(0)
print(f"CAFO census-year blanks set to 0 before the forward-fill (D-53): {_n_blank:,} cells")

# Forward-fill CAFO values across inter-census years.
# Each USDA Agricultural Census is treated as valid until the next one:
# e.g., 2003–2006 inherit 2002 census values; 2008–2011 inherit 2007 values.
# Only forward-fills (no backfill), so pre-2002 years remain NaN.
merged_all = merged_all.sort_values(["fips", "year"]).reset_index(drop=True)
merged_all[_cafo_fill_cols] = (
    merged_all.groupby("fips")[_cafo_fill_cols]
    .ffill()
)
print(f"CAFO forward-fill: {len(_cafo_fill_cols)} columns carried forward to inter-census years.")

# Self-checks against the compact file (D-53), species by size class: (a) every census-year value equals the compact value for that
# county-year, or 0 where the compact has no row; (b) every later non-census year equals the value of its preceding census year,
# wherever that census-year row is in the panel. The build stops if either fails.
_SIZES = ("small", "medium", "large")
_raw = _ensure_key(read_and_prepare(latest[BASE_DESCRIPTOR]))
_raw["commodity_desc"] = _raw["commodity_desc"].astype("string").str.strip().str.lower()
for _s in _SIZES:
    _raw[_s] = pd.to_numeric(_raw[_s], errors="coerce")
_raw = _raw[_raw["commodity_desc"].isin(CAFO_COMMODITIES_ALL)]
_cen_years = sorted(_CAFO_CENSUS_YEARS)
_prev_cen = merged_all["year"].map(lambda y: max([c for c in _cen_years if c <= y], default=np.nan))
_bad_a = _bad_b = _n_a = _n_b = 0
for _c in CAFO_COMMODITIES_ALL:
    _r = _raw[_raw["commodity_desc"] == _c].groupby(["fips", "year"])[list(_SIZES)].sum(min_count=1).reset_index()
    for _s in _SIZES:
        _col = f"cafo_{_c}_{_s}"
        _m = merged_all.loc[merged_all["year"].isin(_cen_years), ["fips", "year", _col]]
        _exp = _m.merge(_r[["fips", "year", _s]], on=["fips", "year"], how="left")[_s].fillna(0)
        _bad_a += int((~np.isclose(_m[_col].to_numpy(float), _exp.to_numpy(float))).sum()); _n_a += len(_m)
        _cv = _m.rename(columns={"year": "prev_cen", _col: "cv"})
        _x = merged_all[["fips", "year", _col]].assign(prev_cen=_prev_cen)
        _x = _x[(_x["year"] >= 2002) & ~_x["year"].isin(_cen_years)].merge(_cv, on=["fips", "prev_cen"], how="inner")
        _bad_b += int((~np.isclose(_x[_col].to_numpy(float), _x["cv"].to_numpy(float), equal_nan=True)).sum()); _n_b += len(_x)
assert _bad_a == 0, f"census-year CAFO counts differ from the compact file in {_bad_a} cells"
assert _bad_b == 0, f"inter-census CAFO counts differ from the preceding census year in {_bad_b} cells"
print(f"  check (D-53): census-year species counts equal the compact file or 0 ({_n_a:,} cells); "
      f"inter-census years equal the preceding census year ({_n_b:,} cells)")


# Merge remaining selected datasets on top of base keys
for descriptor in sorted(MERGE_DESCRIPTORS | active_optional_descriptors):
    path = latest[descriptor]
    part = _read_filter_reduce(path, descriptor, allowed_keys)
    if part is None:
        continue

    merged_all = merged_all.merge(part, on=["fips", "year"], how="left")


merged_all = merged_all.sort_values(["fips", "year"]).reset_index(drop=True)
print("Final merged panel shape:", merged_all.shape)


# --- Derived: crude rate from census population ---
# Deaths column sourced from CDC WONDER county-year downloads (script0c).
# Population from US Census via population_full (100% county-year coverage).
#
# cdc_in_query: indicator = 1 if county-year appeared in any CDC WONDER file.
#   A value of 0 means the county was absent from the CDC download — could be
#   a true zero or simply outside the query scope (ambiguous; see script1d).
#   This flag is important for the ML framework to distinguish missingness types.
#
# crude_rate_from_census_pop: recomputed deaths-of-despair crude rate using
#   the census population denominator instead of the CDC internal population.
#   Allows full-panel rate comparison, bypassing CDC suppression of crude_rate
#   when deaths ≤ 20. Deaths column retains the raw count regardless of suppression.
_deaths_col = "deaths_cdc_county_year_deathsofdespair"
_pop_col = "population_population_full"

if _deaths_col in merged_all.columns and _pop_col in merged_all.columns:
    _deaths = pd.to_numeric(merged_all[_deaths_col], errors="coerce")
    _pop = pd.to_numeric(merged_all[_pop_col], errors="coerce")

    # Three missingness states for the crude rate calculation:
    #   cdc_in_query == 0 : county-year absent from CDC WONDER download — unknown
    #                        whether true zero deaths or outside query scope.
    #   cdc_in_query == 1, deaths_is_zero == 1 : CDC explicitly returned Deaths=0.
    #                        Plausibly a true zero but cannot rule out suppression
    #                        artefact; crude rate is set to NaN (not 0) to avoid
    #                        treating ambiguous zeros as confirmed no-death counties.
    #   cdc_in_query == 1, deaths_is_zero == 0 : Deaths > 0; crude rate computed.
    merged_all["cdc_in_query"] = _deaths.notna().astype("Int64")
    merged_all["deaths_is_zero"] = ((_deaths == 0) & _deaths.notna()).astype("Int64")

    # Compute rate only where deaths are positive and census pop is positive.
    _rate_mask = (_deaths > 0) & (_pop > 0)
    merged_all["crude_rate_from_census_pop"] = (
        (_deaths / _pop * 100_000).where(_rate_mask)
    )
    merged_all["deaths_per_10k_census_pop"] = (
        (_deaths / _pop * 10_000).where(_rate_mask)
    )

    n_in_query = int(merged_all["cdc_in_query"].sum())
    n_zero = int(merged_all["deaths_is_zero"].sum())
    n_rate = int(_rate_mask.sum())
    n_total = len(merged_all)
    print(
        f"Derived crude rate columns added.\n"
        f"  cdc_in_query == 1 : {n_in_query:,} county-years ({100*n_in_query/n_total:.1f}%)\n"
        f"  deaths_is_zero == 1 : {n_zero:,} (rate set to NaN — ambiguous zeros)\n"
        f"  crude rate computed : {n_rate:,} county-years with Deaths > 0"
    )
else:
    _missing = [c for c in [_deaths_col, _pop_col] if c not in merged_all.columns]
    print(f"Warning: cannot compute crude rate from census pop — missing columns: {_missing}")


# --- Derived: CHR count imputation and numerator/denominator verification ---
# Pass 1: County Health Rankings variables that report only a raw_value (a rate
#   or proportion) with no accompanying numerator column.  We back-calculate an
#   implied count using the census population denominator, clearly labelled
#   *_count_imputed so downstream users know these are derived, not measured.
#
# Pass 2: CHR variables that have both numerator and denominator columns.
#   We verify numerator / denominator ≈ raw_value (within tolerance) and write
#   a *_ratio_flag column (1 = discrepancy) for QA auditing.  No values are
#   modified.
#
# These steps are logically downstream of the merge (they need population and
# the full CHR column set), so they are done here rather than in a separate script.

_CHR_SUFFIX = "_mentalhealthrank_full"
_CHR_RATE_ONLY_VARS = [
    "frequent_mental_distress",
    "frequent_physical_distress",
    "insufficient_sleep",
    "access_to_exercise_opportunities",
    "%_american_indian_and_alaskan_native",
    "%_non-hispanic_african_american",
]
_CHR_ABS_TOL = 0.05   # 5 pp in proportion space
_CHR_REL_TOL = 0.10   # 10% relative in proportion space


def _chr_detect_scale(series):
    """
    Classify CHR raw_value units for count imputation (Pass 1).
      Returns 100 when raw_value is a proportion (median ≤ 1.0), meaning
      we multiply by 100 then divide by 100 × pop — equivalent to raw × pop.
      Returns 1  when raw_value is already in percent (0–100) space, meaning
      we divide by 100 × pop.
    NOT used for ratio verification (Pass 2), which has its own unit logic.
    """
    med = series.dropna().median()
    return 100.0 if med <= 1.0 else 1.0


def _chr_safe_stem(var):
    return re.sub(r"[^a-z0-9]+", "_", var.lower()).strip("_")


# Pass 1
_pop_series = pd.to_numeric(merged_all.get(POP_COL := "population_population_full"), errors="coerce")
_pass1_cols = []
for _var in _CHR_RATE_ONLY_VARS:
    _raw_col = f"{_var}_raw_value{_CHR_SUFFIX}"
    _num_col = f"{_var}_numerator{_CHR_SUFFIX}"
    if _raw_col not in merged_all.columns or _num_col in merged_all.columns:
        continue
    _raw = pd.to_numeric(merged_all[_raw_col], errors="coerce")
    _scale = _chr_detect_scale(_raw)
    _out = f"{_chr_safe_stem(_var)}_count_imputed"
    merged_all[_out] = ((_raw * _scale / 100.0) * _pop_series).round(0).astype("Int64")
    _pass1_cols.append(_out)
print(f"CHR Pass 1 complete: {len(_pass1_cols)} count_imputed columns added.")

# Pass 2
_all_cols = set(merged_all.columns)
_flag_counts = []
for _col in sorted(_all_cols):
    if not _col.endswith(f"_numerator{_CHR_SUFFIX}"):
        continue
    _stem = _col[: -(len("_numerator") + len(_CHR_SUFFIX))]
    _den_col = f"{_stem}_denominator{_CHR_SUFFIX}"
    _raw_col = f"{_stem}_raw_value{_CHR_SUFFIX}"
    if _den_col not in _all_cols or _raw_col not in _all_cols:
        continue
    _num = pd.to_numeric(merged_all[_col], errors="coerce")
    _den = pd.to_numeric(merged_all[_den_col], errors="coerce")
    _raw = pd.to_numeric(merged_all[_raw_col], errors="coerce")
    _implied = (_num / _den).where(_den > 0)   # always in proportion (0–1) space

    # Convert raw_value to proportion space for comparison.
    # CHR raw_values come in three unit types:
    #   proportion (median ≤ 1)  → raw_prop = raw_value          (e.g. adult_obesity=0.35)
    #   percentage (1 < med ≤ 100) → raw_prop = raw_value / 100  (e.g. some_college=65.0)
    #   rate per 100k (med > 100) → skip: can't normalize without knowing the rate base
    _med = _raw.dropna().median()
    if pd.isna(_med) or _med > 100:
        # Rate-type variable (e.g. violent_crime per 100k) — skip comparison
        continue
    _raw_prop = _raw if _med <= 1.0 else (_raw / 100.0)

    _abs_diff = (_implied - _raw_prop).abs()
    _rel_diff = (_abs_diff / _raw_prop.abs()).where(_raw_prop.abs() > 1e-9)
    _checkable = _implied.notna() & _raw_prop.notna()
    _flag_mask = ((_abs_diff > _CHR_ABS_TOL) | (_rel_diff > _CHR_REL_TOL)) & _checkable
    _flag_col = f"{_chr_safe_stem(_stem)}_ratio_flag"
    merged_all[_flag_col] = pd.NA
    merged_all.loc[_checkable, _flag_col] = _flag_mask[_checkable].astype("Int64")
    n_flagged = int(_flag_mask.sum())
    n_checkable = int(_checkable.sum())
    _flag_counts.append((_stem, n_checkable, n_flagged))

_high_flag = [(s, nc, nf) for s, nc, nf in _flag_counts if nc > 0 and nf / nc > 0.05]
print(f"CHR Pass 2 complete: {len(_flag_counts)} ratio_flag columns added.")
if _high_flag:
    print("  WARNING — >5% flag rate in:")
    for _s, _nc, _nf in _high_flag:
        print(f"    {_s}: {_nf}/{_nc} ({100*_nf/_nc:.1f}%)")


# ── Rate Standardization ──────────────────────────────────────────────────────
# Derive *_per100k columns for crime counts and CHR variables not already
# expressed per 100,000. Denominator is always population_population_full.
# Purpose: put all rate variables on a common scale before regression/ML.
#
# Variables skipped (not population rates):
#   - premature_death (YPLL, not an incidence rate)
#   - preventable_hospital_stays (per Medicare enrollee, non-standard base)
#   - poor_mental_health_days, poor_physical_health_days (day-count, 0–30 scale)
#   - income_inequality (Gini coefficient)
#   - food_environment_index (composite index, 0–10)
#   - air_pollution_-_particulate_matter (µg/m³)
#   - median_household_income (dollars)
#   - drinking_water_violations (binary flag)
#   - alcohol-impaired_driving_deaths (fraction of driving deaths, not per pop)
#   - demographic composition columns (% by age/race/sex, %_rural, population)

_pop_col = "population_population_full"
_pop = merged_all[_pop_col]

# --- Part 1: UCR crime counts → per 100k ------------------------------------
# Raw incident counts from FBI UCR / state systems aggregated to county-year.
# Metadata columns (state label, county label, n_rows) are excluded.
_CRIME_COUNT_COLS = [
    c for c in merged_all.columns
    if c.endswith("_crime_fips_level_final")
    and not any(c.startswith(p) for p in ("state_", "county_", "n_rows_"))
]
for _col in _CRIME_COUNT_COLS:
    _new = _col.replace("_crime_fips_level_final", "") + "_per100k"
    merged_all[_new] = (merged_all[_col] / _pop * 100_000).where(_pop > 0)

print(f"Crime rate derivation: {len(_CRIME_COUNT_COLS)} count columns → *_per100k.")

# --- Part 2: CHR variables → standardize to per 100,000 ---------------------
# CHR distributes raw_value columns in mixed units. We create *_per100k
# variants using the documented unit for each variable group.

_CHR_SUFFIX = "_raw_value_mentalhealthrank_full"

# 2a. Provider ratios: raw value = providers / population
#     (e.g. 0.0005 ≈ 50 providers per 100,000). Multiply by 100,000.
_CHR_PROVIDER_RATIO = [
    "primary_care_physicians",
    "mental_health_providers",
    "dentists",
    "other_primary_care_providers",
]

# 2b. Per-1,000 base (per 1,000 live births or per 1,000 females 15–19).
#     Multiply by 100 to convert to per 100,000.
_CHR_PER1000 = ["teen_births", "infant_mortality"]

# 2c. Per-10,000 base (civic/social organizations per 10,000 population).
#     Multiply by 10 to convert to per 100,000.
_CHR_PER10000 = ["social_associations"]

# 2d. Proportions (0–1): rate/prevalence variables expressed as a fraction of
#     the relevant population. Multiply by 100,000 to convert to per 100,000.
#     Demographic composition variables (% by race, sex, age, % rural) excluded
#     — they describe population composition, not event rates.
_CHR_PROPORTION = [
    "adult_obesity",
    "children_in_poverty",
    "unemployment",
    "uninsured_adults",
    "access_to_healthy_foods",
    "low_birthweight",
    "poor_or_fair_health",
    "adult_smoking",
    "smoking_during_pregnancy",
    "physical_inactivity",
    "some_college",
    "driving_alone_to_work",
    "%_not_proficient_in_english",
    "diabetes_prevalence",
    "children_in_single-parent_households",
    "mammography_screening",
    "diabetes_monitoring",
    "excessive_drinking",
    "uninsured",
    "uninsured_children",
    "food_insecurity",
    "severe_housing_problems",
    "long_commute_-_driving_alone",
    "access_to_exercise_opportunities",
    "insufficient_sleep",
    "frequent_mental_distress",
    "frequent_physical_distress",
]

# 2e. Already per 100,000 — no new column needed.
_CHR_ALREADY_PER100K = [
    "violent_crime", "homicides", "motor_vehicle_crash_deaths",
    "motor_vehicle_crash_occupancy_rate",
    "on-road_motor_vehicle_crash-related_er_visits",
    "sexually_transmitted_infections", "hiv_prevalence",
    "premature_age-adjusted_mortality", "child_mortality", "injury_deaths",
]


def _make_chr_per100k(stem: str, factor: float) -> None:
    raw_col = f"{stem}{_CHR_SUFFIX}"
    out_col = f"{stem}_per100k"
    if raw_col not in merged_all.columns:
        print(f"  WARNING: {raw_col} not found — skipped.")
        return
    merged_all[out_col] = merged_all[raw_col] * factor


for _stem in _CHR_PROVIDER_RATIO:
    _make_chr_per100k(_stem, 100_000)
for _stem in _CHR_PER1000:
    _make_chr_per100k(_stem, 100)
for _stem in _CHR_PER10000:
    _make_chr_per100k(_stem, 10)
for _stem in _CHR_PROPORTION:
    _make_chr_per100k(_stem, 100_000)

_n_chr = len(_CHR_PROVIDER_RATIO) + len(_CHR_PER1000) + len(_CHR_PER10000) + len(_CHR_PROPORTION)
print(f"CHR rate standardization: {_n_chr} variables → *_per100k.")
print(f"  Provider ratios (×100,000): {_CHR_PROVIDER_RATIO}")
print(f"  Per-1,000   (×100): {_CHR_PER1000}")
print(f"  Per-10,000  (×10):  {_CHR_PER10000}")
print(f"  Proportions (×100,000): {len(_CHR_PROPORTION)} variables")
print(f"  Already per 100k (no copy): {_CHR_ALREADY_PER100K}")


# ── Column cleanup: drop bloat, archive QA columns, rename for legibility ─────
# Reduces 496-column frame to ~150 clean analysis-ready columns. Rules:
#   1. Drop all-null columns (empty CI bounds, empty QA flags).
#   2. Drop CHR confidence interval columns (_ci_low_, _ci_high_).
#   3. Drop CHR numerator/denominator columns (CHR Pass 2 is complete).
#   4. Drop CHR source metadata (name, n_rows, county_ranked, release_year, etc.).
#   5. Original crime count columns: KEPT alongside _per100k versions.
#   6. Drop crime metadata (state/county label columns, n_rows).
#   7. Drop CDC metadata; keep deaths_, crude_rate_, pct_of_total_deaths_raw_, flags.
#   8. Drop CHR raw_value for variables converted to _per100k (raw value is redundant).
#   9. Drop FSIS metadata (county_name_any_, state_any_, n_rows_fsis).
#  10. Drop population metadata duplicates (county_, n_rows_, county_code_).
#  11. Archive ratio_flag columns to a QA CSV, then drop from main frame.
#  12. Drop CHR population-ratio columns (redundant with _per100k).
#      CAFO text/metadata columns also dropped.
# Naming: source-descriptor suffixes stripped; see _strip_source_suffixes().

today_str = date.today().strftime("%Y-%m-%d")

# --- 11. Archive ratio_flag columns to QA CSV --------------------------------
_ratio_flag_cols = [c for c in merged_all.columns if c.endswith("_ratio_flag")]
if _ratio_flag_cols:
    _qa_df = merged_all[["fips", "year"] + _ratio_flag_cols].copy()
    _qa_path = out_file(tables_dir, "0f", f"{today_str}_ratio_flags_qa.csv")   # was merged_dir, then loose in tables/
    _qa_df.to_csv(_qa_path, index=False)
    print(f"Ratio flags archived: {_qa_path} ({len(_ratio_flag_cols)} columns)")

# --- Build drop set ----------------------------------------------------------
_drop = set()

# 1. All-null columns
_drop.update(c for c in merged_all.columns if merged_all[c].isna().all())

# 2. CHR confidence interval columns
_drop.update(
    c for c in merged_all.columns
    if "_ci_low_mentalhealthrank_full" in c or "_ci_high_mentalhealthrank_full" in c
)

# 3. CHR numerator / denominator columns
_drop.update(
    c for c in merged_all.columns
    if "_numerator_mentalhealthrank_full" in c or "_denominator_mentalhealthrank_full" in c
)

# 4. CHR source metadata
_CHR_META_COLS = [
    "name_mentalhealthrank_full",
    "n_rows_mentalhealthrank_full",
    "county_ranked_(yes=1/no=0)_mentalhealthrank_full",
    "release_year_mentalhealthrank_full",
    "state_abbreviation_mentalhealthrank_full",
    "state_fips_code_mentalhealthrank_full",
    "county_fips_code_mentalhealthrank_full",
]
_drop.update(c for c in _CHR_META_COLS if c in merged_all.columns)

# 6. Crime metadata (count columns themselves are retained per user decision)
_drop.update(
    c for c in ["state_crime_fips_level_final", "county_crime_fips_level_final",
                "n_rows_x_crime_fips_level_final", "n_rows_y_crime_fips_level_final"]
    if c in merged_all.columns
)

# 7. CDC metadata — keep reported mortality counts/rates and missingness indicators.
_CDC_SFX = "_cdc_county_year_deathsofdespair"
_CDC_KEEP_PFX = ("deaths_cdc", "crude_rate_cdc", "pct_of_total_deaths_raw_cdc")
_drop.update(
    c for c in merged_all.columns
    if c.endswith(_CDC_SFX) and not any(c.startswith(p) for p in _CDC_KEEP_PFX)
)
_CDC_GROUPED_SFX = "_cdc_behavioral_mortality_county_year"
_CDC_GROUPED_KEEP_PFX = ("deaths_", "population_", "crude_rate_", "rate_unreliable_")
_drop.update(
    c for c in merged_all.columns
    if c.endswith(_CDC_GROUPED_SFX) and not any(c.startswith(p) for p in _CDC_GROUPED_KEEP_PFX)
)

# 8. CHR raw_value columns for variables now expressed as _per100k
_CHR_CONVERTED_STEMS = set(_CHR_PROVIDER_RATIO + _CHR_PER1000 + _CHR_PER10000 + _CHR_PROPORTION)
_drop.update(
    f"{stem}_raw_value_mentalhealthrank_full"
    for stem in _CHR_CONVERTED_STEMS
    if f"{stem}_raw_value_mentalhealthrank_full" in merged_all.columns
)

# 9. FSIS metadata
_FSIS_SFX = "_fsis_county_year_sites_2007_2025"
_drop.update(
    c for c in merged_all.columns
    if c.endswith(_FSIS_SFX) and any(
        c.startswith(p) for p in ("county_name_any_", "state_any_", "n_rows_fsis")
    )
)

# 10. Population metadata duplicates
_drop.update(
    c for c in ["county_population_full", "n_rows_population_full", "county_code_population_full"]
    if c in merged_all.columns
)

# 11. Ratio flag columns (archived above)
_drop.update(_ratio_flag_cols)

# 12. CHR population-ratio columns (redundant with provider _per100k)
_drop.update(
    c for c in merged_all.columns
    if c.startswith("ratio_of_population_to_") and "mentalhealthrank_full" in c
)

# CHR population column (redundant with population_population_full → population)
_drop.add("population_raw_value_mentalhealthrank_full")

# CAFO text / metadata columns
_drop.update(
    c for c in [
        "county_fips_name_cafo_ops_by_size_compact",
        "class_desc_cafo_ops_by_size_compact",
        "commodity_desc_cafo_ops_by_size_compact",
        "n_rows_cafo_ops_by_size_compact",
    ]
    if c in merged_all.columns
)

# Safety: only drop columns that exist
_drop = {c for c in _drop if c in merged_all.columns}
merged_all.drop(columns=list(_drop), inplace=True)
print(f"Column cleanup: dropped {len(_drop)} → {merged_all.shape[1]} remaining.")

# --- Rename columns ----------------------------------------------------------
def _strip_source_suffixes(name: str) -> str:
    """Strip long source-descriptor suffixes and redundant _raw_value infix."""
    n = name
    n = n.replace("_raw_value_mentalhealthrank_full", "")
    n = n.replace("_mentalhealthrank_full", "")
    # script0c's correctly-dated series must land on the PANEL's own names. The
    # CHR versions of these ten are dropped above (CHR_REPLACED_COLS), so there
    # is no collision -- these simply take over the names downstream code uses.
    n = n.replace("_annual_controls_county_year", "")
    n = n.replace("_acs_farm_occupation_county_year", "")
    n = n.replace("_cdc_behavioral_mortality_county_year", "")
    n = n.replace("_cafo_ops_by_size_compact", "_cafo")
    # Fix double-cafo: any_large_cafo_cafo → any_large_cafo
    n = n.replace("_cafo_cafo", "_cafo")
    n = n.replace("_cdc_county_year_deathsofdespair", "_despair")
    n = n.replace("_fsis_county_year_sites_2007_2025", "_fsis")
    n = n.replace("_crime_fips_level_final", "_crime")
    return n

_SPECIFIC_RENAMES = {
    "population_population_full": "population",
    "state_population_full": "state",
    "state_code_population_full": "state_code",
    "region_population_full": "region",
    "division_population_full": "division",
    "non_large_metro": "rural",
}

_rmap = {}
for _col in merged_all.columns:
    if _col in _SPECIFIC_RENAMES:
        _rmap[_col] = _SPECIFIC_RENAMES[_col]
    else:
        _new = _strip_source_suffixes(_col)
        if _new != _col:
            _rmap[_col] = _new

merged_all.rename(columns=_rmap, inplace=True)
print(f"Columns renamed: {len(_rmap)}. Final shape: {merged_all.shape}")


# Flag check on the generic CAFO columns (D-51): true 0/1 indicators (the equality check against the species blocks runs before the
# forward-fill, where both blocks still describe the same census wave).
for _f in ("any_large_cafo", "any_medium_or_large_cafo"):
    assert set(merged_all[_f].dropna().unique()) <= {0.0, 1.0}, f"{_f} is not a 0/1 indicator"

os.makedirs(merged_dir, exist_ok=True)

# Identify FSIS columns (renamed suffix is _fsis after strip_source_suffixes).
_fsis_panel_cols = [c for c in merged_all.columns if c.endswith("_fsis")]

# --- Panel A: no FSIS, full time range ---
# Use for any analysis that doesn't require slaughterhouse data.
# FSIS is only available 2017+; keeping it in the full panel would add ~300 NaN
# rows per county and imply a shorter effective sample window.
panel_no_fsis = merged_all.drop(columns=_fsis_panel_cols)
out_path = os.path.join(merged_dir, f"{today_str}_panel.csv")
panel_no_fsis.to_csv(out_path, index=False)
print("Saved:", out_path, "| rows:", len(panel_no_fsis), "| cols:", panel_no_fsis.shape[1])

# Year slices of the no-FSIS panel
slice_2005_2010  = panel_no_fsis[panel_no_fsis["year"].between(2005, 2010, inclusive="both")].copy()
slice_2010_2020  = panel_no_fsis[panel_no_fsis["year"].between(2010, 2020, inclusive="both")].copy()
slice_census_yrs = panel_no_fsis[panel_no_fsis["year"].isin([2002, 2007, 2012, 2017, 2022])].copy()

slice_05_10_path  = os.path.join(merged_dir, f"{today_str}_panel_05_10.csv")
slice_10_20_path  = os.path.join(merged_dir, f"{today_str}_panel_10_20.csv")
slice_census_path = os.path.join(merged_dir, f"{today_str}_panel_census_years.csv")

slice_2005_2010.to_csv(slice_05_10_path, index=False)
slice_2010_2020.to_csv(slice_10_20_path, index=False)
slice_census_yrs.to_csv(slice_census_path, index=False)

print("Saved:", slice_05_10_path,  "| rows:", len(slice_2005_2010))
print("Saved:", slice_10_20_path,  "| rows:", len(slice_2010_2020))
print("Saved:", slice_census_path, "| rows:", len(slice_census_yrs))

# --- Panel B: with FSIS, restricted to 2007+ ---
# Use only for analyses that include slaughterhouse presence/count as a variable. The activity dummies (D-80) start in 2007; the size, species,
# type and primary-activity columns exist from 2017 and are blank before. Counties with no plant have no FSIS row and stay missing here.
assert not merged_all.columns.duplicated().any(), "duplicate column names after the renames"
panel_fsis = merged_all[merged_all["year"] >= 2007].copy()
out_fsis_path = os.path.join(merged_dir, f"{today_str}_panel_fsis.csv")
panel_fsis.to_csv(out_fsis_path, index=False)
print("Saved:", out_fsis_path, "| rows:", len(panel_fsis), "| cols:", panel_fsis.shape[1])
