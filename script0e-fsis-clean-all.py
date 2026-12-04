#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script0e-fsis-clean-all.py -- FSIS raw files to the county-year FSIS panel input, in one script.

Sections (run in this order; choose with --only):
  extract     raw FOIA demographic + MPI directory files -> establishment-year panels, county-year presence panel, QA files
  size-panel  establishment-year type, primary activity (tie rule), species and size-by-activity panel; blank county codes reused from the
              April 2026 filled run; county-year summary                                               -> *_interim_priorfips.csv
  fills       manual ZIP workbook, deterministic ZIP / Connecticut / city-state / establishment-history fills, manual county labels
              -> clean/YYYY-MM-DD_fsis_county_year_fips_est_size_type_summary_filled.csv (the file script0f merges)

One county-summary builder (build_county_summary) serves every section. Replaces script0e-fsis-slaughterhouses.py, script0i-fsis-hud-fill.py
and script0l-fsis-manual-and-deterministic-fill.py plus the earlier subprocess orchestrator (all moved to z-archive/fsis-scripts-pre-combine/).
Plan: quality_reports/plans/2026-12-03_combine-fsis-scripts.md. The HUD ZIP-county step (local crosswalk files) is added when the files are in place.
Run:  PYTHONHASHSEED=0 python3 script0e-fsis-clean-all.py [--only extract size-panel fills] [--skip-manual-zip] [--skip-manual-county]
                                                          [--require-manual-zip] [--require-manual-county]
"""
import argparse
import io
import os
import sys
from datetime import date

import pandas as pd

from functions import (
    latest_file_by_regex,
    normalize_zip5,
    normalize_fips5,
    normalize_text_upper,
    first_non_null,
    STATE_ABBR_TO_FIPS2,
)
from packages import db_data, diagnostic_dir

clean_dir = os.path.join(db_data, "clean")
qa_dir = os.path.join(db_data, "FOIA-USDA-request", "qa-fsis")
os.makedirs(diagnostic_dir, exist_ok=True)
os.makedirs(qa_dir, exist_ok=True)
today_str = date.today().strftime("%Y-%m-%d")

NUMERIC_INTERIM_COLS = [
    "year", "slaughterhouse_present_year", "processing_present_year", "meat_slaughter_present_year", "poultry_slaughter_present_year",
    "slaughter_cattle", "slaughter_hog", "slaughter_chicken", "slaughter_other_poultry", "slaughter_other_meat",
    "type_slaughter_only", "type_processing_only", "type_both", "type_other",
    "primary_slaughter", "primary_processing", "primary_ambiguous", "type_primary_slaughter", "type_primary_processing",
    "size_slaughter_cat", "size_processing_cat",
]


def build_county_summary(interim: pd.DataFrame) -> pd.DataFrame:
    """County-year counts of establishments (rows with a FIPS only). The one county-summary builder of the FSIS build.

    Accepts the interim table typed (section size-panel) or read back as text (section fills): numeric columns are coerced here."""
    interim = interim.copy()
    for c in NUMERIC_INTERIM_COLS:
        if c in interim.columns:
            interim[c] = pd.to_numeric(interim[c], errors="coerce").astype("Int64")
    src = interim.loc[interim["fips_code"].notna() & interim["year"].notna()].copy()
    src["year"] = src["year"].astype(int)
    for k in range(1, 6):
        src[f"size_slaughter_{k}"] = src["size_slaughter_cat"].eq(k).astype("Int64")
        src[f"size_processing_{k}"] = src["size_processing_cat"].eq(k).astype("Int64")
    src["size_slaughter_missing"] = (src["slaughterhouse_present_year"].eq(1) & src["size_slaughter_cat"].isna()).astype("Int64")
    src["size_processing_missing"] = (src["processing_present_year"].eq(1) & src["size_processing_cat"].isna()).astype("Int64")
    for g in ("small", "medium", "large"):
        src[f"size_slaughter_{g}"] = src["size_slaughter_group"].eq(g).astype("Int64")
        src[f"size_processing_{g}"] = src["size_processing_group"].eq(g).astype("Int64")

    agg = {
        "n_unique_establishments": ("est_key", "nunique"),
        "n_slaughterhouse_present_establishments": ("slaughterhouse_present_year", "sum"),
        "n_processing_present_establishments": ("processing_present_year", "sum"),
        "n_meat_slaughter_establishments": ("meat_slaughter_present_year", "sum"),
        "n_poultry_slaughter_establishments": ("poultry_slaughter_present_year", "sum"),
        "n_slaughter_cattle": ("slaughter_cattle", "sum"),
        "n_slaughter_hog": ("slaughter_hog", "sum"),
        "n_slaughter_chicken": ("slaughter_chicken", "sum"),
        "n_slaughter_other_poultry": ("slaughter_other_poultry", "sum"),
        "n_slaughter_other_meat": ("slaughter_other_meat", "sum"),
        "n_type_slaughter_only": ("type_slaughter_only", "sum"),
        "n_type_processing_only": ("type_processing_only", "sum"),
        "n_type_both": ("type_both", "sum"),
        "n_type_other": ("type_other", "sum"),
        "n_primary_slaughter": ("primary_slaughter", "sum"),
        "n_primary_processing": ("primary_processing", "sum"),
        "n_primary_ambiguous": ("primary_ambiguous", "sum"),
        "n_type_primary_slaughter": ("type_primary_slaughter", "sum"),
        "n_type_primary_processing": ("type_primary_processing", "sum"),
    }
    for k in list(range(1, 6)) + ["missing", "small", "medium", "large"]:
        agg[f"n_size_slaughter_{k}"] = (f"size_slaughter_{k}", "sum")
        agg[f"n_size_processing_{k}"] = (f"size_processing_{k}", "sum")
    agg["county_name_any"] = ("county", first_non_null)
    agg["state_any"] = ("state", first_non_null)

    return (
        src.groupby(["fips_code", "year"], as_index=False)
        .agg(**agg)
        .rename(columns={"fips_code": "fips"})
        .sort_values(["fips", "year"])
        .reset_index(drop=True)
    )



DATED = r"^(\d{4}-\d{2}-\d{2})_"
INTERIM_SRC = DATED + r"fsis_establishment_year_fips_size_type_interim_priorfips\.csv$"
COUNTY_SRC = DATED + r"fsis_county_year_fips_est_size_type_summary_priorfips\.csv$"
FIPS_KEY = DATED + r"fips_full\.csv$"
MANUAL_ZIP = DATED + r"fsis_unmatched_unique_zip_for_manual_fips\.xlsx$"
HUD_LOOKUP = DATED + r"fsis_zip_year_fips_lookup_from_hud_bulk\.csv$"
MANUAL_COUNTY = DATED + r"fsis_missing_county_labels_manual_template\.csv$"


def newest(dirpath, pattern):
    """Newest dated file matching pattern, or None when there is none."""
    try:
        return latest_file_by_regex(dirpath, pattern)
    except (FileNotFoundError, OSError):
        return None


def as_read_back(df):
    """The table as the next script used to receive it: written to CSV text and read back with dtype=str."""
    return pd.read_csv(io.StringIO(df.to_csv(index=False)), dtype=str, low_memory=False)


def normalize_county_name(series):
    """Upper-case county name without COUNTY / PARISH / BOROUGH-type words and punctuation (Connecticut matching)."""
    s = series.astype("string").str.upper()
    for token in ["COUNTY", "PARISH", "BOROUGH", "CENSUS AREA", "MUNICIPALITY", "CITY AND BOROUGH", "CITY", "PLANNING REGION"]:
        s = s.str.replace(token, " ", regex=False)
    s = s.str.replace(r"[^A-Z0-9 ]+", " ", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s.where(s.ne(""), pd.NA)



def column_or_na(df, name):
    return df[name] if name in df.columns else pd.Series([pd.NA] * len(df))


def n_unique_fips(county):
    return int(county["fips"].astype("string").dropna().nunique())


def apply_fill(out, candidate_col, method_label, flag_col):
    """Blank-only fill of fips_code from candidate_col, guarded by the state prefix; returns the number of rows filled."""
    can = normalize_fips5(out[candidate_col])
    state_ok = pd.Series(True, index=out.index)
    has_state = out["state_code"].notna() & can.notna()
    state_ok.loc[has_state] = can.loc[has_state].str[:2].eq(out.loc[has_state, "state_code"])

    mask = out["fips_code"].isna() & can.notna() & state_ok
    out.loc[mask, "fips_code"] = can.loc[mask]
    out.loc[mask, "fips_fill_method"] = method_label
    out[flag_col] = mask.astype("Int64")
    return int(mask.sum())


# ---------------------------------------------------------------------------------------------------------------------
# Step 1: manual ZIP fill (former script0l)
# ---------------------------------------------------------------------------------------------------------------------
def step_manual_zip(df, manual_path, county_source_path):
    manual = pd.read_excel(manual_path, dtype=str)
    if "zip5" not in manual.columns or "fips_manual" not in manual.columns:
        raise KeyError("Manual file must include columns: zip5, fips_manual")

    df = df.copy()
    df["zip5"] = normalize_zip5(df["zip5"] if "zip5" in df.columns else df.get("zip", pd.Series([pd.NA] * len(df))))
    df["fips_code"] = normalize_fips5(df["fips_code"])

    manual = manual[["zip5", "fips_manual"]].copy()
    manual["zip5"] = normalize_zip5(manual["zip5"])
    manual["fips_manual"] = normalize_fips5(manual["fips_manual"])
    manual = manual.dropna(subset=["zip5", "fips_manual"]).drop_duplicates(["zip5"], keep="first")

    out = df.merge(manual.rename(columns={"fips_manual": "fips_manual_from_zip"}), on="zip5", how="left")

    mask_fill = out["fips_code"].isna() & out["fips_manual_from_zip"].notna()
    out.loc[mask_fill, "fips_code"] = out.loc[mask_fill, "fips_manual_from_zip"]
    out.loc[mask_fill, "fips_fill_method"] = out.loc[mask_fill, "fips_fill_method"].where(
        out.loc[mask_fill, "fips_fill_method"].notna(), "manual_zip_template"
    )
    out["manual_zip_fips_filled"] = mask_fill.astype("Int64")

    county_before = (
        pd.read_csv(county_source_path, dtype=str, low_memory=False) if county_source_path is not None else None
    )
    county_before_rebuilt = build_county_summary(df)
    county_after = build_county_summary(out)

    qa = pd.DataFrame(
        {
            "metric": [
                "n_rows_interim_before",
                "n_rows_interim_after",
                "n_missing_fips_before",
                "n_missing_fips_after",
                "n_rows_filled_manual_zip",
                "n_unique_manual_zip_in_template",
                "n_unique_manual_zip_used_to_fill",
                "n_county_year_rows_before_source",
                "n_county_year_rows_before_rebuilt",
                "n_county_year_rows_after",
                "delta_county_year_rows_rebuilt",
                "n_unique_county_fips_before_source",
                "n_unique_county_fips_before_rebuilt",
                "n_unique_county_fips_after",
                "delta_unique_county_fips_rebuilt",
            ],
            "value": [
                len(df),
                len(out),
                int(df["fips_code"].isna().sum()),
                int(out["fips_code"].isna().sum()),
                int(mask_fill.sum()),
                int(manual["zip5"].nunique()),
                int(out.loc[mask_fill, "zip5"].nunique()),
                int(len(county_before)) if county_before is not None else pd.NA,
                int(len(county_before_rebuilt)),
                int(len(county_after)),
                int(len(county_after) - len(county_before_rebuilt)),
                n_unique_fips(county_before) if county_before is not None and "fips" in county_before.columns else pd.NA,
                n_unique_fips(county_before_rebuilt),
                n_unique_fips(county_after),
                n_unique_fips(county_after) - n_unique_fips(county_before_rebuilt),
            ],
        }
    )
    qa_files = {
        f"{today_str}_fsis_manual_zip_fips_mapping_used.csv": manual,
        f"{today_str}_fsis_manual_zip_fill_diff_metrics.csv": qa,
    }
    print("Step 1 manual ZIP rows filled:", int(mask_fill.sum()), "| missing FIPS before:", int(df["fips_code"].isna().sum()),
          "after:", int(out["fips_code"].isna().sum()))
    return out, qa_files


# ---------------------------------------------------------------------------------------------------------------------
# Step 2: deterministic fill (former script0m)
# ---------------------------------------------------------------------------------------------------------------------
def step_deterministic(base, fips_key_path, manual_zip_path, hud_lookup_path):
    base = base.copy()
    base["fips_code"] = normalize_fips5(base["fips_code"])
    base["zip5"] = normalize_zip5(base["zip5"] if "zip5" in base.columns else base.get("zip", pd.Series([pd.NA] * len(base))))
    base["state_u"] = normalize_text_upper(column_or_na(base, "state"))
    base["city_u"] = normalize_text_upper(column_or_na(base, "city"))
    base["county_u"] = normalize_text_upper(column_or_na(base, "county"))
    base["county_norm"] = normalize_county_name(column_or_na(base, "county"))
    base["state_code"] = base["state_u"].map(STATE_ABBR_TO_FIPS2)

    orig_fips = base["fips_code"].copy()

    out = base.copy()
    # Idempotence: remove helper columns from prior runs before remapping.
    helper_cols = [
        "zip_candidate_hud_year",
        "zip_candidate_manual",
        "zip_candidate_hud_stable",
        "zip_candidate_known_stable",
        "zip_candidate_fips",
        "ct_candidate_fips",
        "ct_mapping_source",
        "city_state_candidate_fips",
        "id_history_candidate_fips",
        "filled_zip_fallback",
        "filled_ct_mapping",
        "filled_city_state_unique",
        "filled_id_history_unique",
        "city_state_ambiguous",
        "residual_reason",
        "county_key",
        "year_key",
        "county_year_key",
        "est_year_key",
    ]
    drop_cols = [c for c in helper_cols if c in out.columns]
    if drop_cols:
        out = out.drop(columns=drop_cols)

    # ------------------------------------------------------------------
    # 2a) ZIP fallback pass (deterministic sources only)
    # ------------------------------------------------------------------
    out["zip_candidate_hud_year"] = pd.NA
    out["zip_candidate_manual"] = pd.NA
    out["zip_candidate_hud_stable"] = pd.NA
    out["zip_candidate_known_stable"] = pd.NA

    if hud_lookup_path is not None:
        hud = pd.read_csv(hud_lookup_path, dtype=str)
        # exact zip-year from HUD lookup
        h1 = hud[hud["fips_code_from_hud"].notna()][["year", "zip5", "fips_code_from_hud"]].drop_duplicates()
        out = out.merge(
            h1.rename(columns={"fips_code_from_hud": "zip_candidate_hud_year"}),
            on=["year", "zip5"],
            how="left",
            suffixes=("", "_dup1"),
        )
        if "zip_candidate_hud_year_dup1" in out.columns:
            out["zip_candidate_hud_year"] = out["zip_candidate_hud_year"].where(
                out["zip_candidate_hud_year"].notna(), out["zip_candidate_hud_year_dup1"]
            )
            out = out.drop(columns=["zip_candidate_hud_year_dup1"])

        # stable zip-only from HUD lookup where zip -> one fips across years
        hs = hud[hud["fips_code_from_hud"].notna()][["zip5", "fips_code_from_hud"]].drop_duplicates()
        hs_n = hs.groupby("zip5")["fips_code_from_hud"].nunique().reset_index(name="n")
        hs_ok = hs_n[hs_n["n"] == 1][["zip5"]]
        hs_map = hs.merge(hs_ok, on="zip5", how="inner").drop_duplicates("zip5")
        out = out.merge(
            hs_map.rename(columns={"fips_code_from_hud": "zip_candidate_hud_stable"}),
            on=["zip5"],
            how="left",
            suffixes=("", "_dup2"),
        )
        if "zip_candidate_hud_stable_dup2" in out.columns:
            out["zip_candidate_hud_stable"] = out["zip_candidate_hud_stable"].where(
                out["zip_candidate_hud_stable"].notna(), out["zip_candidate_hud_stable_dup2"]
            )
            out = out.drop(columns=["zip_candidate_hud_stable_dup2"])

    if manual_zip_path is not None:
        man = pd.read_excel(manual_zip_path, dtype=str)
        if {"zip5", "fips_manual"}.issubset(man.columns):
            man = man[["zip5", "fips_manual"]].copy()
            man["zip5"] = normalize_zip5(man["zip5"])
            man["fips_manual"] = normalize_fips5(man["fips_manual"])
            man = man.dropna(subset=["zip5", "fips_manual"]).drop_duplicates(["zip5"], keep="first")
            out = out.merge(
                man.rename(columns={"fips_manual": "zip_candidate_manual"}),
                on=["zip5"],
                how="left",
                suffixes=("", "_dup3"),
            )
            if "zip_candidate_manual_dup3" in out.columns:
                out["zip_candidate_manual"] = out["zip_candidate_manual"].where(
                    out["zip_candidate_manual"].notna(), out["zip_candidate_manual_dup3"]
                )
                out = out.drop(columns=["zip_candidate_manual_dup3"])

    # stable zip from known valid rows in current interim
    known = out[
        out["fips_code"].notna()
        & out["state_code"].notna()
        & out["fips_code"].str[:2].eq(out["state_code"])
        & out["zip5"].notna()
    ][["zip5", "fips_code"]].drop_duplicates()
    kz_n = known.groupby("zip5")["fips_code"].nunique().reset_index(name="n")
    kz_ok = kz_n[kz_n["n"] == 1][["zip5"]]
    kz_map = known.merge(kz_ok, on="zip5", how="inner").drop_duplicates("zip5")
    out = out.merge(
        kz_map.rename(columns={"fips_code": "zip_candidate_known_stable"}),
        on=["zip5"],
        how="left",
        suffixes=("", "_dup4"),
    )
    if "zip_candidate_known_stable_dup4" in out.columns:
        out["zip_candidate_known_stable"] = out["zip_candidate_known_stable"].where(
            out["zip_candidate_known_stable"].notna(), out["zip_candidate_known_stable_dup4"]
        )
        out = out.drop(columns=["zip_candidate_known_stable_dup4"])

    # priority: HUD zip-year, then manual, then HUD stable, then known stable
    out["zip_candidate_fips"] = out["zip_candidate_hud_year"]
    out["zip_candidate_fips"] = out["zip_candidate_fips"].where(out["zip_candidate_fips"].notna(), out["zip_candidate_manual"])
    out["zip_candidate_fips"] = out["zip_candidate_fips"].where(out["zip_candidate_fips"].notna(), out["zip_candidate_hud_stable"])
    out["zip_candidate_fips"] = out["zip_candidate_fips"].where(out["zip_candidate_fips"].notna(), out["zip_candidate_known_stable"])

    n_zip = apply_fill(out, "zip_candidate_fips", "zip_fallback_deterministic", "filled_zip_fallback")

    # ------------------------------------------------------------------
    # 2b) CT normalization pass (auditable mapping layer)
    # ------------------------------------------------------------------
    fips_key = pd.read_csv(fips_key_path, dtype=str)
    ct = fips_key[fips_key["state_code"].astype("string").str.zfill(2) == "09"][["county", "fips"]].copy()
    ct["county_norm"] = normalize_county_name(ct["county"])
    ct["fips5"] = normalize_fips5(ct["fips"])
    ct = ct.dropna(subset=["county_norm", "fips5"]).drop_duplicates(["county_norm", "fips5"])

    # keep only deterministic county_norm -> one fips mapping
    ct_n = ct.groupby("county_norm")["fips5"].nunique().reset_index(name="n")
    ct_ok = ct_n[ct_n["n"] == 1][["county_norm"]]
    ct_map = ct.merge(ct_ok, on="county_norm", how="inner").drop_duplicates(["county_norm"])
    ct_map["mapping_source"] = "ct_legacy_county_name"

    out = out.merge(
        ct_map[["county_norm", "fips5", "mapping_source"]].rename(
            columns={"fips5": "ct_candidate_fips", "mapping_source": "ct_mapping_source"}
        ),
        on=["county_norm"],
        how="left",
    )

    # CT rows only.
    ct_mask = out["state_u"].eq("CT")
    out.loc[~ct_mask, "ct_candidate_fips"] = pd.NA
    n_ct = apply_fill(out, "ct_candidate_fips", "ct_mapping_deterministic", "filled_ct_mapping")

    # ------------------------------------------------------------------
    # 2c) City+State deterministic carry (unique mapping only)
    # ------------------------------------------------------------------
    known_cs = out[
        out["fips_code"].notna()
        & out["state_u"].notna()
        & out["city_u"].notna()
        & out["state_code"].notna()
        & out["fips_code"].str[:2].eq(out["state_code"])
    ][["state_u", "city_u", "fips_code"]].drop_duplicates()

    cs_n = known_cs.groupby(["state_u", "city_u"])["fips_code"].nunique().reset_index(name="n_fips")
    cs_unique = cs_n[cs_n["n_fips"] == 1][["state_u", "city_u"]]
    cs_map = known_cs.merge(cs_unique, on=["state_u", "city_u"], how="inner").drop_duplicates(["state_u", "city_u"])

    out = out.merge(
        cs_map.rename(columns={"fips_code": "city_state_candidate_fips"}),
        on=["state_u", "city_u"],
        how="left",
    )

    n_city = apply_fill(out, "city_state_candidate_fips", "city_state_unique", "filled_city_state_unique")

    # ------------------------------------------------------------------
    # 2d) ID-history deterministic carry (unique FIPS per ID only)
    # ------------------------------------------------------------------
    known_id = out[out["fips_code"].notna() & out["establishment_id"].notna()][["establishment_id", "fips_code"]].drop_duplicates()

    id_n = known_id.groupby("establishment_id")["fips_code"].nunique().reset_index(name="n_fips")
    id_unique = id_n[id_n["n_fips"] == 1][["establishment_id"]]
    id_map = known_id.merge(id_unique, on="establishment_id", how="inner").drop_duplicates(["establishment_id"])

    out = out.merge(
        id_map.rename(columns={"fips_code": "id_history_candidate_fips"}),
        on=["establishment_id"],
        how="left",
    )

    n_id = apply_fill(out, "id_history_candidate_fips", "id_history_unique", "filled_id_history_unique")

    # ------------------------------------------------------------------
    # QA checks and residual reasons
    # ------------------------------------------------------------------
    changed_nonmissing = int(((orig_fips.notna()) & (orig_fips != out["fips_code"]) & out["fips_code"].notna()).sum())
    valid_fips_mask = out["fips_code"].isna() | out["fips_code"].astype("string").str.fullmatch(r"\d{5}", na=False)
    invalid_fips_rows = int((~valid_fips_mask).sum())

    unresolved = out[out["fips_code"].isna()].copy()

    # City-state ambiguity based on known map ambiguity table.
    cs_ambig = cs_n[cs_n["n_fips"] > 1][["state_u", "city_u"]].copy()
    unresolved = unresolved.merge(cs_ambig.assign(city_state_ambiguous=1), on=["state_u", "city_u"], how="left")
    unresolved["city_state_ambiguous"] = unresolved["city_state_ambiguous"].fillna(0).astype("Int64")

    reason = pd.Series("no_geo_signal", index=unresolved.index, dtype="string")
    reason = reason.mask(unresolved["zip5"].isna() & unresolved["county_u"].isna(), "no_zip_no_county")
    reason = reason.mask(
        unresolved["state_u"].eq("CT")
        & unresolved["county_u"].notna()
        & unresolved["county_u"].str.contains("CONNECTICUT|PLANNING REGION", na=False),
        "ct_unmapped_region",
    )
    reason = reason.mask(unresolved["city_state_ambiguous"].eq(1), "city_state_ambiguous")
    unresolved["residual_reason"] = reason

    unresolved["residual_reason"] = unresolved["residual_reason"].fillna("no_geo_signal")
    unresolved["county_key"] = unresolved["county"].astype("string").fillna("NA")
    unresolved["year_key"] = unresolved["year"].astype("string").fillna("NA")
    unresolved["county_year_key"] = unresolved["county_key"] + "::" + unresolved["year_key"]
    unresolved["est_year_key"] = (
        unresolved["establishment_id"].astype("string").fillna("NA") + "::" + unresolved["year_key"]
    )

    residual_counts = (
        unresolved.groupby("residual_reason", as_index=False)
        .agg(
            n_rows=("residual_reason", "size"),
            n_unique_county_labels=("county_key", "nunique"),
            n_unique_years=("year_key", "nunique"),
            n_unique_county_year=("county_year_key", "nunique"),
            n_unique_establishment_year=("est_year_key", "nunique"),
        )
        .sort_values(["n_rows", "residual_reason"], ascending=[False, True])
        .reset_index(drop=True)
    )

    # County-year rebuild + impossible type totals check.
    county_before = build_county_summary(base)
    county_after = build_county_summary(out)

    impossible = county_after.copy()
    for c in [
        "n_unique_establishments",
        "n_type_both",
        "n_type_slaughter_only",
        "n_type_processing_only",
        "n_type_other",
    ]:
        impossible[c] = pd.to_numeric(impossible[c], errors="coerce").fillna(0)
    impossible_rows = impossible[
        (impossible["n_type_both"] > impossible["n_unique_establishments"])
        | (impossible["n_type_slaughter_only"] > impossible["n_unique_establishments"])
        | (impossible["n_type_processing_only"] > impossible["n_unique_establishments"])
        | (impossible["n_type_other"] > impossible["n_unique_establishments"])
        | (impossible[["n_type_both", "n_type_slaughter_only", "n_type_processing_only", "n_type_other"]].sum(axis=1) != impossible["n_unique_establishments"])
    ]

    qa_metrics = pd.DataFrame(
        {
            "metric": [
                "n_rows_input",
                "n_rows_output",
                "n_missing_fips_before",
                "n_missing_fips_after",
                "n_filled_total_round2",
                "n_filled_zip_fallback",
                "n_filled_ct_mapping",
                "n_filled_city_state_unique",
                "n_filled_id_history_unique",
                "n_changed_preexisting_nonmissing_fips",
                "n_invalid_fips_rows_after",
                "n_county_year_rows_before_rebuilt",
                "n_county_year_rows_after_rebuilt",
                "delta_county_year_rows_rebuilt",
                "n_unique_county_fips_before_rebuilt",
                "n_unique_county_fips_after_rebuilt",
                "delta_unique_county_fips_rebuilt",
                "n_impossible_type_total_rows_after",
            ],
            "value": [
                len(base),
                len(out),
                int(base["fips_code"].isna().sum()),
                int(out["fips_code"].isna().sum()),
                int(base["fips_code"].isna().sum() - out["fips_code"].isna().sum()),
                n_zip,
                n_ct,
                n_city,
                n_id,
                changed_nonmissing,
                invalid_fips_rows,
                len(county_before),
                len(county_after),
                len(county_after) - len(county_before),
                n_unique_fips(county_before),
                n_unique_fips(county_after),
                n_unique_fips(county_after) - n_unique_fips(county_before),
                len(impossible_rows),
            ],
        }
    )

    fill_method_counts = pd.DataFrame(
        {
            "method": ["zip_fallback_deterministic", "ct_mapping_deterministic", "city_state_unique", "id_history_unique"],
            "n_rows_filled": [n_zip, n_ct, n_city, n_id],
        }
    )

    zip_audit_cols = [
        "year", "zip5", "state", "city", "establishment_id", "establishment_number", "fips_code",
        "zip_candidate_hud_year", "zip_candidate_manual", "zip_candidate_hud_stable", "zip_candidate_known_stable",
        "zip_candidate_fips", "filled_zip_fallback",
    ]
    zip_audit = out[out["zip5"].notna()][[c for c in zip_audit_cols if c in out.columns]].copy()

    ct_audit = out[out["state_u"].eq("CT")][
        [
            c for c in [
                "year", "state", "county", "county_norm", "city", "establishment_id", "establishment_number",
                "fips_code", "ct_candidate_fips", "ct_mapping_source", "filled_ct_mapping",
            ] if c in out.columns
        ]
    ].copy()

    unresolved_rows = unresolved[
        [
            c for c in [
                "year", "state", "county", "city", "zip", "zip5", "establishment_id", "establishment_number",
                "residual_reason", "city_state_ambiguous",
            ] if c in unresolved.columns
        ]
    ]

    qa_files = {
        f"{today_str}_fsis_round2_completion_metrics.csv": qa_metrics,
        f"{today_str}_fsis_round2_fill_method_counts.csv": fill_method_counts,
        f"{today_str}_fsis_round2_zip_fallback_audit.csv": zip_audit,
        f"{today_str}_fsis_round2_ct_mapping_layer.csv": ct_map,
        f"{today_str}_fsis_round2_ct_mapping_audit.csv": ct_audit,
        f"{today_str}_fsis_round2_unresolved_rows.csv": unresolved_rows,
        f"{today_str}_fsis_round2_residual_reason_counts.csv": residual_counts,
    }
    print("Step 2 missing FIPS before:", int(base["fips_code"].isna().sum()), "after:", int(out["fips_code"].isna().sum()))
    print("Step 2 filled by method -> zip:", n_zip, "ct:", n_ct, "city_state:", n_city, "id_history:", n_id)
    print("Step 2 changed pre-existing nonmissing FIPS rows:", changed_nonmissing)
    print("Step 2 impossible type-total rows after:", len(impossible_rows))
    return out, qa_files


# ---------------------------------------------------------------------------------------------------------------------
# Step 3: manual county-label fill (former script0n)
# ---------------------------------------------------------------------------------------------------------------------
def step_manual_county(df, template_path):
    m = pd.read_csv(template_path, dtype=str)

    if not {"state", "county_label_raw"}.issubset(m.columns):
        raise KeyError("Manual template must include state and county_label_raw")

    fips_col = None
    for c in ["fips", "fips_manual"]:
        if c in m.columns and m[c].astype("string").str.strip().replace({"": pd.NA}).notna().any():
            fips_col = c
            break
    if fips_col is None:
        raise KeyError("Manual template must include a non-empty fips column (fips or fips_manual)")

    orig_fips = normalize_fips5(df["fips_code"])
    out = df.copy()
    out["fips_code"] = orig_fips
    out["state_u"] = normalize_text_upper(column_or_na(out, "state"))
    out["county_u"] = normalize_text_upper(column_or_na(out, "county"))
    out["state_code"] = out["state_u"].map(STATE_ABBR_TO_FIPS2)

    mm = m[["state", "county_label_raw", fips_col]].copy()
    mm = mm.rename(columns={fips_col: "manual_fips"})
    mm["state_u"] = normalize_text_upper(mm["state"])
    mm["county_u"] = normalize_text_upper(mm["county_label_raw"])
    mm["manual_fips"] = normalize_fips5(mm["manual_fips"])
    mm = mm.dropna(subset=["state_u", "county_u", "manual_fips"]).copy()

    # keep one mapping per state+county label; fail if conflicting fips provided
    conf = mm.groupby(["state_u", "county_u"])["manual_fips"].nunique().reset_index(name="n")
    bad = conf[conf["n"] > 1]
    if not bad.empty:
        raise ValueError("Conflicting manual FIPS for same state+county_label_raw")

    mm = mm.drop_duplicates(["state_u", "county_u"], keep="first")

    out = out.merge(mm[["state_u", "county_u", "manual_fips"]], on=["state_u", "county_u"], how="left")

    # state prefix guard
    manual_ok = out["manual_fips"].notna() & out["state_code"].notna() & out["manual_fips"].str[:2].eq(out["state_code"])
    mask_fill = out["fips_code"].isna() & manual_ok

    out.loc[mask_fill, "fips_code"] = out.loc[mask_fill, "manual_fips"]
    out.loc[mask_fill, "fips_fill_method"] = "manual_county_label_template"
    out["manual_county_label_fips_filled"] = mask_fill.astype("Int64")

    changed_nonmissing = int(((orig_fips.notna()) & (orig_fips != out["fips_code"]) & out["fips_code"].notna()).sum())
    invalid_fips_rows = int((~(out["fips_code"].isna() | out["fips_code"].astype("string").str.fullmatch(r"\d{5}", na=False))).sum())

    county_after = build_county_summary(out)

    qa = pd.DataFrame(
        {
            "metric": [
                "n_rows_input",
                "n_rows_output",
                "n_missing_fips_before",
                "n_missing_fips_after",
                "n_rows_filled_manual_county_label",
                "n_unique_manual_county_labels_in_template",
                "n_unique_manual_county_labels_used",
                "n_changed_preexisting_nonmissing_fips",
                "n_invalid_fips_rows_after",
                "n_county_year_rows_after_rebuilt",
                "n_unique_county_fips_after_rebuilt",
            ],
            "value": [
                len(df),
                len(out),
                int(orig_fips.isna().sum()),
                int(out["fips_code"].isna().sum()),
                int(mask_fill.sum()),
                int(mm[["state_u", "county_u"]].drop_duplicates().shape[0]),
                int(out.loc[mask_fill, ["state_u", "county_u"]].drop_duplicates().shape[0]),
                changed_nonmissing,
                invalid_fips_rows,
                int(len(county_after)),
                n_unique_fips(county_after),
            ],
        }
    )
    qa_files = {
        f"{today_str}_fsis_manual_county_label_mapping_used.csv": mm,
        f"{today_str}_fsis_manual_county_label_fill_metrics.csv": qa,
    }
    print("Step 3 manual county-label rows filled:", int(mask_fill.sum()), "| missing FIPS before:", int(orig_fips.isna().sum()),
          "after:", int(out["fips_code"].isna().sum()))
    print("Step 3 changed pre-existing nonmissing FIPS rows:", changed_nonmissing)
    return out, qa_files




def section_extract():
    """Raw FSIS files to establishment-year panels.

    Old script fsis-scripts/script0e-fsis-slaughterhouses.py (docstring below), code moved unchanged.

    Build FSIS slaughterhouse panels from raw demographic + MPI files.

    Outputs:
    - file inventory (required)
    - establishment-year panel (all + slaughterhouse subset)
    - county-year slaughterhouse presence panel
    - QA artifacts (unmatched geography, geo conflicts, summary metrics)
    """

    import os
    import re
    from datetime import date, datetime
    from typing import Dict, List, Optional, Tuple

    import numpy as np
    import pandas as pd
    from functions import first_non_null, normalize_fips5


    # Paths (kept aligned with project conventions in packages.py)
    from packages import db_base            # the same folder as before, now defined once in packages.py
    db_data   = os.path.join(db_base, "Data")
    raw_dir   = os.path.join(db_data, "raw", "fsis")
    clean_dir = os.path.join(db_data, "clean")
    diagnostic_dir = os.path.join(db_data, "clean", "diagnostic")
    qa_dir    = os.path.join(db_data, "FOIA-USDA-request", "qa-fsis")

    os.makedirs(clean_dir, exist_ok=True)
    os.makedirs(diagnostic_dir, exist_ok=True)
    os.makedirs(qa_dir,    exist_ok=True)

    today_str = date.today().strftime("%Y-%m-%d")


    MONTH_MAP = {
        "jan": 1,
        "january": 1,
        "feb": 2,
        "february": 2,
        "mar": 3,
        "march": 3,
        "apr": 4,
        "april": 4,
        "may": 5,
        "jun": 6,
        "june": 6,
        "jul": 7,
        "july": 7,
        "aug": 8,
        "august": 8,
        "sep": 9,
        "sept": 9,
        "september": 9,
        "oct": 10,
        "october": 10,
        "nov": 11,
        "november": 11,
        "dec": 12,
        "december": 12,
    }

    GEO_COLS = [
        "fips_code",
        "county",
        "state",
        "city",
        "zip",
        "latitude",
        "longitude",
        "district",
        "circuit",
    ]

    BASE_KEEP_COLS = [
        "establishment_id",
        "establishment_number",
        "establishment_name",
        "activities",
        "size_classifier",
        "processing_volume_category",
        "slaughter_volume_category",
    ]

    SLAUGHTER_COL_MAP = {
        "beef_slaughter": "beef_slaughter",
        "pork_slaughter": "pork_slaughter",
        "sheep_slaughter": "sheep_slaughter",
        "goat_slaughter": "goat_slaughter",
        "lamb_slaughter": "lamb_slaughter",
        "rabbit_slaughter": "rabbit_slaughter",
        "other_meat_slaughter": "other_meat_slaughter",
        "chicken_slaughter": "chicken_slaughter",
        "turkey_slaughter": "turkey_slaughter",
        "duck_slaughter": "duck_slaughter",
        "goose_slaughter": "goose_slaughter",
        "pheasant_slaughter": "pheasant_slaughter",
        "quail_slaughter": "quail_slaughter",
        "other_poultry_slaughter": "other_poultry_slaughter",
        "meat_slaughter": "meat_slaughter",
        "poultry_slaughter": "poultry_slaughter",
        "slaughter": "slaughter",
    }

    # Species groups (user decision 2026-12-03). Old format (2017 to Feb 2024): one column per species. New format (Mar 2024 on):
    # one column per class. Veal and dairy count as cattle; "other meat" is sheep, goat, lamb, rabbit and every other livestock
    # column. Deliberately excluded: meat_exemption_custom_slaughter, poultry_exemption_custom_slaughter, slaughter_only_*,
    # slaughter_or_processing_only (the last two are text columns that the old substring rule read as "slaughter").
    SPECIES_GROUPS = {
        "slaughter_cattle": [
            "beef_slaughter", "beef_cow_slaughter", "steer_slaughter", "heifer_slaughter", "bull_stag_slaughter",
            "dairy_cow_slaughter", "heavy_calf_slaughter", "bob_veal_slaughter", "formula_fed_veal_slaughter",
            "non_formula_fed_veal_slaughter",
        ],
        "slaughter_hog": [
            "pork_slaughter", "market_swine_slaughter", "sow_slaughter", "roaster_swine_slaughter",
            "boar_stag_swine_slaughter", "stag_swine_slaughter", "feral_swine_slaughter",
        ],
        "slaughter_chicken": [
            "chicken_slaughter", "young_chicken_slaughter", "light_fowl_slaughter", "heavy_fowl_slaughter", "capon_slaughter",
        ],
        "slaughter_other_poultry": [
            "turkey_slaughter", "young_turkey_slaughter", "young_breeder_turkey_slaughter", "old_breeder_turkey_slaughter",
            "fryer_roaster_turkey_slaughter", "duck_slaughter", "goose_slaughter", "pheasant_slaughter", "quail_slaughter",
            "other_poultry_slaughter", "guinea_slaughter", "ostrich_slaughter", "emu_slaughter", "rhea_slaughter",
            "squab_slaughter", "other_voluntary_poultry_slaughter",
        ],
        "slaughter_other_meat": [
            "sheep_slaughter", "goat_slaughter", "young_goat_slaughter", "adult_goat_slaughter", "lamb_slaughter",
            "rabbit_slaughter", "other_meat_slaughter", "deer_reindeer_slaughter", "antelope_slaughter", "elk_slaughter",
            "bison_slaughter", "buffalo_slaughter", "water_buffalo_slaughter", "cattalo_slaughter", "yak_slaughter",
            "other_voluntary_livestock_slaughter",
        ],
    }
    SPECIES_FLAG_COLS = list(SPECIES_GROUPS)
    ALL_SPECIES_COLS = {c for cols in SPECIES_GROUPS.values() for c in cols}
    NON_SPECIES_SLAUGHTER_COLS = {
        "slaughter", "meat_slaughter", "poultry_slaughter", "meat_exemption_custom_slaughter", "poultry_exemption_custom_slaughter",
    }

    # Reference snapshot: the one demographic file per year nearest 1 October (June and September exist only in 2018).
    REFERENCE_MONTH, REFERENCE_DAY, MAX_GAP_DAYS = 10, 1, 45

    COL_MAP = {
        # keys
        "establishmentid": "establishment_id",
        "estid": "establishment_id",
        "establishmentnumber": "establishment_number",
        "estnumber": "establishment_number",
        "establishmentname": "establishment_name",
        "company": "establishment_name",
        # common descriptors
        "activities": "activities",
        "size": "size_classifier",
        "processedvolumecategory": "processing_volume_category",
        "processingvolumecategory": "processing_volume_category",
        "slaughtervolumecategory": "slaughter_volume_category",
        "processing_volume_category": "processing_volume_category",
        "slaughter_volume_category": "slaughter_volume_category",
        # geography
        "fipscode": "fips_code",
        "county": "county",
        "state": "state",
        "city": "city",
        "zip": "zip",
        "zipcode": "zip",
        "latitude": "latitude",
        "longitude": "longitude",
        "district": "district",
        "circuit": "circuit",
        # 2017-2019 demographic files use different headers (2020 onward: Activities, Size, District, Circuit)
        "inspectionactivities": "activities",
        "establishmentsize": "size_classifier",
        "districtnumber": "district",
        "circuitnumber": "circuit",
        # modern names that normalize without underscore
        "establishment_number": "establishment_number",
        "establishment_id": "establishment_id",
        "establishment_name": "establishment_name",
        # slaughter columns (legacy + modern compatible)
        "beefslaughter": "beef_slaughter",
        "porkslaughter": "pork_slaughter",
        "sheepslaughter": "sheep_slaughter",
        "goatslaughter": "goat_slaughter",
        "lambslaughter": "lamb_slaughter",
        "rabbitslaughter": "rabbit_slaughter",
        "othermeatslaughter": "other_meat_slaughter",
        "chickenslaughter": "chicken_slaughter",
        "turkeyslaughter": "turkey_slaughter",
        "duckslaughter": "duck_slaughter",
        "gooseslaughter": "goose_slaughter",
        "pheasantslaughter": "pheasant_slaughter",
        "quailslaughter": "quail_slaughter",
        "otherpoultryslaughter": "other_poultry_slaughter",
        "meatslaughter": "meat_slaughter",
        "poultryslaughter": "poultry_slaughter",
    }


    def _clean_string(x) -> str:
        if pd.isna(x):
            return ""
        return str(x).strip()


    def _snake(s: str) -> str:
        s = _clean_string(s).lower()
        s = s.replace("&", " and ")
        s = s.replace("\n", " ")
        s = re.sub(r"[^a-z0-9]+", "_", s)
        s = re.sub(r"_+", "_", s).strip("_")
        return s


    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", _clean_string(s).lower())


    def _mode_non_null(s: pd.Series):
        s = s.dropna()
        if s.empty:
            return pd.NA
        vc = s.astype("string").value_counts(dropna=True)
        return vc.index[0] if len(vc) else pd.NA


    _first_non_null = first_non_null


    def _collapse_operation_category(s: pd.Series):
        vals = set(s.dropna().astype("string").tolist())
        for cat in ("both_slaughter_and_processing", "slaughter_only", "processing_only"):
            if cat in vals:
                return cat
        return "other"


    def _is_positive(v) -> bool:
        if pd.isna(v):
            return False
        t = str(v).strip().lower()
        if t in {"", "nan", "none", "null", "na", "n/a", "no", "n", "false", "0"}:
            return False
        return True


    def _normalize_est_id(s: pd.Series) -> pd.Series:
        out = s.astype("string").str.strip()
        out = out.str.replace(r"\.0$", "", regex=True)
        out = out.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
        return out


    def _normalize_est_number(s: pd.Series) -> pd.Series:
        out = s.astype("string").str.strip().str.upper()
        out = out.str.replace(r"\s+", "", regex=True)
        out = out.replace({"": pd.NA, "NAN": pd.NA, "NONE": pd.NA})
        return out


    _normalize_fips = normalize_fips5


    def _family_from_path(path: str) -> str:
        p = path.lower()
        b = os.path.basename(path).lower()
        if "mpi" in p or "allmpibyestname" in b or "directory_by_establishment" in b:
            return "mpi"
        if "demographic" in p or "demographic" in b:
            return "demographic"
        return "other"


    def _infer_time(path: str) -> Tuple[Optional[int], Optional[int], pd.Timestamp]:
        p = path.lower()
        b = os.path.basename(path).lower()
        text = f"{p} {b}"

        # 1) strict YYYYMMDD token
        m = re.search(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)", text)
        if m:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            try:
                dt = pd.Timestamp(datetime(y, mo, d))
                return y, mo, dt
            except ValueError:
                pass

        # 2) DDMONYY or DDMONYYYY
        m = re.search(r"(?<!\d)(\d{1,2})([a-z]{3,9})(\d{2,4})(?!\d)", text)
        if m:
            d = int(m.group(1))
            mo_txt = m.group(2)[:3]
            yy = m.group(3)
            mo = MONTH_MAP.get(mo_txt)
            if mo is not None:
                y = int(yy)
                if y < 100:
                    y = 2000 + y
                try:
                    dt = pd.Timestamp(datetime(y, mo, d))
                    return y, mo, dt
                except ValueError:
                    pass

        # 3) Month + Year patterns
        mo = None
        for k, v in MONTH_MAP.items():
            if re.search(rf"\b{k}\b", text):
                mo = v
                break
        y_match = re.findall(r"(20\d{2})", text)
        y = int(y_match[-1]) if y_match else None
        if y is not None:
            if mo is not None:
                dt = pd.Timestamp(datetime(y, mo, 1))
                return y, mo, dt
            return y, None, pd.NaT

        return None, None, pd.NaT


    def _month_from_name(name: str) -> Optional[int]:
        """Month named in a file name; letters on either side disqualify a match, underscores do not (October_2017)."""
        for key in sorted(MONTH_MAP, key=len, reverse=True):
            if re.search(rf"(?<![a-z]){key}(?![a-z])", name):
                return MONTH_MAP[key]
        return None


    def _reference_date(path: str, year, snapshot_date) -> pd.Timestamp:
        """Snapshot date for choosing the reference file; month-only file names are dated the 15th."""
        if pd.notna(snapshot_date):
            return pd.Timestamp(snapshot_date)
        if year is None:
            return pd.NaT
        m = _month_from_name(os.path.basename(path).lower())
        return pd.Timestamp(int(year), m, 15) if m else pd.NaT


    def _select_reference_files(demo: pd.DataFrame) -> pd.DataFrame:
        """One demographic file per year: smallest distance to 1 October, within MAX_GAP_DAYS; later date breaks ties."""
        d = demo.dropna(subset=["year", "ref_date"]).copy()
        d["year"] = d["year"].astype(int)
        d["target_date"] = pd.to_datetime(d["year"].astype(str) + f"-{REFERENCE_MONTH:02d}-{REFERENCE_DAY:02d}")
        d["gap_days"] = (d["ref_date"] - d["target_date"]).abs().dt.days
        d = d.loc[d["gap_days"] <= MAX_GAP_DAYS]
        d = d.sort_values(["year", "gap_days", "ref_date", "path"], ascending=[True, True, False, True])
        return d.drop_duplicates("year", keep="first").sort_values("year")


    def _inject_mpi_activities(df: pd.DataFrame, ref_date: pd.Timestamp, mpi_frames: list) -> pd.DataFrame:
        """New-format demographic files (Mar 2024 on) have no Activities column: read it from the MPI directory of the same month."""
        df = df.copy()
        cands = [f for f in mpi_frames if f["year"] == ref_date.year]
        if not cands:
            df["activities_source"] = pd.NA
            return df
        pick = min(cands, key=lambda f: (abs(f["month"] - ref_date.month), f["path"]))
        m = pick["frame"]
        id_map = m.dropna(subset=["establishment_id"]).drop_duplicates("establishment_id").set_index("establishment_id")["activities"]
        num_map = m.dropna(subset=["establishment_number"]).drop_duplicates("establishment_number").set_index("establishment_number")["activities"]
        act = df["establishment_id"].map(id_map)
        act = act.fillna(df["establishment_number"].map(num_map))
        df["activities"] = act
        df["activities_source"] = "mpi_directory:" + os.path.basename(pick["path"])
        return df


    def _detect_header_row(path: str, family: str, sheet_name: str) -> int:
        preview = pd.read_excel(path, sheet_name=sheet_name, header=None, nrows=15, dtype=str)
        for i, row in preview.iterrows():
            vals = {_norm(v) for v in row.tolist() if _clean_string(v)}
            if not vals:
                continue
            if family == "demographic":
                if ("estnumber" in vals and "estid" in vals) or (
                    "establishmentnumber" in vals and "establishmentid" in vals
                ):
                    return int(i)
            if family == "mpi":
                if (
                    ("establishmentid" in vals or "estid" in vals)
                    and ("county" in vals or "fipscode" in vals or "state" in vals)
                ):
                    return int(i)
        return 0


    def _coalesce_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
        if not df.columns.duplicated().any():
            return df

        out = pd.DataFrame(index=df.index)
        for c in pd.Index(df.columns).unique():
            cols = df.loc[:, df.columns == c]
            if cols.shape[1] == 1:
                out[c] = cols.iloc[:, 0]
            else:
                out[c] = cols.bfill(axis=1).iloc[:, 0]
        return out


    def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
        raw_cols = list(df.columns)
        new_cols = []
        for c in raw_cols:
            c_norm = _norm(c)
            if c_norm in COL_MAP:
                new_cols.append(COL_MAP[c_norm])
            else:
                new_cols.append(_snake(c))
        df = df.copy()
        df.columns = new_cols
        df = _coalesce_duplicate_columns(df)
        return df


    def _read_tabular(path: str, family: str) -> Tuple[Optional[pd.DataFrame], Dict]:
        ext = os.path.splitext(path)[1].lower()
        meta = {
            "file_ext": ext,
            "header_row_used": pd.NA,
            "sheet_name_used": pd.NA,
            "n_rows_read": pd.NA,
            "n_cols_read": pd.NA,
            "read_status": "ok",
            "error_msg": "",
        }

        try:
            if ext == ".csv":
                df = pd.read_csv(path, dtype=str, low_memory=False)
                meta["header_row_used"] = 0
                meta["sheet_name_used"] = pd.NA
            elif ext in {".xlsx", ".xls"}:
                xl = pd.ExcelFile(path)
                sheet_name = xl.sheet_names[0]
                header_row = _detect_header_row(path, family=family, sheet_name=sheet_name)
                df = pd.read_excel(path, sheet_name=sheet_name, header=header_row, dtype=str)
                meta["header_row_used"] = int(header_row)
                meta["sheet_name_used"] = sheet_name
            else:
                raise ValueError(f"Unsupported file extension: {ext}")
        except Exception as e:
            # Some legacy files are tab-delimited text mislabeled as .xls.
            if ext == ".xls":
                for sep, label in [("\t", "text_tab_fallback"), (",", "text_csv_fallback"), ("|", "text_pipe_fallback")]:
                    try:
                        df = pd.read_csv(path, dtype=str, sep=sep, engine="python")
                        if df.shape[1] <= 1:
                            continue
                        meta["header_row_used"] = 0
                        meta["sheet_name_used"] = label
                        meta["n_rows_read"] = int(df.shape[0])
                        meta["n_cols_read"] = int(df.shape[1])
                        return df, meta
                    except Exception:
                        continue
            meta["read_status"] = "error"
            meta["error_msg"] = str(e)[:500]
            return None, meta

        # trim and normalize obvious empties
        for c in df.columns:
            if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]):
                df[c] = df[c].astype("string").str.strip()
                df[c] = df[c].replace(
                    {
                        "": pd.NA,
                        "nan": pd.NA,
                        "NaN": pd.NA,
                        "None": pd.NA,
                        "NULL": pd.NA,
                        "null": pd.NA,
                    }
                )

        meta["n_rows_read"] = int(df.shape[0])
        meta["n_cols_read"] = int(df.shape[1])
        return df, meta


    def _key_style(df: pd.DataFrame) -> str:
        ncols = df.shape[1]
        cols = set(df.columns)
        if ncols >= 240:
            return "modern_253col"
        if ncols >= 25 and (
            "district" in cols or "size_classifier" in cols or "slaughter_volume_category" in cols
        ):
            return "legacy_30ish"
        return "other"


    def _any_positive(df: pd.DataFrame, cols: List[str]) -> pd.Series:
        cols = [c for c in cols if c in df.columns]
        if not cols:
            return pd.Series(False, index=df.index)
        return df[cols].apply(lambda col: col.map(_is_positive)).any(axis=1)


    def _check_species_columns(df: pd.DataFrame, path: str) -> dict:
        """Every *_slaughter column must be a mapped species column or a known aggregate/exemption column; otherwise stop."""
        unassigned = [c for c in df.columns if c.endswith("_slaughter") and c not in ALL_SPECIES_COLS and c not in NON_SPECIES_SLAUGHTER_COLS]
        if unassigned:
            raise RuntimeError(f"Unassigned slaughter columns in {path}: {unassigned}")
        out = {"file": os.path.basename(path), "n_rows": len(df)}
        if "meat_slaughter" in df.columns and "poultry_slaughter" in df.columns:
            meat_species = _any_positive(df, SPECIES_GROUPS["slaughter_cattle"] + SPECIES_GROUPS["slaughter_hog"] + SPECIES_GROUPS["slaughter_other_meat"])
            poultry_species = _any_positive(df, SPECIES_GROUPS["slaughter_chicken"] + SPECIES_GROUPS["slaughter_other_poultry"])
            out["meat_union_vs_raw_mismatch"] = int((meat_species != _any_positive(df, ["meat_slaughter"])).sum())
            out["poultry_union_vs_raw_mismatch"] = int((poultry_species != _any_positive(df, ["poultry_slaughter"])).sum())
        return out


    def _build_slaughter_flags(df: pd.DataFrame) -> pd.DataFrame:
        """Row-level activity flags for one snapshot file (rules: plan 2026-12-03, Steps 1 and 2).

        slaughter  = any species flag, or the aggregate `slaughter` column (new format), or a slaughter volume category,
                     or an Activities text that mentions slaughter (keeps plants that hold a slaughter grant but recorded no animals).
        processing = any product flag (old format) or the `processing` column (new format); for plants that do not slaughter
                     also a processing volume category or an Activities text mentioning processing. For slaughter plants the
                     old-format processing volume and the Activities word "processing" are filled almost universally and are
                     not used (they hid ~150 slaughter-only plants a year).
        """
        df = df.copy()
        activities = df["activities"].astype("string") if "activities" in df.columns else pd.Series(pd.NA, index=df.index, dtype="string")

        species = {name: _any_positive(df, cols) for name, cols in SPECIES_GROUPS.items()}
        species_any = pd.concat(list(species.values()), axis=1).any(axis=1)
        meat_species = species["slaughter_cattle"] | species["slaughter_hog"] | species["slaughter_other_meat"]
        poultry_species = species["slaughter_chicken"] | species["slaughter_other_poultry"]

        slaughter_signal = (
            species_any
            | _any_positive(df, ["slaughter", "slaughter_volume_category"])
            | activities.str.contains("slaughter", case=False, na=False)
        )
        product_cols = [c for c in df.columns if c.replace("_", "").endswith("products")]
        processing_signal = (
            _any_positive(df, product_cols + ["processing"])
            | (
                ~slaughter_signal
                & (_any_positive(df, ["processing_volume_category"]) | activities.str.contains(r"\bprocess", case=False, na=False))
            )
        )
        meat_flag = meat_species | _any_positive(df, ["meat_slaughter"]) | activities.str.contains("meat slaughter", case=False, na=False)
        poultry_flag = poultry_species | _any_positive(df, ["poultry_slaughter"]) | activities.str.contains("poultry slaughter", case=False, na=False)

        df["is_slaughterhouse_row"] = slaughter_signal.astype("Int64")
        df["is_processing_row"] = processing_signal.astype("Int64")
        df["is_meat_slaughter_row"] = meat_flag.astype("Int64")
        df["is_poultry_slaughter_row"] = poultry_flag.astype("Int64")
        for name, flag in species.items():
            df[name] = flag.astype("Int64")
        category = np.select(
            [slaughter_signal & processing_signal, slaughter_signal, processing_signal],
            ["both_slaughter_and_processing", "slaughter_only", "processing_only"],
            default="other",
        )
        df["operation_category_row"] = pd.Series(category, index=df.index, dtype="string")
        return df


    def _extract_geo_rows(df: pd.DataFrame, family: str, file_path: str, year, snapshot_date) -> pd.DataFrame:
        if "establishment_id" not in df.columns and "establishment_number" not in df.columns:
            return pd.DataFrame()

        cols = [c for c in GEO_COLS if c in df.columns]
        size_cols = [c for c in ["size_classifier", "processing_volume_category", "slaughter_volume_category"] if c in df.columns]
        if not cols and not size_cols:
            return pd.DataFrame()

        keep = [c for c in ["establishment_id", "establishment_number"] if c in df.columns] + cols + size_cols
        out = df[keep].copy()
        out["source_family"] = family
        out["source_file"] = file_path
        out["year"] = pd.to_numeric(year, errors="coerce")
        out["snapshot_date"] = snapshot_date

        for c in GEO_COLS:
            if c not in out.columns:
                out[c] = pd.NA

        out["establishment_id"] = _normalize_est_id(out.get("establishment_id", pd.Series(pd.NA, index=out.index)))
        out["establishment_number"] = _normalize_est_number(
            out.get("establishment_number", pd.Series(pd.NA, index=out.index))
        )
        out["fips_code"] = _normalize_fips(out["fips_code"])
        out["state"] = out["state"].astype("string").str.upper()

        return out


    def _geo_completeness(df: pd.DataFrame) -> pd.Series:
        score_cols = ["fips_code", "county", "state", "city", "zip", "latitude", "longitude"]
        return df[score_cols].notna().sum(axis=1).astype("Int64")


    def _choose_best_geo_per_key_year(geo_rows: pd.DataFrame, key_col: str) -> pd.DataFrame:
        if geo_rows.empty:
            return geo_rows
        d = geo_rows.loc[geo_rows[key_col].notna()].copy()
        if d.empty:
            return d

        d = d.loc[d["year"].notna()].copy()
        if d.empty:
            return d

        d["year"] = pd.to_numeric(d["year"], errors="coerce").astype("Int64")
        d["geo_score"] = _geo_completeness(d)
        d["snapshot_date"] = pd.to_datetime(d["snapshot_date"], errors="coerce")
        d = d.sort_values(
            [key_col, "year", "geo_score", "snapshot_date"],
            ascending=[True, True, False, False],
        )
        return d.drop_duplicates([key_col, "year"], keep="first")


    def _choose_best_geo_undated(geo_rows: pd.DataFrame, key_col: str) -> pd.DataFrame:
        if geo_rows.empty:
            return geo_rows
        d = geo_rows.loc[geo_rows[key_col].notna()].copy()
        if d.empty:
            return d
        d = d.loc[d["year"].isna()].copy()
        if d.empty:
            return d

        d["geo_score"] = _geo_completeness(d)
        d["snapshot_date"] = pd.to_datetime(d["snapshot_date"], errors="coerce")
        d = d.sort_values([key_col, "geo_score", "snapshot_date"], ascending=[True, False, False])
        return d.drop_duplicates([key_col], keep="first")


    def _fill_same_year_geo(panel: pd.DataFrame, geo_best: pd.DataFrame, key_col: str, label: str) -> pd.DataFrame:
        if panel.empty or geo_best.empty:
            return panel
        if key_col not in panel.columns or key_col not in geo_best.columns:
            return panel

        geo_keep = [key_col, "year"] + GEO_COLS + ["source_family", "source_file", "snapshot_date"]
        geo_keep = [c for c in geo_keep if c in geo_best.columns]
        m = panel[["row_id", key_col, "year"]].merge(
            geo_best[geo_keep],
            on=[key_col, "year"],
            how="left",
            suffixes=("", "_geo"),
        )

        for c in GEO_COLS:
            if c not in m.columns:
                continue
            before_null = panel[c].isna()
            panel.loc[:, c] = panel[c].where(panel[c].notna(), m[c])
            filled = before_null & panel[c].notna()
            if c == "fips_code" and "fips_fill_method" in panel.columns:
                fips_method_mask = filled & panel["fips_fill_method"].isna()
                panel.loc[fips_method_mask, "fips_fill_method"] = f"{label}_same_year"
            mask_primary = filled & panel["geo_source_primary"].isna()
            mask_file = filled & panel["geo_source_file"].isna()
            mask_family = filled & panel["geo_source_family"].isna()
            panel.loc[mask_primary, "geo_source_primary"] = f"{label}_same_year"
            panel.loc[mask_file, "geo_source_file"] = m.loc[mask_file, "source_file"].values
            panel.loc[mask_family, "geo_source_family"] = m.loc[mask_family, "source_family"].values

        return panel


    def _fill_prior_year_geo(panel: pd.DataFrame, geo_best: pd.DataFrame, key_col: str, label: str) -> pd.DataFrame:
        if panel.empty or geo_best.empty or key_col not in panel.columns:
            return panel
        if key_col not in geo_best.columns:
            return panel

        d_geo = geo_best[[key_col, "year"] + GEO_COLS + ["source_family", "source_file"]].copy()
        d_geo = d_geo.loc[d_geo[key_col].notna() & d_geo["year"].notna()].copy()
        if d_geo.empty:
            return panel

        d_geo["year"] = pd.to_numeric(d_geo["year"], errors="coerce").astype("Int64")
        d_geo = d_geo.sort_values([key_col, "year"])

        lookup = {k: g.reset_index(drop=True) for k, g in d_geo.groupby(key_col, sort=False)}
        core_cols = ["fips_code", "county", "state"]

        for i, row in panel.loc[panel[key_col].notna()].iterrows():
            key = row[key_col]
            y = row["year"]
            if pd.isna(y):
                continue
            if key not in lookup:
                continue

            group = lookup[key]
            prior = group.loc[group["year"] < y]
            if prior.empty:
                continue
            best = prior.iloc[-1]

            filled_any = False
            filled_fips = False
            for c in GEO_COLS:
                if c not in panel.columns or c not in best.index:
                    continue
                if pd.isna(panel.at[i, c]) and pd.notna(best[c]):
                    panel.at[i, c] = best[c]
                    filled_any = True
                    if c == "fips_code":
                        filled_fips = True

            if filled_any:
                if filled_fips and "fips_fill_method" in panel.columns and pd.isna(panel.at[i, "fips_fill_method"]):
                    panel.at[i, "fips_fill_method"] = f"{label}_prior_year_fallback"
                if pd.isna(panel.at[i, "geo_fallback_from_year"]):
                    panel.at[i, "geo_fallback_from_year"] = int(best["year"])
                if pd.isna(panel.at[i, "geo_source_primary"]):
                    panel.at[i, "geo_source_primary"] = f"{label}_prior_year_fallback"
                if pd.isna(panel.at[i, "geo_source_file"]):
                    panel.at[i, "geo_source_file"] = best.get("source_file", pd.NA)
                if pd.isna(panel.at[i, "geo_source_family"]):
                    panel.at[i, "geo_source_family"] = best.get("source_family", pd.NA)

                if panel.loc[i, core_cols].isna().all():
                    panel.at[i, "geo_source_primary"] = f"{label}_prior_year_fallback"

        return panel


    def _fill_undated_geo(panel: pd.DataFrame, geo_undated: pd.DataFrame, key_col: str, label: str) -> pd.DataFrame:
        if panel.empty or geo_undated.empty:
            return panel
        if key_col not in panel.columns or key_col not in geo_undated.columns:
            return panel

        g = geo_undated.set_index(key_col)
        for i, row in panel.loc[panel[key_col].notna()].iterrows():
            key = row[key_col]
            if key not in g.index:
                continue
            best = g.loc[key]
            filled_any = False
            filled_fips = False
            for c in GEO_COLS:
                if c in panel.columns and c in best.index and pd.isna(panel.at[i, c]) and pd.notna(best[c]):
                    panel.at[i, c] = best[c]
                    filled_any = True
                    if c == "fips_code":
                        filled_fips = True
            if filled_fips and "fips_fill_method" in panel.columns and pd.isna(panel.at[i, "fips_fill_method"]):
                panel.at[i, "fips_fill_method"] = f"{label}_undated_reference"
            if filled_any and pd.isna(panel.at[i, "geo_source_primary"]):
                panel.at[i, "geo_source_primary"] = f"{label}_undated_reference"
                panel.at[i, "geo_source_file"] = best.get("source_file", pd.NA)
                panel.at[i, "geo_source_family"] = best.get("source_family", pd.NA)

        return panel


    def _fill_future_year_fips_by_id(panel: pd.DataFrame, geo_best_id: pd.DataFrame) -> pd.DataFrame:
        """
    Fill only fips_code using nearest future-year value for the same establishment_id.
    Leaves county/state/city/etc untouched.
    """
        if panel.empty or geo_best_id.empty:
            return panel
        if "establishment_id" not in panel.columns or "establishment_id" not in geo_best_id.columns:
            return panel

        d = geo_best_id[["establishment_id", "year", "fips_code", "source_file", "source_family"]].copy()
        d = d.loc[d["establishment_id"].notna() & d["year"].notna() & d["fips_code"].notna()].copy()
        if d.empty:
            return panel

        d["year"] = pd.to_numeric(d["year"], errors="coerce").astype("Int64")
        d = d.sort_values(["establishment_id", "year"])
        lookup = {k: g.reset_index(drop=True) for k, g in d.groupby("establishment_id", sort=False)}

        for i, row in panel.loc[
            panel["establishment_id"].notna() & panel["year"].notna() & panel["fips_code"].isna()
        ].iterrows():
            key = row["establishment_id"]
            y = row["year"]
            if key not in lookup:
                continue
            g = lookup[key]
            fut = g.loc[g["year"] > y]
            if fut.empty:
                continue
            best = fut.iloc[0]  # nearest future year
            panel.at[i, "fips_code"] = best["fips_code"]
            if "geo_forward_from_year" in panel.columns and pd.isna(panel.at[i, "geo_forward_from_year"]):
                panel.at[i, "geo_forward_from_year"] = int(best["year"])
            if "fips_fill_method" in panel.columns and pd.isna(panel.at[i, "fips_fill_method"]):
                panel.at[i, "fips_fill_method"] = "id_future_year_fips_only"
            if pd.isna(panel.at[i, "geo_source_file"]):
                panel.at[i, "geo_source_file"] = best.get("source_file", pd.NA)
            if pd.isna(panel.at[i, "geo_source_family"]):
                panel.at[i, "geo_source_family"] = best.get("source_family", pd.NA)
            # keep geo_source_primary as-is because other geography may already be same-year.

        return panel


    def _build_file_list(root: str) -> List[str]:
        out = []
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if fn.startswith("~$") or fn == ".DS_Store":
                    continue
                ext = os.path.splitext(fn)[1].lower()
                if ext in {".csv", ".xlsx", ".xls"}:
                    out.append(os.path.join(dp, fn))
        return sorted(out)


    def main():
        # Re-ensure output dirs in case cloud sync deletes/recreates during long runs.
        os.makedirs(clean_dir, exist_ok=True)
        os.makedirs(qa_dir, exist_ok=True)

        if not os.path.isdir(raw_dir):
            raise FileNotFoundError(f"Missing FSIS raw directory: {raw_dir}")

        files = _build_file_list(raw_dir)
        if not files:
            raise FileNotFoundError(f"No tabular FSIS files found in: {raw_dir}")

        inventory_rows = []
        demo_rows = []
        geo_rows = []
        species_check_rows = []
        mpi_frames = []

        # Reference snapshot per year, chosen from the file names alone (the 2026-12-03 rule replaces the maximum over every snapshot).
        file_info = []
        for p in files:
            fam = _family_from_path(p)
            yr, mo, snap = _infer_time(p)
            file_info.append({"path": p, "family": fam, "year": yr, "month": mo, "snapshot_date": snap,
                              "ref_date": _reference_date(p, yr, snap)})
        info = pd.DataFrame(file_info)
        info["ref_date"] = pd.to_datetime(info["ref_date"])
        reference = _select_reference_files(info.loc[info["family"] == "demographic"])
        ref_paths = set(reference["path"])
        ref_out = os.path.join(qa_dir, f"{today_str}_fsis_reference_snapshots.csv")
        reference[["year", "path", "ref_date", "target_date", "gap_days"]].to_csv(ref_out, index=False)
        print("Reference snapshots (one demographic file per year, nearest 1 October):")
        print(reference[["year", "ref_date", "gap_days"]].assign(file=reference["path"].map(os.path.basename)).to_string(index=False))

        # MPI and other files first (geography, and the Activities text for new-format years), then the reference demographic files.
        ordered = [r for r in file_info if r["family"] != "demographic"] + [r for r in file_info if r["family"] == "demographic"]

        for rec in ordered:
            p = rec["path"]
            family = rec["family"]
            year, month, snapshot_date = rec["year"], rec["month"], rec["snapshot_date"]

            inv = {
                "file_path": p,
                "file_name": os.path.basename(p),
                "family": family,
                "file_ext": os.path.splitext(p)[1].lower(),
                "year_inferred": year if year is not None else pd.NA,
                "month_inferred": month if month is not None else pd.NA,
                "snapshot_date_inferred": snapshot_date,
                "header_row_used": pd.NA,
                "sheet_name_used": pd.NA,
                "n_rows_read": pd.NA,
                "n_cols_read": pd.NA,
                "key_style": pd.NA,
                "read_status": "ok",
                "error_msg": "",
            }
            if family == "demographic" and p not in ref_paths:
                inv["read_status"] = "skipped_not_reference_snapshot"
                inventory_rows.append(inv)
                continue

            df_raw, meta = _read_tabular(p, family=family)
            for k in ("header_row_used", "sheet_name_used", "n_rows_read", "n_cols_read", "read_status", "error_msg"):
                inv[k] = meta[k]

            if df_raw is None:
                inventory_rows.append(inv)
                continue

            df = _standardize_columns(df_raw)
            inv["key_style"] = _key_style(df)
            inventory_rows.append(inv)

            if "establishment_id" in df.columns:
                df["establishment_id"] = _normalize_est_id(df["establishment_id"])
            else:
                df["establishment_id"] = pd.NA
            if "establishment_number" in df.columns:
                df["establishment_number"] = _normalize_est_number(df["establishment_number"])
            else:
                df["establishment_number"] = pd.NA

            # Geography rows from any readable source family
            geo = _extract_geo_rows(df, family=family, file_path=p, year=year, snapshot_date=snapshot_date)
            if not geo.empty:
                geo_rows.append(geo)

            if family == "mpi" and "activities" in df.columns and pd.notna(rec["ref_date"]):
                mpi_frames.append({
                    "path": p,
                    "year": int(rec["ref_date"].year),
                    "month": int(rec["ref_date"].month),
                    "frame": df[["establishment_id", "establishment_number", "activities"]].copy(),
                })

            # Demographic rows for slaughterhouse build (reference snapshot files only)
            if family != "demographic":
                continue
            if year is None:
                continue

            species_check_rows.append(_check_species_columns(df, p))
            if "activities" in df.columns:
                df["activities_source"] = "demographic_file"
            else:
                df = _inject_mpi_activities(df, rec["ref_date"], mpi_frames)
                share = float(df["activities"].notna().mean())
                print(f"  {os.path.basename(p)}: Activities from MPI directory for {int(share * 100)}% of rows")
                species_check_rows[-1]["activities_filled_share"] = round(share, 4)

            d = _build_slaughter_flags(df)
            d["year"] = int(year)
            d["snapshot_date"] = snapshot_date
            d["source_file"] = p

            for c in BASE_KEEP_COLS + list(SLAUGHTER_COL_MAP.values()) + ["activities_source"]:
                if c not in d.columns:
                    d[c] = pd.NA

            keep = (
                BASE_KEEP_COLS
                + ["activities_source", "year", "snapshot_date", "source_file"]
                + [
                    "is_slaughterhouse_row",
                    "is_processing_row",
                    "is_meat_slaughter_row",
                    "is_poultry_slaughter_row",
                    "operation_category_row",
                ]
                + SPECIES_FLAG_COLS
            )
            d = d[keep].copy()
            d = d.loc[d["establishment_id"].notna() | d["establishment_number"].notna()].copy()
            demo_rows.append(d)

        if species_check_rows:
            sc = pd.DataFrame(species_check_rows)
            sc_out = os.path.join(qa_dir, f"{today_str}_fsis_species_column_check.csv")
            sc.to_csv(sc_out, index=False)
            print("Saved QA:", sc_out)
            print(sc.to_string(index=False))

        # Save required inventory immediately
        inventory_df = pd.DataFrame(inventory_rows)
        inv_out = os.path.join(qa_dir, f"{today_str}_fsis_file_inventory.csv")
        inventory_df.to_csv(inv_out, index=False)
        print("Saved inventory:", inv_out)

        if not demo_rows:
            raise RuntimeError("No readable demographic rows were extracted. Check inventory read_status/error_msg.")

        demo_df = pd.concat(demo_rows, ignore_index=True, sort=False)
        demo_df["year"] = pd.to_numeric(demo_df["year"], errors="coerce").astype("Int64")
        demo_df = demo_df.dropna(subset=["year"])
        demo_df["year"] = demo_df["year"].astype(int)

        demo_df["est_key"] = np.where(
            demo_df["establishment_id"].notna(),
            "ID:" + demo_df["establishment_id"].astype("string"),
            "NUM:" + demo_df["establishment_number"].astype("string"),
        )

        # Establishment-year collapse (any-month-in-year logic)
        est_year = (
            demo_df.groupby(["est_key", "year"], as_index=False)
            .agg(
                establishment_id=("establishment_id", _first_non_null),
                establishment_number=("establishment_number", _first_non_null),
                establishment_name=("establishment_name", _mode_non_null),
                slaughterhouse_present_year=("is_slaughterhouse_row", "max"),
                processing_present_year=("is_processing_row", "max"),
                meat_slaughter_present_year=("is_meat_slaughter_row", "max"),
                poultry_slaughter_present_year=("is_poultry_slaughter_row", "max"),
                operation_category_year=("operation_category_row", _collapse_operation_category),
                slaughter_cattle=("slaughter_cattle", "max"),
                slaughter_hog=("slaughter_hog", "max"),
                slaughter_chicken=("slaughter_chicken", "max"),
                slaughter_other_poultry=("slaughter_other_poultry", "max"),
                slaughter_other_meat=("slaughter_other_meat", "max"),
                activities_text=("activities", _mode_non_null),
                activities_source=("activities_source", _first_non_null),
                size_classifier_mode=("size_classifier", _mode_non_null),
                processing_volume_category_mode=("processing_volume_category", _mode_non_null),
                slaughter_volume_category_mode=("slaughter_volume_category", _mode_non_null),
                n_source_rows=("source_file", "size"),
                n_files_seen_in_year=("source_file", "nunique"),
                first_snapshot_date=("snapshot_date", "min"),
                last_snapshot_date=("snapshot_date", "max"),
            )
        )

        for c in [
            "slaughterhouse_present_year",
            "processing_present_year",
            "meat_slaughter_present_year",
            "poultry_slaughter_present_year",
        ] + SPECIES_FLAG_COLS:
            est_year[c] = pd.to_numeric(est_year[c], errors="coerce").fillna(0).astype("Int64")

        # Geography build from all readable sources
        geo_df = pd.concat(geo_rows, ignore_index=True, sort=False) if geo_rows else pd.DataFrame()
        if geo_df.empty:
            print("Warning: no geography rows extracted from readable files.")
            for c in GEO_COLS:
                est_year[c] = pd.NA
            est_year["geo_source_primary"] = pd.NA
            est_year["geo_source_family"] = pd.NA
            est_year["geo_source_file"] = pd.NA
            est_year["geo_fallback_from_year"] = pd.NA
            est_year["geo_forward_from_year"] = pd.NA
            est_year["fips_fill_method"] = pd.NA
        else:
            geo_df["year"] = pd.to_numeric(geo_df["year"], errors="coerce").astype("Int64")
            geo_df["snapshot_date"] = pd.to_datetime(geo_df["snapshot_date"], errors="coerce")
            geo_df["fips_code"] = _normalize_fips(geo_df["fips_code"])
            geo_df["establishment_id"] = _normalize_est_id(geo_df["establishment_id"])
            geo_df["establishment_number"] = _normalize_est_number(geo_df["establishment_number"])

            # QA: conflicting same-year geographies
            conflict_rows = []
            for key_col in ["establishment_id", "establishment_number"]:
                d = geo_df.loc[geo_df[key_col].notna() & geo_df["year"].notna()].copy()
                if d.empty:
                    continue
                g = (
                    d.groupby([key_col, "year"], as_index=False)
                    .agg(
                        n_fips=("fips_code", lambda s: int(s.dropna().astype("string").nunique())),
                        n_county=("county", lambda s: int(s.dropna().astype("string").nunique())),
                        sample_files=("source_file", lambda s: " | ".join(pd.Series(s).dropna().astype(str).head(3))),
                    )
                )
                g = g.loc[(g["n_fips"] > 1) | (g["n_county"] > 1)].copy()
                if not g.empty:
                    g["key_type"] = key_col
                    conflict_rows.append(g)

            geo_conflicts = pd.concat(conflict_rows, ignore_index=True, sort=False) if conflict_rows else pd.DataFrame()
            geo_conf_out = os.path.join(qa_dir, f"{today_str}_fsis_geo_conflicts.csv")
            geo_conflicts.to_csv(geo_conf_out, index=False)
            print("Saved QA:", geo_conf_out)

            geo_best_id = _choose_best_geo_per_key_year(geo_df, key_col="establishment_id")
            geo_best_num = _choose_best_geo_per_key_year(geo_df, key_col="establishment_number")
            geo_undated_id = _choose_best_geo_undated(geo_df, key_col="establishment_id")
            geo_undated_num = _choose_best_geo_undated(geo_df, key_col="establishment_number")

            est_geo = est_year.copy()
            est_geo["row_id"] = np.arange(len(est_geo))
            for c in GEO_COLS:
                est_geo[c] = pd.NA
            est_geo["geo_source_primary"] = pd.NA
            est_geo["geo_source_family"] = pd.NA
            est_geo["geo_source_file"] = pd.NA
            est_geo["geo_fallback_from_year"] = pd.NA
            est_geo["geo_forward_from_year"] = pd.NA
            est_geo["fips_fill_method"] = pd.NA

            # Same-year fills
            est_geo = _fill_same_year_geo(est_geo, geo_best_id, key_col="establishment_id", label="id")
            est_geo = _fill_same_year_geo(est_geo, geo_best_num, key_col="establishment_number", label="number")

            # Prior-year fallback
            est_geo = _fill_prior_year_geo(est_geo, geo_best_id, key_col="establishment_id", label="id")
            est_geo = _fill_prior_year_geo(est_geo, geo_best_num, key_col="establishment_number", label="number")

            # Future-year carry for FIPS only (ID-based only)
            est_geo = _fill_future_year_fips_by_id(est_geo, geo_best_id=geo_best_id)

            # Undated reference fallback (from wherever available)
            est_geo = _fill_undated_geo(est_geo, geo_undated_id, key_col="establishment_id", label="id")
            est_geo = _fill_undated_geo(est_geo, geo_undated_num, key_col="establishment_number", label="number")

            est_year = est_geo.drop(columns=["row_id"])

        # Save establishment-year outputs
        est_all_out = os.path.join(diagnostic_dir, f"{today_str}_fsis_establishment_year_all.csv")
        est_year.to_csv(est_all_out, index=False)
        print("Saved:", est_all_out)

        est_slaughter = est_year.loc[est_year["slaughterhouse_present_year"] == 1].copy()
        est_slaughter_out = os.path.join(diagnostic_dir, f"{today_str}_fsis_establishment_year_slaughterhouse.csv")
        est_slaughter.to_csv(est_slaughter_out, index=False)
        print("Saved:", est_slaughter_out)

        # Unmatched geo QA among slaughterhouse establishment-years
        unmatched_geo = est_slaughter.loc[
            est_slaughter["fips_code"].isna() & est_slaughter["county"].isna() & est_slaughter["state"].isna()
        ].copy()
        unmatched_geo_out = os.path.join(qa_dir, f"{today_str}_fsis_establishment_year_unmatched_geo.csv")
        unmatched_geo.to_csv(unmatched_geo_out, index=False)
        print("Saved QA:", unmatched_geo_out)

        # County-year presence panel
        county_src = est_slaughter.loc[est_slaughter["fips_code"].notna()].copy()
        county_src["fips_code"] = _normalize_fips(county_src["fips_code"])
        county_src = county_src.loc[county_src["fips_code"].notna()].copy()

        if county_src.empty:
            county_year = pd.DataFrame(
                columns=[
                    "fips",
                    "year",
                    "slaughterhouse_present",
                    "n_establishments",
                    "n_meat_establishments",
                    "n_poultry_establishments",
                    "n_both_ops_establishments",
                    "n_slaughter_only_establishments",
                ]
            )
        else:
            county_year = (
                county_src.groupby(["fips_code", "year"], as_index=False)
                .agg(
                    n_establishments=("est_key", "nunique"),
                    n_meat_establishments=("meat_slaughter_present_year", lambda s: int((s == 1).sum())),
                    n_poultry_establishments=("poultry_slaughter_present_year", lambda s: int((s == 1).sum())),
                    n_both_ops_establishments=(
                        "operation_category_year",
                        lambda s: int((s.astype("string") == "both_slaughter_and_processing").sum()),
                    ),
                    n_slaughter_only_establishments=(
                        "operation_category_year",
                        lambda s: int((s.astype("string") == "slaughter_only").sum()),
                    ),
                )
                .rename(columns={"fips_code": "fips"})
            )
            county_year["slaughterhouse_present"] = 1
            county_year = county_year[
                [
                    "fips",
                    "year",
                    "slaughterhouse_present",
                    "n_establishments",
                    "n_meat_establishments",
                    "n_poultry_establishments",
                    "n_both_ops_establishments",
                    "n_slaughter_only_establishments",
                ]
            ]

        county_out = os.path.join(diagnostic_dir, f"{today_str}_fsis_county_year_slaughterhouse_presence.csv")
        county_year.to_csv(county_out, index=False)
        print("Saved:", county_out)

        # Summary QA metrics
        inv_ok = inventory_df.loc[inventory_df["read_status"] == "ok"].copy()
        same_year_geo = est_slaughter["geo_source_primary"].astype("string").str.contains("same_year", na=False).sum()
        fallback_geo = est_slaughter["geo_source_primary"].astype("string").str.contains("prior_year_fallback", na=False).sum()
        undated_geo = est_slaughter["geo_source_primary"].astype("string").str.contains("undated_reference", na=False).sum()
        future_fips_geo = est_slaughter["fips_fill_method"].astype("string").str.contains(
            "future_year_fips_only", na=False
        ).sum()
        missing_fips_all = int(est_year["fips_code"].isna().sum())
        missing_core_geo_all = int(
            (
                est_year["fips_code"].isna()
                & est_year["county"].isna()
                & est_year["state"].isna()
            ).sum()
        )
        missing_fips_sl = int(est_slaughter["fips_code"].isna().sum())
        missing_geo = int(
            (
                est_slaughter["fips_code"].isna()
                & est_slaughter["county"].isna()
                & est_slaughter["state"].isna()
            ).sum()
        )

        summary = pd.DataFrame(
            {
                "metric": [
                    "n_files_total",
                    "n_files_read_ok",
                    "n_files_read_error",
                    "n_establishment_year_all",
                    "n_establishment_year_slaughterhouse",
                    "n_est_year_processing_present",
                    "n_est_year_both_ops",
                    "n_est_year_processing_only",
                    "n_est_year_other",
                    "n_est_year_same_year_geo",
                    "n_est_year_prior_fallback_geo",
                    "n_est_year_undated_geo",
                    "n_est_year_future_year_fips_only",
                    "n_est_year_all_missing_fips",
                    "n_est_year_all_missing_core_geo",
                    "n_est_year_slaughter_missing_fips",
                    "n_est_year_missing_geo",
                    "n_county_year_rows",
                ],
                "value": [
                    len(inventory_df),
                    len(inv_ok),
                    int((inventory_df["read_status"] == "error").sum()),
                    len(est_year),
                    len(est_slaughter),
                    int((est_year["processing_present_year"] == 1).sum()),
                    int((est_year["operation_category_year"].astype("string") == "both_slaughter_and_processing").sum()),
                    int((est_year["operation_category_year"].astype("string") == "processing_only").sum()),
                    int((est_year["operation_category_year"].astype("string") == "other").sum()),
                    int(same_year_geo),
                    int(fallback_geo),
                    int(undated_geo),
                    int(future_fips_geo),
                    missing_fips_all,
                    missing_core_geo_all,
                    missing_fips_sl,
                    missing_geo,
                    len(county_year),
                ],
            }
        )
        summary_out = os.path.join(qa_dir, f"{today_str}_fsis_summary_metrics.csv")
        summary.to_csv(summary_out, index=False)
        print("Saved QA:", summary_out)


    if __name__ == "__main__":
        main()


def section_size_panel():
    """Establishment-year type, primary-activity and size-by-activity panel, and the county-year summary.

    Rewritten 2026-12-03 (plan quality_reports/plans/2026-12-03_fsis-establishment-rebuild.md, Steps 2 and 3).
    The old merged size code (slaughter category, else processing category, else a text size) is retired: slaughter size is head
    per year and processing size is pounds per month, so each gets its own field and only exists for plants doing that activity.

    Input:
    - latest Data/clean/diagnostic/YYYY-MM-DD_fsis_establishment_year_all.csv (section extract)

    Outputs (Data/clean/diagnostic):
    - YYYY-MM-DD_fsis_establishment_year_fips_size_type_interim.csv
    - YYYY-MM-DD_fsis_county_year_fips_est_size_type_summary.csv
    """

    import os
    from datetime import date

    import numpy as np
    import pandas as pd
    from functions import latest_file_by_regex, first_non_null


    from packages import db_base            # the same folder as before, now defined once in packages.py
    db_data   = os.path.join(db_base, "Data")
    diagnostic_dir = os.path.join(db_data, "clean", "diagnostic")
    qa_dir    = os.path.join(db_data, "FOIA-USDA-request", "qa-fsis")

    os.makedirs(diagnostic_dir, exist_ok=True)
    os.makedirs(qa_dir,    exist_ok=True)

    today_str = date.today().strftime("%Y-%m-%d")

    # Product pounds per head, 2025, used only to compare slaughter with processing for plants that do both.
    # Livestock: USDA NASS Livestock Slaughter 2025 Summary (April 2026), federally inspected average dressed weight:
    #   cattle 878, hogs 215, sheep and lambs 61 (read from the report text by a subagent; recheck before citing).
    # Poultry: USDA NASS Poultry Slaughter 2025 Annual Summary (February 2026), chilled and frozen ready-to-cook pounds
    #   over head slaughtered: chickens 48,515,309 / 9,685,410 (thousands); turkeys, ducks and other 4,971,807 / 215,401
    #   (the report gives no head count for the "other" poultry pounds, which are included).
    LB_PER_HEAD = {
        "slaughter_cattle": 878.0,
        "slaughter_hog": 215.0,
        "slaughter_other_meat": 61.0,
        "slaughter_chicken": 48515309 / 9685410,
        "slaughter_other_poultry": (4844167 + 125743 + 1897) / (190973 + 24428),
    }
    # FSIS volume categories (MPI supplement documentation). Open-ended bins are closed at one decade.
    SLAUGHTER_HEAD_BINS = {1: (1e2, 1e3), 2: (1e3, 1e4), 3: (1e4, 1e5), 4: (1e5, 1e7), 5: (1e7, 1e8)}        # head per 360 days
    PROCESSING_LB_MONTH_BINS = {1: (1e3, 1e4), 2: (1e4, 1e5), 3: (1e5, 1e6), 4: (1e6, 1e7), 5: (1e7, 1e8)}  # pounds per month
    SIZE_GROUP = {1: "small", 2: "small", 3: "medium", 4: "large", 5: "large"}
    TYPE_CATEGORIES = ["both_slaughter_and_processing", "slaughter_only", "processing_only", "other"]
    # FSIS re-based both volume categories between the 4 March 2024 file (30 columns) and the 11 March 2024 file (253 columns):
    # the same plants move up about one processing category and down about one slaughter category. The documentation we hold
    # (2026) gives the bin edges of the current scale only, so the pounds comparison below is valid for reference years 2024 on.
    CURRENT_SIZE_SCALE_FROM_YEAR = 2024


    def _latest_est_year_all_path() -> str:
        return latest_file_by_regex(
            diagnostic_dir,
            r"^(\d{4}-\d{2}-\d{2})_fsis_establishment_year_all\.csv$",
        )


    _first_non_null = first_non_null


    def _size_category(series: pd.Series, present: pd.Series) -> pd.Series:
        """Volume category 1-5, set only where the plant does the activity."""
        cat = pd.to_numeric(series, errors="coerce")
        cat = cat.where(cat.isin([1, 2, 3, 4, 5]) & present.eq(1))
        return cat.astype("Int64")


    def _primary_activity(est: pd.DataFrame) -> pd.DataFrame:
        """Which activity is larger for plants that do both (pounds of product per year; flag when the bins cannot tell)."""
        is_both = est["type_both"].eq(1)
        weights = pd.DataFrame(
            {c: np.where(est[c].fillna(0).astype(int) == 1, w, np.nan) for c, w in LB_PER_HEAD.items()}, index=est.index
        )
        w_min, w_max = weights.min(axis=1), weights.max(axis=1)           # NaN when no species flag is set

        s_cat = est["size_slaughter_cat"].astype("float")
        p_cat = est["size_processing_cat"].astype("float")
        s_lo, s_hi = s_cat.map({k: v[0] for k, v in SLAUGHTER_HEAD_BINS.items()}), s_cat.map({k: v[1] for k, v in SLAUGHTER_HEAD_BINS.items()})
        p_lo = p_cat.map({k: v[0] for k, v in PROCESSING_LB_MONTH_BINS.items()}) * 12
        p_hi = p_cat.map({k: v[1] for k, v in PROCESSING_LB_MONTH_BINS.items()}) * 12

        on_current_scale = est["size_scale"].eq("current")
        determinable = is_both & on_current_scale & w_min.notna() & s_lo.notna() & p_lo.notna()
        slaughter_mid = np.sqrt(s_lo * s_hi) * np.sqrt(w_min * w_max)      # geometric midpoints
        processing_mid = np.sqrt(p_lo * p_hi)
        ranges_overlap = ~((s_lo * w_min > p_hi) | (s_hi * w_max < p_lo))

        out = pd.DataFrame(index=est.index)
        out["primary_basis"] = pd.Series(pd.NA, index=est.index, dtype="string")
        out.loc[is_both, "primary_basis"] = "ok"
        out.loc[is_both & w_min.isna(), "primary_basis"] = "no_species_flag"
        out.loc[is_both & w_min.notna() & (s_lo.isna() | p_lo.isna()), "primary_basis"] = "missing_size"

        # Midpoint comparison, kept as an interim column (NA where it cannot be computed)
        out["primary_slaughter_midpoint"] = pd.Series(pd.NA, index=est.index, dtype="Int64")
        out.loc[determinable, "primary_slaughter_midpoint"] = (slaughter_mid[determinable] > processing_mid[determinable]).astype(int)
        out["primary_ambiguous"] = pd.Series(pd.NA, index=est.index, dtype="Int64")
        out.loc[is_both, "primary_ambiguous"] = 1
        out.loc[determinable & ~ranges_overlap, "primary_ambiguous"] = 0

        # Tie rule (user decisions 2026-12-03 and 2026-12-04): a plant doing both is primarily processing or slaughter only when the pound
        # comparison is possible and the ranges do not overlap. Otherwise (about equal, legacy size scale, no species flag, no size) it counts as slaughter.
        strict = determinable & out["primary_ambiguous"].eq(0)
        out["primary_slaughter"] = out["primary_slaughter_midpoint"].where(strict)
        tie = is_both & ~strict
        out.loc[tie, "primary_slaughter"] = 1
        out.loc[tie & ~on_current_scale & w_min.notna(), "primary_basis"] = "legacy_scale_tie_to_slaughter"
        out.loc[tie & on_current_scale & w_min.notna() & out["primary_ambiguous"].eq(1) & s_lo.notna() & p_lo.notna(), "primary_basis"] = "overlap_tie_to_slaughter"
        out.loc[tie & on_current_scale & w_min.notna() & (s_lo.isna() | p_lo.isna()), "primary_basis"] = "missing_size_tie_to_slaughter"
        out.loc[tie & w_min.isna(), "primary_basis"] = "no_species_flag_tie_to_slaughter"
        out["primary_processing"] = (1 - out["primary_slaughter"]).astype("Int64")
        return out


    # State (and territory) FIPS prefixes, to reject a reused county code that disagrees with the plant's state
    STATE_FIPS_PREFIX = {
        "AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06", "CO": "08", "CT": "09", "DE": "10", "DC": "11", "FL": "12",
        "GA": "13", "HI": "15", "ID": "16", "IL": "17", "IN": "18", "IA": "19", "KS": "20", "KY": "21", "LA": "22", "ME": "23",
        "MD": "24", "MA": "25", "MI": "26", "MN": "27", "MS": "28", "MO": "29", "MT": "30", "NE": "31", "NV": "32", "NH": "33",
        "NJ": "34", "NM": "35", "NY": "36", "NC": "37", "ND": "38", "OH": "39", "OK": "40", "OR": "41", "PA": "42", "RI": "44",
        "SC": "45", "SD": "46", "TN": "47", "TX": "48", "UT": "49", "VT": "50", "VA": "51", "WA": "53", "WV": "54", "WI": "55",
        "WY": "56", "PR": "72", "GU": "66", "MP": "69", "VI": "78", "AS": "60",
    }


    def _reuse_prior_fips(interim: pd.DataFrame):
        """Fill blank fips_code from the newest earlier filled run (HUD + manual fills of April 2026), by establishment.

        Rules (decided with the user 2026-12-03): the earlier run must give exactly one county code for the establishment; the code's
        state prefix must match the plant's state; if the plant's ZIP in this extract differs from its ZIP in the earlier run the
        row is skipped (the plant may have moved). Existing codes are never overwritten. Returns (filled table, QA table).
        """
        prior_dir = os.path.join(db_base, "z-archive", "python-output-old")
        prior_path = latest_file_by_regex(prior_dir, r"(\d{4}-\d{2}-\d{2})_fsis_establishment_year_fips_size_type_interim_hudbulk_manualzip\.csv$")
        prior = pd.read_csv(prior_path, dtype=str, low_memory=False)
        prior = prior[prior["fips_code"].notna()]
        n_codes = prior.groupby("est_key")["fips_code"].nunique()
        prior_one = prior[prior["est_key"].isin(n_codes[n_codes == 1].index)].drop_duplicates("est_key").set_index("est_key")

        out = interim.copy()
        zip_now = out["zip"].astype("string").str.extract(r"(\d{5})")[0]
        zip_then = out["est_key"].map(prior_one["zip"]).astype("string").str.extract(r"(\d{5})")[0]
        code = out["est_key"].map(prior_one["fips_code"])
        state_ok = out["state"].map(STATE_FIPS_PREFIX).eq(code.str[:2])
        zip_moved = zip_now.notna() & zip_then.notna() & zip_now.ne(zip_then)
        blank = out["fips_code"].isna()

        reason = pd.Series("filled", index=out.index, dtype="string")
        reason[~blank] = "already_has_fips"
        reason[blank & out["est_key"].isin(n_codes[n_codes > 1].index)] = "skip_several_prior_codes"
        reason[blank & code.isna() & ~out["est_key"].isin(n_codes[n_codes > 1].index)] = "skip_not_in_prior_run"
        reason[blank & code.notna() & ~state_ok] = "skip_state_mismatch"
        reason[blank & code.notna() & state_ok & zip_moved] = "skip_zip_changed"
        take = reason.eq("filled")

        out.loc[take, "fips_code"] = code[take]
        out["fips_fill_method"] = out["fips_fill_method"].astype("string")
        out.loc[take, "fips_fill_method"] = "prior_run_by_establishment"
        out["fips_prior_run_file"] = pd.Series(pd.NA, index=out.index, dtype="string")
        out.loc[take, "fips_prior_run_file"] = os.path.basename(prior_path)

        qa = reason[blank].groupby(out.loc[blank, "year"]).value_counts().unstack(fill_value=0).reset_index()
        print(f"Prior-run FIPS reuse from {os.path.basename(prior_path)}: filled {int(take.sum())} of {int(blank.sum())} blank rows")
        assert out.loc[~blank, "fips_code"].equals(interim.loc[~blank, "fips_code"]), "existing codes were changed"
        return out, qa


    def main():
        src = _latest_est_year_all_path()
        print("Using source:", src)

        df = pd.read_csv(src, low_memory=False)
        if "est_key" not in df.columns or "year" not in df.columns:
            raise KeyError("Source file must contain est_key and year columns.")

        for c in ["est_key", "establishment_id", "establishment_number", "establishment_name", "fips_code", "county", "state",
                  "operation_category_year", "size_classifier_mode"]:
            if c in df.columns:
                df[c] = df[c].astype("string").str.strip()

        df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
        df["fips_code"] = (
            df["fips_code"]
            .astype("string")
            .str.replace(r"\.0$", "", regex=True)
            .str.replace(r"\D", "", regex=True)
            .str.zfill(5)
        )
        df.loc[df["fips_code"].str.len() != 5, "fips_code"] = pd.NA

        # Activity flags -> strict 0/1 ints
        flag_cols = ["slaughterhouse_present_year", "processing_present_year", "meat_slaughter_present_year",
                     "poultry_slaughter_present_year"] + list(LB_PER_HEAD)
        for c in flag_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype("Int64") if c in df.columns else pd.Series(0, index=df.index, dtype="Int64")

        # Type: four mutually exclusive categories
        df["operation_category_year"] = df["operation_category_year"].where(df["operation_category_year"].isin(TYPE_CATEGORIES), "other")
        df["type_slaughter_only"] = (df["operation_category_year"] == "slaughter_only").astype("Int64")
        df["type_processing_only"] = (df["operation_category_year"] == "processing_only").astype("Int64")
        df["type_both"] = (df["operation_category_year"] == "both_slaughter_and_processing").astype("Int64")
        df["type_other"] = (df["operation_category_year"] == "other").astype("Int64")

        # Size by activity (1-5 and small / medium / large), only where the plant does the activity
        df["size_slaughter_cat"] = _size_category(df["slaughter_volume_category_mode"], df["slaughterhouse_present_year"])
        df["size_processing_cat"] = _size_category(df["processing_volume_category_mode"], df["processing_present_year"])
        df["size_slaughter_group"] = df["size_slaughter_cat"].map(SIZE_GROUP).astype("string")
        df["size_processing_group"] = df["size_processing_cat"].map(SIZE_GROUP).astype("string")

        df["size_scale"] = np.where(df["year"] >= CURRENT_SIZE_SCALE_FROM_YEAR, "current", "legacy")

        # Primary activity for plants doing both, then the combined type (interim columns are kept)
        df = pd.concat([df, _primary_activity(df)], axis=1)
        df["type_primary_slaughter"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
        df["type_primary_processing"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
        decided = ~df["type_both"].eq(1) | df["primary_slaughter"].notna()
        df.loc[decided, "type_primary_slaughter"] = (
            df["type_slaughter_only"].eq(1) | (df["type_both"].eq(1) & df["primary_slaughter"].eq(1))
        )[decided].astype(int)
        df.loc[decided, "type_primary_processing"] = (
            df["type_processing_only"].eq(1) | (df["type_both"].eq(1) & df["primary_processing"].eq(1))
        )[decided].astype(int)

        # One row per establishment-year (defensive dedupe)
        dedupe_cols = ["est_key", "year"]
        prefer_cols = ["fips_code", "size_slaughter_cat", "size_processing_cat", "operation_category_year",
                       "slaughterhouse_present_year", "processing_present_year"]
        df["_non_null_score"] = df[prefer_cols].notna().sum(axis=1).astype("Int64")
        df = df.sort_values(dedupe_cols + ["_non_null_score"], ascending=[True, True, False])
        est_year = df.drop_duplicates(dedupe_cols, keep="first").copy().drop(columns=["_non_null_score"])
        print(f"Establishment-years: {len(df)} read, {len(est_year)} after dedupe on (est_key, year)")

        interim_cols = [
            "est_key", "establishment_id", "establishment_number", "establishment_name", "year",
            "fips_code", "county", "city", "state", "zip",
            "operation_category_year", "type_slaughter_only", "type_processing_only", "type_both", "type_other",
            "primary_slaughter", "primary_processing", "primary_slaughter_midpoint", "primary_ambiguous", "primary_basis",
            "type_primary_slaughter", "type_primary_processing",
            "slaughterhouse_present_year", "processing_present_year", "meat_slaughter_present_year", "poultry_slaughter_present_year",
            "slaughter_cattle", "slaughter_hog", "slaughter_chicken", "slaughter_other_poultry", "slaughter_other_meat",
            "size_slaughter_cat", "size_slaughter_group", "size_processing_cat", "size_processing_group", "size_scale",
            "size_classifier_mode", "processing_volume_category_mode", "slaughter_volume_category_mode",
            "activities_text", "activities_source",
            "geo_source_primary", "fips_fill_method", "geo_fallback_from_year", "geo_forward_from_year",
        ]
        interim_cols = [c for c in interim_cols if c in est_year.columns]
        interim = est_year[interim_cols].copy()

        interim_out = os.path.join(diagnostic_dir, f"{today_str}_fsis_establishment_year_fips_size_type_interim.csv")
        interim.to_csv(interim_out, index=False)

        county_summary = build_county_summary(interim)
        final_out = os.path.join(diagnostic_dir, f"{today_str}_fsis_county_year_fips_est_size_type_summary.csv")
        county_summary.to_csv(final_out, index=False)

        # Same tables with blank county codes filled from the April 2026 filled run; the unfilled files above are kept
        interim_f, reuse_qa = _reuse_prior_fips(interim)
        interim_f_out = os.path.join(diagnostic_dir, f"{today_str}_fsis_establishment_year_fips_size_type_interim_priorfips.csv")
        interim_f.to_csv(interim_f_out, index=False)
        county_f = build_county_summary(interim_f)
        county_f_out = os.path.join(diagnostic_dir, f"{today_str}_fsis_county_year_fips_est_size_type_summary_priorfips.csv")
        county_f.to_csv(county_f_out, index=False)
        reuse_qa.to_csv(os.path.join(qa_dir, f"{today_str}_fsis_prior_fips_reuse_by_year.csv"), index=False)
        print("Saved:", interim_f_out)
        print("Saved:", county_f_out)
        print(reuse_qa.to_string(index=False))
        print("Establishment-year rows without county code, unfilled vs filled:", int(interim["fips_code"].isna().sum()), int(interim_f["fips_code"].isna().sum()))

        # QA table: counts by year for every new classification, printed and saved
        by_year = interim.groupby("year").agg(
            establishments=("est_key", "size"),
            slaughter=("slaughterhouse_present_year", "sum"),
            processing=("processing_present_year", "sum"),
            slaughter_only=("type_slaughter_only", "sum"),
            processing_only=("type_processing_only", "sum"),
            both=("type_both", "sum"),
            other=("type_other", "sum"),
            primary_slaughter=("primary_slaughter", "sum"),
            primary_processing=("primary_processing", "sum"),
            primary_ambiguous=("primary_ambiguous", "sum"),
            cattle=("slaughter_cattle", "sum"),
            hog=("slaughter_hog", "sum"),
            chicken=("slaughter_chicken", "sum"),
            other_poultry=("slaughter_other_poultry", "sum"),
            other_meat=("slaughter_other_meat", "sum"),
            missing_fips=("fips_code", lambda s: int(s.isna().sum())),
        )
        qa_out = os.path.join(qa_dir, f"{today_str}_fsis_size_type_panel_metrics.csv")
        by_year.reset_index().to_csv(qa_out, index=False)

        print("Saved:", interim_out)
        print("Saved:", final_out)
        print("Saved QA:", qa_out)
        print("Interim shape:", interim.shape)
        print("County-year shape:", county_summary.shape)
        print(by_year.to_string())


    main()


def section_fills(args):
    src_interim = newest(diagnostic_dir, INTERIM_SRC)
    src_county = newest(diagnostic_dir, COUNTY_SRC)
    src_fips_key = newest(clean_dir, FIPS_KEY)
    src_manual_zip = newest(qa_dir, MANUAL_ZIP)
    src_hud_lookup = newest(qa_dir, HUD_LOOKUP)
    src_manual_county = newest(qa_dir, MANUAL_COUNTY)
    for label, path in (("interim file with prior-run codes (section size-panel output)", src_interim), ("fips_full key (script0a output)", src_fips_key)):
        if path is None:
            raise FileNotFoundError(f"Required input not found: {label}")
    if args.require_manual_zip and src_manual_zip is None:
        raise FileNotFoundError("Manual ZIP workbook not found in qa-fsis folder.")
    if args.require_manual_county and src_manual_county is None:
        raise FileNotFoundError("Manual county-label template not found in qa-fsis folder.")

    print("Interim source:", src_interim)
    print("County source (QA only):", src_county)
    print("FIPS key:", src_fips_key)
    print("Manual ZIP workbook:", src_manual_zip)
    print("HUD zip-year lookup:", src_hud_lookup)
    print("Manual county-label template:", src_manual_county)

    qa_files = {}
    out = pd.read_csv(src_interim, dtype=str, low_memory=False)
    n_input = len(out)

    if not args.skip_manual_zip and src_manual_zip is not None:
        out, qa = step_manual_zip(out, src_manual_zip, src_county)
        qa_files.update(qa)
        out = as_read_back(out)
    else:
        print("Step 1 skipped (manual ZIP fill)")

    out, qa = step_deterministic(out, src_fips_key, src_manual_zip, src_hud_lookup)
    qa_files.update(qa)

    if not args.skip_manual_county and src_manual_county is not None:
        out = as_read_back(out)
        out, qa = step_manual_county(out, src_manual_county)
        qa_files.update(qa)
    else:
        print("Step 3 skipped (manual county-label fill)")

    county_after = build_county_summary(out)
    interim_out = os.path.join(diagnostic_dir, f"{today_str}_fsis_establishment_year_fips_size_type_interim_filled.csv")
    county_out = os.path.join(clean_dir, f"{today_str}_fsis_county_year_fips_est_size_type_summary_filled.csv")
    out.to_csv(interim_out, index=False)
    county_after.to_csv(county_out, index=False)
    for name, table in qa_files.items():
        table.to_csv(os.path.join(qa_dir, name), index=False)

    assert len(out) == n_input, "row count changed between the input and the output"
    print("Saved:", interim_out)
    print("Saved:", county_out)
    print(f"Saved {len(qa_files)} QA files to {qa_dir}")
    print("Missing FIPS in the final table:", int(out["fips_code"].isna().sum()), "of", len(out), "rows")



SECTIONS = {
    "extract": lambda args: section_extract(),
    "size-panel": lambda args: section_size_panel(),
    "fills": section_fills,
}


def main():
    parser = argparse.ArgumentParser(description="FSIS build: extract, size-panel, fills.")
    parser.add_argument("--only", nargs="+", choices=list(SECTIONS), help="run only these sections, in the order given")
    parser.add_argument("--skip-manual-zip", action="store_true", help="fills: skip the manual ZIP fill; the deterministic step still uses the workbook if found.")
    parser.add_argument("--skip-manual-county", action="store_true", help="fills: skip the manual county-label fill.")
    parser.add_argument("--require-manual-zip", action="store_true", help="fills: fail if the manual ZIP workbook is not found.")
    parser.add_argument("--require-manual-county", action="store_true", help="fills: fail if the manual county-label template is not found.")
    args = parser.parse_args()
    for name in (args.only or list(SECTIONS)):
        print(f"\n{'=' * 78}\nscript0e-fsis-clean-all: section {name}\n{'=' * 78}", flush=True)
        SECTIONS[name](args)


if __name__ == "__main__":
    main()
