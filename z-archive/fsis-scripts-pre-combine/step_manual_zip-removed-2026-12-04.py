# Removed from script0e-fsis-clean-all.py on 2026-12-04 (D-77: HUD is the only ZIP source). Kept for the record; not run.
# Needs: pandas as pd, normalize_zip5, normalize_fips5, build_county_summary, n_unique_fips, today_str from script0e.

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


