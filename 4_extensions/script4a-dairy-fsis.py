#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script4a-dairy-fsis.py -- A4: is the large-dairy association larger where a slaughterhouse (FSIS plant) is present? Exploratory (D-94).

One regression per treatment and outcome with the dairy measure, the plant indicator and their product, county and year fixed effects.
Reads:   the panel, through script4_treatment.load_panel(); Data/merged/*_panel_fsis.csv
Writes:  Data/output/tables/<date>_4a-designs_A4_fsis_interaction.csv (the name it had before the scripts were split) and
         <date>_4a-dairy-fsis_VIF_audit.csv
Run:     PYTHONHASHSEED=0 python3 4_extensions/script4a-dairy-fsis.py     (under a minute)
Method:  METHODS.md section 1; the regression helpers are in lib/main_regressions.py.
"""
import os
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))    # the shared modules
from designs import FSIS_WINDOW
from main_regressions import CONTROLS_HEADLINE, fit, prep, print_vif_summary, rhs_vif, variation
from packages import out_file, pinned_panel, tables_dir
from script4_treatment import CORE_TREATMENT_LABELS, CORE_TREATMENTS, OUTCOMES, SPEC_EXTRA_REGRESSORS, load_panel

warnings.filterwarnings("ignore")
TAG = "4a-designs"                        # output-name tag of the A4 table, unchanged by the split
TODAY = date.today().strftime("%Y-%m-%d")


# =============================================================================
# A4 : dairy x FSIS interaction   (was A6)
# =============================================================================
# Is the dairy association concentrated where a slaughterhouse is also present?
# ONE regression per treatment x outcome, containing the dairy term, the FSIS
# term and their interaction -- not three separate regressions, which would not
# identify the interaction. This is a TWFE interaction model, NOT an event study
# (that is A5); it has no leads or lags.
#
# RUNS ACROSS ALL FOUR TREATMENTS (fixed 2026-09-28). The previous version
# hard-coded tr_e1_lg_bin (T1) alone, which made A4 the only model in Part A not
# estimated over the decided treatment set. There is no reason for the
# restriction: T2/T3/T4 x FSIS-presence are all well defined (count x presence,
# per-capita x presence, log-count x presence).
#
# SAMPLE: the FSIS window, designs.FSIS_WINDOW = 2010-2023 (D-94, which replaced
# the 2017-2023 window of D-22 once the FSIS panel was extended back to 2010, D-84).
#
# IDENTIFICATION (D-22). Treatment is measured at ag-census waves and forward-
# filled, so it moves ONLY in 2007, 2012, 2017 and 2022. Inside 2010-2023 the
# 2012, 2017 and 2022 transitions fall inside every outcome's years. Under the
# old 2017-2023 window only 2022 was inside, and the crime and mortality outcomes
# had no transition at all. The test below still runs per outcome: with zero
# switchers county FE absorbs the dairy term, and the row is written with
# identified=False rather than reported as a null.
def main():
    print("=" * 78 + f"\nA4: dairy x FSIS interaction ({FSIS_WINDOW[0]}-{FSIS_WINDOW[1]}, exploratory, D-94)\n" + "=" * 78)
    df = load_panel()
    fsis_rows, vif_rows = [], []
    _fp = pinned_panel("panel_fsis")
    _f = pd.read_csv(_fp, low_memory=False)[["fips", "year", "n_sites_fsis"]]
    _f["fips"] = _f["fips"].astype(str).str.zfill(5)
    dff = df.merge(_f, on=["fips", "year"], how="left")
    cov = dff["year"].between(*FSIS_WINDOW)
    # Outside the FSIS window the indicator is NaN, never 0, so those years drop.
    dff["any_fsis"] = np.where(cov, (dff["n_sites_fsis"].fillna(0) > 0)
                               .astype(float), np.nan)
    for tid, tcol in CORE_TREATMENTS.items():
        extra_spec = SPEC_EXTRA_REGRESSORS.get(tid, [])
        ix = f"{tcol}_x_fsis"
        dff[ix] = dff[tcol] * dff["any_fsis"]
        for okey, ocol in OUTCOMES.items():
            need = (["fips", "year", "state_fips", ocol, tcol, "any_fsis", ix,
                     "cafo_dairy_large"] + list(extra_spec) + CONTROLS_HEADLINE)
            sub, mp = prep(dff, need)
            if len(sub) < 200:
                continue
            cc  = [mp[c] for c in CONTROLS_HEADLINE]
            var = variation(sub, mp[tcol])
            # IDENTIFICATION TEST -- on the RAW CAFO COUNT, not on the treatment
            # variable. T3 is count/population, so its within-county variance is
            # non-zero whenever POPULATION moves, even when no CAFO ever opens or
            # closes. In 2017-2021 the raw count changes in 0 counties but T3
            # "switches" in 603 -- that variation is denominator drift, not
            # exposure, and a coefficient identified off it is not a dairy effect.
            # Testing the numerator catches this for every functional form at once.
            raw_sw = int((sub.groupby("fips")[mp["cafo_dairy_large"]].nunique() > 1).sum())
            identified = raw_sw > 0
            r = fit(sub, mp[ocol], mp[ix],
                    [mp[tcol], mp["any_fsis"]] + [mp[x] for x in extra_spec],
                    cc, "fips + year", f"A4|{tid}|{okey}")
            if r:
                vif = rhs_vif(sub, [mp[ix], mp[tcol], mp["any_fsis"]]
                              + [mp[x] for x in extra_spec] + cc)
                fsis_rows.append({"registry": "A4", "treatment_id": tid,
                                  "treatment": CORE_TREATMENT_LABELS[tid],
                                  "outcome": okey, "term": f"{tid} x FSIS",
                                  "identified": identified,
                                  "n_raw_count_switchers": raw_sw,
                                  "not_identified_reason": ("" if identified else
                                      "raw large-dairy count never changes inside this "
                                      "outcome's year range -- no ag-census wave "
                                      "transition. Any apparent variation in T3 is "
                                      "population-denominator drift, not exposure."),
                                  **r, **var, **vif})
                vif_rows.append({"model": "A4", "treatment_id": tid, "outcome": okey,
                                  "control_set": "step8", "within": True, **vif})
    print(f"  FSIS merged from {os.path.basename(_fp)}")

    fs = pd.DataFrame(fsis_rows)
    if len(fs):
        fs.to_csv(out_file(tables_dir, TAG, f"{TODAY}_A4_fsis_interaction.csv"), index=False)
        ok = fs[fs.identified]
        print(f"\n  REPORTABLE ({len(ok)} of {len(fs)} specs -- the rest have 0 switchers):")
        if len(ok):
            print(ok[["treatment_id", "outcome", "beta", "se_state", "p_state", "N",
                      "n_switchers", "n_raw_count_switchers"]].to_string(index=False))
        bad = sorted(fs.loc[~fs.identified, "outcome"].unique())
        print(f"\n  NOT IDENTIFIED, suppressed: {', '.join(bad)}")
        pd.DataFrame(vif_rows).to_csv(out_file(tables_dir, "4a-dairy-fsis", f"{TODAY}_VIF_audit.csv"), index=False)
        print_vif_summary(vif_rows)


if __name__ == "__main__":
    main()
