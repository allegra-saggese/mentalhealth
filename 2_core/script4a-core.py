#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script4a-core.py -- the reported regressions: large dairies and county mental health, mortality and crime.

  A2  county and year fixed effects; treatments T1 (presence), T3 (per 10,000 residents), T4 (log count), first expansion (E2), and the count T2
  A5  event study around the first expansion
  A6  Callaway-Sant'Anna for the first expansion, covariate-adjusted
  Then the A2-against-A6 comparison with the treatment held fixed, the variance inflation factors of A2 and A5, and three check figures.

Reads:   the panel, through script4_treatment.load_panel()
Writes:  Data/output/tables/<date>_4a-designs_{A1_A2_treatment_grid (A2 rows), A5_event_study, A6_cs_att_gt, A6_cs_aggregated, HEADLINE_twfe_vs_cs,
         VIF_audit}.csv and figures/<date>_4a-designs_{F1_A2_treatment_grid, F2_A5_event_study, F3_A6_cs_event_time}.png
Run:     PYTHONHASHSEED=0 python3 2_core/script4a-core.py     (about 4 minutes; 300 bootstrap draws)
Method:  METHODS.md sections 1-2; the regressions are in lib/main_regressions.py, called by the robustness and slaughterhouse scripts too.
Notes:   the other rows of these tables come from 3_robustness/script4a-robustness.py --only designs (A1, population trends, no covariates)
         and 4_extensions/script4a-dairy-fsis.py (A4). main_regressions.design_results() joins them.
"""
import os
import sys
import warnings
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))    # the shared modules
from main_regressions import (CLEAN_HEAD, CONTROLS_HEADLINE, callaway_santanna, grid_treatments, print_vif_summary, rhs_vif,
                              run_event_study, treatment_grid)
from packages import figs_dir, out_file, tables_dir
from script4_treatment import OUTCOMES, REPORT_TREATMENTS, load_panel

warnings.filterwarnings("ignore")
TAG = "4a-designs"                        # output-name tag (packages.py)
TODAY = date.today().strftime("%Y-%m-%d")


def save_table(rows, stem):
    path = out_file(tables_dir, TAG, f"{TODAY}_{stem}.csv")
    rows.to_csv(path, index=False)
    print(f"Saved: {path}   ({len(rows):,} rows)")


def banner(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78, flush=True)


# =============================================================================
# HEADLINE COMPARISON: A2 (TWFE) vs A6 (Callaway-Sant'Anna)
# =============================================================================
# The comparison is only meaningful if the TREATMENT DEFINITION is held fixed and
# the ONLY thing that changes is the estimator. A gap is then the
# forbidden-comparison problem showing up.
#
# WHICH TREATMENT CS ACTUALLY USES (corrected 2026-09-28). CS is defined on
# cohorts, and `cohort = add_year` = the first ag-census wave at which the county
# records a POSITIVE change in its large-dairy count. That treatment is BINARY
# and ABSORBING -- once treated, always treated. It is `tr_e2_add_absorb`, NOT
# T1.
#
# T1 (tr_e1_lg_bin) is contemporaneous PRESENCE and can switch back off when a
# county loses its last large dairy. The two disagree on 10.6% of rows
# (T1=1/absorb=0 in 5,462 rows; T1=0/absorb=1 in 430) and cover different county
# sets (759 vs 572 ever-treated; 365 vs 572 switchers).
#
# Comparing A2(T1) against A6(cohort) would therefore change the estimator AND
# the treatment at once, and any gap could not be attributed to either. The TWFE
# side of this table is estimated on tr_e2_add_absorb for that reason. T1 results
# live in the A2 grid and are not comparable to CS.
def compare_estimators(grid, csag):
    print("\n" + "=" * 78)
    print("HEADLINE: A2 (TWFE) vs A6 (Callaway-Sant'Anna)")
    print("  treatment held fixed at tr_e2_add_absorb (the CS cohort definition)")
    print("  CS arm = covariate-adjusted, so both sides condition on the step-8 set")
    print("=" * 78)

    CMP_TID = "E2"
    cmp_rows = []
    for okey in OUTCOMES:
        a2 = grid[(grid.registry == "A2") & (grid.treatment_id == CMP_TID)
                  & (grid.outcome == okey) & (grid.control_set.str.startswith("step8"))]
        # Use the COVARIATE-ADJUSTED arm: it conditions on the same step-8 set that
        # the TWFE side uses, so the only difference between the columns is the
        # estimator. The unconditional arm is run by script4a-robustness.py.
        a6 = (csag[(csag["agg_level"] == "overall_ATT") & (csag.outcome == okey)
                   & (csag.arm == "covariate-adjusted")]
              if len(csag) else pd.DataFrame())
        if a2.empty or a6.empty:
            continue
        a2, a6 = a2.iloc[0], a6.iloc[0]
        sig2 = a2.p_state < 0.05
        sig6 = bool(a6.se_state and abs(a6.att) > 1.96 * a6.se_state)
        cmp_rows.append({
            "outcome": okey,
            "TWFE_beta": a2.beta, "TWFE_se": a2.se_state, "TWFE_sig": sig2,
            "CS_ATT": a6.att, "CS_se": a6.se_state, "CS_sig": sig6,
            "ratio_CS_over_TWFE": a6.att / a2.beta if a2.beta else np.nan,
            "verdict": ("survives CS" if (sig2 and sig6) else
                        "TWFE-only (likely forbidden comparisons)" if sig2 else
                        "CS-only" if sig6 else "null in both"),
            "n_switchers_TWFE": a2.n_switchers, "n_treated_CS": a6.n_treated,
        })
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(out_file(tables_dir, TAG, f"{TODAY}_HEADLINE_twfe_vs_cs.csv"), index=False)
    if len(cmp):
        print(cmp[["outcome", "TWFE_beta", "TWFE_se", "TWFE_sig",
                   "CS_ATT", "CS_se", "CS_sig", "verdict"]].to_string(index=False))


def draw_figures(grid, es, csag):
    plt.rcParams.update({"figure.dpi": 110, "font.size": 9})

    outs = [o for o in OUTCOMES if o in set(grid.outcome)]

    # --- F1: A2 within coefficients, step-8 controls, REPORTED treatments ---------
    # The estimation above covers every treatment; the figure shows the reported set
    # (script4_treatment.REPORT_TREATMENTS, 2026-10-15).
    if len(outs):
        n = len(outs); ncol = 4; nrow = int(np.ceil(n / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False)
        for ax, okey in zip(axes.ravel(), outs):
            v = grid[(grid.registry == "A2") & (grid.outcome == okey)
                     & (grid.control_set.str.startswith("step8"))
                     & grid.treatment_id.isin(REPORT_TREATMENTS)].sort_values("treatment_id")
            if v.empty:
                ax.axis("off"); continue
            y = np.arange(len(v))
            ax.errorbar(v.beta, y, xerr=1.96 * v.se_state, fmt="o", ms=4, lw=1, capsize=2)
            ax.axvline(0, color="grey", lw=0.8, ls="--")
            ax.set_yticks(y); ax.set_yticklabels(v.treatment_id, fontsize=8)
            ax.set_title(okey, fontsize=9)
        for ax in axes.ravel()[len(outs):]:
            ax.axis("off")
        fig.suptitle("A2 within-county, step-8 pre-committed controls (95% CI, state-clustered)",
                     fontsize=10)
        fig.tight_layout()
        f1 = out_file(figs_dir, TAG, f"{TODAY}_F1_A2_treatment_grid.png")
        fig.savefig(f1, dpi=110, bbox_inches="tight"); plt.close(fig)
        print("\nSaved:", f1)

    # --- F2: A5 event studies ----------------------------------------------------
    if len(es):
        eo = [o for o in OUTCOMES if o in set(es.outcome)]
        n = len(eo); ncol = 4; nrow = int(np.ceil(n / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False)
        for ax, okey in zip(axes.ravel(), eo):
            v = es[es.outcome == okey].sort_values("event_time")
            ax.errorbar(v.event_time, v.beta, yerr=1.96 * v.se_state, fmt="o-", ms=3, lw=1, capsize=2)
            ax.axhline(0, color="grey", lw=0.8, ls="--")
            ax.axvline(-1, color="red", lw=0.8, ls=":")
            ax.set_title(okey, fontsize=9); ax.set_xlabel("event time", fontsize=8)
        for ax in axes.ravel()[len(eo):]:
            ax.axis("off")
        fig.suptitle("A5 TWFE event study (95% CI, state-clustered; ref = -1)", fontsize=10)
        fig.tight_layout()
        f2 = out_file(figs_dir, TAG, f"{TODAY}_F2_A5_event_study.png")
        fig.savefig(f2, dpi=110, bbox_inches="tight"); plt.close(fig)
        print("Saved:", f2)

    # --- F3: A6 event-time ATT ---------------------------------------------------
    if len(csag):
        ev = csag[(csag["agg_level"] == "event_time") & (csag.arm == "covariate-adjusted")]
        eo = [o for o in OUTCOMES if o in set(ev.outcome)]
        if eo:
            n = len(eo); ncol = 4; nrow = int(np.ceil(n / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False)
            for ax, okey in zip(axes.ravel(), eo):
                v = ev[ev.outcome == okey].sort_values("event_time")
                ax.plot(v.event_time, v.att, "o-", ms=3, lw=1)
                ax.axhline(0, color="grey", lw=0.8, ls="--")
                ax.axvline(0, color="red", lw=0.8, ls=":")
                ax.set_title(okey, fontsize=9); ax.set_xlabel("event time", fontsize=8)
            for ax in axes.ravel()[len(eo):]:
                ax.axis("off")
            fig.suptitle("A6 Callaway-Sant'Anna ATT by event time (cohort-size weighted)",
                         fontsize=10)
            fig.tight_layout()
            f3 = out_file(figs_dir, TAG, f"{TODAY}_F3_A6_cs_event_time.png")
            fig.savefig(f3, dpi=110, bbox_inches="tight"); plt.close(fig)
            print("Saved:", f3)


def main():
    banner("script4a-core -- the reported regressions (A2, A5, A6)")
    df = load_panel()
    treatments = grid_treatments(legacy="--legacy-grid" in sys.argv)
    print(f"panel: {os.path.basename(df.attrs['panel_path'])}  {df.shape[0]:,} rows, {df.fips.nunique():,} counties, {int(df.year.min())}-{int(df.year.max())}")
    print(f"{len(treatments)} treatments x {len(OUTCOMES)} outcomes; controls: step-8 pre-committed ({len(CONTROLS_HEADLINE)}), D-16")
    print(f"cohorts: {df[df.cohort.notna()].groupby('cohort').fips.nunique().to_dict()}")

    banner("A2: county and year fixed effects")
    grid, vif_rows = treatment_grid(df, "A2", treatments)
    save_table(grid, "A1_A2_treatment_grid")
    hl = grid[(grid.control_set.str.startswith("step8")) & (grid.outcome == "Poor MH Days")]
    if len(hl):
        print("\n--- A2 within, step-8 controls, Poor MH Days ---")
        print(hl[["treatment_id", "beta", "se_state", "p_state", "N", "n_switchers", "vif_max"]].to_string(index=False))

    banner("A5: event study around the first expansion")
    es_rows = []
    for okey, ocol in OUTCOMES.items():
        rows, sub = run_event_study(df, ocol, okey, CONTROLS_HEADLINE, "A5")
        es_rows += rows
        if sub is not None:
            # VIF for A5 is computed on the COVARIATE BLOCK ONLY. The event-time
            # indicators are a mutually exclusive partition of the sample, so they
            # are collinear with each other BY CONSTRUCTION.
            vif_rows.append({"model": "A5", "treatment_id": "E2", "outcome": okey, "control_set": "step8", "within": True,
                             "note": "covariate block only; event-time dummies excluded (collinear by construction)",
                             **rhs_vif(sub, CLEAN_HEAD, within=True)})
    es = pd.DataFrame(es_rows)
    save_table(es, "A5_event_study")

    banner("A6: Callaway-Sant'Anna, covariate-adjusted")
    cs, csag = callaway_santanna(df, "covariate-adjusted")
    save_table(cs, "A6_cs_att_gt")
    save_table(csag, "A6_cs_aggregated")

    compare_estimators(grid, csag)

    # VIF IS COMPUTED PER MODEL, NOT ONCE FOR THE COVARIATE SET. Two reasons, both
    # demonstrated on this panel:
    #   1. THE FE STRUCTURE CHANGES IT. Collinearity among these controls is almost
    #      entirely CROSS-SECTIONAL, and county FE removes it. On the headline
    #      sample median_household_income is VIF 2.98 in raw levels but 1.16
    #      within-transformed; children_in_poverty 2.86 -> 1.13; the block max falls
    #      2.98 -> 1.45. Quoting a raw-level VIF for a county-FE model overstates
    #      collinearity by roughly a factor of two.
    #   2. THE RIGHT-HAND SIDE CHANGES IT. The treatment and any conditioning terms
    #      are part of the design matrix. Adding T2 plus log_pop moves the block max
    #      1.45 -> 1.57. A3's conditioning sets and A4's interaction move it further.
    # So each row below is the VIF of the ACTUAL design matrix that produced the
    # corresponding coefficient, within-transformed wherever the model uses county FE.
    save_table(pd.DataFrame(vif_rows), "VIF_audit")
    print_vif_summary(vif_rows)
    draw_figures(grid, es, csag)
    banner("script4a-core COMPLETE")


if __name__ == "__main__":
    main()
