#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script4a-robustness.py -- the main regressions under other specifications, samples, species and event dates.

  designs       next to the reported A2, A5, A6: state fixed effects (A1), population trends and log population as the outcome (A5), Callaway-Sant'Anna
                without covariates (A6), Conley spatial standard errors for A2; LP-DiD (A7) is off (estimators.INCLUDE_LPDID, D-57)
  cohorts       first expansion and first entry: TWFE, event study, Callaway-Sant'Anna, pre-trend adjustments
  species       per-species TWFE and Callaway-Sant'Anna estimates and forest plots (about 25 minutes)
  windows       headline design on 2010-2023, 2010-2015 and 2016-2023 around the 2016 CDC method break (D-62)
  timing        census-timing designs for the first expansion and first entry: census-wave panel, Callaway-Sant'Anna with base year g-5,
                and the yearly panel without years g-4..g-1 (D-88)
  timing-types  the timing designs for dairy, beef, cattle, hogs, chickens, all CAFOs x large, large + medium, all sizes (D-90; about 15 minutes)
  step2016      falsification check of the 2015-to-2016 step in Poor MH Days by expansion-timing group (D-91)
  timing-rw     Romano-Wolf across the type x size cells for the base-year g-5 estimate, joint state bootstrap (D-92; after timing-types)

Reads:   the panel, through script4_treatment.load_panel() / designs.load_designs()
Writes:  Data/output/tables/ and figures/, named <date>_<tag>_<stem> with tag 4a-robustness (designs), 4a-cohorts, 4a-species, 4a-windows, 4a-timing;
         "-quick" is added in --quick runs. A2_conley_se keeps the tag 4a-designs it had before the scripts were split.
Run:     PYTHONHASHSEED=0 python3 3_robustness/script4a-robustness.py [--only SECTION ...]
         flags passed through to the sections: --quick (cohorts, species), --no-cs (cohorts), --plot-only (species), --legacy-grid (designs)
Order:   2_core/script4a-core.py first (cohorts and species check themselves against its output).
"""
import warnings; warnings.filterwarnings("ignore")
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyfixest as pf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))    # the shared modules
from estimators import run_cs, clean
from designs import species_treatments
from script4_treatment import load_panel, OUTCOMES, COVARIATE_ORDER, figs_dir, tables_dir, date
from packages import out_file, out_glob
from functions import load_script_module
from designs import load_designs, cafo_designs, usable_sample

# ---------------------------------------------------------------------------------------------------------------------
# section `species` (was script4x-species-forest.py): constants and process-pool workers stay at module level, because
# worker processes re-import this module and `one_task` must be importable from it
# ---------------------------------------------------------------------------------------------------------------------
QUICK = "--quick" in sys.argv
PLOT_ONLY = "--plot-only" in sys.argv
XLIM = 1.0          # figures are clipped at +/- this many outcome SDs; arrows mark intervals that run off
N_BOOT = 20 if QUICK else 300
SPECIES = ["dairy"] if QUICK else ["dairy", "beef", "hogs", "chickens"]
SCOPES = {"large": ["large"], "all sizes": ["small", "medium", "large"]}
OUTCOME_LIST = dict(list(OUTCOMES.items())[:2]) if QUICK else OUTCOMES
CONTROLS = COVARIATE_ORDER[:8]
TAG_SP = "4a-species" + ("-quick" if QUICK else "")    # output-name tag (packages.py); was folder script4x
OUT_T, OUT_F = tables_dir, figs_dir
TODAY = date.today().strftime("%Y-%m-%d")
ESTS = [("T1", "T1  presence (0/1)"), ("T3", "T3  per 10,000 residents"), ("T4", "T4  log(1 + count)"),
        ("E2", "E2  first expansion (0/1)"), ("CS", "CS  Callaway-Sant'Anna")]

def one_task(args):
    species, scope = args
    df = load_panel().sort_values(["fips", "year"]).reset_index(drop=True)
    tr = species_treatments(df, species, SCOPES[scope])
    data = pd.concat([df[["fips", "year", "state_fips", "population", "log_pop"] + CONTROLS + list(OUTCOME_LIST.values())], tr], axis=1)
    check = None
    if species == "dairy" and scope == "large":                                # validation against script4_treatment
        pairs = {"T1": "tr_e1_lg_bin", "T3": "tr_i4_lg_p10k", "T4": "tr_c3_log_lg", "E2": "tr_e2_add_absorb"}
        check = {k: float(np.nanmax(np.abs(tr[k].to_numpy(float) - df[v].to_numpy(float)))) for k, v in pairs.items()}
        check["add_year_mismatch"] = int((tr["add_year"].fillna(-1) != df["add_year"].fillna(-1)).sum())
    rows = []
    n_treated = int(data.loc[data["add_year"].notna(), "fips"].nunique())
    for okey, ocol in OUTCOME_LIST.items():
        for est in ("T1", "T3", "T4", "E2"):
            extra = {"T4": ["log_pop"]}.get(est, [])
            need = list(dict.fromkeys(["fips", "year", "state_fips", ocol, est] + extra + CONTROLS))
            sub = data[need].dropna().rename(columns={c: clean(c) for c in need})
            if len(sub) < 500 or sub[clean(est)].nunique() < 2:
                continue
            nsw = int((sub.groupby("fips")[clean(est)].nunique() > 1).sum())
            f = f"{clean(ocol)} ~ " + " + ".join([clean(est)] + [clean(x) for x in extra] + [clean(c) for c in CONTROLS]) + " | fips + year"
            try:
                m = pf.feols(f, data=sub, vcov={"CRV1": "state_fips"}); t = m.tidy().loc[clean(est)]
                rows.append({"species": species, "scope": scope, "estimator": est, "outcome": okey,
                             "estimate": float(t["Estimate"]), "se": float(t["Std. Error"]), "p": float(t["Pr(>|t|)"]),
                             "N": int(m._N), "n_switchers": nsw, "n_treated_counties": n_treated})
            except Exception:
                pass
        gt, ag = run_cs(data, ocol, "add_year", CONTROLS, n_boot=N_BOOT)
        if len(ag):
            o = ag[ag.agg_level == "overall_ATT"].iloc[0]
            rows.append({"species": species, "scope": scope, "estimator": "CS", "outcome": okey,
                         "estimate": float(o.att), "se": float(o.se_state), "p": float(o.p_state),
                         "N": np.nan, "n_switchers": np.nan, "n_treated_counties": int(o.n_treated),
                         "n_cohorts": int(o.n_cohorts), "n_fallback_cells": int(o.n_fallback_cells)})
    return species, scope, rows, check


def plot_species(res, sd, species):
    names = list(OUTCOME_LIST)
    colors = {"T1": "#2a78d6", "T3": "#eb6834", "T4": "#1baf7a", "E2": "#eda100", "CS": "#e87ba4"}
    marks = {"T1": "o", "T3": "s", "T4": "^", "E2": "D", "CS": "*"}
    gap = 0.9
    nrow = len(names) * (len(ESTS) + gap)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 0.30 * nrow + 2.4), sharey=True, sharex=True, facecolor="#fcfcfb")
    fig.suptitle(f"{species.capitalize()} CAFOs: estimates for all outcomes", x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color="#0b0b0b", y=0.995)
    fig.text(0.01, 0.962, "x = coefficient / the outcome's within-county SD (one common scale). Treatment units differ by row. "
             "Bars = 95% intervals (state-clustered; CS: state bootstrap); arrows = interval runs past +/-1 SD.", fontsize=8.5, color="#52514e")
    for ax, scope in zip(axes, SCOPES):
        ax.set_facecolor("#fcfcfb")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#52514e"); ax.tick_params(colors="#52514e", labelsize=8, length=3)
        ax.axvline(0, color="#52514e", linewidth=0.9)
        ax.grid(axis="x", color="#e6e5e1", linewidth=0.7); ax.set_axisbelow(True)
        for gi, o in enumerate(names):
            y0 = gi * (len(ESTS) + gap)
            for k, (e, lab) in enumerate(ESTS):
                r = res[(res.species == species) & (res.scope == scope) & (res.outcome == o) & (res.estimator == e)]
                y = y0 + k
                if r.empty:
                    continue
                r = r.iloc[0]; b, s_ = r.estimate / sd[o], r.se / sd[o]
                lo, hi = b - 1.96 * s_, b + 1.96 * s_
                ax.plot([max(lo, -XLIM), min(hi, XLIM)], [y, y], color=colors[e], linewidth=1.4, solid_capstyle="butt")
                if abs(b) <= XLIM:
                    ax.plot(b, y, marker=marks[e], color=colors[e], markersize=8 if e == "CS" else 5.5,
                            markeredgecolor="#fcfcfb", markeredgewidth=1.0, linestyle="none")
                if lo < -XLIM:
                    ax.plot(-XLIM, y, marker="<", color=colors[e], markersize=5, linestyle="none")
                if hi > XLIM:
                    ax.plot(XLIM, y, marker=">", color=colors[e], markersize=5, linestyle="none")
            if scope == "large":
                ax.text(-0.02, y0 - 0.95, o, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9,
                        fontweight="bold", color="#0b0b0b")
        ax.set_xlim(-XLIM * 1.04, XLIM * 1.04)
        ax.set_title(f"{scope}", fontsize=10, loc="left", color="#0b0b0b")
        ax.set_xlabel("effect in within-county SDs of the outcome", fontsize=8.5, color="#52514e")
    ytl = [y0 + k for y0 in [g * (len(ESTS) + gap) for g in range(len(names))] for k in range(len(ESTS))]
    axes[0].set_yticks(ytl); axes[0].set_yticklabels([lab for _ in names for _, lab in ESTS], fontsize=8, color="#0b0b0b")
    axes[0].set_ylim(nrow - gap, -1.8)
    handles = [plt.Line2D([0], [0], marker=marks[e], color=colors[e], linestyle="none", markersize=7) for e, _ in ESTS]
    fig.legend(handles, [lab for _, lab in ESTS], loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.035, 1, 0.955))
    fig.savefig(out_file(figs_dir, TAG_SP, f"{TODAY}_forest_{species}.png"), dpi=140, facecolor="#fcfcfb"); plt.close(fig)


def section_species():
    """Per-species TWFE and Callaway-Sant'Anna estimates and forest plots.

    Old script script4x-species-forest.py (docstring below), code moved unchanged; the worker functions are above.

    script4x-species-forest.py -- per-species TWFE and Callaway-Sant'Anna estimates and forest plots.

    Species: dairy, beef, hogs, chickens. Scope: large operations, and all sizes. Estimates: T1, T3, T4, E2 (TWFE) and CS-adjusted, for 7 outcomes.
    Reads:   panel via script4_treatment.load_panel()
    Writes:  Data/output/tables/<date>_4a-species_species_results.csv and figures/<date>_4a-species_forest_<species>.png
    Run:     python3 script4x-species-forest.py     (about 25 minutes; --plot-only redraws the figures; --quick is a test run)
    Method:  METHODS.md sections 1, 2 and 5. Dairy / large is checked against script4a. Plot x-axis = coefficient / outcome within-county SD.
    """
    if PLOT_ONLY:
        res = pd.read_csv(out_glob(tables_dir, TAG_SP, "*_species_results.csv")[-1])
        sdf = pd.read_csv(out_glob(tables_dir, TAG_SP, "*_outcome_within_sd.csv")[-1], index_col=0).iloc[:, 0]
        for sp in SPECIES:
            plot_species(res, sdf.to_dict(), sp)
        print("redrew figures for", SPECIES, "->", OUT_F)
        return

    if True:
        tasks = [(s, sc) for s in SPECIES for sc in SCOPES]
        allrows, checks = [], {}
        with ProcessPoolExecutor(max_workers=min(len(tasks), 8)) as ex:
            for species, scope, rows, check in ex.map(one_task, tasks):
                allrows += rows
                if check:
                    checks = check
                print(f"done: {species} / {scope}  ({len(rows)} estimates)", flush=True)
        res = pd.DataFrame(allrows)
        res.to_csv(out_file(tables_dir, TAG_SP, f"{TODAY}_species_results.csv"), index=False)

        # within-county SD of each outcome (for the common x-axis)
        df = load_panel()
        sd = {o: float((df[c] - df.groupby("fips")[c].transform("mean")).std()) for o, c in OUTCOME_LIST.items()}
        pd.Series(sd).rename("within_county_sd").to_csv(out_file(tables_dir, TAG_SP, f"{TODAY}_outcome_within_sd.csv"))
        for sp in SPECIES:
            plot_species(res, sd, sp)

        # ---------------- validation: dairy / large against script4_treatment and script4a ----------------
        print("\nVALIDATION  dairy / large")
        print("  treatment variables vs script4_treatment (max abs diff):", {k: float(f"{v:.2e}") if isinstance(v, float) else v for k, v in checks.items()})
        g = out_glob(tables_dir, "4a-designs", "*_A1_A2_treatment_grid.csv")
        cs = out_glob(tables_dir, "4a-designs", "*_A6_cs_aggregated.csv")
        if g:
            grid = pd.read_csv(g[-1]); grid = grid[grid.registry == "A2"]
            for est, tid in [("T1", "T1"), ("T3", "T3"), ("T4", "T4"), ("E2", "E2")]:
                a = res[(res.species == "dairy") & (res.scope == "large") & (res.estimator == est)].set_index("outcome")["estimate"]
                b = grid[grid.treatment_id == tid].set_index("outcome")["beta"]
                idx = a.index.intersection(b.index)
                print(f"  TWFE {est} vs script4a: max abs diff {float((a[idx] - b[idx]).abs().max()):.2e} over {len(idx)} outcomes")
        if cs:
            c = pd.read_csv(cs[-1]); c = c[(c.arm == "covariate-adjusted") & (c.agg_level == "overall_ATT")].set_index("outcome")
            a = res[(res.species == "dairy") & (res.scope == "large") & (res.estimator == "CS")].set_index("outcome")
            idx = a.index.intersection(c.index)
            print(f"  CS overall ATT vs script4a: max abs diff {float((a.loc[idx, 'estimate'] - c.loc[idx, 'att']).abs().max()):.2e}; "
                  f"SE diff {float((a.loc[idx, 'se'] - c.loc[idx, 'se_state']).abs().max()):.2e} (SEs equal only with 300 draws)")
        print(f"\nSaved -> {OUT_T}\n         {OUT_F}")




def section_designs():
    """The specifications next to the reported A2, A5 and A6: A1 with state fixed effects, A5 with population trends and with log population as the
    outcome, A6 without covariates, A7 (LP-DiD, off), and Conley spatial standard errors for A2. The regressions are in lib/main_regressions.py;
    the reported ones are run by 2_core/script4a-core.py. Tag 4a-robustness; A2_conley_se and A7_lpdid keep the tag 4a-designs."""
    from estimators import INCLUDE_LPDID, conley_se, load_centroids, lpdid, clean as _clean
    from main_regressions import (CLEAN_HEAD, CONTROLS_HEADLINE, LAGS, LEADS, callaway_santanna, grid_treatments, prep, print_vif_summary,
                                  run_event_study, treatment_grid)
    from packages import db_data

    TAG = "4a-robustness"
    df = load_panel()
    treatments = grid_treatments(legacy="--legacy-grid" in sys.argv)

    print("\nA1: state and year fixed effects (pooled)")
    grid, vif_rows = treatment_grid(df, "A1", treatments)
    grid.to_csv(out_file(tables_dir, TAG, f"{TODAY}_A1_A2_treatment_grid.csv"), index=False)
    pd.DataFrame(vif_rows).to_csv(out_file(tables_dir, TAG, f"{TODAY}_VIF_audit.csv"), index=False)
    print_vif_summary(vif_rows)

    print("\nA5 with population trends, and with log population as the outcome")
    # Baseline log population: the county's log population in 2000 (first panel
    # year, before every cohort's entry), so interacting it with year adjusts for
    # differential population TRENDS without conditioning on post-entry population,
    # which CAFO employment could itself move.
    _lp0 = (df[df.year == df.year.min()].set_index("fips")["log_pop"])
    df["log_pop_base"] = df["fips"].map(_lp0)
    es_rows = []
    for okey, ocol in OUTCOMES.items():
        # (a) baseline log population x year -- adjusts for population trends
        rows, _ = run_event_study(df, ocol, okey, CONTROLS_HEADLINE, "A5_popbase", extra_terms=" + i(year, log_pop_base)",
                                  extra_cols=["log_pop_base"])
        es_rows += rows
    # (b) depopulation placebo: log population as the outcome, no controls
    rows, _ = run_event_study(df, "log_pop", "Log population (placebo)", [], "A5_logpop")
    es_rows += rows
    pd.DataFrame(es_rows).to_csv(out_file(tables_dir, TAG, f"{TODAY}_A5_event_study.csv"), index=False)

    print("\nA6: Callaway-Sant'Anna without covariates")
    cs, csag = callaway_santanna(df, "unconditional")
    cs.to_csv(out_file(tables_dir, TAG, f"{TODAY}_A6_cs_att_gt.csv"), index=False)
    csag.to_csv(out_file(tables_dir, TAG, f"{TODAY}_A6_cs_aggregated.csv"), index=False)

    # =============================================================================
    # A7 : LP-DiD  (Dube, Girardi, Jorda & Taylor 2023)   -- added 2026-10-12
    # =============================================================================
    # Same E2 cohorts as A5/A6. For each horizon h, a stacked regression of the long
    # difference Y_{t+h} - Y_{t-1} on a newly-treated dummy, event-year FE, and the
    # step-8 controls measured at t-1, on newly treated + clean (not-yet / never
    # treated) counties only. Regression-based inference, state-clustered. h < -1 is
    # the pre-trend test. Treatment timing is still only observed at census waves,
    # so h is in years but the identifying events occur every 5 years.
    if INCLUDE_LPDID:
        print("\n" + "=" * 78)
        print("A7: LP-DiD (clean controls: not-yet-treated + never-treated)")
        print("=" * 78)
        lp_rows = []
        for okey, ocol in OUTCOMES.items():
            pan = df[["fips", "year", "state_fips", "cohort", ocol] + CONTROLS_HEADLINE].copy()
            pan = pan.rename(columns={c: _clean(c) for c in pan.columns})
            for arm, ctrls in [("no controls", []), ("step-8 at t-1", CLEAN_HEAD)]:
                r = lpdid(pan, _clean(ocol), horizons=range(-LEADS, LAGS + 1), controls=ctrls)
                if r.empty:
                    continue
                r.insert(0, "arm", arm); r.insert(0, "outcome", okey); r.insert(0, "registry", "A7")
                lp_rows.append(r)
                pre = r[r.h < -1]
                print(f"  {okey:26s} {arm:14s} pre sig={int((pre.p < .05).sum())}/{len(pre)}  "
                      f"h=0: {r.loc[r.h == 0, 'beta'].squeeze() if (r.h == 0).any() else float('nan'):+.4f}")
        lp_df = pd.concat(lp_rows, ignore_index=True) if lp_rows else pd.DataFrame()
        lp_df.to_csv(out_file(tables_dir, "4a-designs", f"{TODAY}_A7_lpdid.csv"), index=False)
    else:
        print("A7 LP-DiD skipped (estimators.INCLUDE_LPDID = False; D-57)")

    # =============================================================================
    # CONLEY SPATIAL SEs on the A2 grid   -- added 2026-10-12
    # =============================================================================
    # State clustering allows arbitrary correlation inside a state and none across a
    # state line. Conley SEs instead let correlation decay with distance (Bartlett,
    # cutoffs 100/250/500 km, within year) plus serial correlation within county.
    # Needs county centroids; skipped with a message if the Gazetteer file is absent.
    cent = load_centroids(db_data)
    if cent is None:
        print("\nConley SEs skipped: no county Gazetteer file in Data/raw/gazetteer/ "
              "(download 2020_Gaz_counties_national.txt from census.gov).")
    else:
        print("\n" + "=" * 78)
        print("Conley spatial SEs, A2 grid")
        print("=" * 78)
        conley_rows = []
        for tid, spec in treatments.items():
            tcol, extra, _ = spec
            for okey, ocol in OUTCOMES.items():
                need = ["fips", "year", "state_fips", ocol, tcol] + list(extra) + CONTROLS_HEADLINE
                sub, mp = prep(df, need)
                sub = sub.merge(cent, on="fips", how="inner").reset_index(drop=True)
                if len(sub) < 200:
                    continue
                fml = (f"{mp[ocol]} ~ " + " + ".join([mp[tcol]] + [mp[x] for x in extra]
                       + [mp[c] for c in CONTROLS_HEADLINE]) + " | fips + year")
                try:
                    m = pf.feols(fml, data=sub, vcov="hetero", fixef_rm="none")
                except Exception as e:
                    print(f"  [{tid}|{okey}] {e}"); continue
                if m._N != len(sub):
                    print(f"  [{tid}|{okey}] row mismatch, skipped"); continue
                rec = {"treatment_id": tid, "outcome": okey,
                       "beta": float(m.coef()[mp[tcol]]), "N": int(m._N)}
                for km in (100, 250, 500):
                    rec[f"se_conley_{km}km"] = conley_se(m, sub, mp[tcol], sub["lat"].values,
                                                         sub["lon"].values, cutoff_km=km)
                conley_rows.append(rec)
            print(f"  {tid} done")
        pd.DataFrame(conley_rows).to_csv(
            out_file(tables_dir, "4a-designs", f"{TODAY}_A2_conley_se.csv"), index=False)


def section_cohorts():
    """First expansion and first entry designs.

    Old script script4u-did-by-treatment.py (docstring below), code moved unchanged.

    script4u-did-by-treatment.py -- TWFE, event study and Callaway-Sant'Anna for first expansion and first entry, with pre-trend adjustments.

    Designs: first expansion (all rural counties); first entry (entry counties plus never-large counties as controls; D-32).
    Adjustments: county trends, state x year FE, baseline characteristics x time polynomial, past outcomes in CS.
    Reads:   panel via designs.load_designs()
    Writes:  Data/output/tables/<date>_4a-cohorts_{static_twfe, event_study, event_study_leads_joint, cs_att_gt, cs_aggregated, validation_vs_script4a}.csv
    Run:     python3 script4u-did-by-treatment.py   (about 30 minutes; --no-cs skips CS; --quick is a test run)
    Method:  METHODS.md sections 2-3. The first-expansion baseline is checked against script4a; the CS code is in estimators.py.
    """
    import warnings; warnings.filterwarnings("ignore")
    import sys

    import numpy as np
    import pandas as pd
    import pyfixest as pf
    from scipy.stats import chi2

    from estimators import run_cs, clean, joint_wald, fe_ols, event_study_frame, stars as st
    from designs import load_designs
    from script4_treatment import OUTCOMES, COVARIATE_ORDER, tables_dir, date

    QUICK = "--quick" in sys.argv
    NO_CS = "--no-cs" in sys.argv
    N_BOOT = 20 if QUICK else 300
    OUT, TAG = tables_dir, "4a-cohorts" + ("-quick" if QUICK else "")    # was folder script4u
    TODAY = date.today().strftime("%Y-%m-%d")
    CONTROLS = COVARIATE_ORDER[:8]
    CLIP = 8
    OUTCOME_LIST = dict(list(OUTCOMES.items())[:2]) if QUICK else OUTCOMES


    df, DESIGNS, POLY_COLS, _counts = load_designs(with_polynomial=True)
    PF_SPECS = [("baseline", "fips + year", []),
                ("state x year FE", "fips + state_fips^year", []),
                ("baseline chars x time polynomial", "fips + year", POLY_COLS)]

    print(f"entry design: {_counts['n_entry']} entry counties + {_counts['n_never_large']} never-large counties "
          f"= {_counts['n_entry_sample']} of {_counts['n_all']} counties")

    static_rows, es_rows, joint_rows, gt_all, agg_all, fe_checks = [], [], [], [], [], []

    for dname, D in DESIGNS.items():
        data, treat, cohort = D["data"], D["treat"], D["cohort"]
        print(f"\n##### {dname}: {data[cohort].notna().groupby(data.fips).first().sum() if False else data.loc[data[cohort].notna(),'fips'].nunique()} treated counties")
        for okey, ocol in OUTCOME_LIST.items():
            # ----------------------------- static TWFE -----------------------------
            for spec, fe, extra in PF_SPECS:
                need = list(dict.fromkeys(["fips", "year", "state_fips", ocol, treat] + CONTROLS + extra))
                sub = data[need].dropna().rename(columns={c: clean(c) for c in need})
                nsw = int((sub.groupby("fips")[clean(treat)].nunique() > 1).sum())
                xc = [clean(treat)] + [clean(c) for c in CONTROLS] + [clean(c) for c in extra]
                f = f"{clean(ocol)} ~ " + " + ".join(xc) + f" | {fe}"
                try:
                    m = pf.feols(f, data=sub, vcov={"CRV1": "state_fips"}); t = m.tidy().loc[clean(treat)]
                    static_rows.append({"design": dname, "spec": spec, "outcome": okey, "beta": float(t["Estimate"]),
                                        "se_state": float(t["Std. Error"]), "p_state": float(t["Pr(>|t|)"]),
                                        "N": int(m._N), "n_switchers": nsw})
                    if spec == "baseline":
                        # internal check: fe_ols without trends must reproduce pyfixest
                        chk, _, _ = fe_ols(sub.reset_index(drop=True), clean(ocol), xc, trend=False)
                        fe_checks.append({"design": dname, "outcome": okey,
                                          "beta_diff": abs(chk.loc[clean(treat), "beta"] - float(t["Estimate"])),
                                          "se_diff": abs(chk.loc[clean(treat), "se"] - float(t["Std. Error"])) / float(t["Std. Error"])})
                        res, _, N_ = fe_ols(sub.reset_index(drop=True), clean(ocol), xc, trend=True)
                        r = res.loc[clean(treat)]
                        static_rows.append({"design": dname, "spec": "county trends", "outcome": okey, "beta": float(r.beta),
                                            "se_state": float(r.se), "p_state": float(r.p), "N": int(N_), "n_switchers": nsw})
                except Exception as e:
                    print(f"  static [{dname}|{spec}|{okey}] failed: {type(e).__name__}: {e}")
            # ----------------------------- event study -----------------------------
            for spec, fe, extra in PF_SPECS:
                try:
                    es = event_study_frame(data, ocol, CONTROLS, extra, CLIP)
                    f = (f"{clean(ocol)} ~ i(ev, ref=-1) + " + " + ".join(clean(c) for c in CONTROLS + extra) + f" | {fe}")
                    m = pf.feols(f, data=es, vcov={"CRV1": "state_fips"}); tid = m.tidy()
                    leads = []
                    for idx, r in tid.iterrows():
                        if not str(idx).startswith("ev::"):
                            continue
                        e = int(float(str(idx).split("::")[1]))
                        es_rows.append({"design": dname, "spec": spec, "outcome": okey, "event_time": e,
                                        "beta": float(r["Estimate"]), "se_state": float(r["Std. Error"]),
                                        "p_state": float(r["Pr(>|t|)"]), "N": int(m._N)})
                        if e < -1:
                            leads.append(str(idx))
                    stat, k, p = joint_wald(m, leads)
                    joint_rows.append({"design": dname, "spec": spec, "outcome": okey, "n_leads": k,
                                       "wald_chi2": stat, "joint_p": p, "N": int(m._N)})
                except Exception as e:
                    print(f"  event [{dname}|{spec}|{okey}] failed: {type(e).__name__}: {e}")
            # county trends: event-time dummies built by hand, residualized with county trends
            try:
                es = event_study_frame(data, ocol, CONTROLS, [], CLIP)
                evs = sorted(int(x) for x in es["ev"].unique() if x != -1)
                D_ = pd.DataFrame({f"ev_{e}": (es["ev"] == e).astype(float) for e in evs}, index=es.index)
                ee = pd.concat([es.reset_index(drop=True), D_.reset_index(drop=True)], axis=1)
                xc = list(D_.columns) + [clean(c) for c in CONTROLS]
                res, Vc, N_ = fe_ols(ee, clean(ocol), xc, trend=True)
                lead_idx = [i for i, e in enumerate(evs) if e < -1]
                bl = res.beta.to_numpy()[lead_idx]; Vl = Vc[np.ix_(lead_idx, lead_idx)]
                stat = float(bl @ np.linalg.solve(Vl, bl))
                for e in evs:
                    r = res.loc[f"ev_{e}"]
                    es_rows.append({"design": dname, "spec": "county trends", "outcome": okey, "event_time": e,
                                    "beta": float(r.beta), "se_state": float(r.se), "p_state": float(r.p), "N": int(N_)})
                joint_rows.append({"design": dname, "spec": "county trends", "outcome": okey, "n_leads": len(lead_idx),
                                   "wald_chi2": stat, "joint_p": float(1 - chi2.cdf(stat, len(lead_idx))), "N": int(N_)})
            except Exception as e:
                print(f"  event [{dname}|county trends|{okey}] failed: {type(e).__name__}: {e}")
            # ----------------------------- Callaway-Sant'Anna -----------------------------
            for spec, lags in ([] if NO_CS else [("controls", 0), ("controls + past outcomes", 2)]):
                gt, ag = run_cs(data, ocol, cohort, CONTROLS, n_boot=N_BOOT, outcome_lags=lags)
                if len(gt):
                    gt.insert(0, "outcome", okey); gt.insert(0, "spec", spec); gt.insert(0, "design", dname)
                    ag.insert(0, "outcome", okey); ag.insert(0, "spec", spec); ag.insert(0, "design", dname)
                    gt_all.append(gt); agg_all.append(ag)
            print(f"  done: {okey}", flush=True)

    static = pd.DataFrame(static_rows); es_df = pd.DataFrame(es_rows); joint = pd.DataFrame(joint_rows)
    outputs = [("static_twfe", static), ("event_study", es_df), ("event_study_leads_joint", joint)]
    if not NO_CS:
        gt_df = pd.concat(gt_all, ignore_index=True); agg_df = pd.concat(agg_all, ignore_index=True)
        outputs += [("cs_att_gt", gt_df), ("cs_aggregated", agg_df)]
    for name, x in outputs:
        x.to_csv(out_file(tables_dir, TAG, f"{TODAY}_{name}.csv"), index=False)

    # ---------------------------- validation against script4a (first expansion, baseline) ------------------
    val = []
    def newest(pat):
        f = out_glob(tables_dir, "4a-designs", pat)
        return pd.read_csv(f[-1]) if f else None
    grid, a5, a6 = newest("*_A1_A2_treatment_grid.csv"), newest("*_A5_event_study.csv"), newest("*_A6_cs_aggregated.csv")
    mine = "first expansion"
    if grid is not None:
        g = grid[(grid.registry == "A2") & (grid.treatment_id == "E2")].set_index("outcome")
        s = static[(static.design == mine) & (static.spec == "baseline")].set_index("outcome")
        common = s.index.intersection(g.index)
        val.append({"check": "static TWFE beta", "max_abs_diff": float((s.loc[common, "beta"] - g.loc[common, "beta"]).abs().max()),
                    "n": len(common)})
        val.append({"check": "static TWFE se", "max_abs_diff": float((s.loc[common, "se_state"] - g.loc[common, "se_state"]).abs().max()),
                    "n": len(common)})
    if a5 is not None:
        a = a5[a5.registry == "A5"][["outcome", "event_time", "beta"]]
        m_ = es_df[(es_df.design == mine) & (es_df.spec == "baseline")].merge(a, on=["outcome", "event_time"], suffixes=("", "_4a"))
        val.append({"check": "event study beta", "max_abs_diff": float((m_.beta - m_.beta_4a).abs().max()), "n": len(m_)})
    if a6 is not None and not NO_CS:
        a = a6[(a6.arm == "covariate-adjusted") & (a6.agg_level == "overall_ATT")][["outcome", "att", "se_state"]]
        m_ = agg_df[(agg_df.design == mine) & (agg_df.spec == "controls") & (agg_df.agg_level == "overall_ATT")] \
            .merge(a, on="outcome", suffixes=("", "_4a"))
        val.append({"check": "CS overall ATT", "max_abs_diff": float((m_.att - m_.att_4a).abs().max()), "n": len(m_)})
        val.append({"check": "CS overall ATT bootstrap se", "max_abs_diff": float((m_.se_state - m_.se_state_4a).abs().max()), "n": len(m_)})
    fc = pd.DataFrame(fe_checks)
    val.append({"check": "fe_ols (no trend) vs pyfixest, static beta", "max_abs_diff": float(fc.beta_diff.max()), "n": len(fc)})
    val.append({"check": "fe_ols (no trend) vs pyfixest, static se (RELATIVE diff)", "max_abs_diff": float(fc.se_diff.max()), "n": len(fc)})
    val = pd.DataFrame(val)
    val.to_csv(out_file(tables_dir, TAG, f"{TODAY}_validation_vs_script4a.csv"), index=False)


    print("\n" + "=" * 100 + "\nVALIDATION: first-expansion baseline vs script4a (should be ~0)\n" + "=" * 100)
    print(val.to_string(index=False))
    print("\n" + "=" * 100 + "\nSTATIC TWFE   beta (stars)   [county FE + year FE, SE clustered by state]\n" + "=" * 100)
    for dname in DESIGNS:
        print(f"\n{dname}")
        for o in OUTCOME_LIST:
            r = static[(static.design == dname) & (static.outcome == o)]
            print(f"  {o[:24]:24s} " + " | ".join(f"{x.spec}: {x.beta:+.3g}{st(x.p_state)} (z{x.beta / x.se_state:+.1f})" for x in r.itertuples())
                  + f" | N={int(r.N.iloc[0]):,} switchers={int(r.n_switchers.iloc[0])}")
    print("\n" + "=" * 100 + "\nEVENT STUDY: joint test that all leads = 0 (p)\n" + "=" * 100)
    print(joint.pivot_table(index=["design", "outcome"], columns="spec", values="joint_p").round(3).to_string())
    print("\n" + "=" * 100 + "\nCS OVERALL ATT   att (stars) [bootstrap over states]\n" + "=" * 100)
    ov = agg_df[agg_df.agg_level == "overall_ATT"] if not NO_CS else pd.DataFrame(columns=["design", "outcome"])
    for dname in DESIGNS:
        print(f"\n{dname}")
        for o in OUTCOME_LIST:
            r = ov[(ov.design == dname) & (ov.outcome == o)]
            print(f"  {o[:24]:24s} " + " | ".join(f"{x.spec}: {x.att:+.3g}{st(x.p_state)} (z{x.att / x.se_state:+.1f}, fb={int(x.n_fallback_cells)})" for x in r.itertuples()))
    print(f"\nSaved -> {OUT}")





# =============================================================================
# windows  (was script4j-measurement-split.py; code moved unchanged, renames: main->section_windows, N_BOOT->SPLIT_N_BOOT, OUT->SPLIT_OUT, WINDOWS->SPLIT_WINDOWS, window_sample->split_window_sample)
# script4j-measurement-split.py -- the headline design on both sides of the 2016 measurement break (D-62; plan 2026-11-23, step 2).
# =============================================================================



SPLIT_OUT = "Poor MH Days"
SPLIT_WINDOWS = {"full 2010-2023": (2010, 2023), "pre-break 2010-2015": (2010, 2015), "post-break 2016-2023": (2016, 2023)}
SPLIT_N_BOOT = 300


def split_window_sample(Dz, ocol, controls, lo, hi):
    """Design sample inside [lo, hi]: cohorts after hi become untreated (missing cohort), then the shared usable_sample rule (a pre-period is needed)."""
    data = Dz["data"][Dz["data"].year.between(lo, hi)].copy()
    data.loc[data[Dz["cohort"]] > hi, Dz["cohort"]] = np.nan
    return usable_sample(data, ocol, Dz["treat"], Dz["cohort"], controls)


def section_windows():
    g = load_script_module("script4g-spillovers.py", "script4g")
    ocol, controls, xcols = OUTCOMES[SPLIT_OUT], g.CONTROLS, [f"x{i + 1}" for i in range(len(g.CONTROLS))]
    df, designs, _p, _c = load_designs()
    df, _ = cafo_designs(df, "dairy", "large")
    geo, _D = g.load_geometry(df)
    rows = []
    for wname, (lo, hi) in SPLIT_WINDOWS.items():
        for dname, Dz in designs.items():
            tag = "E2" if dname == "first expansion" else "E3"
            d = split_window_sample(Dz, ocol, controls, lo, hi)
            treated = d[d.cohort.notna()]
            info = dict(window=wname, design=tag, counties=int(d.fips.nunique()), treated_counties=int(treated.fips.nunique()),
                        cohorts=",".join(str(int(c)) for c in sorted(treated.cohort.unique())), n_obs=len(d))
            if info["treated_counties"] == 0:
                print(f"  {wname} {tag}: no treated counties, skipped"); continue
            m = pf.feols("y ~ D + " + " + ".join(xcols) + " | fips + year", data=d, vcov={"CRV1": "state_fips"})
            t = m.tidy().loc["D"]
            rows.append({**info, "estimator": "TWFE (design sample)", "estimate": float(t["Estimate"]), "se": float(t["Std. Error"]), "p": float(t["Pr(>|t|)"])})
            _, agg = run_cs(d, "y", "cohort", xcols, n_boot=SPLIT_N_BOOT, seed=g.CS_SEED)
            ov = agg[agg.agg_level == "overall_ATT"].iloc[0]
            from scipy.stats import norm
            rows.append({**info, "estimator": "Callaway-Sant'Anna", "estimate": float(ov.att), "se": float(ov.se_state), "p": float(2 * norm.sf(abs(ov.att / ov.se_state)))})
            print(f"  {wname} {tag}: TWFE {rows[-2]['estimate']:+.3f} ({rows[-2]['se']:.3f}), CS {ov.att:+.3f} ({ov.se_state:.3f}); treated {info['treated_counties']}, cohorts {info['cohorts']}")
        # A2 reported specification (E2, full panel sample)
        sub, mp = g.a2_sample(df[df.year.between(lo, hi)], geo, ocol, g.TREAT_COL["E2"], [])
        if sub[mp[g.TREAT_COL["E2"]]].nunique() > 1:
            m = g.fit_twfe(sub, g.formula(mp, ocol, g.TREAT_COL["E2"], []))
            b, se, p = g.coef_row(m, mp[g.TREAT_COL["E2"]])
            rows.append(dict(window=wname, design="E2", estimator="TWFE (A2 reported spec)", estimate=b, se=se, p=p, n_obs=int(m._N),
                             counties=int(sub.fips.nunique()), treated_counties=np.nan, cohorts=""))
    t = pd.DataFrame(rows)
    # replication of the reported numbers on the full window (D-62)
    f = t[t.window == "full 2010-2023"].set_index(["design", "estimator"])
    checks = {("E2", "TWFE (A2 reported spec)"): 0.104, ("E2", "Callaway-Sant'Anna"): 0.037, ("E3", "Callaway-Sant'Anna"): 0.026}
    for k, v in checks.items():
        print(f"  replication {k}: {f.loc[k, 'estimate']:.4f} vs reported {v}")
        assert abs(f.loc[k, "estimate"] - v) < 1e-3, f"full-window {k} does not reproduce the reported estimate"
    t.to_csv(out_file(tables_dir, "4a-windows", f"{TODAY}_split_results.csv"), index=False)
    pd.set_option("display.width", 220)
    print(t.round(3).to_string(index=False))


# =============================================================================
# timing  (new 2026-12-18, D-88): CAFO counts exist only in census years and are carried forward, so an event dated at census
# year g happened in (g-5, g]. Three designs that do not use years g-4..g-1 as an untreated baseline, next to the stored ones.
# =============================================================================
TIMING_OUTCOMES = ["Poor MH Days", "Frequent Mental Distress"]
TIMING_GAP = 4                      # years between a census year and the one before it, minus 1: the years g-4..g-1
TIMING_N_BOOT = 300


def _needs_pre(d):
    """Keep never-treated counties and treated counties with at least one remaining year before their cohort year."""
    first = d.groupby("fips").year.min()
    return d[d.cohort.isna() | (d.fips.map(first) < d.cohort)].reset_index(drop=True)


def _twfe_row(d, xcols):
    m = pf.feols("y ~ D + " + " + ".join(xcols) + " | fips + year", data=d, vcov={"CRV1": "state_fips"})
    t = m.tidy().loc["D"]
    return dict(estimate=float(t["Estimate"]), se=float(t["Std. Error"]), p=float(t["Pr(>|t|)"]), n_obs=int(m._N))


def _sample_info(d):
    tr = d[d.cohort.notna()]
    return dict(counties=int(d.fips.nunique()), treated_counties=int(tr.fips.nunique()),
                switchers=int((d.groupby("fips").D.nunique() > 1).sum()),
                cohorts=",".join(str(int(c)) for c in sorted(tr.cohort.unique())))


def timing_cell(task):
    """All D-88 rows for one CAFO type and size scope (module level: worker processes import it). Returns (rows, event-time
    frames, by-cohort ATT(g,t) frames); every row carries cafo and scope."""
    from scipy.stats import norm
    import estimators as est
    from script4_treatment import CENSUS_YEARS
    from estimators import att_gt_table, base_period_covariates
    ctype, scope = task
    g = load_script_module("script4g-spillovers.py", "script4g")
    controls, xcols = g.CONTROLS, [f"x{i + 1}" for i in range(len(g.CONTROLS))]
    _df, designs, _p, _c = load_designs()
    if (ctype, scope) != ("dairy", "large"):
        _d, designs = cafo_designs(_df, ctype, scope, verbose=False)
    rows, ev_rows, gt_rows = [], [], []
    cell = dict(cafo=ctype, scope=scope)

    def add(okey, tag, variant, estimator, d, res):
        rows.append(dict(**cell, outcome=okey, design=tag, variant=variant, estimator=estimator, **res, **_sample_info(d)))
        r = rows[-1]
        print(f"  [{ctype}/{scope}] {okey} {tag} | {variant} | {estimator}: {r['estimate']:+.4f} ({r['se']:.4f}), p {r['p']:.3f}; "
              f"N {r.get('n_obs', '')}, switchers {r['switchers']}, cohorts {r['cohorts']}", flush=True)

    def fail(okey, tag, variant, estimator, ex):                # listed, not skipped silently
        rows.append(dict(**cell, outcome=okey, design=tag, variant=variant, estimator=estimator, error=str(ex)[:200]))
        print(f"  [{ctype}/{scope}] {okey} {tag} | {variant} | {estimator} FAILED: {str(ex)[:120]}", flush=True)

    def cs_rows(okey, tag, variant, d, a):
        _, agg = run_cs(d, "y", "cohort", xcols, n_boot=TIMING_N_BOOT, seed=g.CS_SEED, anticipation=a)
        if agg.empty or not (agg.agg_level == "overall_ATT").any():
            raise ValueError("no estimable cohort-year cell (fewer than 10 treated or comparison counties, or no base year)")
        ov = agg[agg.agg_level == "overall_ATT"].iloc[0]
        used = d[d.cohort.isna() | d.cohort.isin([c for c in d.cohort.dropna().unique() if (c - 1 - a) in set(d.year)])]
        add(okey, tag, variant, "Callaway-Sant'Anna", used,
            dict(estimate=float(ov.att), se=float(ov.se_state), p=float(2 * norm.sf(abs(ov.att / ov.se_state))), n_obs=len(used)))
        e = agg[agg.agg_level == "event_time"].copy()
        for k, v in dict(base_year=f"g-{1 + a}", design=tag, outcome=okey, scope=scope, cafo=ctype).items():
            e.insert(0, k, v)
        ev_rows.append(e)
        return float(ov.att)

    for okey in TIMING_OUTCOMES:
        ocol = OUTCOMES[okey]
        for dname, Dz in designs.items():
            tag = "E2" if dname == "first expansion" else "E3"
            d = usable_sample(Dz["data"], ocol, Dz["treat"], Dz["cohort"], controls)
            if d.cohort.notna().sum() == 0 or d.D.nunique() < 2:
                fail(okey, tag, "all", "all", "no treated county with a pre-period in the outcome's years"); continue
            steps = [("stored: yearly panel", "TWFE", lambda: (d, _twfe_row(d, xcols)))]
            da = _needs_pre(d[d.year.isin(CENSUS_YEARS)])
            dc = _needs_pre(d[~(d.cohort.notna() & d.year.between(d.cohort - TIMING_GAP, d.cohort - 1))])

            def stacked():
                o = est.stacked_did(dc, y="y", controls=xcols)
                o = o[o.kind == "overall"].iloc[0]
                return dc, dict(estimate=float(o.est), se=float(o.se), p=float(o.p))
            steps += [("(a) census years only", "TWFE", lambda: (da, _twfe_row(da, xcols))),
                      ("(c) years g-4..g-1 dropped", "TWFE", lambda: (dc, _twfe_row(dc, xcols))),
                      ("(c) years g-4..g-1 dropped", "Stacked DiD", stacked)]
            got = {}
            for variant, estimator, fn in steps:
                try:
                    dd, res = fn()
                    if dd.D.nunique() < 2:
                        raise ValueError("treatment does not vary in this sample")
                    add(okey, tag, variant, estimator, dd, res); got[(variant, estimator)] = res["estimate"]
                except Exception as ex:
                    fail(okey, tag, variant, estimator, ex)
            for variant, a in (("stored: yearly panel, base year g-1", 0), ("(b) yearly panel, base year g-5", TIMING_GAP)):
                try:
                    got[(variant, "CS")] = cs_rows(okey, tag, variant, d, a)
                except Exception as ex:
                    fail(okey, tag, variant, "Callaway-Sant'Anna", ex)
            if (ctype, scope, okey, tag) == ("dairy", "large", "Poor MH Days", "E2"):   # anticipation = 0 must reproduce 4d-estimators
                saved = pd.read_csv(out_glob(tables_dir, "4d-estimators", "*_overall_estimates.csv")[-1])
                saved = saved[(saved.design == dname) & (saved.outcome == okey)].set_index("estimator").est
                for key, name in ((("stored: yearly panel", "TWFE"), "TWFE (static, reference)"),
                                  (("stored: yearly panel, base year g-1", "CS"), "Callaway-Sant'Anna (benchmark)")):
                    assert abs(got[key] - saved[name]) < 1e-8, f"{name}: {got[key]} here, {saved[name]} in 4d-estimators"
                    print(f"  check: {name} {saved[name]:.4f} from 4d-estimators reproduced to 1e-8")
            # ATT(g,t) by cohort and year with base year g-5 (point estimates; D-88 addendum, D-90 iv)
            wide = d.pivot_table(index="fips", columns="year", values="y", aggfunc="first")
            cohorts = sorted(d.cohort.dropna().unique())
            gt = pd.DataFrame(att_gt_table(wide, d.groupby("fips").cohort.first(), cohorts, sorted(d.year.unique()),
                                           Xbase=base_period_covariates(d, cohorts, xcols, wide=wide), use_cov=True, anticipation=TIMING_GAP))
            if len(gt):
                for k, v in dict(design=tag, outcome=okey, scope=scope, cafo=ctype).items():
                    gt.insert(0, k, v)
                gt_rows.append(gt)
    return rows, ev_rows, gt_rows


def section_timing():
    """D-88: large dairy."""
    rows, ev_rows, _gt = timing_cell(("dairy", "large"))
    res = pd.DataFrame(rows).drop(columns=["cafo", "scope"])
    res.to_csv(out_file(tables_dir, "4a-timing", f"{TODAY}_results.csv"), index=False)
    pd.concat(ev_rows, ignore_index=True).drop(columns=["cafo", "scope"]).to_csv(out_file(tables_dir, "4a-timing", f"{TODAY}_cs_event_time.csv"), index=False)

    # stored event-time paths re-expressed relative to year -5 (point estimates only; no new estimation, no SEs)
    paths = pd.read_csv(out_glob(tables_dir, "4d-estimators", "*_event_paths.csv")[-1])
    paths = paths[(paths.kind == "event") & paths.outcome.isin(TIMING_OUTCOMES)]
    ref = paths[paths.event_time == -5].set_index(["estimator", "design", "outcome"]).est
    key = pd.MultiIndex.from_frame(paths[["estimator", "design", "outcome"]])
    paths = paths.assign(est_ref_minus5=paths.est.values - ref.reindex(key).values)[["estimator", "design", "outcome", "event_time", "est", "est_ref_minus5"]]
    paths.to_csv(out_file(tables_dir, "4a-timing", f"{TODAY}_paths_ref_minus5.csv"), index=False)
    pd.set_option("display.width", 240)
    print(res.drop(columns=[c for c in ["error"] if c in res]).round(4).to_string(index=False))


TIMING_TYPES = ["dairy", "beef", "cattle", "hogs", "chickens", "aggregate"]   # D-90 and its addendum (owner); aggregate = all CAFOs (cattle + hogs + chickens, D-51)
TIMING_SCOPES = ["large", "large_medium", "all"]
TIMING_WORKERS = 5


def section_timing_types():
    """D-90: the D-88 designs for every type x size scope; Holm across the 18 cells within outcome x design x variant x estimator."""
    from statsmodels.stats.multitest import multipletests
    tasks = [(t, s) for t in TIMING_TYPES for s in TIMING_SCOPES]
    with ProcessPoolExecutor(max_workers=TIMING_WORKERS) as ex:
        out = list(ex.map(timing_cell, tasks))
    res = pd.DataFrame([r for o in out for r in o[0]])
    if "error" not in res:
        res["error"] = np.nan
    ok = res.error.isna() & res.p.notna()
    res["p_holm_cells"] = np.nan
    for _k, idx in res[ok].groupby(["outcome", "design", "variant", "estimator"]).groups.items():
        res.loc[idx, "p_holm_cells"] = multipletests(res.loc[idx, "p"], method="holm")[1]
    res.to_csv(out_file(tables_dir, "4a-timing", f"{TODAY}_by_type_results.csv"), index=False)
    pd.concat([e for o in out for e in o[1]], ignore_index=True).to_csv(out_file(tables_dir, "4a-timing", f"{TODAY}_by_type_cs_event_time.csv"), index=False)
    pd.concat([e for o in out for e in o[2]], ignore_index=True).to_csv(out_file(tables_dir, "4a-timing", f"{TODAY}_by_type_cohort_year.csv"), index=False)
    print(f"  {int(ok.sum())} estimates, {int((~ok).sum())} failed or not estimable (listed in the results file, column error)")


# ---------------------------------------------------------------------------------------------------------------------
# D-92: state bootstrap that keeps repeated states (a state drawn k times enters k times), with the SAME draws for every
# estimate in a family, so that estimates can be compared with each other (Romano-Wolf; differences between groups).
# estimators.run_cs keeps each drawn county once, which understates the SE (D-92); it is left unchanged here.
# ---------------------------------------------------------------------------------------------------------------------
RW_DRAWS, RW_SEED = 999, 20261218


def _post_average(cells):
    post = [r for r in cells if r["event_time"] >= 0]
    return float(np.average([r["att"] for r in post], weights=[float(r["n_treated"]) for r in post])) if post else np.nan


def cs_joint_bootstrap(d, real_state, xcols, draws, anticipation, stat=_post_average):
    """Callaway-Sant'Anna (covariate-adjusted) statistic for one sample and its value in every bootstrap draw.
    d: usable_sample-style frame (fips, year, y, cohort, x1..xk); real_state: Series fips -> state code shared across samples;
    draws: list of arrays of state codes (the same list for every sample in the family). Returns (estimate, array of draws)."""
    from estimators import att_gt_table, base_period_covariates
    wide = d.pivot_table(index="fips", columns="year", values="y", aggfunc="first")
    coh = d.groupby("fips").cohort.first().reindex(wide.index)
    years, cohorts = sorted(d.year.unique()), sorted(d.cohort.dropna().unique())
    Xb = base_period_covariates(d, cohorts, xcols, wide=wide)
    est = stat(att_gt_table(wide, coh, cohorts, years, Xbase=Xb, use_cov=True, anticipation=anticipation))
    st = real_state.reindex(wide.index).values
    pos_by = {s_: np.flatnonzero(st == s_) for s_ in np.unique(st)}
    Xarr = {y: Xb[y].reindex(wide.index) for y in Xb}
    empty = np.array([], dtype=int)
    boot = np.full(len(draws), np.nan)
    for b, draw in enumerate(draws):
        pos = np.concatenate([pos_by.get(s_, empty) for s_ in draw])
        if len(pos) == 0:
            continue
        wb, cb = pd.DataFrame(wide.values[pos], columns=wide.columns), pd.Series(coh.values[pos])
        xb = {y: pd.DataFrame(Xarr[y].values[pos], columns=Xarr[y].columns) for y in Xarr}
        boot[b] = stat(att_gt_table(wb, cb, cohorts, years, Xbase=xb, use_cov=True, anticipation=anticipation))
    return est, boot


def _state_draws(all_states, n, seed):
    rng = np.random.default_rng(seed)
    return [rng.choice(all_states, size=len(all_states), replace=True) for _ in range(n)]


def rw_cell(task):
    """Worker: base-year g-5 estimate and its joint-bootstrap draws for one type x scope, every outcome and design."""
    ctype, scope, draws = task
    g = load_script_module("script4g-spillovers.py", "script4g")
    controls, xcols = g.CONTROLS, [f"x{i + 1}" for i in range(len(g.CONTROLS))]
    _df, designs, _p, _c = load_designs()
    real_state = _df.groupby("fips")["state_fips"].first()
    real_state.index = real_state.index.astype(int)
    if (ctype, scope) != ("dairy", "large"):
        _d, designs = cafo_designs(_df, ctype, scope, verbose=False)
    out = []
    for okey in TIMING_OUTCOMES:
        for dname, Dz in designs.items():
            tag = "E2" if dname == "first expansion" else "E3"
            d = usable_sample(Dz["data"], OUTCOMES[okey], Dz["treat"], Dz["cohort"], controls)
            est, boot = cs_joint_bootstrap(d, real_state, xcols, draws, TIMING_GAP)
            out.append(dict(cafo=ctype, scope=scope, outcome=okey, design=tag, estimate=est, boot=boot))
            print(f"  [{ctype}/{scope}] {okey} {tag}: {est:+.4f}, bootstrap SE {np.nanstd(boot, ddof=1):.4f}", flush=True)
    return out


def section_timing_rw():
    """D-92: Romano-Wolf across the type x scope cells for the base-year g-5 Callaway-Sant'Anna estimate, per outcome and design."""
    import inference_tools as it
    from scipy.stats import norm
    from statsmodels.stats.multitest import multipletests
    df0, _designs, _p, _c = load_designs()
    draws = _state_draws(np.sort(df0["state_fips"].dropna().unique()), RW_DRAWS, RW_SEED)
    tasks = [(t, s_, draws) for t in TIMING_TYPES for s_ in TIMING_SCOPES]
    with ProcessPoolExecutor(max_workers=TIMING_WORKERS) as ex:
        cells = [r for o in ex.map(rw_cell, tasks) for r in o]
    stored = pd.read_csv(out_glob(tables_dir, "4a-timing", "*_by_type_results.csv")[-1])
    stored = stored[stored.variant.str.startswith("(b)")].set_index(["cafo", "scope", "outcome", "design"])
    rows = []
    for (okey, tag) in sorted({(c["outcome"], c["design"]) for c in cells}):
        fam = [c for c in cells if c["outcome"] == okey and c["design"] == tag and np.isfinite(c["estimate"])]
        B = np.column_stack([c["boot"] for c in fam])
        ok = np.isfinite(B).all(axis=1)                         # draws in which every cell of the family is estimable
        est = np.array([c["estimate"] for c in fam])
        se = np.nanstd(B, axis=0, ddof=1)
        t_obs, t_boot = est / se, (B[ok] - est) / se
        p = 2 * norm.sf(np.abs(t_obs))
        p_rw, p_holm = it.romano_wolf(t_obs, t_boot), multipletests(p, method="holm")[1]
        for k, c in enumerate(fam):
            key = (c["cafo"], c["scope"], okey, tag)
            assert abs(stored.loc[key, "estimate"] - est[k]) < 1e-8, f"{key}: estimate differs from the stored by-type result"
            rows.append(dict(cafo=c["cafo"], scope=c["scope"], outcome=okey, design=tag, estimate=est[k], se_bootstrap=se[k], p=p[k],
                             p_romano_wolf=p_rw[k], p_holm=p_holm[k], cells_in_family=len(fam), draws_used=int(ok.sum()),
                             se_stored_run_cs=float(stored.loc[key, "se"]), p_stored_run_cs=float(stored.loc[key, "p"]),
                             switchers=int(stored.loc[key, "switchers"]), cohorts=stored.loc[key, "cohorts"]))
    res = pd.DataFrame(rows)
    res.to_csv(out_file(tables_dir, "4a-timing", f"{TODAY}_by_type_romano_wolf.csv"), index=False)
    print("  check: every estimate equals the stored by-type result (1e-8)")
    pd.set_option("display.width", 240); pd.set_option("display.max_rows", 200)
    print(res.round(4).to_string(index=False))


STEP_TYPES = ["dairy", "hogs"]          # D-91: large operations of these types
STEP_YEARS = (2015, 2016)               # the step: change from 2015 to 2016
STEP_GROUPS = ["R  first expansion 2017", "P1 expanded by 2012, no rise 2012-2017", "P2 expanded by 2012, rose again 2012-2017",
               "P3 never expanded, present 2012 and 2017", "P4 first expansion 2022"]


def section_step2016():
    """D-91, SEs as D-92: the 2015-to-2016 change in Poor MH Days for groups of counties defined by when (and whether) their large-operation
    count expanded, each against counties that never had a large operation of the type. With a pseudo-cohort of 2016 (base year 2015) the
    cell ATT(2016, 2016) is the adjusted difference in (y_2016 - y_2015) between the group and the comparison counties. One set of state
    draws (repeated states kept) is used for every group, so the difference between two groups' steps has a bootstrap SE too."""
    from scipy.stats import norm
    from script4_treatment import CENSUS_YEARS
    g = load_script_module("script4g-spillovers.py", "script4g")
    controls, xcols = g.CONTROLS, [f"x{i + 1}" for i in range(len(g.CONTROLS))]
    ocol, (y0, y1) = OUTCOMES["Poor MH Days"], STEP_YEARS
    df0, _designs, _p, _c = load_designs()
    real_state = df0.groupby("fips")["state_fips"].first()
    draws = _state_draws(np.sort(df0["state_fips"].dropna().unique()), RW_DRAWS, RW_SEED)

    def step_stat(cells):
        hit = [r["att"] for r in cells if r["year"] == y1]
        return float(hit[0]) if hit else np.nan

    rows, diffs = [], []
    for ctype in STEP_TYPES:
        d, _ = cafo_designs(df0, ctype, "large", verbose=False)
        w = d[d.year.isin(CENSUS_YEARS)].pivot(index="fips", columns="year", values="_cafo_count").fillna(0)
        add = d.groupby("fips")["add_year"].first().reindex(w.index)
        rose = w[2017] > w[2012]
        masks = [add == 2017, (add <= 2012) & ~rose, (add <= 2012) & rose, add.isna() & (w[2012] > 0) & (w[2017] > 0), add == 2022]
        never = set(w.index[(w[CENSUS_YEARS] == 0).all(axis=1)])
        z = d[["fips", "year", "state_fips", ocol] + controls].dropna().rename(columns={ocol: "y", **dict(zip(controls, xcols))})
        z = z[z.year.isin([y0, y1])]
        boots = {}
        for gname, mask in zip(STEP_GROUPS, masks):
            members = set(mask.index[mask.values])
            assert not (members & never), "a group overlaps the comparison counties"
            s = z[z.fips.isin(members | never)].copy()
            s["cohort"] = np.where(s.fips.isin(members), float(y1), np.nan)
            est, boot = cs_joint_bootstrap(s, real_state, xcols, draws, 0, stat=step_stat)
            se = float(np.nanstd(boot, ddof=1))
            both = s.groupby("fips").year.nunique() == 2                     # counties with the outcome and controls in both years
            in_g = s.groupby("fips").cohort.first().notna()
            rows.append(dict(cafo=ctype, group=gname, counties_in_group=len(members), n_group=int((both & in_g).sum()), n_comparison=int((both & ~in_g).sum()),
                             step_2015_2016=est, se=se, p=float(2 * norm.sf(abs(est / se))), ci_lo=est - 1.96 * se, ci_hi=est + 1.96 * se))
            boots[gname] = (est, boot)
        eR, bR = boots[STEP_GROUPS[0]]
        for gname in STEP_GROUPS[1:]:
            eP, bP = boots[gname]
            dd, se = eR - eP, float(np.nanstd(bR - bP, ddof=1))
            diffs.append(dict(cafo=ctype, comparison=f"R minus {gname[:2]}", difference=dd, se=se, p=float(2 * norm.sf(abs(dd / se))),
                              ci_lo=dd - 1.96 * se, ci_hi=dd + 1.96 * se))
    res, dif = pd.DataFrame(rows), pd.DataFrame(diffs)
    res.to_csv(out_file(tables_dir, "4a-timing", f"{TODAY}_step2016.csv"), index=False)
    dif.to_csv(out_file(tables_dir, "4a-timing", f"{TODAY}_step2016_differences.csv"), index=False)
    pd.set_option("display.width", 240)
    print(f"Change in Poor MH Days {y0} to {y1}, group minus never-present counties (adjusted; {RW_DRAWS} state draws, repeated states kept):")
    print(res.round(3).to_string(index=False))
    print("Real cohort minus placebo group (same draws):")
    print(dif.round(3).to_string(index=False))


SECTIONS = {"designs": section_designs, "cohorts": section_cohorts, "species": section_species, "windows": section_windows,
            "timing": section_timing, "timing-types": section_timing_types, "step2016": section_step2016, "timing-rw": section_timing_rw}


def main():
    args = sys.argv[1:]
    only = []
    if "--only" in args:
        for a in args[args.index("--only") + 1:]:
            if a.startswith("--"):
                break
            only.append(a)
    unknown = [o for o in only if o not in SECTIONS]
    if unknown:
        raise SystemExit(f"unknown section(s) {unknown}; choose from {list(SECTIONS)}")
    for name in (only or list(SECTIONS)):
        print(f"\n{'=' * 78}\nscript4a-robustness: section {name}\n{'=' * 78}", flush=True)
        SECTIONS[name]()


if __name__ == "__main__":
    main()
