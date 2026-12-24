#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main_regressions.py -- the regressions behind A1 to A6, written once and called by the core, robustness and slaughterhouse scripts.

  2_core/script4a-core.py               A2 county and year fixed effects; A5 event study; A6 Callaway-Sant'Anna, covariate-adjusted
  3_robustness/script4a-robustness.py   A1 state fixed effects; A5 with population trends and with log population as the outcome; A6 without covariates
  4_extensions/script4a-dairy-fsis.py   A4 large dairy x slaughterhouse

Each script writes its own rows under its own output-name tag; design_results() puts the rows of one table back together for the exhibits.
Method:  METHODS.md sections 1-2; standard errors clustered by state; the Callaway-Sant'Anna cell means come from estimators.py.
"""
import numpy as np
import pandas as pd
import pyfixest as pf
from scipy.stats import norm as _norm

from estimators import att_gt_table, base_period_covariates, bootstrap_resampler, clean as _clean
from packages import out_glob, tables_dir
from script4_treatment import CORE_TREATMENT_LABELS, CORE_TREATMENTS, COVARIATE_ORDER, OUTCOMES, SPEC_EXTRA_REGRESSORS, TREATMENTS

# D-16 / D-29: the step-8 set is the ONLY control set run. CONTROL_PRETREAT was
# dropped as a robustness arm on 2026-09-29 -- not on coverage grounds (on the
# headline sample it costs only 15% of rows) but because each of its ten extra
# members is excluded FOR CAUSE: two colliders, one measure break, one unusable
# series, one with no variation, and five that cannot be tested for pre-trends.
# Reporting a set that contains known colliders as a "robustness check" would
# imply the exclusions were arbitrary. They are not. See D-29.
CONTROLS_HEADLINE = COVARIATE_ORDER[:8]
CLEAN_HEAD = [_clean(c) for c in CONTROLS_HEADLINE]
CONTROL_SETS = {"step8 (pre-committed, D-16)": CONTROLS_HEADLINE}

N_BOOT = 300                              # cluster-bootstrap reps for A6
CS_SEED = 20260928                        # the same state draws for every outcome and for both arms of A6
LEADS, LAGS = 8, 8                        # event-study window (A5)
FE_SPECS = {"A1": ("state_fips + year", False), "A2": ("fips + year", True)}    # registry: (fixed effects, VIF on within-county data)

# Output-name tags that hold rows of the A1-A6 tables, in the order the scripts run.
DESIGN_TAGS = ("4a-designs", "4a-robustness", "4a-dairy-fsis")
_ROW_KEYS = ("registry", "model", "arm", "treatment_id", "outcome", "control_set", "agg_level", "event_time", "cohort", "year")


def design_results(stem, tags=DESIGN_TAGS):
    """All rows of one main-regression table (for example "A1_A2_treatment_grid"): the newest file of each script that writes part of it, or
    None when no script has written it. Files made before the scripts were split (up to 2026-12-23) hold every row under the first tag; a row
    found in two files is taken from the later script."""
    files = [out_glob(tables_dir, tag, f"*_{stem}.csv") for tag in tags]
    parts = [pd.read_csv(f[-1]) for f in files if f]
    if not parts:
        return None
    rows = pd.concat(parts, ignore_index=True)
    return rows.drop_duplicates([c for c in _ROW_KEYS if c in rows.columns], keep="last").reset_index(drop=True)


def grid_treatments(legacy=False):
    """The treatments of the A1/A2 grid: {id: (column, extra regressors, label)}. legacy: the 12 earlier definitions (--legacy-grid)."""
    if legacy:
        return TREATMENTS
    grid = {k: (v, SPEC_EXTRA_REGRESSORS.get(k, []), CORE_TREATMENT_LABELS[k]) for k, v in CORE_TREATMENTS.items()}
    # E2 (tr_e2_add_absorb) is NOT a core treatment, but the A2-vs-A6 comparison
    # requires it: it is the binary absorbing treatment that CS's cohort
    # definition implies. Added to the grid so the two estimators can be compared on
    # the SAME treatment. It is reported only in that comparison table.
    grid["E2"] = ("tr_e2_add_absorb", [], "First positive change in large dairy ops (absorbing)")
    return grid


# =============================================================================
# Helpers
# =============================================================================
def prep(df, cols):
    """Subset to `cols`, drop incomplete rows, return (frame, {orig: clean})."""
    cols = list(dict.fromkeys(cols))
    sub = df[cols].dropna().copy()
    return sub.rename(columns={c: _clean(c) for c in cols}), {c: _clean(c) for c in cols}


def variation(sub, tcol):
    """Counties whose treatment changes, and how many changes. This is what
    actually identifies a within-county coefficient."""
    n_units = sub["fips"].nunique()
    nun = sub.groupby("fips")[tcol].nunique()
    sw = nun[nun > 1].index
    if len(sw) == 0:
        return dict(n_counties=n_units, n_states=sub["state_fips"].nunique(),
                    n_switchers=0, n_transitions=0)
    e = sub[sub["fips"].isin(sw)].sort_values(["fips", "year"]).copy()
    e["_d"] = e.groupby("fips")[tcol].diff()
    return dict(n_counties=n_units, n_states=sub["state_fips"].nunique(),
                n_switchers=int(len(sw)), n_transitions=int((e["_d"].abs() > 0).sum()))


def rhs_vif(sub, rhs_cols, within=True):
    """VIF over the FULL right-hand side of THIS spec, not just the control block.

    Computed on WITHIN-TRANSFORMED data when `within`, because that is the
    variation a county+year FE regression actually uses. Raw-level VIF is the
    wrong diagnostic: collinearity among these controls is almost entirely
    cross-sectional and county FE removes it (children_in_poverty 9.10 raw ->
    1.13 within).

    n_zero_var counts regressors with NO within-county variation -- absorbed by
    the FE, contributing nothing. This is how the old C4 spec was caught
    conditioning on a county-constant variable.
    """
    W = sub[rhs_cols].astype(float).copy()
    if within:
        for c in rhs_cols:
            W[c] = (W[c] - sub.groupby("fips")[c].transform("mean")
                        - sub.groupby("year")[c].transform("mean") + sub[c].mean())
    zero_var = [c for c in rhs_cols if W[c].std() <= 1e-10]
    keep = [c for c in rhs_cols if c not in zero_var]
    if len(keep) < 2:
        return {"vif_max": np.nan, "vif_max_var": "", "vif_treat": np.nan,
                "n_zero_var": len(zero_var)}
    try:
        R = np.corrcoef(W[keep].values, rowvar=False)
        v = pd.Series(np.diag(np.linalg.pinv(R)), index=keep)
    except Exception:
        return {"vif_max": np.nan, "vif_max_var": "", "vif_treat": np.nan,
                "n_zero_var": len(zero_var)}
    return {"vif_max": float(v.max()), "vif_max_var": str(v.idxmax()),
            "vif_treat": float(v.get(rhs_cols[0], np.nan)), "n_zero_var": len(zero_var)}


def fit(sub, y, tcol, extra, controls_clean, fe, label):
    """One regression, three variance estimators. Returns a flat dict or None."""
    fml = f"{y} ~ " + " + ".join([tcol] + list(extra) + controls_clean) + f" | {fe}"
    if len(sub) < 200:
        return None
    out = {}
    try:
        for key, vc in [("state", {"CRV1": "state_fips"}),
                        ("county", {"CRV1": "fips"}),
                        ("hetero", "hetero")]:
            m = pf.feols(fml, data=sub, vcov=vc)
            t = m.tidy()
            if tcol not in t.index:
                return None
            r = t.loc[tcol]
            out[f"se_{key}"] = float(r["Std. Error"])
            out[f"p_{key}"]  = float(r["Pr(>|t|)"])
            if key == "state":
                out["beta"] = float(r["Estimate"])
                out["N"] = int(m._N)
                out["r2_within"] = float(getattr(m, "_r2_within", np.nan))
                for x in extra:
                    if x in t.index:
                        out[f"cond_{x}_beta"] = float(t.loc[x, "Estimate"])
                        out[f"cond_{x}_se"]   = float(t.loc[x, "Std. Error"])
                        out[f"cond_{x}_p"]    = float(t.loc[x, "Pr(>|t|)"])
    except Exception as e:
        print(f"      [{label}] failed: {type(e).__name__}: {e}")
        return None
    out["ci_lo"] = out["beta"] - 1.96 * out["se_state"]
    out["ci_hi"] = out["beta"] + 1.96 * out["se_state"]
    return out


# =============================================================================
# A1 and A2 : the treatment grid under one fixed-effects structure
# =============================================================================
def treatment_grid(df, registry, treatments):
    """Every treatment x outcome regression of A1 or A2. Returns (coefficient rows, VIF rows)."""
    fe, within = FE_SPECS[registry]
    grid_rows, vif_rows = [], []
    for tid, spec in treatments.items():
        tcol, extra, tlabel = spec
        for okey, ocol in OUTCOMES.items():
            for cs_label, controls in CONTROL_SETS.items():
                need = ["fips", "year", "state_fips", ocol, tcol] + list(extra) + controls
                sub, mp = prep(df, need)
                if len(sub) < 200:
                    continue
                cc = [mp[c] for c in controls]
                var = variation(sub, mp[tcol])
                r = fit(sub, mp[ocol], mp[tcol], [mp[x] for x in extra], cc, fe, f"{registry}|{tid}|{okey}|{cs_label}")
                if not r:
                    continue
                vif = rhs_vif(sub, [mp[tcol]] + [mp[x] for x in extra] + cc, within=within)
                grid_rows.append({"registry": registry, "treatment_id": tid, "treatment": tlabel,
                                  "outcome": okey, "control_set": cs_label, **r, **var, **vif})
                vif_rows.append({"model": registry, "treatment_id": tid, "outcome": okey,
                                 "control_set": cs_label, "within": within, **vif})
        print(f"  {tid} done")
    return pd.DataFrame(grid_rows), vif_rows


# =============================================================================
# A5 : TWFE event study around the first positive change   (was A7)
# =============================================================================
# Leads/lags relative to the county's first positive change in large-dairy ops,
# omitted category t_rel = -1. Control group = never-treated pooled with
# not-yet-treated (the standard TWFE event study). 95% CI throughout.
#
# READ THE PRE-TREND COEFFICIENTS BEFORE THE POST ONES. Treatment timing carries
# up to 5 years of measurement error (ag census every 5 years, forward-filled),
# so leads close to zero are partly contaminated by already-treated periods.
#
# This estimator inherits the forbidden-comparison problem that A6 exists to fix.
# Read the two together, never A5 alone.
def run_event_study(df, ycol, ylabel, controls, registry, extra_terms="", extra_cols=()):
    """TWFE event study around the first positive change. Returns rows."""
    rows = []
    need = ["fips", "year", "state_fips", ycol, "t_rel"] + list(controls) + list(extra_cols)
    sub = df[list(dict.fromkeys(need))].copy()
    sub["ev"] = sub["t_rel"].clip(-LEADS, LAGS)
    # never-treated (t_rel NaN) are pooled into the omitted category so pyfixest
    # KEEPS them as the comparison group instead of dropping them.
    sub.loc[sub["t_rel"].isna(), "ev"] = -1
    sub = sub.drop(columns=["t_rel"]).dropna()
    sub = sub.rename(columns={c: _clean(c) for c in sub.columns})
    if len(sub) < 500:
        return rows, None
    cc = [_clean(c) for c in controls]
    rhs = " + ".join(["i(ev, ref=-1)"] + cc) + extra_terms
    fml = f"{_clean(ycol)} ~ {rhs} | fips + year"
    try:
        m = pf.feols(fml, data=sub, vcov={"CRV1": "state_fips"})
        t = m.tidy()
    except Exception as e:
        print(f"  [{registry}|{ylabel}] event study failed: {type(e).__name__}: {e}")
        return rows, None
    for idx, r in t.iterrows():
        if not str(idx).startswith("ev::"):
            continue
        try:
            e = int(float(str(idx).split("::")[1]))
        except (ValueError, IndexError):
            continue
        b, se = float(r["Estimate"]), float(r["Std. Error"])
        rows.append({"registry": registry, "outcome": ylabel, "event_time": e,
                     "beta": b, "se_state": se, "p_state": float(r["Pr(>|t|)"]),
                     "ci_lo": b - 1.96 * se, "ci_hi": b + 1.96 * se, "N": int(m._N)})
    pre = [x for x in rows if x["event_time"] < -1]
    nsig = sum(1 for x in pre if x["p_state"] < 0.05)
    print(f"  {registry:12s} {ylabel:26s} pre-period coefs={len(pre):2d}  significant={nsig}  "
          f"{'PRE-TREND CONCERN' if nsig else 'pre-trend flat'}")
    return rows, sub


# =============================================================================
# A6 : CALLAWAY-SANT'ANNA STAGGERED DiD   (was A18)
# =============================================================================
# WHY THIS EXISTS. A2/A5 are two-way FE estimators. Under staggered adoption with
# heterogeneous effects, TWFE is a variance-weighted average of 2x2 DiDs in which
# ALREADY-TREATED units serve as controls for later-treated ones. Those
# "forbidden comparisons" can carry NEGATIVE weights, so the TWFE coefficient
# need not lie inside the range of the true county-level effects. CS removes them
# by construction.
#
# ESTIMATOR, written out rather than called from a package (no `differences` or
# `csdid` installed, and an explicit implementation is reviewable):
#
#   For cohort g (first positive change) and calendar year t, base period g-1:
#       ATT(g,t) = E[Y_t - Y_{g-1} | G = g]  -  E[Y_t - Y_{g-1} | control]
#   Control = NOT-YET-TREATED at t (cohort > t) plus NEVER-TREATED. No unit that
#   is already treated at t is ever used as a control.
#
#   ATT(e) for event time e = t - g is the cohort-size-weighted mean of
#   ATT(g, g+e). Overall ATT is the cohort-size-weighted mean of post ATT(g,t).
#
# INFERENCE: nonparametric cluster bootstrap resampling STATES with replacement
# (300 reps), matching the state-clustered SEs of A1, A2 and A5.
#
# TWO ARMS, one per call (the core script runs the adjusted arm, the robustness script the other):
#   unconditional       ATT(g,t) is a raw difference of long differences.
#                       Parallel trends assumed UNCONDITIONALLY -- a STRONGER
#                       assumption than A2 makes, since A2 conditions on X.
#   covariate-adjusted  outcome-regression adjustment using the step-8 set
#                       measured at base period g-1. Parallel trends assumed
#                       CONDITIONAL on X, matching A2.
# The headline TWFE-vs-CS table uses the adjusted arm, so the comparison isolates
# the ESTIMATOR rather than confounding it with the conditioning set. Both arms
# share the same cells and, through CS_SEED, the same bootstrap draws.
#
# A doubly-robust version would additionally need a propensity model fitted
# inside each (g,t) cell; the cells are too thin for that and it is not attempted.
# Cells too thin even for the outcome regression fall back to the unconditional
# estimate and are counted in n_fallback_cells -- check that column before
# describing an aggregate as "adjusted".
def callaway_santanna(df, arm, n_boot=N_BOOT):
    """One arm of A6 ("unconditional" or "covariate-adjusted") for every outcome. Returns (ATT(g,t) rows, aggregated rows)."""
    use_cov = {"unconditional": False, "covariate-adjusted": True}[arm]
    cohorts = sorted(df.loc[df["cohort"].notna(), "cohort"].unique())
    x_cs = [c for c in CONTROLS_HEADLINE if c in df.columns]
    print(f"  cohorts: {[int(c) for c in cohorts]}")
    print("  control group: not-yet-treated (cohort > t) + never-treated")
    print(f"  inference: {n_boot}-rep cluster bootstrap over states")
    print(f"  covariates: {f'the step-8 set ({len(x_cs)} vars) at the earlier of year t and base period g-1 (D-44)' if use_cov else 'none (unconditional parallel trends)'}\n")
    print(f"  {'outcome':26s} {'ATT':>11s}  {'se':>8s} {'cells':>6s} {'fallback':>9s}")
    cs_rows, csagg_rows = [], []
    for okey, ocol in OUTCOMES.items():
        d = df[["fips", "year", "state_fips", "cohort", ocol] + x_cs].dropna(subset=[ocol])
        if d.empty:
            continue
        wide      = d.pivot_table(index="fips", columns="year", values=ocol, aggfunc="first")
        cohort_of = d.groupby("fips")["cohort"].first()
        state_of  = d.groupby("fips")["state_fips"].first()
        years     = sorted(d["year"].unique())
        Xbase     = base_period_covariates(d, cohorts, x_cs)

        states   = state_of.dropna().unique()
        by_state = {s: state_of.index[state_of == s] for s in states}
        pt = att_gt_table(wide, cohort_of, cohorts, years, Xbase=Xbase, use_cov=use_cov)
        if not pt:
            continue
        keys = [(r["cohort"], r["year"]) for r in pt]
        boot, boot_overall = {k: [] for k in keys}, []
        boot_e = {}                                  # event-time aggregates per draw
        rng = np.random.default_rng(CS_SEED)          # same draws for both arms
        resample = bootstrap_resampler(wide, cohort_of, Xbase)
        for _b in range(n_boot):
            draw   = rng.choice(states, size=len(states), replace=True)
            wide_b, cohort_b, Xbase_b = resample(np.concatenate([by_state[s].values for s in draw]))   # repeated states kept (D-93)
            pb = att_gt_table(wide_b, cohort_b, cohorts, years, Xbase=Xbase_b, use_cov=use_cov)
            m = {(r["cohort"], r["year"]): r["att"] for r in pb}
            for k in keys:
                if k in m:
                    boot[k].append(m[k])
            # event-time aggregate computed INSIDE the draw, with the same
            # cohort-size weights as the point estimate, so its SE is the
            # bootstrap SD of the aggregate itself (added 2026-10-12)
            _pbd = pd.DataFrame(pb)
            if len(_pbd):
                for _e, _g in _pbd.groupby("event_time"):
                    boot_e.setdefault(int(_e), []).append(
                        float(np.average(_g["att"], weights=_g["n_treated"].astype(float))))
            post_b = [r for r in pb if r["event_time"] >= 0]
            if post_b:
                w = np.array([r["n_treated"] for r in post_b], float)
                boot_overall.append(float(np.average([r["att"] for r in post_b], weights=w)))

        for r in pt:
            b  = boot[(r["cohort"], r["year"])]
            se = float(np.std(b, ddof=1)) if len(b) > 10 else np.nan
            cs_rows.append({"registry": "A6", "arm": arm, "outcome": okey, **r,
                            "se_state": se,
                            "ci_lo": r["att"] - 1.96 * se, "ci_hi": r["att"] + 1.96 * se,
                            "p_state": float(2 * (1 - _norm.cdf(abs(r["att"] / se))))
                            if se and se > 0 else np.nan})

        pdf = pd.DataFrame(pt)
        for e, grp in pdf.groupby("event_time"):
            w = grp["n_treated"].astype(float)
            att_e = float(np.average(grp["att"], weights=w))
            be = boot_e.get(int(e), [])
            se_e = float(np.std(be, ddof=1)) if len(be) > 10 else np.nan
            csagg_rows.append({"registry": "A6", "arm": arm, "outcome": okey,
                               "agg_level": "event_time", "event_time": int(e),
                               "att": att_e, "se_state": se_e,
                               "ci_lo": att_e - 1.96 * se_e, "ci_hi": att_e + 1.96 * se_e,
                               "p_state": (float(2 * (1 - _norm.cdf(abs(att_e / se_e))))
                                           if se_e and se_e > 0 else np.nan),
                               "n_cohorts": int(grp["cohort"].nunique()),
                               "n_treated": int(grp["n_treated"].sum())})
        post = pdf[pdf.event_time >= 0]
        if len(post):
            overall = float(np.average(post["att"], weights=post["n_treated"].astype(float)))
            se_o = float(np.std(boot_overall, ddof=1)) if len(boot_overall) > 10 else np.nan
            nfb  = int(pdf.get("fallback", pd.Series(0, index=pdf.index)).sum())
            csagg_rows.append({"registry": "A6", "arm": arm, "outcome": okey,
                               "agg_level": "overall_ATT",
                               "event_time": np.nan, "att": overall, "se_state": se_o,
                               "ci_lo": overall - 1.96 * se_o, "ci_hi": overall + 1.96 * se_o,
                               "n_cohorts": int(post["cohort"].nunique()),
                               "n_treated": int(post["n_treated"].sum()),
                               "n_fallback_cells": nfb})
            star = "*" if (se_o and abs(overall) > 1.96 * se_o) else " "
            print(f"  {okey:26s} {overall:+11.4f}{star} {se_o:8.4f} {len(pdf):6d} {nfb:9d}")
    return pd.DataFrame(cs_rows), pd.DataFrame(csagg_rows)


def print_vif_summary(vif_rows):
    """Printed summary of a VIF audit: one line per model."""
    va = pd.DataFrame(vif_rows)
    print("\n" + "=" * 78)
    print("VIF AUDIT -- per model, on the actual design matrix")
    print("=" * 78)
    if va.empty:
        return
    summ = (va.groupby("model")
              .agg(specs=("vif_max", "size"), transform=("within", "first"),
                   vif_max=("vif_max", "max"), vif_median=("vif_max", "median"),
                   over10=("vif_max", lambda s: int((s > 10).sum())),
                   absorbed=("n_zero_var", "sum"))
              .reset_index())
    summ["transform"] = np.where(summ["transform"], "within", "raw levels")
    print(summ.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\n  TOTAL specs audited: {len(va):,}   max VIF anywhere: {va.vif_max.max():.2f}"
          f"  on {va.loc[va.vif_max.idxmax(),'vif_max_var']}")
    print(f"  specs above 10 (the usual rule of thumb): {int((va.vif_max > 10).sum())}")
    print(f"  regressors absorbed by the FE (zero within-variance): {int(va.n_zero_var.sum())}")
    print("\n  A6 has no VIF: Callaway-Sant'Anna estimates cell means, not a regression.")
