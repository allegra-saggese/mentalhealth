#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script4k-fsis-large-plants.py -- FSIS large-plant event studies, one script (D-63 to D-66; replaces script4k, 4l, 4m, 4n).

A county has a large plant in a year when an FSIS establishment there has size category 4 or 5 in the chosen ACTIVITY (--activity slaughter|processing):
large slaughter = n_size_slaughter_4/5_fsis > 0, large processing = n_size_processing_4/5_fsis > 0. The two are never mixed. 2017-2023 only.
Sections (--only; default = all, in this order; each writes its own tagged result files):
  entry-exit      (was 4k, D-63) entry: counties with no large plant in 2017, treated from the first year one appears; exit: counties with a large
                  plant in 2017, treated from the first year without one. Callaway-Sant'Anna (state bootstrap) and TWFE, event time, COVID-cohort
                  sensitivity, reversal check.                                          -> <date>_4k-fsis-large-<activity>_{overall,event_time,reversal}.csv
  zone            (was 4l, D-64) entry at the commuting-zone level: A all counties of an at-risk zone, B non-host counties only; TWFE adds a
                  zone-clustered p.                                                     -> <date>_4l-fsis-cz-<activity>_{overall,event_time}.csv
  closure-control (was 4n, D-66) closure as its own control (ClosePost) in the county and zone entry designs; TWFE and imputation (did2s).
                                                                  -> <date>_4n-fsis-ctrl-<activity>_{overall,event_time}.csv
Reads:  panel via designs.load_designs(); Data/merged/*_panel_fsis.csv (latest); control set from script4_treatment; county-to-zone crosswalk (script4g-spillovers)
Run:    PYTHONHASHSEED=0 python3 script4k-fsis-large-plants.py [--only entry-exit zone closure-control] [--activity slaughter|processing] [--quick]
        (about 45 minutes in all; --quick = first outcome, 20 bootstrap draws)
Limits: see D-63 to D-66 (window 2017-2023, COVID, short pre-periods; rural panel only; closure control is post-treatment if entry causes closures).
"""
import warnings; warnings.filterwarnings("ignore")
import argparse
import importlib.util
import os
from datetime import date

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy.stats import norm

from designs import load_designs, usable_sample, FSIS_WINDOW
from estimators import run_cs, joint_wald, did2s_estimates
from functions import latest_file_glob
from packages import db_data, out_file, tables_dir
from script4_treatment import OUTCOMES, COVARIATE_ORDER

TODAY = date.today().strftime("%Y-%m-%d")
HERE = os.path.dirname(os.path.abspath(__file__))
CONTROLS = COVARIATE_ORDER[:8]
XCOLS = [f"x{i + 1}" for i in range(len(CONTROLS))]
CS_SEED = 20260928
CLOSE = None                               # county-year closure events, set by section closure-control
ACTIVITY = "slaughter"
BUCKETS = ["n_size_slaughter_4_fsis", "n_size_slaughter_5_fsis"]
TAG = "4k-fsis-large-slaughter"


def set_activity(activity):
    """Choose which activity defines a large plant: size category 4 or 5 of slaughter, or of processing (never combined). 4m and 4n call this too."""
    global ACTIVITY, BUCKETS, TAG
    assert activity in ("slaughter", "processing"), activity
    ACTIVITY = activity
    BUCKETS = [f"n_size_{activity}_4_fsis", f"n_size_{activity}_5_fsis"]
    TAG = f"4k-fsis-large-{activity}"


COVID_COHORTS = (2020, 2021)


def _load(name):
    """Import a sibling script by file name (script4g-spillovers, for the county-to-zone crosswalk)."""
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod




def build_panel(df):
    """Panel with L = 1 if the county-year has a large FSIS plant in ACTIVITY (size category 4 or 5), 0 if not (0 also for counties absent from the FSIS panel), NaN outside 2017-2023."""
    fp = latest_file_glob(os.path.join(db_data, "merged"), "*_panel_fsis.csv")
    f = pd.read_csv(fp, low_memory=False, usecols=["fips", "year"] + BUCKETS)
    f["fips"] = f["fips"].astype(str).str.zfill(5)
    d = df.drop(columns=BUCKETS, errors="ignore").merge(f, on=["fips", "year"], how="left").sort_values(["fips", "year"]).reset_index(drop=True)
    inwin = d.year.between(*FSIS_WINDOW)
    d["L"] = np.where(inwin, (d[BUCKETS].fillna(0).sum(axis=1) > 0).astype(float), np.nan)
    return d


def designs_from(d):
    """Entry and exit designs as {name: DataFrame with cohort and absorbing treatment}. Events are first changes after the first window year."""
    w = d[d.year.between(*FSIS_WINDOW)]
    L = w.pivot(index="fips", columns="year", values="L")
    y0 = FSIS_WINDOW[0]
    out = {}
    for name, start, change in (("entry", 0, 1), ("exit", 1, 0)):
        keep = L.index[L[y0] == start]
        ev = L.loc[keep].drop(columns=y0).eq(change)
        cohort = ev.idxmax(axis=1).where(ev.any(axis=1))
        z = d[d.fips.isin(keep) & d.year.between(*FSIS_WINDOW)].copy()
        z["cohort"] = z.fips.map(cohort)
        z["D"] = (z.cohort.notna() & (z.year >= z.cohort)).astype(float)
        out[name] = z
        print(f"  {name}: {len(keep):,} counties at risk, {int(cohort.notna().sum())} events; cohorts {cohort.value_counts().sort_index().to_dict()}")
    return out


def estimate(z, ocol, n_boot):
    d = usable_sample(z, ocol, "D", "cohort", CONTROLS)
    treated = d[d.cohort.notna()]
    if treated.fips.nunique() < 10:
        return None
    m = pf.feols("y ~ D + " + " + ".join(XCOLS) + " | fips + year", data=d, vcov={"CRV1": "state_fips"})
    t = m.tidy().loc["D"]
    _, agg = run_cs(d, "y", "cohort", XCOLS, n_boot=n_boot, seed=CS_SEED)
    if agg.empty or "agg_level" not in agg:
        return None                                   # run_cs found no estimable cohort in this sample
    ov = agg[agg.agg_level == "overall_ATT"].iloc[0]
    ev = agg[(agg.agg_level == "event_time")].copy()
    ev["p"] = 2 * norm.sf((ev.att / ev.se_state).abs())
    pre = ev[ev.event_time <= -2]
    base = dict(n_obs=len(d), counties=int(d.fips.nunique()), treated_counties=int(treated.fips.nunique()),
                cohorts=",".join(str(int(c)) for c in sorted(treated.cohort.unique())))
    res = [dict(**base, estimator="TWFE", estimate=float(t["Estimate"]), se=float(t["Std. Error"]), p=float(t["Pr(>|t|)"])),
           dict(**base, estimator="Callaway-Sant'Anna", estimate=float(ov.att), se=float(ov.se_state),
                p=float(2 * norm.sf(abs(ov.att / ov.se_state))), pre_periods=len(pre), pre_sig_5pct=int((pre.p < 0.05).sum()))]
    return res, ev


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    out = np.empty_like(adj)
    out[o] = adj
    return out


def zone_designs(d):
    """{version: panel with cohort and absorbing D}; zones at risk have no large plant in any panel county in the first window year."""
    y0 = FSIS_WINDOW[0]
    w = d[d.year.between(*FSIS_WINDOW)]
    Z = w.groupby(["cz", "year"]).L.max().unstack()
    risk = Z.index[Z[y0] == 0]
    ev = Z.loc[risk].drop(columns=y0).eq(1)
    cohort = ev.idxmax(axis=1).where(ev.any(axis=1))
    host = set(w.loc[w.L == 1, "fips"])
    base = d[d.cz.isin(risk) & d.year.between(*FSIS_WINDOW)].copy()
    base["cohort"] = base.cz.map(cohort)
    base["D"] = (base.cohort.notna() & (base.year >= base.cohort)).astype(float)
    out = {"A all counties in zone": base, "B non-host counties only": base[~base.fips.isin(host)].copy()}
    print(f"  zones at risk {len(risk):,}; entering zones {int(cohort.notna().sum())}; cohorts {cohort.value_counts().sort_index().to_dict()}")
    for k, z in out.items():
        print(f"  {k}: {z.fips.nunique():,} counties, {z.loc[z.cohort.notna(), 'fips'].nunique():,} treated, "
              f"{z.loc[z.cohort.notna(), 'cz'].nunique()} treated zones, {z.loc[z.cohort.isna(), 'cz'].nunique()} never-treated zones")
    return out


def closure_events(buckets):
    """County-year closure event: the FSIS establishment count falls over the previous year, or the large-plant indicator goes 1 -> 0 (2018-2023)."""
    fp = latest_file_glob(os.path.join(db_data, "merged"), "*_panel_fsis.csv")
    f = pd.read_csv(fp, low_memory=False, usecols=["fips", "year", "n_sites_fsis"] + buckets)
    f["fips"] = f["fips"].astype(str).str.zfill(5)
    f = f[f.year.between(*FSIS_WINDOW)]
    U = f.pivot_table(index="fips", columns="year", values="n_sites_fsis", aggfunc="first").fillna(0)
    Lg = (f.assign(L=f[buckets].fillna(0).sum(axis=1)).pivot_table(index="fips", columns="year", values="L", aggfunc="sum").fillna(0) > 0).astype(int)
    ev = ((U.diff(axis=1) < 0) | (Lg.diff(axis=1) < 0)).iloc[:, 1:].astype(int)
    return ev.stack().rename("close_event").reset_index()          # fips, year, close_event


def add_close_post(z, level):
    """ClosePost for the sample z: absorbing indicator of the unit's first closure (unit = county or commuting zone)."""
    key = "fips" if level == "county" else "cz"
    ev = z[["fips", "year"]].merge(CLOSE, on=["fips", "year"], how="left").fillna({"close_event": 0})
    if level == "zone":
        ev["cz"] = ev.fips.map(dict(zip(z.fips, z.cz)))
    g = ev.groupby([key, "year"]).close_event.max().groupby(level=0).cummax().rename("ClosePost").reset_index()
    out = z.merge(g, on=[key, "year"], how="left")
    out["ClosePost"] = out["ClosePost"].fillna(0.0)
    return out


def run_one(z, ocol, controls, xcols_label):
    """TWFE and imputation overall (+ imputation event time) on the usable sample with the given control list; returns rows and event frame."""
    d = usable_sample(z, ocol, "D", "cohort", controls)
    xcols = [f"x{i + 1}" for i in range(len(controls))]
    treated = d[d.cohort.notna()]
    if treated.fips.nunique() < 10:
        return None
    base = dict(spec=xcols_label, n_obs=len(d), counties=int(d.fips.nunique()), treated_counties=int(treated.fips.nunique()))
    m = pf.feols("y ~ D + " + " + ".join(xcols) + " | fips + year", data=d, vcov={"CRV1": "state_fips"})
    t = m.tidy().loc["D"]
    rows = [dict(**base, estimator="TWFE", estimate=float(t["Estimate"]), se=float(t["Std. Error"]), p=float(t["Pr(>|t|)"]))]
    n_close = None
    if "ClosePost" in [c for c in controls]:
        k = controls.index("ClosePost") + 1
        tc = m.tidy().loc[f"x{k}"]
        rows[0]["closure_coef"], rows[0]["closure_p"] = float(tc["Estimate"]), float(tc["Pr(>|t|)"])
    ev = None
    try:
        keep = d.groupby("fips").apply(lambda g: int((g.D == 0).sum()) >= 2)
        dd = d[d.fips.isin(keep.index[keep])]
        e = did2s_estimates(dd, "y", "D", controls=xcols, clip=6)
        ov = e[e.kind == "overall"].iloc[0]
        rows.append(dict(**base, estimator="Imputation (did2s)", estimate=float(ov.est), se=float(ov.se), p=float(ov.p)))
        ev = e[e.kind == "event"].copy()
    except Exception as exc:                                    # a failing imputation fit is reported, not skipped silently
        rows.append(dict(**base, estimator="Imputation (did2s)", estimate=np.nan, se=np.nan, p=np.nan, error=f"{type(exc).__name__}: {str(exc)[:120]}"))
    return rows, ev




# ---------------------------------------------------------------------------------------------------------------------
# Sections (the bodies of the former main() of script4k, 4l, 4m, 4n)
# ---------------------------------------------------------------------------------------------------------------------
def section_entry_exit(args):
    n_boot = 20 if args.quick else 300
    df, _designs, _p, _c = load_designs()
    d = build_panel(df)
    designs = designs_from(d)
    rows, evs = [], []
    for dname, z0 in designs.items():
        for sens, z in (("baseline", z0), ("drop cohorts 2020-21", z0[~z0.cohort.isin(COVID_COHORTS)])):
            for okey, ocol in list(OUTCOMES.items())[: 1 if args.quick else None]:
                r = estimate(z, ocol, n_boot)
                if r is None:
                    print(f"  {dname} {sens} {okey}: too few treated counties or no estimable cohort, skipped"); continue
                res, ev = r
                for x in res:
                    rows.append(dict(design=dname, sensitivity=sens, outcome=okey, **x))
                ev.insert(0, "outcome", okey); ev.insert(0, "sensitivity", sens); ev.insert(0, "design", dname)
                evs.append(ev)
                cs = res[1]
                print(f"  {dname:5s} {sens:22s} {okey:26s} CS {cs['estimate']:+9.3f} ({cs['se']:.3f}) p {cs['p']:.3f}  TWFE {res[0]['estimate']:+9.3f}  "
                      f"treated {cs['treated_counties']:3d}  pre-sig {cs['pre_sig_5pct']}/{cs['pre_periods']}")
    if not rows:
        print("  no design produced an estimate (every cohort has fewer than 10 treated counties); no result file written"); return
    t = pd.DataFrame(rows)
    t["p_holm_7_outcomes"] = np.nan
    for _, g in t.groupby(["design", "sensitivity", "estimator"]):
        t.loc[g.index, "p_holm_7_outcomes"] = holm(g.p.values)
    t.to_csv(out_file(tables_dir, TAG, f"{TODAY}_overall.csv"), index=False)
    pd.concat(evs, ignore_index=True).to_csv(out_file(tables_dir, TAG, f"{TODAY}_event_time.csv"), index=False)
    # reversal check (rule fixed in D-63): opposite signs and the exit 95% CI contains minus the entry estimate
    rv = []
    for (sens, okey), g in t[t.estimator == "Callaway-Sant'Anna"].groupby(["sensitivity", "outcome"]):
        if set(g.design) == {"entry", "exit"}:
            a, b = g[g.design == "entry"].iloc[0], g[g.design == "exit"].iloc[0]
            ok = (bool(np.sign(a.estimate) != np.sign(b.estimate) and abs(b.estimate + a.estimate) <= 1.96 * b.se)
                  if np.isfinite(b.se) else "not assessable (exit standard error missing)")
            rv.append(dict(sensitivity=sens, outcome=okey, entry=a.estimate, entry_se=a.se, exit=b.estimate, exit_se=b.se, reversal_consistent=ok))
    pd.DataFrame(rv).to_csv(out_file(tables_dir, TAG, f"{TODAY}_reversal.csv"), index=False)
    pd.set_option("display.width", 220)
    print("\nreversal check:"); print(pd.DataFrame(rv).round(3).to_string(index=False))


def section_zone(args):
    tag = f"4l-fsis-cz-{ACTIVITY}"
    n_boot = 20 if args.quick else 300
    g = _load("script4g-spillovers")
    df, _designs, _p, _c = load_designs()
    d = build_panel(df)
    cz = g.load_cz()
    if cz is None:
        raise SystemExit("no commuting-zone crosswalk found (Data/raw/cz or Data/clean/cz)")
    d = d.merge(cz, on="fips", how="left")
    miss = d.loc[d.cz.isna(), "fips"].nunique()
    print(f"  {miss} of {d.fips.nunique():,} panel counties have no commuting-zone match and are left out")
    d = d[d.cz.notna()]
    designs = zone_designs(d)
    rows, evs = [], []
    for vname, z0 in designs.items():
        for sens, z in (("baseline", z0), ("drop cohorts 2020-21", z0[~z0.cohort.isin(COVID_COHORTS)])):
            cz_of = dict(zip(z.fips.astype(int), z.cz))
            for okey, ocol in list(OUTCOMES.items())[: 1 if args.quick else None]:
                r = estimate(z, ocol, n_boot)
                if r is None:
                    print(f"  {vname} {sens} {okey}: too few treated counties or no estimable cohort, skipped"); continue
                res, ev = r
                u = usable_sample(z, ocol, "D", "cohort", CONTROLS)
                u["cz"] = u.fips.map(cz_of)
                m = pf.feols("y ~ D + " + " + ".join(XCOLS) + " | fips + year", data=u, vcov={"CRV1": "cz"})
                res[0]["p_zone_cluster"] = float(m.tidy().loc["D", "Pr(>|t|)"])
                res[0]["zone_clusters"] = int(u.cz.nunique())
                for x in res:
                    rows.append(dict(version=vname, sensitivity=sens, outcome=okey, **x))
                ev.insert(0, "outcome", okey); ev.insert(0, "sensitivity", sens); ev.insert(0, "version", vname)
                evs.append(ev)
                cs = res[1]
                print(f"  {vname[:1]} {sens:22s} {okey:26s} CS {cs['estimate']:+9.3f} ({cs['se']:.3f}) p {cs['p']:.3f}  TWFE {res[0]['estimate']:+9.3f} "
                      f"(p_state {res[0]['p']:.3f}, p_zone {res[0]['p_zone_cluster']:.3f})  treated {cs['treated_counties']:3d}  pre-sig {cs['pre_sig_5pct']}/{cs['pre_periods']}")
    if not rows:
        print("  no design produced an estimate (every cohort has fewer than 10 treated counties); no result file written"); return
    t = pd.DataFrame(rows)
    t["p_holm_7_outcomes"] = np.nan
    for _, gp in t.groupby(["version", "sensitivity", "estimator"]):
        t.loc[gp.index, "p_holm_7_outcomes"] = holm(gp.p.values)
    t.to_csv(out_file(tables_dir, tag, f"{TODAY}_overall.csv"), index=False)
    pd.concat(evs, ignore_index=True).to_csv(out_file(tables_dir, tag, f"{TODAY}_event_time.csv"), index=False)


def section_closure_control(args):
    global CLOSE
    tag = f"4n-fsis-ctrl-{ACTIVITY}"
    n_out = 1 if args.quick else None
    g = _load("script4g-spillovers")
    df, _designs, _p, _c = load_designs()
    CLOSE = closure_events(BUCKETS)
    d = build_panel(df).merge(g.load_cz(), on="fips", how="left")
    versions = {"county entry": ("county", designs_from(d)["entry"])}
    for name, z in zone_designs(d[d.cz.notna()]).items():
        versions[f"zone {name}"] = ("zone", z)
    rows, evs = [], []
    for vname, (level, z0) in versions.items():
        z = add_close_post(z0, level)
        print(f"  {vname}: {z.fips.nunique():,} counties, {z.loc[z.cohort.notna(), 'fips'].nunique()} treated; units with a closure: "
              f"{int(z.groupby('fips' if level == 'county' else 'cz').ClosePost.max().sum())}")
        for okey, ocol in list(OUTCOMES.items())[:n_out]:
            for spec, controls in (("with ClosePost", CONTROLS + ["ClosePost"]), ("without ClosePost", CONTROLS)):
                r = run_one(z, ocol, controls, spec)
                if r is None:
                    print(f"  {vname} {okey} {spec}: too few treated counties, skipped"); continue
                res, ev = r
                for x in res:
                    rows.append(dict(version=vname, outcome=okey, **x))
                if ev is not None:
                    ev.insert(0, "spec", spec); ev.insert(0, "outcome", okey); ev.insert(0, "version", vname)
                    evs.append(ev)
                a = {x["estimator"]: x for x in res}
                print(f"  {vname:24s} {okey:26s} {spec:18s} TWFE {a['TWFE']['estimate']:+9.3f} (p {a['TWFE']['p']:.3f})  "
                      f"imputation {a['Imputation (did2s)']['estimate']:+9.3f} (p {a['Imputation (did2s)']['p']:.3f})")
    t = pd.DataFrame(rows)
    t["p_holm_7_outcomes"] = np.nan
    for _, gp in t.dropna(subset=["p"]).groupby(["version", "spec", "estimator"]):
        t.loc[gp.index, "p_holm_7_outcomes"] = holm(gp.p.values)
    t.to_csv(out_file(tables_dir, tag, f"{TODAY}_overall.csv"), index=False)
    if evs:
        e = pd.concat(evs, ignore_index=True)
        e.to_csv(out_file(tables_dir, tag, f"{TODAY}_event_time.csv"), index=False)


SECTIONS = {"entry-exit": section_entry_exit, "zone": section_zone, "closure-control": section_closure_control}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--only", nargs="+", choices=list(SECTIONS), help="run only these sections, in the order given")
    ap.add_argument("--quick", action="store_true", help="first outcome only, 20 bootstrap draws")
    ap.add_argument("--activity", choices=["slaughter", "processing"], default="slaughter", help="activity whose size category 4-5 defines a large plant")
    args = ap.parse_args()
    set_activity(args.activity)
    for name in (args.only or list(SECTIONS)):
        print(f"\n{'=' * 78}\nscript4k-fsis-large-plants: section {name} (activity {ACTIVITY})\n{'=' * 78}", flush=True)
        SECTIONS[name](args)


if __name__ == "__main__":
    main()
