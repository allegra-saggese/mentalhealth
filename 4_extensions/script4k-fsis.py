#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script4k-fsis.py -- slaughterhouses (FSIS sites that slaughter) and the outcomes: every FSIS estimate in one script (D-84).

Treatment: S_it = 1 if county i has at least one FSIS site that slaughters in year t (designs.fsis_designs, column tr_e1_lg_bin), 2010-2023;
0 for a county with no listed site; a site of unknown activity (2010-2016) counts as slaughter. No entry or exit designs.
Sections (--only; default = all):
  presence   TWFE  y_it = a_i + l_t + b S_it + X_it'g + e_it   (county and year fixed effects, the control set of 8, SEs clustered by state),
             each of the 7 outcomes over its available years inside 2010-2023; Holm over the 7 outcomes.   -> <date>_4k-fsis_presence_twfe.csv
  compare    year effects only: y_it = l_t + c S_it + X_it'g + e_it (no county effects; SEs clustered by state). c is the average gap
             between counties with and without a slaughter site in the same year, after the controls: a comparison, not a causal effect.
             Same samples and Holm family as presence.                                                    -> <date>_4k-fsis_compare_yearfe.csv
  statefe    state and year effects: y_it = a_s + l_t + c S_it + X_it'g + e_it (counties with and without a site in the same state
             and year; SEs clustered by state). Same samples as presence.                                 -> <date>_4k-fsis_statefe.csv
  spatial    statefe with spatial checks (D-58 settings): (A) Conley SEs at 100/250/500 km; (B) donut, no-plant counties within 50 or
             100 km of a plant county dropped; (C) spatial lag of the treatment, + q WS_it, WS = share of counties within 100 km with a
             plant. Plants are counted in every U.S. county (urban too), from the clean FSIS county-year file.  -> <date>_4k-fsis_spatial.csv
  sdm        spatial Durbin model, state and year effects: y_it = rho (Wy)_it + b S_it + q (WS)_it + X_it'g + a_s + l_t + e_it on a
             balanced panel per outcome (W: panel counties within 100 km); direct, spillover, total effects; state-block wild
             bootstrap SEs (499 draws).                                                                   -> <date>_4k-fsis_sdm_statefe.csv
  migrant    statefe on 2011-2023 with % Hispanic, % not proficient in English, or both (D-85, robustness); joint test and lincom
             of the two; their correlations; and base-year shares x year (2000 % Hispanic; 2000 % foreign born, Census SF3,
             from script0c --only base2000), each with or without the yearly % Hispanic.
                                                                -> <date>_4k-fsis_migrant_controls.csv, _migrant_correlations.csv
  interaction  statefe plus log(1 + C) and S x log(1 + C), C = any CAFO, large CAFO, large dairy, large beef (D-86 draft).
                                                                                                  -> <date>_4k-fsis_interaction_cafo.csv
  interaction-fe  county and year effects, CAFO count fixed at a base census year b (2007, 2012; D-89):
             y_it = a_i + l_t + b1 S_it + b3 S_it x log(1 + C_i,b) + X_it'g + e_it; only S varies within county, and S is yearly.
             Also counties whose S changes by level of C, and a joint test of 3 leads of S.
                                                  -> <date>_4k-fsis_interaction_fe.csv, _interaction_fe_switchers.csv
Reads:  panel via script4_treatment.load_panel(); Data/merged/*_panel_fsis.csv (latest) through designs.fsis_designs;
        spatial also Data/clean/*_fsis_county_year_sites_2007_2025.csv and Data/clean/geo/*_us_counties.geojson
Run:    PYTHONHASHSEED=0 python3 4_extensions/script4k-fsis.py [--only presence compare statefe spatial sdm migrant interaction interaction-fe]   (about 2 minutes; sdm about 1)
Earlier FSIS designs (entry and exit, commuting zone, closure) are archived in archive/z-archive/fsis-4k-4n-pre-merge/.
"""
import warnings; warnings.filterwarnings("ignore")
import argparse
import glob
import json
import os
from datetime import date

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats
from statsmodels.stats.multitest import multipletests

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))    # the shared modules
import spatial as sp
from designs import fsis_designs, FSIS_WINDOW, FSIS_COLUMN, FSIS_UNKNOWN
from estimators import conley_se
from packages import db_data, out_file, tables_dir
from script4_treatment import load_panel, OUTCOMES, COVARIATE_ORDER

TODAY = date.today().strftime("%Y-%m-%d")
TAG = "4k-fsis"
CONTROLS = COVARIATE_ORDER[:8]                 # the control set (D-16, D-31)
XCOLS = [f"x{i + 1}" for i in range(len(CONTROLS))]
TREAT = "tr_e1_lg_bin"                         # FSIS presence, written by designs.fsis_designs
MDE_FACTOR = 2.8016                            # (1.96 + 0.84): 80% power at 5%, two-sided
NEIGHBOUR_KM = 100                             # neighbours for the spatial lag W*S: centroids within 100 km (D-58's W_dist)
DONUT_KM = (50, 100)                           # no-plant counties this close to a plant county are dropped (D-58)
CONLEY_KM = (100, 250, 500)                    # Bartlett cut-offs for the Conley standard errors (D-58)
SDM_SEED, SDM_BOOT = 20261205, 499             # spatial Durbin: one rng for effect simulation and the state-block wild bootstrap


def safe_out(name):
    """Output path; out_file moves an earlier run's file of the same name to the archive first (never overwrites)."""
    return out_file(tables_dir, TAG, name)


def presence_sample(d, ocol):
    """County-years inside the FSIS window with the outcome, presence, every control and the state observed."""
    need = ["fips", "year", "state_fips", ocol, TREAT] + CONTROLS
    z = d.loc[d.year.between(*FSIS_WINDOW), need].dropna().copy()
    return z.rename(columns={ocol: "y", TREAT: "S", **dict(zip(CONTROLS, XCOLS))})


def twfe_presence(z):
    """y ~ S + controls | county + year, state-clustered; returns one result row (b, SE, p, sample counts, minimum detectable effect)."""
    m = pf.feols("y ~ S + " + " + ".join(XCOLS) + " | fips + year", data=z, vcov={"CRV1": "state_fips"})
    t = m.tidy().loc["S"]
    se = float(t["Std. Error"])
    sd_within = float((z["y"] - z.groupby("fips")["y"].transform("mean")).std())
    return dict(beta=float(t["Estimate"]), se_state=se, p_state=float(t["Pr(>|t|)"]), N=int(m._N),
                counties=int(z.fips.nunique()), states=int(z.state_fips.nunique()),
                switchers=int((z.groupby("fips")["S"].nunique() > 1).sum()),     # counties whose presence changes: these identify b
                share_present=float(z["S"].mean()), years=f"{int(z.year.min())}-{int(z.year.max())}",
                sd_within=sd_within, mde_sd_within=MDE_FACTOR * se / sd_within if sd_within > 0 else np.nan)


def yearfe_compare(z):
    """y ~ S + controls | year, state-clustered: slaughter counties against the rest within each year (no county effects)."""
    m = pf.feols("y ~ S + " + " + ".join(XCOLS) + " | year", data=z, vcov={"CRV1": "state_fips"})
    t = m.tidy().loc["S"]
    g = z.groupby("fips")["S"]
    return dict(beta=float(t["Estimate"]), se_state=float(t["Std. Error"]), p_state=float(t["Pr(>|t|)"]),
                ci95_low=float(t["2.5%"]), ci95_high=float(t["97.5%"]), N=int(m._N), counties=int(z.fips.nunique()),
                states=int(z.state_fips.nunique()), county_years_with=int(z["S"].sum()), county_years_without=int((z["S"] == 0).sum()),
                counties_always=int((g.min() == 1).sum()), counties_never=int((g.max() == 0).sum()),
                counties_switch=int((g.nunique() > 1).sum()), years=f"{int(z.year.min())}-{int(z.year.max())}",
                mean_y_with=float(z.loc[z.S == 1, "y"].mean()), mean_y_without=float(z.loc[z.S == 0, "y"].mean()))


def section_compare(d):
    rows = []
    for okey, ocol in OUTCOMES.items():
        z = presence_sample(d, ocol)
        rows.append(dict(outcome=okey, treatment="FSIS slaughter presence", **yearfe_compare(z)))
    res = pd.DataFrame(rows)
    res["p_holm_7"] = multipletests(res["p_state"], method="holm")[1]
    res["spec"] = "year FE only (no county FE); control set of 8; CRV1 by state; window " + f"{FSIS_WINDOW[0]}-{FSIS_WINDOW[1]}"
    out = safe_out(f"{TODAY}_compare_yearfe.csv")
    res.to_csv(out, index=False)
    print(res[["outcome", "mean_y_with", "mean_y_without", "beta", "se_state", "p_state", "p_holm_7", "N", "counties", "years"]]
          .round(4).to_string(index=False))
    print("Saved:", out)


def section_statefe(d):
    """y ~ S + controls | state + year, state-clustered: counties with and without a slaughter site in the same state and year."""
    rows = []
    for okey, ocol in OUTCOMES.items():
        z = presence_sample(d, ocol)
        m = pf.feols("y ~ S + " + " + ".join(XCOLS) + " | state_fips + year", data=z, vcov={"CRV1": "state_fips"})
        t = m.tidy().loc["S"]
        rows.append(dict(outcome=okey, treatment="FSIS slaughter presence", beta=float(t["Estimate"]),
                         se_state=float(t["Std. Error"]), p_state=float(t["Pr(>|t|)"]), N=int(m._N),
                         r2=float(m._r2), counties=int(z.fips.nunique()), years=f"{int(z.year.min())}-{int(z.year.max())}"))
    res = pd.DataFrame(rows)
    res["p_holm_7"] = multipletests(res["p_state"], method="holm")[1]
    res["spec"] = "state + year FE; control set of 8; CRV1 by state; window " + f"{FSIS_WINDOW[0]}-{FSIS_WINDOW[1]}"
    out = safe_out(f"{TODAY}_statefe.csv")
    res.to_csv(out, index=False)
    print(res[["outcome", "beta", "se_state", "N", "r2"]].round(4).to_string(index=False))
    print("Saved:", out)


def plant_geography(d):
    """Centroids of every U.S. county (urban ones too) and, for each year in the window, which of them have an FSIS site that slaughters.
    Plants come from the clean all-county FSIS file with the D-84 rule (primary slaughter + unknown activity > 0); on panel counties this
    must equal the treatment S built by designs.fsis_designs, which is checked. Returns (fips, lat, lon, distance matrix km, plant table)."""
    cent = sp.county_centroids(json.load(open(sorted(glob.glob(os.path.join(db_data, "clean", "geo", "*_us_counties.geojson")))[-1])))
    fips = np.array(sorted(cent))
    lat, lon = np.array([cent[f][0] for f in fips]), np.array([cent[f][1] for f in fips])
    D = sp.haversine_km(lat, lon)
    src = sorted(glob.glob(os.path.join(db_data, "clean", "*_fsis_county_year_sites_2007_2025.csv")))[-1]
    c1, c2 = FSIS_COLUMN.removesuffix("_fsis"), FSIS_UNKNOWN.removesuffix("_fsis")
    cy = pd.read_csv(src, dtype={"fips": str}, usecols=["fips", "year", c1, c2])
    cy["fips"] = cy.fips.str.zfill(5)
    assert not cy.duplicated(["fips", "year"]).any(), "FSIS county-year file is not unique on fips-year"
    cy = cy[cy.year.between(*FSIS_WINDOW)]
    plant = cy.loc[cy[c1].fillna(0) + cy[c2].fillna(0) > 0, ["fips", "year"]].assign(plant=1)
    chk = d.loc[d.year.between(*FSIS_WINDOW) & d[TREAT].notna(), ["fips", "year", TREAT]].copy()
    chk["fips"] = chk.fips.astype(str).str.zfill(5)
    chk = chk.merge(plant, on=["fips", "year"], how="left").fillna({"plant": 0})
    bad = int((chk[TREAT] != chk.plant).sum())
    print(f"  plant check: {os.path.basename(src)} vs S on {len(chk):,} panel county-years: {bad} differ; "
          f"{plant.fips.nunique():,} counties (all U.S.) have a plant in some year, {len(fips):,} counties have an outline")
    assert bad == 0, "plant presence from the clean FSIS file does not match designs.fsis_designs"
    return fips, lat, lon, D, plant


def spatial_sample(d, ocol, fips, D, plant):
    """presence_sample restricted to counties with an outline, with centroid, the spatial lag WS (share of counties within NEIGHBOUR_KM
    with a plant that year, own county excluded; NaN for a county with no neighbour) and the distance to the nearest other plant county."""
    z = presence_sample(d, ocol)
    z["fips"] = z.fips.astype(str).str.zfill(5)
    idx = {f: i for i, f in enumerate(fips)}
    n0 = z.fips.nunique()
    z = z[z.fips.isin(idx)].copy()
    ii = z.fips.map(idx).values
    A = (D <= NEIGHBOUR_KM).astype(float); np.fill_diagonal(A, 0.0)
    nn = A.sum(axis=1)
    ws = np.full(len(z), np.nan)
    for y in np.unique(z.year):
        s = np.isin(fips, plant.loc[plant.year == y, "fips"]).astype(float)
        share = np.divide(A @ s, nn, out=np.full(len(fips), np.nan), where=nn > 0)
        m = (z.year == y).values
        ws[m] = share[ii[m]]
    z["WS"] = ws
    ever = np.isin(fips, plant.fips.unique())
    Dp = D[:, ever].copy(); Dp[Dp == 0] = np.inf                      # the county itself does not count as its own nearest plant
    z["km_to_plant"] = Dp.min(axis=1)[ii]
    return z.reset_index(drop=True), n0 - z.fips.nunique()


def section_spatial(d):
    """State + year effects with spatial checks, each outcome:
      (A) the statefe model, SEs clustered by state and Conley SEs at 100/250/500 km;
      (B) donut: no-plant counties within 50 or 100 km of a plant county (any U.S. county) dropped from the comparison;
      (C) spatial Durbin (lag of the treatment): y = a_s + l_t + b S_it + q WS_it + X'g, WS = share of counties within 100 km with a plant."""
    fips, lat, lon, D, plant = plant_geography(d)
    cent_idx = {f: i for i, f in enumerate(fips)}
    rows = []
    rhs = "S + " + " + ".join(XCOLS)
    for okey, ocol in OUTCOMES.items():
        z, no_geo = spatial_sample(d, ocol, fips, D, plant)
        base = dict(outcome=okey, counties_no_outline=no_geo)
        # (A) state-clustered and Conley SEs on the same rows
        m = pf.feols(f"y ~ {rhs} | state_fips + year", data=z, vcov={"CRV1": "state_fips"})
        t = m.tidy().loc["S"]
        rec = dict(base, spec="A: state + year FE", term="S", beta=float(t["Estimate"]), se_state=float(t["Std. Error"]),
                   p_state=float(t["Pr(>|t|)"]), N=int(m._N), r2=float(m._r2), counties=int(z.fips.nunique()))
        mh = pf.feols(f"y ~ {rhs} | state_fips + year", data=z, vcov="hetero", fixef_rm="none")   # every row kept: Conley needs row alignment
        if mh._N == len(z):
            ll = z.fips.map(cent_idx).values
            for km in CONLEY_KM:
                rec[f"se_conley_{km}km"] = conley_se(mh, z, "S", lat[ll], lon[ll], cutoff_km=km)
        else:
            print(f"  [{okey}] Conley skipped: row mismatch {mh._N} vs {len(z)}")
        rows.append(rec)
        # (B) donut
        never = z.groupby("fips")["S"].max() == 0
        dist = z.groupby("fips")["km_to_plant"].first()
        for km in DONUT_KM:
            drop = set(never.index[never & (dist <= km)])
            s = z[~z.fips.isin(drop)]
            m = pf.feols(f"y ~ {rhs} | state_fips + year", data=s, vcov={"CRV1": "state_fips"})
            t = m.tidy().loc["S"]
            rows.append(dict(base, spec=f"B: donut {km} km", term="S", beta=float(t["Estimate"]), se_state=float(t["Std. Error"]),
                             p_state=float(t["Pr(>|t|)"]), N=int(m._N), r2=float(m._r2), counties=int(s.fips.nunique()),
                             no_plant_dropped=len(drop), no_plant_kept=int(never.sum()) - len(drop)))
        # (C) spatial lag of the treatment
        s = z[z.WS.notna()]
        m = pf.feols(f"y ~ S + WS + {' + '.join(XCOLS)} | state_fips + year", data=s, vcov={"CRV1": "state_fips"})
        for term in ("S", "WS"):
            t = m.tidy().loc[term]
            rows.append(dict(base, spec="C: spatial lag", term=term, beta=float(t["Estimate"]), se_state=float(t["Std. Error"]),
                             p_state=float(t["Pr(>|t|)"]), N=int(m._N), r2=float(m._r2), counties=int(s.fips.nunique()),
                             isolates_dropped=int(z.WS.isna().groupby(z.fips).any().sum())))
        print(f"  spatial {okey} done")
    res = pd.DataFrame(rows)
    res["window"] = f"{FSIS_WINDOW[0]}-{FSIS_WINDOW[1]}"
    res["controls"] = "control set of 8"
    out = safe_out(f"{TODAY}_spatial.csv")
    res.to_csv(out, index=False)
    cols = ["outcome", "spec", "term", "beta", "se_state"] + [f"se_conley_{k}km" for k in CONLEY_KM] + ["N", "r2", "counties",
                                                                                                          "no_plant_dropped", "no_plant_kept"]
    print(res[[c for c in cols if c in res]].round(4).to_string(index=False))
    print("Saved:", out)


def section_sdm(d):
    """Spatial Durbin model with state and year effects (spatial.sdm_fit(state=...)), each outcome on a balanced panel (counties observed
    in every year of the outcome's window inside 2010-2023, with an outline and a neighbour within NEIGHBOUR_KM):
      y_it = rho (W y)_it + b S_it + q (W S)_it + X_it'g + a_s + l_t + e_it,   W = centroids within 100 km, row-standardised.
    Direct, indirect (spillover) and total effects (LeSage-Pace). SEs: state-block wild bootstrap (SDM_BOOT draws; Hessian SEs also saved)."""
    from designs import OUTCOME_WINDOWS
    rng = np.random.default_rng(SDM_SEED)
    fips_all, lat, lon, D_all, _ = plant_geography(d)
    idx = {f: i for i, f in enumerate(fips_all)}
    dd = d.copy(); dd["fips"] = dd.fips.astype(str).str.zfill(5)
    rows = []
    for okey, ocol in OUTCOMES.items():
        lo, hi = max(OUTCOME_WINDOWS[okey][0], FSIS_WINDOW[0]), min(OUTCOME_WINDOWS[okey][1], FSIS_WINDOW[1])
        s = dd.loc[dd.year.between(lo, hi), ["fips", "year", "state_fips", ocol, TREAT] + CONTROLS].dropna()
        s = s[s.fips.isin(idx)]
        n = s.groupby("fips").year.nunique()
        f = np.array(sorted(n.index[n == hi - lo + 1]))
        ii = np.array([idx[x] for x in f])
        A = (D_all[np.ix_(ii, ii)] <= NEIGHBOUR_KM).astype(float); np.fill_diagonal(A, 0.0)
        keep = A.sum(axis=1) > 0
        f, A = f[keep], A[np.ix_(keep, keep)]
        W = sp.row_standardise(A)
        ss = s[s.fips.isin(f)].sort_values(["fips", "year"])
        piv = lambda col: ss.pivot(index="fips", columns="year", values=col).loc[f].values
        state = ss.groupby("fips").state_fips.first().loc[f].values
        fit = sp.sdm_fit(piv(ocol), piv(TREAT), [piv(c) for c in CONTROLS], W, state=state)
        eff = sp.sdm_effects(fit, rng=rng)
        boot = sp.sdm_wild_bootstrap(fit, state, n_boot=SDM_BOOT, rng=rng)
        rec = dict(outcome=okey, years=f"{lo}-{hi}", counties=len(f), N=len(f) * (hi - lo + 1), isolates_dropped=int((~keep).sum()),
                   states=len(np.unique(state)), share_present=float(piv(TREAT).mean()), boot_draws=SDM_BOOT, effects=fit["effects"])
        for k in ("rho", "beta", "theta"):
            rec[k], rec[f"se_hessian_{k}"] = fit[k], fit[f"se_{k}"]
        for k in ("direct", "indirect", "total"):
            rec[k], rec[f"se_sim_{k}"] = eff[k], eff[f"se_{k}"]
        for k in ("rho", "beta", "theta", "direct", "indirect", "total"):
            rec[f"se_boot_{k}"] = float(np.std(boot[k], ddof=1))
        rows.append(rec)
        print(f"  sdm {okey}: {len(f)} counties x {hi - lo + 1} years, rho {fit['rho']:+.3f}, beta {fit['beta']:+.4f}, theta {fit['theta']:+.4f}", flush=True)
    res = pd.DataFrame(rows)
    res["W"] = f"centroids within {NEIGHBOUR_KM} km, row-standardised"; res["controls"] = "control set of 8"
    out = safe_out(f"{TODAY}_sdm_statefe.csv")
    res.to_csv(out, index=False)
    print(res[["outcome", "counties", "rho", "se_boot_rho", "beta", "se_boot_beta", "theta", "se_boot_theta", "direct", "indirect",
               "se_boot_indirect", "total"]].round(4).to_string(index=False))
    print("Saved:", out)


MIGRANT_ENG = "%_not_proficient_in_english_per100k"     # CHR (ACS 5-year), 2011-2023; candidate control #7, flagged as a possible mediator
MIGRANT_HISP = "%_hispanic"                             # in the control set of 8 (a share, 0-1)


def section_migrant(d):
    """State + year effects, S = slaughter presence, with migrant-composition controls (D-85, robustness; owner request 2026-12-05).
    Common sample: county-years 2011-2023 with English proficiency observed (it starts in 2011). Both covariates in percentage points.
      (1) the control set of 8 (includes % Hispanic)        (2) % Hispanic replaced by % not proficient in English
      (3) the 8 controls plus % not proficient in English (both)
    For (3): joint Wald test that both migrant coefficients are 0 (Stata `test`, F(2, G-1)) and lincom of their sum (Stata `lincom`,
    t(G-1)), both with the state-clustered covariance. Correlations of the two covariates: pooled, within county, within state-year."""
    others = [c for c in CONTROLS if c != MIGRANT_HISP]
    xo = [f"x{i + 1}" for i in range(len(others))]
    # Base-year migrant share: % Hispanic in 2000, fixed per county (ten years before the window, so plants in 2010-2023 cannot have
    # caused it), entered as h0 x year so counties with large 2000 Hispanic shares follow their own year pattern.
    h0 = d.loc[d.year == 2000, ["fips", MIGRANT_HISP]].dropna()
    assert h0.fips.is_unique
    h0 = h0.assign(h0_pp=100 * h0[MIGRANT_HISP])[["fips", "h0_pp"]]
    print(f"  2000 % Hispanic: {len(h0):,} counties, median {h0.h0_pp.median():.2f} pp", flush=True)
    # 2000 foreign-born share (Census 2000 SF3 P021, script0c --only base2000): the direct migrant measure, same base-year logic
    fbf = sorted(glob.glob(os.path.join(db_data, "clean", "*_census2000_foreign_born_county.csv")))[-1]
    fb0 = pd.read_csv(fbf, dtype={"fips": str})
    assert fb0.fips.is_unique
    fb0 = fb0.assign(fb0_pp=100 * fb0["foreign_born_share_2000"])[["fips", "fb0_pp"]]
    base0 = h0.merge(fb0, on="fips", how="outer", validate="one_to_one")
    print(f"  2000 foreign born: {os.path.basename(fbf)}, {len(fb0):,} counties, median {fb0.fb0_pp.median():.2f} pp; "
          f"corr with 2000 % Hispanic {base0[['h0_pp', 'fb0_pp']].corr().iloc[0, 1]:.3f}", flush=True)
    rows, corr_rows = [], []
    for okey, ocol in OUTCOMES.items():
        need = ["fips", "year", "state_fips", ocol, TREAT, MIGRANT_HISP, MIGRANT_ENG] + others
        z = d.loc[d.year.between(*FSIS_WINDOW), need].dropna().copy()
        z = z.rename(columns={ocol: "y", TREAT: "S", **dict(zip(others, xo))})
        z["hisp_pp"] = 100 * z[MIGRANT_HISP]                 # share -> percentage points
        z["eng_pp"] = z[MIGRANT_ENG] / 1000                  # per 100,000 -> percentage points
        # correlations of the two covariates on this outcome's sample
        h, e = z["hisp_pp"], z["eng_pp"]
        dm = lambda s, g: s - s.groupby(g).transform("mean")
        res_fe = lambda s: s - pf.feols("v ~ 1 | state_fips + year", data=z.assign(v=s)).predict()
        corr_rows.append(dict(outcome=okey, N=len(z), counties=z.fips.nunique(), corr_pooled=float(h.corr(e)),
                              corr_within_county=float(dm(h, z.fips).corr(dm(e, z.fips))),
                              corr_within_state_year=float(np.corrcoef(res_fe(h), res_fe(e))[0, 1])))
        base = " + ".join(xo)
        specs = {"(1) % Hispanic (control set of 8)": f"y ~ S + hisp_pp + {base}",
                 "(2) % not proficient in English instead": f"y ~ S + eng_pp + {base}",
                 "(3) both": f"y ~ S + hisp_pp + eng_pp + {base}",
                 "(4) control set of 8 + 2000 % Hispanic x year": f"y ~ S + hisp_pp + i(year, h0_pp) + {base}",
                 "(5) 2000 % Hispanic x year instead of % Hispanic": f"y ~ S + i(year, h0_pp) + {base}",
                 "(6) control set of 8 + 2000 % foreign born x year": f"y ~ S + hisp_pp + i(year, fb0_pp) + {base}",
                 "(7) 2000 % foreign born x year instead of % Hispanic": f"y ~ S + i(year, fb0_pp) + {base}"}
        z = z.merge(base0, on="fips", how="left", validate="many_to_one")
        n_before = len(z)
        z = z.dropna(subset=["h0_pp", "fb0_pp"])            # counties lacking a 2000 value; same sample for all seven specs
        if len(z) < n_before:
            print(f"  migrant {okey}: {n_before - len(z)} county-years dropped, no 2000 base share", flush=True)
        for spec, fml in specs.items():
            m = pf.feols(fml + " | state_fips + year", data=z, vcov={"CRV1": "state_fips"})
            t = m.tidy()
            rec = dict(outcome=okey, spec=spec, N=int(m._N), r2=float(m._r2), counties=int(z.fips.nunique()),
                       states=int(z.state_fips.nunique()), years=f"{int(z.year.min())}-{int(z.year.max())}")
            yx = [n for n in m._coefnames if n.startswith("year::")]
            if yx:                                           # Stata `testparm`: all base-share x year coefficients are 0, F(k, G-1)
                names = list(m._coefnames); V = np.asarray(m._vcov); b = np.asarray(m._beta_hat)
                R = np.zeros((len(yx), len(names)))
                for r_, n in enumerate(yx):
                    R[r_, names.index(n)] = 1
                Rb = R @ b
                F = float(Rb @ np.linalg.solve(R @ V @ R.T, Rb) / len(yx))
                G = int(z.state_fips.nunique())
                rec["h0yr_k"], rec["h0yr_F"], rec["h0yr_p"] = len(yx), F, float(stats.f.sf(F, len(yx), G - 1))
                rec["h0yr_first"], rec["h0yr_last"] = float(b[names.index(yx[0])]), float(b[names.index(yx[-1])])
            for term, lab in (("S", "S"), ("hisp_pp", "hisp"), ("eng_pp", "eng")):
                if term in t.index:
                    rec[f"b_{lab}"], rec[f"se_{lab}"], rec[f"p_{lab}"] = (float(t.loc[term, "Estimate"]), float(t.loc[term, "Std. Error"]),
                                                                         float(t.loc[term, "Pr(>|t|)"]))
            if spec.startswith("(3)"):
                names = list(m._coefnames); V = np.asarray(m._vcov); b = np.asarray(m._beta_hat)
                ii = [names.index("hisp_pp"), names.index("eng_pp")]
                G = int(z.state_fips.nunique())
                R = np.zeros((2, len(names))); R[0, ii[0]] = 1; R[1, ii[1]] = 1
                Rb = R @ b
                F = float(Rb @ np.linalg.solve(R @ V @ R.T, Rb) / 2)
                rec["joint_F"], rec["joint_p"] = F, float(stats.f.sf(F, 2, G - 1))
                rec["joint_p_pyfixest"] = float(m.wald_test(R=R)["pvalue"])          # cross-check
                c = R.sum(axis=0)
                est, se = float(c @ b), float(np.sqrt(c @ V @ c))
                rec["lincom_sum"], rec["lincom_se"], rec["lincom_p"] = est, se, float(2 * stats.t.sf(abs(est / se), G - 1))
            rows.append(rec)
        print(f"  migrant {okey} done", flush=True)
    res, cor = pd.DataFrame(rows), pd.DataFrame(corr_rows)
    res["fe"] = "state + year"; res["inference"] = "CRV1 by state; joint F(2, G-1), lincom t(G-1)"
    out1, out2 = safe_out(f"{TODAY}_migrant_controls.csv"), safe_out(f"{TODAY}_migrant_correlations.csv")
    res.to_csv(out1, index=False); cor.to_csv(out2, index=False)
    print(cor.round(3).to_string(index=False))
    print(res[["outcome", "spec", "b_S", "se_S", "b_hisp", "se_hisp", "b_eng", "se_eng", "joint_F", "joint_p", "joint_p_pyfixest",
               "lincom_sum", "lincom_se", "lincom_p", "h0yr_F", "h0yr_p", "N", "r2"]].round(4).to_string(index=False))
    print("Saved:", out1, out2)


INTERACT_C = {"Any CAFO": "bin_sum_cafo", "Large CAFO": "large_cafo",          # D-86: the four CAFO measures (owner)
              "Large dairy CAFO": "cafo_dairy_large", "Large beef CAFO": "cafo_beef_large"}


def section_interaction(d):
    """D-86 draft: y ~ S + log(1+C) + S x log(1+C) + controls | state + year, state-clustered; one regression per outcome and CAFO measure C."""
    d = d.copy()
    late = d["year"] >= 2002
    for col in INTERACT_C.values():                          # D-34: a missing CAFO count from 2002 on is 0
        n0 = int(d.loc[late, col].isna().sum())
        d.loc[late, col] = d.loc[late, col].fillna(0)
        print(f"  {col}: {n0:,} missing values from 2002 set to 0 (D-34)")
    rows = []
    for cname, col in INTERACT_C.items():
        for okey, ocol in OUTCOMES.items():
            z = presence_sample(d, ocol)
            z = z.join(np.log1p(d.loc[z.index, col]).rename("L"))
            assert z["L"].notna().all(), f"{col}: missing count inside the sample"
            z["SL"] = z["S"] * z["L"]
            m = pf.feols("y ~ S + L + SL + " + " + ".join(XCOLS) + " | state_fips + year", data=z, vcov={"CRV1": "state_fips"})
            t = m.tidy()
            row = dict(cafo_measure=cname, cafo_column=col, outcome=okey, N=int(m._N), r2=float(m._r2),
                       counties=int(z.fips.nunique()), years=f"{int(z.year.min())}-{int(z.year.max())}",
                       mean_L=float(z["L"].mean()), mean_L_S1=float(z.loc[z.S == 1, "L"].mean()))
            for term, key in (("S", "S"), ("L", "logC"), ("SL", "SxlogC")):
                row.update({f"b_{key}": float(t.loc[term, "Estimate"]), f"se_{key}": float(t.loc[term, "Std. Error"]),
                            f"p_{key}": float(t.loc[term, "Pr(>|t|)"])})
            rows.append(row)
    res = pd.DataFrame(rows)
    res["p_SxlogC_holm_7"] = res.groupby("cafo_measure")["p_SxlogC"].transform(lambda p: multipletests(p, method="holm")[1])
    res["spec"] = ("state + year FE; S + log(1+C) + S x log(1+C); control set of 8; CRV1 by state; window "
                   f"{FSIS_WINDOW[0]}-{FSIS_WINDOW[1]}; D-86 draft")
    out = safe_out(f"{TODAY}_interaction_cafo.csv")
    res.to_csv(out, index=False)
    print(res[["cafo_measure", "outcome", "b_S", "se_S", "b_logC", "se_logC", "b_SxlogC", "se_SxlogC", "p_SxlogC", "N"]]
          .round(4).to_string(index=False))
    print("Saved:", out)


INTERACT_BASE_YEARS = (2007, 2012)             # D-89 (owner): the census year at which the CAFO count is fixed; both are run
INTERACT_LEADS = 3                             # leads of S in the pre-trend check


def section_interaction_fe(d):
    """D-89: y ~ S + S x log(1 + C_base) + controls | county + year, state-clustered. C_base is the county's CAFO count in one census
    year, so it is constant within county (its main effect is absorbed) and b1, b3 are identified by yearly changes in S only."""
    d = d.sort_values(["fips", "year"]).copy()
    for k in range(1, INTERACT_LEADS + 1):                   # S in year t+k, from the full FSIS panel years (before the sample cut)
        d[f"S_lead{k}"] = d.groupby("fips")[TREAT].shift(-k).where(d.groupby("fips")["year"].shift(-k) == d["year"] + k)
    rows, sw = [], []
    for b in INTERACT_BASE_YEARS:
        for cname, col in INTERACT_C.items():
            base = d.loc[d.year == b].set_index("fips")[col].fillna(0)        # D-34: a missing census-year count from 2002 on is 0
            L0 = np.log1p(d["fips"].map(base))
            for okey, ocol in OUTCOMES.items():
                z = presence_sample(d, ocol)
                z = z.join(L0.rename("L0")).join(d[[f"S_lead{k}" for k in range(1, INTERACT_LEADS + 1)]])
                z = z[z["L0"].notna()]
                z["SL"] = z["S"] * z["L0"]
                switch = z.groupby("fips")["S"].nunique() > 1
                l0 = z.groupby("fips")["L0"].first()
                pos = l0[l0 > 0]
                cut = pos.quantile([1 / 3, 2 / 3]).values if len(pos) else [np.nan, np.nan]
                grp = pd.Series(np.where(l0 == 0, "C = 0", np.where(l0 <= cut[0], "low", np.where(l0 <= cut[1], "middle", "high"))), index=l0.index)
                for gname in ("C = 0", "low", "middle", "high"):
                    sw.append(dict(base_year=b, cafo_measure=cname, outcome=okey, group=gname, counties=int((grp == gname).sum()),
                                   counties_S_changes=int((switch & (grp == gname)).sum())))
                if z["S"].nunique() < 2 or z.loc[switch.reindex(z.fips).values, "L0"].nunique() < 2:
                    print(f"  {b} {cname} {okey}: no variation to identify the interaction, skipped"); continue
                m = pf.feols("y ~ S + SL + " + " + ".join(XCOLS) + " | fips + year", data=z, vcov={"CRV1": "state_fips"})
                t = m.tidy()
                row = dict(base_year=b, cafo_measure=cname, cafo_column=col, outcome=okey, N=int(m._N), counties=int(z.fips.nunique()),
                           counties_S_changes=int(switch.sum()), counties_S_changes_C_positive=int((switch & (l0 > 0)).sum()),
                           years=f"{int(z.year.min())}-{int(z.year.max())}", mean_L0=float(l0.mean()))
                for term, key in (("S", "S"), ("SL", "SxlogC")):
                    row.update({f"b_{key}": float(t.loc[term, "Estimate"]), f"se_{key}": float(t.loc[term, "Std. Error"]),
                                f"p_{key}": float(t.loc[term, "Pr(>|t|)"])})
                # pre-trend check: 3 leads of S and of S x log(1 + C_base), joint Wald test of the 6 coefficients
                zl = z.dropna(subset=[f"S_lead{k}" for k in range(1, INTERACT_LEADS + 1)]).copy()
                lead_terms = []
                for k in range(1, INTERACT_LEADS + 1):
                    zl[f"SL_lead{k}"] = zl[f"S_lead{k}"] * zl["L0"]
                    lead_terms += [f"S_lead{k}", f"SL_lead{k}"]
                try:
                    ml = pf.feols("y ~ S + SL + " + " + ".join(lead_terms + XCOLS) + " | fips + year", data=zl, vcov={"CRV1": "state_fips"})
                    names = list(ml._coefnames)
                    R = np.zeros((len(lead_terms), len(names)))
                    for i, nm in enumerate(lead_terms):
                        R[i, names.index(nm)] = 1.0
                    w = ml.wald_test(R=R, distribution="F")
                    row.update(leads_joint_p=float(w["pvalue"]), leads_N=int(ml._N))
                except Exception as ex:
                    row.update(leads_joint_p=np.nan, leads_error=str(ex)[:150])
                rows.append(row)
    res = pd.DataFrame(rows)
    res["p_SxlogC_holm_7"] = res.groupby(["base_year", "cafo_measure"])["p_SxlogC"].transform(lambda p: multipletests(p, method="holm")[1])
    res["spec"] = ("county + year FE; S + S x log(1 + C_base); control set of 8; CRV1 by state; window "
                   f"{FSIS_WINDOW[0]}-{FSIS_WINDOW[1]}; D-89")
    out = safe_out(f"{TODAY}_interaction_fe.csv")
    res.to_csv(out, index=False)
    out2 = safe_out(f"{TODAY}_interaction_fe_switchers.csv")
    pd.DataFrame(sw).to_csv(out2, index=False)
    pd.set_option("display.width", 240)
    print(res[["base_year", "cafo_measure", "outcome", "b_S", "se_S", "p_S", "b_SxlogC", "se_SxlogC", "p_SxlogC", "p_SxlogC_holm_7",
               "leads_joint_p", "N", "counties_S_changes", "counties_S_changes_C_positive"]].round(4).to_string(index=False))
    print("Saved:", out, "and", out2)


def section_presence(d):
    rows = []
    for okey, ocol in OUTCOMES.items():
        z = presence_sample(d, ocol)
        if z["S"].nunique() < 2:
            print(f"  {okey}: presence does not vary in the sample, skipped"); continue
        rows.append(dict(outcome=okey, treatment="FSIS slaughter presence", **twfe_presence(z)))
    res = pd.DataFrame(rows)
    res["p_holm_7"] = multipletests(res["p_state"], method="holm")[1]
    res["spec"] = "county + year FE; control set of 8; CRV1 by state; window " + f"{FSIS_WINDOW[0]}-{FSIS_WINDOW[1]}"
    out = safe_out(f"{TODAY}_presence_twfe.csv")
    res.to_csv(out, index=False)
    print(res[["outcome", "beta", "se_state", "p_state", "p_holm_7", "N", "counties", "switchers", "years", "mde_sd_within"]]
          .round(4).to_string(index=False))
    print("Saved:", out)


SECTIONS = {"presence": section_presence, "compare": section_compare, "statefe": section_statefe, "spatial": section_spatial,
            "sdm": section_sdm, "migrant": section_migrant, "interaction": section_interaction,
            "interaction-fe": section_interaction_fe}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--only", nargs="+", choices=list(SECTIONS), help="run only these sections")
    args = ap.parse_args()
    d, _ = fsis_designs(load_panel())
    for name in (args.only or list(SECTIONS)):
        print(f"\n=== script4k-fsis: section {name} ===", flush=True)
        SECTIONS[name](d)


if __name__ == "__main__":
    main()
