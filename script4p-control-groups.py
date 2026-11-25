#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script4p-control-groups.py -- which counties serve as controls under TWFE, Callaway-Sant'Anna and Sun-Abraham, by cohort and year.

Design: first expansion (E2), large dairy, the control set (COVARIATE_ORDER[:8]); one sample per outcome from designs.usable_sample().
  TWFE             one pooled regression, so no per-cohort control group. The comparisons for cohort g (Goodman-Bacon 2x2 pairs): never-treated in
                   every year; later cohorts while still untreated; earlier cohorts once treated (the "forbidden" comparison).
                   Also the implied weight on each cohort's treated cells (county + year fixed effects and the control set partialled out of D).
  Callaway-Sant'Anna  n_control of every ATT(g,t) cell, taken from estimators.att_gt_table (covariate-adjusted, as the reported arm): never-treated
                   plus cohorts first treated after max(t, g), with the outcome observed in t and g-1 and the covariates complete.
  Sun-Abraham      never-treated only (pyfixest saturated: i(rel_time, first_treated_period, ref=-1, ref2=0), reference cohort 0); other cohorts
                   have their own cohort x event-time dummies and are not controls.
Nothing is estimated: counts and weights only (METHODS.md section 2 has the estimators).
Reads:  the panel via designs.load_designs()
Writes: Data/output/controls/<date>_4p-controls_{sample,twfe_pool,cs_summary,cs_cells,sa_pool}.csv and
        <date>_4p-controls_control_groups_by_cohort.{pdf,png}
Run:    PYTHONHASHSEED=0 python3 script4p-control-groups.py   (about 1 minute)
Limits: counts are for the E2 never-treated group, which includes counties with a large dairy throughout (the entry design E3 drops them);
        the figure shows three of the seven outcomes (the four crime outcomes have identical samples); the tables hold all seven.
"""
import os

import numpy as np
import pandas as pd
import pyfixest as pf
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import estimators as est
import figstyle
from designs import load_designs, usable_sample
from packages import out_file, output_dir
from script4_treatment import COVARIATE_ORDER, OUTCOMES

TAG = "4p-controls"
CONTROLS_DIR = os.path.join(output_dir, "controls")
CONTROLS = COVARIATE_ORDER[:8]
XCOLS = [f"x{i + 1}" for i in range(len(CONTROLS))]
FIGURE_OUTCOMES = ["Poor MH Days", "Aggravated Assault", "Deaths of Despair"]
COL = {"never": figstyle.PALETTE["blue"], "notyet": figstyle.PALETTE["sky"], "already": figstyle.PALETTE["vermillion"],
       "cs": figstyle.PALETTE["black"], "sa": figstyle.PALETTE["green"]}


def twfe_weights(d):
    """Residual of the treatment dummy on the control set and county + year fixed effects (Frisch-Waugh-Lovell), aligned to d.
    pyfixest drops singleton counties, exactly as in the reported TWFE, so those rows get NaN."""
    fit = pf.feols("D ~ " + " + ".join(XCOLS) + " | fips + year", data=d)
    kept = fit._data.index
    assert len(kept) == len(fit.resid()) and kept.isin(d.index).all(), "residuals do not align to the sample"
    out = pd.Series(np.nan, index=d.index)
    out.loc[kept] = fit.resid()
    return out


def twfe_pool_rows(d, g):
    """County-year rows that static TWFE uses as comparison for cohort g's effect (the Goodman-Bacon 2x2 comparisons of g):
    never treated (every year); later cohorts h > g while still untreated (t < h); earlier cohorts h < g once treated (t >= h),
    the 'forbidden' comparison. Cohort h > g after h switches, and h < g before h switches, are not comparisons for g's effect
    (there h is the treated side and g the control)."""
    return {"never": d[d.cohort.isna()],
            "notyet": d[(d.cohort > g) & (d.year < d.cohort)],
            "already": d[(d.cohort < g) & (d.year >= d.cohort)]}


def status_pool(d, g, years):
    """Counties per year in each TWFE comparison type for cohort g (the stacked areas of the figure)."""
    return {k: x.groupby("year").fips.nunique().reindex(years, fill_value=0) for k, x in twfe_pool_rows(d, g).items()}


def build():
    """One pass over the seven outcomes; returns the five tables and the per-outcome samples needed for the figure."""
    _, designs, _, _ = load_designs()
    design = designs["first expansion"]
    sample, twfe, cs_sum, cs_cells, sa, kept = [], [], [], [], [], {}
    for okey, ocol in OUTCOMES.items():
        d = usable_sample(design["data"], ocol, design["treat"], design["cohort"], CONTROLS)
        cohort_of = d.groupby("fips")["cohort"].first()
        cohorts = sorted(int(c) for c in cohort_of.dropna().unique())
        n_by_g = cohort_of.value_counts().sort_index()
        n_never = int(cohort_of.isna().sum())
        years = sorted(d.year.unique())
        kept[okey] = (d, cohorts, years)
        sample.append(dict(outcome=okey, years=f"{d.year.min()}-{d.year.max()}", counties=len(cohort_of), never_treated=n_never,
                           **{f"cohort_{int(g)}": int(n) for g, n in n_by_g.items()}))

        # TWFE pool and implied weights ---------------------------------------------------------
        d = d.copy()
        d["Dt"] = twfe_weights(d)
        wsum = d.loc[d.D == 1, "Dt"].sum()
        for g in cohorts:
            rows = twfe_pool_rows(d, g)
            cell = d[(d.cohort == g) & (d.D == 1)]
            total_rows = sum(len(r) for r in rows.values())
            twfe.append(dict(outcome=okey, cohort=g, treated=int(n_by_g[g]),
                             counties_never=rows["never"].fips.nunique(), counties_notyet=rows["notyet"].fips.nunique(),
                             counties_already=rows["already"].fips.nunique(),
                             county_years_never=len(rows["never"]), county_years_notyet=len(rows["notyet"]),
                             county_years_already=len(rows["already"]), share_already=len(rows["already"]) / max(1, total_rows),
                             weight_share=cell.Dt.sum() / wsum, weight_share_negative=cell.loc[cell.Dt < 0, "Dt"].sum() / wsum))
            sa.append(dict(outcome=okey, cohort=g, treated=int(n_by_g[g]), counties_never=n_never,
                           county_years_never=len(d[d.cohort.isna()]), other_cohorts_as_control=0))

        # Callaway-Sant'Anna cells (the repo's own function) -----------------------------------------
        wide = d.pivot_table(index="fips", columns="year", values="y", aggfunc="first")
        Xbase = est.base_period_covariates(d, cohorts, XCOLS, wide=wide)
        pt = pd.DataFrame(est.att_gt_table(wide, cohort_of, cohorts, years, Xbase=Xbase, use_cov=True))
        if pt.empty:
            continue
        pt.insert(0, "outcome", okey)
        cs_cells.append(pt)
        for g, s in pt.groupby("cohort"):
            post, e0 = s[s.event_time >= 0], s[s.event_time == 0]
            cs_sum.append(dict(outcome=okey, cohort=int(g), treated_in_cells=int(s.n_treated.max()), n_cells=len(s), n_post_cells=len(post),
                               control_at_e0=int(e0.n_control.iloc[0]) if len(e0) else np.nan,
                               control_min_post=int(post.n_control.min()) if len(post) else np.nan,
                               control_max_post=int(post.n_control.max()) if len(post) else np.nan,
                               control_min_all=int(s.n_control.min()), control_max_all=int(s.n_control.max()), counties_never=n_never))
    tables = {"sample": pd.DataFrame(sample), "twfe_pool": pd.DataFrame(twfe), "cs_summary": pd.DataFrame(cs_sum),
              "cs_cells": pd.concat(cs_cells, ignore_index=True), "sa_pool": pd.DataFrame(sa)}
    return tables, kept


def draw(cs_cells, kept):
    """3 x 3 grid: rows = outcomes, columns = cohorts; stacked TWFE pool by status, CS n_control, Sun-Abraham controls, by calendar year."""
    figstyle.apply_style()
    fig, axes = figstyle.new_grid(len(FIGURE_OUTCOMES), 3, width="double", height_mm=150.0)
    for r, okey in enumerate(FIGURE_OUTCOMES):
        d, cohorts, years = kept[okey]
        for c in range(3):
            ax = axes[r, c]
            if c >= len(cohorts):
                ax.axis("off")
                continue
            g = cohorts[c]
            pool = status_pool(d, g, years)
            ax.stackplot(years, pool["never"], pool["notyet"], pool["already"], colors=[COL["never"], COL["notyet"], COL["already"]],
                         alpha=0.35, linewidth=0)
            cs = cs_cells[(cs_cells.outcome == okey) & (cs_cells.cohort == g)].sort_values("year")
            ax.plot(cs.year, cs.n_control, color=COL["cs"], marker="o", ms=2)
            ax.plot(years, pool["never"], color=COL["sa"], ls="--")
            ax.axvline(g, color="grey", lw=0.5, ls=":")
            ax.set_title(f"{okey}, cohort {g} ({d[d.cohort == g].fips.nunique()} treated)", loc="left", fontsize=6.5)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            ax.set_ylim(0, None)
            if c == 0:
                ax.set_ylabel("Counties")
            if r == len(FIGURE_OUTCOMES) - 1:
                ax.set_xlabel("Year")
    handles = [Patch(fc=COL["never"], alpha=0.35), Patch(fc=COL["notyet"], alpha=0.35), Patch(fc=COL["already"], alpha=0.35),
               Line2D([], [], color=COL["cs"], marker="o", ms=2), Line2D([], [], color=COL["sa"], ls="--")]
    labels = ["TWFE pool: never treated", "TWFE pool: not yet treated", "TWFE pool: already treated (forbidden)",
              "Callaway-Sant'Anna n_control (outcome in t and g-1)", "Sun-Abraham controls (never treated)"]
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    return fig


def main():
    tables, kept = build()
    for name, t in tables.items():
        path = out_file(CONTROLS_DIR, TAG, f"{figstyle.dated(name)}.csv")
        t.to_csv(path, index=False)
        print(f"{os.path.basename(path)}: {len(t)} rows")
    fig = draw(tables["cs_cells"], kept)
    pdf, png = figstyle.save_figure(fig, CONTROLS_DIR, f"{TAG}_control_groups_by_cohort")
    print(f"figure: {pdf.name}, {png.name}")


if __name__ == "__main__":
    main()
