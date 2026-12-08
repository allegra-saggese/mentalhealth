#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script4f-figures.py -- the estimator-comparison figures (exhibit script; reads result files, no estimation).

Sections (run in this order; select with --only, e.g. --only triangulation permutation):
  triangulation       forest plot of the estimator triangulation, one figure per design     (was script4zb)
  treatment-by-model  every treatment against every model: one figure per model + one overall (was script4zd)
  permutation         permutation null distributions and p-values                            (was script4zf)
  pretrends-leads     outcome leads for T1, T3, T4, E2, E3 with a dotted straight-line fit    (new 2026-10-26, D-55)
  pretrends-controls  pre-trend coefficients of the 8 selected controls, x-y panels with fits (new, D-55)
  pretrends-raw       raw pre-period paths, treated vs never-treated counties, outcomes        (new, D-55)
  pretrends-controls-raw  the same raw paths for the 8 selected controls                      (new, D-55)
Reads:   (Data/output/tables/, by the tag of the section that wrote them; naming: packages.py)
         triangulation: 4d-estimators_{overall_estimates,agreement,samples}, 4a-species_outcome_within_sd
         treatment-by-model: 4d-treatment-by-model_treatment_by_model, 4a-species_outcome_within_sd
         permutation: 4c-permutation_{permutation_pvalues*,null_draws*}
         pretrends-*: 4b-leads_leads_coefficients, 4b-controls_{control_pretrend_lags,control_pretrends},
                      4b-pretrends_{pretrend_raw_means,pretrend_fits}   (written by script4b-diagnostics.py --only controls pretrends)
         (--quick reads the -quick tags of 4d / 4c and writes -quick tags; triangulation has no quick mode)
Writes:  Data/output/figures/YYYY-MM-DD_4f-triangulation_triangulation_{first_expansion,first_entry}.{pdf,png}
         YYYY-MM-DD_4f-treatment-by-model_treatment_by_model_{model, all_models}.{pdf,png}
         YYYY-MM-DD_4f-permutation_permutation_inference.{pdf,png}
         YYYY-MM-DD_4f-pretrends_pretrends_{leads_mental_health, leads_crime, controls, raw_<design>_outcomes, raw_<design>_controls}.{pdf,png}
         YYYY-MM-DD_4f-slides_<stem>__{main,backup}.{pdf,png}   (sections slides, slides-other)
         YYYY-MM-DD_4f-slides_{forest_a2_treatment_grid,forest_species_dairy}__talk.{pdf,png}   (section slides-talk: two outcomes,
         rows named in words, for deck_research_talk.tex; same result files as section slides)
         YYYY-MM-DD_4f-slides_forest_triangulation3_{first_expansion,first_entry}__{main,backup}.{pdf,png}   (section
         slides-triangulation-three: Callaway-Sant'Anna, TWFE and Stacked only; same result files as section slides)
Run:     PYTHONHASHSEED=0 python3 script4f-figures.py [--only triangulation|treatment-by-model|permutation ...] [--quick]
Style:   figstyle.py (Nature/Science), checked with scripts/figure_check.py. Output folders keep their old names so no reader moves.
"""
import argparse
import os
import re

import matplotlib as mpl
import numpy as np
import pandas as pd

import figstyle
from matplotlib.ticker import MaxNLocator
from estimators import INCLUDE_LPDID                       # False: LP-DiD is not drawn (D-57); the rows stay in the older result files
from packages import out_glob, out_latest, tagged
from script4_treatment import OUTCOMES, figs_dir, tables_dir

# Outcome labels shared by the treatment-by-model and permutation figures.

SHORT_OUTCOME = {"Poor MH Days": "Poor MH Days", "Frequent Mental Distress": "Freq. mental distress", "Deaths of Despair": "Deaths of despair",
                 "Aggravated Assault": "Aggravated assault", "Assault, all severities": "Assault, all", "Violence index (partial)": "Violence index",
                 "NIBRS curated total": "NIBRS total"}


# =============================================================== section triangulation (was script4zb)
CS, TW = "Callaway-Sant'Anna (benchmark)", "TWFE (static, reference)"
ROWS = [r for r in [(CS, "Callaway-Sant'Anna", "black"), (TW, "TWFE (reference)", "grey"),
                    ("LP-DiD", "LP-DiD", "blue"), ("Sun-Abraham", "Sun-Abraham", "vermillion"),
                    ("Imputation (did2s)", "Imputation", "green"), ("de Chaisemartin-D'Haultfoeuille", "dCDH", "orange"),
                    ("Stacked DiD", "Stacked", "purple")] if INCLUDE_LPDID or r[0] != "LP-DiD"]
ESTIMATOR_COLOUR = {**figstyle.PALETTE, "grey": "#8c8c8c"}
DESIGNS = {"first expansion": "first_expansion", "first entry (clean controls)": "first_entry"}


def triangulation_panel(ax, data, ag, sd, outcome, letter, n_text):
    cs = data[data.estimator == CS].iloc[0]
    ax.axvspan(cs.ci_lo / sd, cs.ci_hi / sd, color=ESTIMATOR_COLOUR["sky"], alpha=0.25, lw=0)
    ax.axvline(0, color="black", lw=0.5, ls=":")
    for k, (name, _, colour) in enumerate(ROWS):
        r = data[data.estimator == name]
        if r.empty:
            continue
        r = r.iloc[0]
        a = ag[ag.estimator == name]
        filled = name in (CS,) or (len(a) and bool(a.agrees.iloc[0]))
        marker = "D" if name == CS else ("s" if name == TW else "o")
        ax.errorbar(r.est / sd, k, xerr=[[(r.est - r.ci_lo) / sd], [(r.ci_hi - r.est) / sd]], fmt=marker, ms=3.2, lw=0.8,
                    capsize=1.2, color=ESTIMATOR_COLOUR[colour], mfc=ESTIMATOR_COLOUR[colour] if filled else "white", mew=0.8)
    ax.set_yticks(range(len(ROWS)), [lab for _, lab, _ in ROWS])
    ax.set_ylim(len(ROWS) - 0.4, -0.6)
    ax.set_xlabel("Effect (within-county SD of the outcome)")
    ax.set_title(outcome, loc="left", fontsize=6.5, pad=2)
    figstyle.panel_label(ax, letter)
    ax.text(1.0, 1.0, n_text, transform=ax.transAxes, ha="right", va="bottom", fontsize=5, color="#555555")   # above the axes: no overlap



def triangulation():
    """One forest-plot figure per design: a panel per outcome, a row per estimator, in within-county SD of the outcome."""
    overall = pd.read_csv(out_latest(tables_dir, "4d-estimators", "*_overall_estimates.csv"))
    agree = pd.read_csv(out_latest(tables_dir, "4d-estimators", "*_agreement.csv"))
    agree = agree[agree.estimator.isin([n for n, _, _ in ROWS])]       # the agreement count is over the estimators drawn (3 of 4 rule, D-57)
    samples = pd.read_csv(out_latest(tables_dir, "4d-estimators", "*_samples.csv"))
    within_sd = pd.read_csv(out_latest(tables_dir, "4a-species", "*_outcome_within_sd.csv"),
                            index_col=0)["within_county_sd"]
    figstyle.apply_style()

    for design, tag in DESIGNS.items():
        fig, axes = figstyle.new_grid(4, 2, width="double", height_mm=185.0)
        fig.get_layout_engine().set(rect=(0, 0.075, 1, 0.925))
        flat = list(axes.ravel())
        for i, outcome in enumerate(OUTCOMES):
            d = overall[(overall.design == design) & (overall.outcome == outcome)]
            ag = agree[(agree.design == design) & (agree.outcome == outcome)]
            s = samples[(samples.design == design) & (samples.outcome == outcome)].iloc[0]
            triangulation_panel(flat[i], d, ag, float(within_sd[outcome]), outcome, "abcdefg"[i],
                  f"{int(s.counties):,} counties, {int(s.treated_counties)} treated")
        key = flat[-1]
        key.axis("off")
        pm = agree[(agree.design == design) & (agree.outcome == "Poor MH Days")]
        key.text(0.0, 0.95, "How to read", fontsize=6.5, fontweight="bold", va="top", transform=key.transAxes)
        key.text(0.0, 0.80, "Filled marker: agrees with Callaway-Sant'Anna\n(same sign, inside its 95% interval; D-45).\n"
                 "Open marker: does not agree.\nShaded band: Callaway-Sant'Anna 95% interval.\nDiamond: benchmark. Square: TWFE, for reference.",
                 fontsize=5.8, va="top", transform=key.transAxes, linespacing=1.4)
        key.text(0.0, 0.18, f"Poor MH Days: {int(pm.agrees.sum())} of {len(pm)} estimators agree.", fontsize=6, va="bottom",
                 transform=key.transAxes)
        fig.text(0.005, 0.005,
                 "Overall post-treatment ATT with 95% interval, one common complete-case sample per outcome; standard errors clustered by state "
                 "(CS: state bootstrap,\n300 draws); imputation drops counties with a single untreated observation; dCDH" + (" and LP-DiD stop" if INCLUDE_LPDID else " stops") + " at event "
                 "time 8. Design: " + design + ".\nSource: script4za-estimator-triangulation.py; agreement rule D-45; scale: within-county SD "
                 "(script4x).", fontsize=5, va="bottom", ha="left", color="#333333")
        pdf, png = figstyle.save_figure(fig, figs_dir, tagged("4f-triangulation", f"triangulation_{tag}"))
        print("wrote", pdf, png)


# =============================================================== section treatment-by-model (was script4zd)
MODELS = [m for m in ["TWFE", "Callaway-Sant'Anna", "LP-DiD", "Sun-Abraham", "Imputation", "dCDH", "Stacked DiD"] if INCLUDE_LPDID or m != "LP-DiD"]
TREATMENTS = ["E2", "E3", "T1", "T3", "T4"]
SHORT_TREATMENT = {"E2": "E2 first expansion", "E3": "E3 first entry", "T1": "T1 presence", "T3": "T3 per 10k", "T4": "T4 log count"}
TREATMENT_COLOUR = {"E2": "vermillion", "E3": "black", "T1": "blue", "T3": "green", "T4": "purple"}   # five hues that stay distinct



def robust_xlim(rows):
    """Axis limits from the bulk of the intervals: an interval more than 4x the median half-width is drawn clipped."""
    lo, hi = np.array([r.ci_lo for r in rows]), np.array([r.ci_hi for r in rows])
    half = (hi - lo) / 2
    keep = half <= 4 * np.median(half)
    a, b = min(lo[keep].min(), 0.0), max(hi[keep].max(), 0.0)
    pad = 0.06 * (b - a)
    return a - pad, b + pad


def draw(ax, y, row, xlim):
    """One estimate on row position y; an interval beyond the axis is clipped with an arrow and its values are printed."""
    c = figstyle.PALETTE[TREATMENT_COLOUR[row.treatment_id]]
    filled = row.ci_lo > 0 or row.ci_hi < 0
    clipped = row.ci_lo < xlim[0] or row.ci_hi > xlim[1]
    if not clipped:
        ax.errorbar(row.est, y, xerr=[[row.est - row.ci_lo], [row.ci_hi - row.est]], fmt="o", ms=3.2, lw=0.8, capsize=1.2,
                    color=c, mfc=c if filled else "white", mew=0.8)
        return
    ax.plot([max(row.ci_lo, xlim[0]), min(row.ci_hi, xlim[1])], [y, y], color=c, lw=0.8)
    if xlim[0] <= row.est <= xlim[1]:
        ax.plot(row.est, y, "o", ms=3.2, color=c, mfc=c if filled else "white", mew=0.8)
    if row.ci_hi > xlim[1]:
        ax.plot(xlim[1], y, ">", ms=3.2, color=c, clip_on=False)
    if row.ci_lo < xlim[0]:
        ax.plot(xlim[0], y, "<", ms=3.2, color=c, clip_on=False)
    ax.text(xlim[1], y - 0.3, f"{row.est:.2f} ({row.ci_lo:.2f}, {row.ci_hi:.2f})", fontsize=4.5, color=c, ha="right", va="bottom")


def style(ax, letter, title, n_rows, xlim):
    ax.set_xlim(xlim)
    ax.axvline(0, color="black", lw=0.5, ls=":")
    ax.set_xlabel("Effect (within-county SD of the outcome)")
    ax.set_title(title, loc="left", fontsize=6.5, pad=2)
    figstyle.panel_label(ax, letter)
    ax.set_ylim(n_rows - 0.4, -0.6)


def key_panel(ax, lines, colours=True):
    ax.axis("off")
    ax.text(0.0, 0.97, "How to read", fontsize=6.5, fontweight="bold", va="top", transform=ax.transAxes)
    ax.text(0.0, 0.85, "Filled marker: the 95% interval excludes zero.\nOpen marker: it includes zero.\nArrow: interval runs past the axis (values printed).", fontsize=5.8, va="top",
            transform=ax.transAxes, linespacing=1.4)
    if colours:
        for k, tid in enumerate(TREATMENTS):
            yy = 0.58 - 0.09 * k
            ax.plot([0.02], [yy], "o", color=figstyle.PALETTE[TREATMENT_COLOUR[tid]], ms=3.5, transform=ax.transAxes, clip_on=False)
            ax.text(0.07, yy, SHORT_TREATMENT[tid], fontsize=5.8, va="center", transform=ax.transAxes)
    for k, line in enumerate(lines):
        ax.text(0.0, 0.10 - 0.07 * k, line, fontsize=5.5, va="top", transform=ax.transAxes, color="#444444")




def treatment_by_model(quick=False):
    """Format A: one figure per model (panel per outcome, line per treatment). Format B: one figure, a panel per model."""
    OUT_DIR = figs_dir
    TAG = "4f-treatment-by-model" + ("-quick" if quick else "")    # output-name tag (packages.py); was folder script4zd

    res = pd.read_csv(out_latest(tables_dir, "4d-treatment-by-model" + ("-quick" if quick else ""), "*_treatment_by_model.csv"))
    sd = pd.read_csv(out_latest(tables_dir, "4a-species", "*_outcome_within_sd.csv"), index_col=0)["within_county_sd"]
    for c in ("est", "ci_lo", "ci_hi"):
        res[c] = res[c] / res.outcome.map(sd)                       # in within-county SDs of the outcome
    chg = res[(res.model == "dCDH") & res.note.notna()].copy()
    chg["avg"] = chg.note.str.extract(r"average first change ([+-]?[\d.]+)").astype(float)
    SWITCH = chg.groupby("treatment_id").avg.mean().to_dict()      # average first change by treatment, for the note
    figstyle.apply_style()
    NOTE = ("Overall post-treatment effect with 95% interval, in within-county SD of the outcome; a filled marker means the interval excludes zero. "
            "TWFE: per one unit of the treatment.\ndCDH for T1, T3, T4: effect of the treatment changes counties experienced (average first change: "
            + ", ".join(f"{k} {v:+.2f}" for k, v in sorted(SWITCH.items())) + "), not per unit. Cohort-based models exist for E2 and E3 only. "
            "Units of T1, T3, T4, E2, E3 differ, so\nline-to-line magnitudes are not comparable. Sources: script4zc (this table), script4za, script4a; scale: script4x.")


    # ---------------- format A: one figure per model, a panel per outcome, a line per treatment
    for model in MODELS:
        m = res[res.model == model]
        treats = [t for t in TREATMENTS if t in set(m.treatment_id)]
        if not treats:
            continue
        k = len(treats)
        fig, axes = figstyle.new_grid(4, 2, width="double", height_mm=min(4 * (5 * k + 24) + 22, 240))
        fig.get_layout_engine().set(rect=(0, 0.085, 1, 0.915))
        flat = list(axes.ravel())
        for i, outcome in enumerate(OUTCOMES):
            ax = flat[i]
            sub = m[(m.outcome == outcome) & m.treatment_id.isin(treats)]
            xl = robust_xlim(list(sub.itertuples()))
            for j, tid in enumerate(treats):
                r = m[(m.treatment_id == tid) & (m.outcome == outcome)]
                if len(r):
                    draw(ax, j, r.iloc[0], xl)
            ax.set_yticks(range(k), [SHORT_TREATMENT[t] for t in treats])
            style(ax, "abcdefg"[i], outcome, k, xl)
        key_panel(flat[-1], [f"Model: {model}"], colours=False)
        fig.text(0.005, 0.005, NOTE, fontsize=5, va="bottom", ha="left", color="#333333")
        stem = "treatment_by_model_" + re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
        print("wrote", *figstyle.save_figure(fig, figs_dir, tagged(TAG, stem)))

    # ---------------- format B: one figure, a panel per model, colour = treatment, a row per outcome
    fig, axes = figstyle.new_grid(4, 2, width="double", height_mm=232.0)
    fig.get_layout_engine().set(rect=(0, 0.075, 1, 0.925))
    flat = list(axes.ravel())
    outs = list(OUTCOMES)
    for i, model in enumerate(MODELS):
        ax = flat[i]
        m = res[res.model == model]
        treats = [t for t in TREATMENTS if t in set(m.treatment_id)]
        offsets = np.linspace(-0.3, 0.3, len(TREATMENTS))
        xl = robust_xlim(list(m[m.treatment_id.isin(treats)].itertuples()))
        for o, outcome in enumerate(outs):
            for tid in treats:
                r = m[(m.treatment_id == tid) & (m.outcome == outcome)]
                if len(r):
                    draw(ax, o + offsets[TREATMENTS.index(tid)], r.iloc[0], xl)
        ax.set_yticks(range(len(outs)), [SHORT_OUTCOME[o] for o in outs] if i % 2 == 0 else [""] * len(outs))
        style(ax, "abcdefg"[i], model, len(outs), xl)
    key_panel(flat[-1], ["Rows: outcomes. Each row has up to five", "colours, one per treatment."], colours=True)
    fig.text(0.005, 0.005, NOTE, fontsize=5, va="bottom", ha="left", color="#333333")
    print("wrote", *figstyle.save_figure(fig, figs_dir, tagged(TAG, "treatment_by_model_all_models")))


# =============================================================== section permutation (was script4zf)
EXPANSION, ENTRY = "first expansion", "first entry (clean controls)"



def permutation(quick=False):
    """Panels a, b: null distributions of the TWFE coefficient for the two confirmatory outcomes; panel c: permutation p-values."""
    IN, TAG_IN = tables_dir, "4c-permutation" + ("-quick" if quick else "")
    OUT_DIR, TAG = figs_dir, "4f-permutation" + ("-quick" if quick else "")    # was folder script4zf

    def newest(pattern):
        """Concatenate the newest dated file per design suffix (the two designs may be written by separate runs)."""
        files = out_glob(tables_dir, TAG_IN, pattern)
        dates = sorted({os.path.basename(f)[:10] for f in files})
        return pd.concat([pd.read_csv(f) for f in files if os.path.basename(f).startswith(dates[-1])], ignore_index=True)


    pv = newest("*_permutation_pvalues*.csv")
    nd = newest("*_null_draws*.csv")
    figstyle.apply_style()
    fig, axes = figstyle.new_grid(2, 2, width="double", height_mm=120.0)
    fig.get_layout_engine().set(rect=(0, 0.1, 1, 0.9))
    ax_a, ax_b, ax_c, ax_note = axes.ravel()

    for ax, outcome, letter in ((ax_a, "Poor MH Days", "a"), (ax_b, "Frequent Mental Distress", "b")):
        null = nd[(nd.design == EXPANSION) & (nd.outcome == outcome)].coef.to_numpy()
        row = pv[(pv.design == EXPANSION) & (pv.outcome == outcome)].iloc[0]
        ax.hist(null, bins=40, color="#BBBBBB", edgecolor="white", lw=0.3)
        ax.axvline(row.observed_coef, color=figstyle.PALETTE["vermillion"], lw=1.0)
        ax.axvline(0, color="black", lw=0.5, ls=":")
        ax.set_xlabel("TWFE coefficient (" + ("days per month" if outcome == "Poor MH Days" else "per 100,000") + ")")
        ax.set_ylabel("Permutations")
        ax.set_title(outcome, loc="left", fontsize=6.5, pad=2)
        ax.text(0.03, 0.95, f"Observed {row.observed_coef:.3g}\nPermutation mean {null.mean():.3g}\np = {row.p_perm_coef:.3f}", transform=ax.transAxes, ha="left", va="top", bbox=dict(facecolor="white", edgecolor="none", pad=1.0),
                fontsize=5.8, color=figstyle.PALETTE["vermillion"])
        figstyle.panel_label(ax, letter)

    outs = list(OUTCOMES)
    for k, (design, colour, label) in enumerate(((EXPANSION, "vermillion", "First expansion (E2)"), (ENTRY, "black", "First entry (E3)"))):
        sub = pv[pv.design == design].set_index("outcome")
        ys = [i + (-0.15 if k == 0 else 0.15) for i, o in enumerate(outs) if o in sub.index]
        ps = [sub.loc[o, "p_perm_coef"] for o in outs if o in sub.index]
        ax_c.plot(ps, ys, "o", ms=3.2, color=figstyle.PALETTE[colour], mfc=figstyle.PALETTE[colour] if False else "white", mew=0.8,
                  label=label)
        filled = [i for i, p in enumerate(ps) if p <= 0.05]
        ax_c.plot([ps[i] for i in filled], [ys[i] for i in filled], "o", ms=3.2, color=figstyle.PALETTE[colour])
    ax_c.axvline(0.05, color="black", lw=0.5, ls=":")
    ax_c.set_xscale("log")
    ax_c.set_xlim(0.006, 1.3)
    ax_c.set_yticks(range(len(outs)), [SHORT_OUTCOME[o] for o in outs])
    ax_c.set_ylim(len(outs) - 0.4, -0.6)
    ax_c.set_xlabel("Permutation p-value (two-sided, log scale)")
    figstyle.panel_label(ax_c, "c")
    ax_note.axis("off")
    ax_note.text(0.0, 0.95, "How to read", fontsize=6.5, fontweight="bold", va="top", transform=ax_note.transAxes)
    ax_note.text(0.0, 0.82, "Grey bars: coefficients obtained when each state's first-treated\nyears are shuffled among its treated counties "
                 "(never-treated\ncounties fixed). Red line: the observed coefficient. The p-value\nis the share of shuffles at least as large in absolute value.\n"
                 "The permutation mean is not zero, so the test compares the observed\ncoefficient with this distribution, not with zero.\nPanel c: filled marker, p <= 0.05; open marker, p > 0.05.", fontsize=5.6, va="top", transform=ax_note.transAxes, linespacing=1.4)
    n_draws, n_states = int(pv.draws.iloc[0]), int(pv.states_with_shuffle.min())
    fig.text(0.005, 0.005, f"TWFE with county and year fixed effects and the 8 pre-committed controls; samples as in script4za. {n_draws:,} permutations, seed "
             f"{int(pv.seed.iloc[0])}; p = (1 + #{{|null| >= |observed|}}) / (1 + {n_draws:,}).\nTests the sharp null of no effect in any county, conditional on each state's "
             "treated counties and cohorts; only states with two or more different cohorts can be shuffled.\nSources: script4ze (this table), script4za (samples).",
             fontsize=5, va="bottom", ha="left", color="#333333")
    h, l = ax_c.get_legend_handles_labels()
    ax_note.legend(h, l, loc="lower left", fontsize=5.8, frameon=False)
    print("wrote", *figstyle.save_figure(fig, figs_dir, tagged(TAG, "permutation_inference")))


# =============================================================== sections pretrends-* (new 2026-10-26, D-55)
# The dotted lines are ordinary least-squares straight lines through the plotted pre-period points, computed in
# script4b-diagnostics.py (pretrend_fits.csv). They describe the drift; the pre-trend tests are in leads_joint_tests.csv.
PRE_FIG_DIR = figs_dir    # output-name tag "4f-pretrends" (sections pretrends-*); was folder script4f
MENTAL_OUTCOMES = ["Poor MH Days", "Frequent Mental Distress", "Deaths of Despair"]
CRIME_OUTCOMES = ["Aggravated Assault", "Assault, all severities", "Violence index (partial)", "NIBRS curated total"]
DOTTED = dict(ls=":", lw=1.1)


def _fit_line(ax, fits, x_range, colour, **where):
    """Dotted line from the saved slope and intercept; `where` picks the row of pretrend_fits.csv."""
    m = fits
    for k, v in where.items():
        m = m[m[k] == v]
    if m.empty or m.slope.isna().iloc[0]:
        return
    x = np.array(x_range, float)
    ax.plot(x, m.intercept.iloc[0] + m.slope.iloc[0] * x, color=colour, **DOTTED)


def _pre_inputs():
    fits = pd.read_csv(out_latest(tables_dir, "4b-pretrends", "*_pretrend_fits.csv"))
    return fits


def pretrends_leads():
    """Lead coefficients of the outcome on each treatment format (rows: outcomes, columns: treatments), with a dotted fit."""
    figstyle.apply_style()
    lc = pd.read_csv(out_latest(tables_dir, "4b-leads", "*_leads_coefficients.csv"))
    lc["x"] = np.where(lc.design == "lead test", -lc.lead, lc.lead)          # a lead k years ahead sits at -k
    fits = _pre_inputs()
    for tag, outs, h in (("mental_health", MENTAL_OUTCOMES, 92), ("crime", CRIME_OUTCOMES, 118)):
        fig, axes = figstyle.new_grid(len(outs), len(TREATMENTS), width="double", height_mm=h)
        fig.get_layout_engine().set(rect=(0, 0.11, 1, 0.89))
        for i, o in enumerate(outs):
            for j, t in enumerate(TREATMENTS):
                ax, g = axes[i, j], lc[(lc.treatment == t) & (lc.outcome == o)].sort_values("x")
                col = figstyle.PALETTE[TREATMENT_COLOUR[t]]
                ax.axhline(0, color="black", lw=0.4)
                ax.errorbar(g.x, g.beta, yerr=1.96 * g.se_state, fmt="o", ms=2.6, lw=0.7, capsize=1, color=col)
                _fit_line(ax, fits, [g.x.min(), g.x.max()], col, source="lead_coefficients", design=t, variable=o)
                ax.set_xlim(-8.6, -1.4) if t in ("E2", "E3") else ax.set_xlim(-4.6, -0.4)
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                if i == 0:
                    ax.set_title(SHORT_TREATMENT[t], fontsize=6.5, pad=2)
                if j == 0:
                    ax.set_ylabel(SHORT_OUTCOME[o], fontsize=6)
                if i == len(outs) - 1:
                    ax.set_xlabel("Years before treatment")
        fig.text(0.005, 0.005, "Coefficient on treatment k years ahead (T1, T3, T4: lead test; plotted at minus k) or on event time -8 to -2 (E2, E3: "
                 "event study), outcome units, 95% interval, SE clustered by state;\ncounty and year fixed effects, 8 pre-committed controls. Dotted line: "
                 "least-squares line through the plotted points (descriptive; tests in leads_joint_tests.csv). Each panel has its own y-axis.\n"
                 "Source: script4b-diagnostics.py (leads, pretrends); script4f-figures.py.", fontsize=5, va="bottom", ha="left", color="#333333")
        print("wrote", *figstyle.save_figure(fig, figs_dir, tagged("4f-pretrends", f"pretrends_leads_{tag}")))


def pretrends_controls():
    """Each selected control as the dependent variable in the event-study design: pre-period coefficients in SD, x-y panels."""
    figstyle.apply_style()
    lag = pd.read_csv(out_latest(tables_dir, "4b-controls", "*_control_pretrend_lags.csv"))
    ver = pd.read_csv(out_latest(tables_dir, "4b-controls", "*_control_pretrends.csv")).set_index("variable")
    fits = _pre_inputs()
    from script4_treatment import COVARIATE_ORDER
    ctrl = COVARIATE_ORDER[:8]
    fig, axes = figstyle.new_grid(2, 4, width="double", height_mm=100)
    fig.get_layout_engine().set(rect=(0, 0.09, 1, 0.91))
    col = figstyle.PALETTE["blue"]
    for ax, c, letter in zip(axes.ravel(), ctrl, "abcdefgh"):
        g = lag[(lag.variable == c) & (lag.lag < -1)].sort_values("lag")
        ax.axhline(0, color="black", lw=0.4)
        ax.errorbar(g.lag, g.estimate / g.outcome_sd, yerr=1.96 * g.se / g.outcome_sd, fmt="o", ms=2.6, lw=0.7, capsize=1, color=col)
        ax.plot([-1], [0], "o", ms=2.6, mfc="white", color=col, mew=0.7)           # reference year, zero by construction
        _fit_line(ax, fits, [g.lag.min(), -1], col, source="control_lag_coefficients", variable=c)
        ax.set_xlim(-6.6, -0.4)
        ax.set_title(f"{ver.loc[c, 'description']} ({ver.loc[c, 'n_pre_significant']} of {ver.loc[c, 'n_pre_coefs']} sig.)", fontsize=6, pad=2, loc="left")
        figstyle.panel_label(ax, letter)
        ax.set_xlabel("Years before first expansion")
        if ax in axes[:, 0]:
            ax.set_ylabel("Coefficient (SD of the control)")
    fig.text(0.005, 0.005, "Each control is the dependent variable of the E2 event study (first expansion), county and year fixed effects, 95% interval, SE "
             "clustered by state; reference year -1 (open marker).\nDotted line: least-squares line through the plotted points (descriptive). "
             "Title: pre-period coefficients significant at 5% out of those estimated.\nSource: script4b-diagnostics.py (controls); script4f-figures.py.",
             fontsize=5, va="bottom", ha="left", color="#333333")
    print("wrote", *figstyle.save_figure(fig, figs_dir, tagged("4f-pretrends", "pretrends_controls")))


def _raw_figures(kind):
    """Raw change since the year before treatment, treated vs never-treated counties, event times -8 to -1, dotted pre-period fits."""
    figstyle.apply_style()
    raw = pd.read_csv(out_latest(tables_dir, "4b-pretrends", "*_pretrend_raw_means.csv"))
    fits = _pre_inputs()
    ctrl_desc = pd.read_csv(out_latest(tables_dir, "4b-controls", "*_control_pretrends.csv")).set_index("variable").description
    names = {"E2": "first expansion (E2; also the timing of T3 and T4)", "E3": "first entry (E3; also the timing of T1)"}
    comparison = {"E2": "counties that never add or enter", "E3": "counties that never had a large dairy"}
    for d in ("E2", "E3"):
        sub = raw[(raw.design == d) & (raw.kind == kind) & (raw.event_time < 0)]
        labels = [v for v in sub.variable.unique()]
        fig, axes = figstyle.new_grid(2, 4, width="double", height_mm=100)
        fig.get_layout_engine().set(rect=(0, 0.1, 1, 0.9))
        for ax, v, letter in zip(axes.ravel(), labels, "abcdefgh"):
            g = sub[sub.variable == v].sort_values("event_time")
            ax.axhline(0, color="black", lw=0.4)
            for series, colour, ls, lab in (("treated", "vermillion", "-", "treated"), ("comparison", "blue", "-", "comparison")):
                c = figstyle.PALETTE[colour]
                ax.plot(g.event_time, g[series], color=c, lw=0.8, marker="o", ms=2.2, label=lab)
                _fit_line(ax, fits, [g.event_time.min(), -2], c, source="raw_mean", design=d, variable=v, series=series)
            ax.set_xlim(-8.6, -0.4)
            ax.set_title(SHORT_OUTCOME.get(v, ctrl_desc.get(v, v)), fontsize=6, pad=2, loc="left")
            figstyle.panel_label(ax, letter)
            ax.set_xlabel("Years before treatment")
            if ax in axes[:, 0]:
                ax.set_ylabel("Change since year -1")
        axes.ravel()[0].legend(frameon=False, fontsize=5.5, loc="best")
        for ax in axes.ravel()[len(labels):]:
            ax.axis("off")                                              # no empty axes with default ticks
        fig.text(0.005, 0.005, f"Design: {names[d]}, against {comparison[d]}. Mean change in the variable since the year before treatment,\n"
                 "averaged over cohorts weighted by treated counties (cohort-years with fewer than 10 treated or comparison counties are dropped). "
                 "No controls, no fixed effects.\nDotted lines: least-squares lines through event times -8 to -2 (descriptive). "
                 "Source: script4b-diagnostics.py (pretrends); script4f-figures.py.", fontsize=5, va="bottom", ha="left", color="#333333")
        print("wrote", *figstyle.save_figure(fig, figs_dir, tagged("4f-pretrends", f"pretrends_raw_{d}_{kind}s")))


def pretrends_raw():
    _raw_figures("outcome")


def pretrends_controls_raw():
    _raw_figures("control")


# =============================================================== section slides (new 2026-10-26, D-56)
# Slide-format redraws of every forest plot: 145 x 70 mm canvas, 8 pt text, placed at 1:1 in a 16:9 Beamer frame. The data are the same result
# files as the print figures above (nothing is estimated). Each plot is drawn twice: `main` = Poor MH Days, Frequent Mental Distress and
# Deaths of Despair (1 x 3 panels); `backup` = the four crime outcomes (2 x 2 panels), for the backup section of the deck.
SLIDE_DIR = figs_dir      # output-name tag "4f-slides" (sections slides, slides-other); was folder figs/slides
SLIDE_GROUPS = {"main": MENTAL_OUTCOMES, "backup": CRIME_OUTCOMES}
SPECIES = ["dairy", "beef", "hogs", "chickens"]
SPECIES_ROWS = [("T1", "T1 presence"), ("T3", "T3 per 10k"), ("T4", "T4 log count"), ("E2", "E2 first expansion"), ("CS", "Callaway-Sant'Anna")]
SCOPE_COLOUR = {"large": "blue", "all sizes": "grey"}


def _hex(name):
    return ESTIMATOR_COLOUR[name]


def _slide_xlim(lo, hi):
    """Axis limits from the bulk of the intervals; an interval more than 4x the median half-width is clipped with an arrow."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ok = np.isfinite(lo) & np.isfinite(hi)
    lo, hi = lo[ok], hi[ok]
    half = (hi - lo) / 2
    keep = half <= 4 * np.median(half)
    if not keep.any():                                   # e.g. a zero median half-width: keep every finite interval
        keep = np.ones_like(half, bool)
    a, b = min(lo[keep].min(), 0.0), max(hi[keep].max(), 0.0)
    pad = 0.06 * (b - a)
    return a - pad, b + pad


def _slide_interval(ax, y, r, xlim):
    """One estimate on row position y (a tidy-frame row); clipped intervals end in an arrow."""
    ms, face = 4.2, (r.colour if r.filled else "white")
    if r.lo >= xlim[0] and r.hi <= xlim[1]:
        ax.errorbar(r.est, y, xerr=[[r.est - r.lo], [r.hi - r.est]], fmt=r.marker, ms=ms, lw=1.0, capsize=1.5, color=r.colour, mfc=face, mew=0.9)
        return
    ax.plot([max(r.lo, xlim[0]), min(r.hi, xlim[1])], [y, y], color=r.colour, lw=1.0)
    if xlim[0] <= r.est <= xlim[1]:
        ax.plot(r.est, y, r.marker, ms=ms, color=r.colour, mfc=face, mew=0.9)
    if r.hi > xlim[1]:
        ax.plot(xlim[1], y, ">", ms=ms, color=r.colour, clip_on=False)
    if r.lo < xlim[0]:
        ax.plot(xlim[0], y, "<", ms=ms, color=r.colour, clip_on=False)


def slide_forest(tidy, panels, rows, row_labels, xlabel, stem, tag, series=None, series_style=None, bands=None, key=None, label_rows=True, titles=None):
    """Forest plot on a slide canvas. tidy: panel, row, series, est, lo, hi, colour, marker, filled. rows: row keys top to bottom.
    series: ordered series keys (offset within a row); series_style: {series: (label, colour, marker)} for the legend; bands: {panel: (lo, hi)}.
    key: [(label, colour)] or [(label, colour, marker)] drawn as one shared legend; with label_rows=False the rows carry no text, the key identifies them
    (every panel has the same rows, so the labels would only repeat). The canvas height follows the number of rows. titles: {panel: title}, default SHORT_OUTCOME."""
    n = len(panels)
    nrows, ncols = (1, n) if n <= 3 else (2, 2)
    series = series or [None]
    n_leg = len(key) if key else (len(series_style) if series_style else 0)
    leg_mm = 0.0 if not n_leg else (6.0 if n_leg <= 4 else 11.0)
    axes_mm = len(rows) * (5.0 if len(series) == 1 else 8.5)
    height = nrows * (axes_mm + 5.0) + 9.0 + leg_mm + (0.0 if label_rows else 0.0)
    fig, axes = figstyle.new_slide(nrows, ncols, height_mm=min(height, figstyle.SLIDE_HEIGHT_MM + 10.0))
    w = 0.30 if len(series) > 1 else 0.0
    offsets = dict(zip(series, np.linspace(-w, w, len(series)))) if len(series) > 1 else {series[0]: 0.0}
    for ax, p in zip(axes.ravel(), panels):
        sub = tidy[tidy.panel == p].dropna(subset=["est", "lo", "hi"])
        if sub.empty:
            ax.axis("off")
            continue
        xlim = _slide_xlim(sub.lo, sub.hi)
        if bands and p in bands:
            ax.axvspan(*bands[p], color=figstyle.PALETTE["sky"], alpha=0.25, lw=0)
        ax.axvline(0, color="black", lw=0.6, ls=":")
        for k, row in enumerate(rows):
            for s in series:
                m = sub[(sub.row == row) & ((sub.series == s) if s is not None else True)]
                if len(m):
                    _slide_interval(ax, k + offsets[s], m.iloc[0], xlim)
        ax.set_xlim(xlim)
        ax.set_ylim(len(rows) - 0.45, -0.55)
        if label_rows:
            ax.set_yticks(range(len(rows)), [row_labels[r] for r in rows] if ax in axes[:, 0] else [""] * len(rows))
        else:
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
        ax.set_title((titles or SHORT_OUTCOME)[p], loc="left", pad=2)
        if ax in axes[-1, :]:
            ax.set_xlabel(xlabel)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    entries = key if key else ([(l_, c_, m_) for l_, c_, m_ in series_style.values()] if series_style else [])
    if entries:
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], marker=(e[2] if len(e) > 2 else "o"), ls="", color=e[1], ms=4.2, label=e[0]) for e in entries]
        fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 4 if len(handles) > 5 else 5), frameon=False, columnspacing=1.0, handletextpad=0.2)
    print("wrote", *figstyle.save_figure(fig, SLIDE_DIR, tagged("4f-slides", f"{stem}__{tag}"), png_dpi=300))


def _emit(tidy, stem, rows, row_labels, xlabel, **kw):
    for tag, outs in SLIDE_GROUPS.items():
        slide_forest(tidy, outs, rows, row_labels, xlabel, stem, tag, **kw)


def _tidy(panel, row, est, lo, hi, colour, marker="o", series="", filled=None):
    t = pd.DataFrame({"panel": panel, "row": row, "series": series, "est": est, "lo": lo, "hi": hi, "colour": colour, "marker": marker})
    t["filled"] = ((t.lo > 0) | (t.hi < 0)) if filled is None else filled
    return t


def _within_sd():
    return pd.read_csv(out_latest(tables_dir, "4a-species", "*_outcome_within_sd.csv"), index_col=0)["within_county_sd"]


def slides_a2_grid():
    g = pd.read_csv(out_latest(tables_dir, "4a-designs", "*_A1_A2_treatment_grid.csv"))
    g = g[(g.registry == "A2") & g.treatment_id.isin(TREATMENTS)]
    colour = g.treatment_id.map(lambda t: _hex(TREATMENT_COLOUR[t]))
    rows = [t for t in TREATMENTS if t in set(g.treatment_id)]
    _emit(_tidy(g.outcome, g.treatment_id, g.beta, g.ci_lo, g.ci_hi, colour), "forest_a2_treatment_grid",
          rows, SHORT_TREATMENT, "Coefficient (outcome units)", key=[(SHORT_TREATMENT[t], _hex(TREATMENT_COLOUR[t])) for t in rows], label_rows=False)


def slides_species():
    res = pd.read_csv(out_latest(tables_dir, "4a-species", "*_species_results.csv"))
    sd = _within_sd()
    spec_colour = {**{t: _hex(TREATMENT_COLOUR[t]) for t in ("T1", "T3", "T4", "E2")}, "CS": _hex("black")}      # colour = specification
    scope_marker = {"large": "o", "all sizes": "s"}                                                            # shape = size class
    key = [(lab, spec_colour[k]) for k, lab in SPECIES_ROWS] + [(sc, "#8c8c8c", m_) for sc, m_ in scope_marker.items()]
    for sp in SPECIES:
        r = res[(res.species == sp) & res.estimator.isin([k for k, _ in SPECIES_ROWS])].copy()
        scale = r.outcome.map(sd)
        r["est_sd"], r["half"] = r.estimate / scale, 1.96 * r.se / scale
        _emit(_tidy(r.outcome, r.estimator, r.est_sd, r.est_sd - r.half, r.est_sd + r.half, r.estimator.map(spec_colour),
                    r.scope.map(scope_marker), series=r.scope), f"forest_species_{sp}", [k for k, _ in SPECIES_ROWS], dict(SPECIES_ROWS),
              "Effect (within-county SD)", series=list(SCOPE_COLOUR), key=key, label_rows=False)


def slides_triangulation(keep=None, stem="forest_triangulation"):
    """Forest of the overall estimates, one row per estimator, one figure per design. keep: estimator names to draw (default: every
    row of ROWS); with keep the legend shows each estimator's own marker, since few rows leave room to tell them apart by shape."""
    rows = [r for r in ROWS if keep is None or r[0] in keep]
    overall = pd.read_csv(out_latest(tables_dir, "4d-estimators", "*_overall_estimates.csv"))
    agree = pd.read_csv(out_latest(tables_dir, "4d-estimators", "*_agreement.csv"))
    sd = _within_sd()
    for design, tag in DESIGNS.items():
        o = overall[overall.design == design].copy()
        o = o[o.estimator.isin([n for n, _, _ in rows])]
        a = agree[agree.design == design][["outcome", "estimator", "agrees"]]
        o = o.merge(a, on=["outcome", "estimator"], how="left")             # merge resets the row index: scale after it, so the divisor aligns row by row
        k = o.outcome.map(sd)
        o["filled"] = (o.estimator == CS) | o.agrees.fillna(False).astype(bool)
        colour = o.estimator.map({n: _hex(c) for n, _, c in rows})
        shape = lambda e: "D" if e == CS else ("s" if e == TW else "o")
        marker = o.estimator.map(shape)
        bands = {out: (g.ci_lo.iloc[0] / sd[out], g.ci_hi.iloc[0] / sd[out]) for out, g in o[o.estimator == CS].groupby("outcome")}
        key = [(lab, _hex(c)) if keep is None else (lab, _hex(c), shape(n)) for n, lab, c in rows]
        _emit(_tidy(o.outcome, o.estimator, o.est / k, o.ci_lo / k, o.ci_hi / k, colour, marker, filled=o.filled), f"{stem}_{tag}",
              [n for n, _, _ in rows], {n: lab for n, lab, _ in rows}, "Effect (within-county SD)", bands=bands,
              key=key, label_rows=False)


def _tbm_results():
    res = pd.read_csv(out_latest(tables_dir, "4d-treatment-by-model", "*_treatment_by_model.csv"))
    sd = _within_sd()
    for c in ("est", "ci_lo", "ci_hi"):
        res[c] = res[c] / res.outcome.map(sd)
    return res


def slides_treatment_by_model():
    res = _tbm_results()
    for model in MODELS:                                              # one figure per model: rows = treatments
        m = res[res.model == model]
        treats = [t for t in TREATMENTS if t in set(m.treatment_id)]
        colour = m.treatment_id.map(lambda t: _hex(TREATMENT_COLOUR[t]))
        stem = "forest_treatment_by_model_" + re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
        _emit(_tidy(m.outcome, m.treatment_id, m.est, m.ci_lo, m.ci_hi, colour), stem, treats, SHORT_TREATMENT, "Effect (within-county SD)",
              key=[(SHORT_TREATMENT[t], _hex(TREATMENT_COLOUR[t])) for t in treats], label_rows=False)
    # all models together: panels = outcomes, rows = models, one offset slot per treatment
    colour = res.treatment_id.map(lambda t: _hex(TREATMENT_COLOUR[t]))
    style = {t: (SHORT_TREATMENT[t], _hex(TREATMENT_COLOUR[t]), "o") for t in TREATMENTS}
    _emit(_tidy(res.outcome, res.model, res.est, res.ci_lo, res.ci_hi, colour, series=res.treatment_id), "forest_treatment_by_model_all_models",
          MODELS, {m: m for m in MODELS}, "Effect (within-county SD)", series=TREATMENTS, series_style=style)


def _have(section, stem):
    """True when a script4g result file exists; the spillover forests are skipped (and it is said) before that script has been run."""
    ok = bool(out_glob(tables_dir, f"4g-{section}", f"*_{stem}.csv"))
    if not ok:
        print(f"spillover forest skipped: no 4g-{section} {stem} file")
    return ok


def slides_donut():
    """Donut check (script4g): the first-expansion and first-entry estimates, and the TWFE estimates of T1, T3, T4, as the never-treated
    counties within 50 and 100 km of a treated county are dropped. Effects in within-county SD of the outcome."""
    r = pd.read_csv(out_latest(tables_dir, "4g-donut", "*_donut_results.csv"))
    sd = _within_sd()
    k = r.outcome.map(sd)
    r = r.assign(est=r.estimate / k, lo=(r.estimate - 1.96 * r.se) / k, hi=(r.estimate + 1.96 * r.se) / k)
    label = {0: "All comparison counties", 50: "Drop within 50 km", 100: "Drop within 100 km"}
    style = {"TWFE": ("TWFE", _hex("blue"), "o"), "Callaway-Sant'Anna": ("Callaway-Sant'Anna", _hex("black"), "D")}
    for design, stem in (("E2", "first_expansion"), ("E3", "first_entry")):
        g = r[r.design == design]
        _emit(_tidy(g.outcome, g.radius_km, g.est, g.lo, g.hi, g.estimator.map(lambda e: style[e][1]), g.estimator.map(lambda e: style[e][2]), series=g.estimator),
              f"forest_donut_{stem}", list(label), label, "Effect (within-county SD)", series=list(style), series_style=style)
    g = r[r.design.isin(["T1", "T3", "T4"])]
    tstyle = {t: (SHORT_TREATMENT[t], _hex(TREATMENT_COLOUR[t]), "o") for t in ("T1", "T3", "T4")}
    _emit(_tidy(g.outcome, g.radius_km, g.est, g.lo, g.hi, g.design.map(lambda t: tstyle[t][1]), series=g.design),
          "forest_donut_dose", list(label), label, "Effect (within-county SD)", series=list(tstyle), series_style=tstyle)


def slides_durbin():
    """Spatial Durbin model (script4g): direct, indirect (spillover) and total effect of each treatment, in within-county SD of the outcome;
    intervals are the maximum-likelihood simulation standard errors (the state-block bootstrap, confirmatory family only, is in the table)."""
    r = pd.read_csv(out_latest(tables_dir, "4g-durbin", "*_durbin_results.csv"))
    r = r[r.w.str.startswith("W_dist")]
    sd = _within_sd()
    k = r.outcome.map(sd)
    style = {"direct": ("Direct", _hex("blue"), "o"), "indirect": ("Indirect (spillover)", _hex("vermillion"), "s"), "total": ("Total", _hex("black"), "D")}
    rows = []
    for eff, (_, colour, marker) in style.items():
        est, se = r[eff] / k, 1.96 * r["se_" + eff] / k
        rows.append(_tidy(r.outcome, r.treatment_id, est, est - se, est + se, colour, marker, series=eff))
    _emit(pd.concat(rows, ignore_index=True), "forest_durbin", ["T1", "T3", "T4", "E2"], SHORT_TREATMENT, "Effect (within-county SD)",
          series=list(style), series_style=style)


TALK_OUTCOMES = ["Poor MH Days", "Frequent Mental Distress"]          # deck_research_talk: the two mental-health outcomes only
TALK_TITLES = {"Poor MH Days": "Poor mental health days", "Frequent Mental Distress": "Frequent Mental Distress"}
TALK_ROWS = {"T1": "Presence (0/1)", "T3": "Per 10,000 residents", "T4": "Log(1 + count)", "E2": "First expansion",
             "CS": "Callaway-Sant'Anna"}


def slides_talk():
    """The treatment grid and the dairy large-vs-all-sizes plot for the research-talk appendix: two outcomes, rows named in words
    (no T-codes), so the plot reads without a key. Same result files as slides_a2_grid and slides_species; tag `talk`."""
    figstyle.apply_style("slide")
    g = pd.read_csv(out_latest(tables_dir, "4a-designs", "*_A1_A2_treatment_grid.csv"))
    rows = ["T1", "T3", "T4", "E2"]
    g = g[(g.registry == "A2") & g.treatment_id.isin(rows)]
    slide_forest(_tidy(g.outcome, g.treatment_id, g.beta, g.ci_lo, g.ci_hi, g.treatment_id.map(lambda t: _hex(TREATMENT_COLOUR[t]))),
                 TALK_OUTCOMES, rows, TALK_ROWS, "Coefficient (outcome units)", "forest_a2_treatment_grid", "talk", titles=TALK_TITLES)
    res = pd.read_csv(out_latest(tables_dir, "4a-species", "*_species_results.csv"))
    sd = _within_sd()
    spec_colour = {**{t: _hex(TREATMENT_COLOUR[t]) for t in rows}, "CS": _hex("black")}
    scope_marker = {"large": "o", "all sizes": "s"}
    r = res[(res.species == "dairy") & res.estimator.isin(list(TALK_ROWS))].copy()
    scale = r.outcome.map(sd)
    r["est_sd"], r["half"] = r.estimate / scale, 1.96 * r.se / scale
    slide_forest(_tidy(r.outcome, r.estimator, r.est_sd, r.est_sd - r.half, r.est_sd + r.half, r.estimator.map(spec_colour),
                       r.scope.map(scope_marker), series=r.scope), TALK_OUTCOMES, list(TALK_ROWS), TALK_ROWS,
                 "Effect (within-county SD)", "forest_species_dairy", "talk", series=list(SCOPE_COLOUR),
                 key=[("Large dairy operations (500+ milk cows)", "#8c8c8c", "o"), ("Dairy operations of all sizes", "#8c8c8c", "s")],
                 titles=TALK_TITLES)


THREE_ESTIMATORS = [CS, TW, "Stacked DiD"]     # benchmark, reference, and the stacked design, for a slide that names each one


def slides_triangulation_three():
    """The triangulation forest with three estimators only (Callaway-Sant'Anna, TWFE, Stacked). Same result files, scale, colours and
    agreement rule as slides_triangulation; the other estimators stay in the full figure and in the 4e tables."""
    figstyle.apply_style("slide")
    slides_triangulation(keep=THREE_ESTIMATORS, stem="forest_triangulation3")


def slides():
    figstyle.apply_style("slide")
    for fn in (slides_a2_grid, slides_species, slides_triangulation, slides_treatment_by_model):
        fn()
    if _have("donut", "donut_results"):
        slides_donut()
    if _have("durbin", "durbin_results"):
        slides_durbin()


# ---------------------------------------------------------------- slides: the non-forest figures of the deck
def slide_panels(panels, draw, stem, tag, xlabel=None, ylabel=None, grid=None, height_mm=figstyle.SLIDE_HEIGHT_MM, handles=None, small=False):
    """Slide canvas with one panel per entry of `panels`; draw(ax, panel_key) fills a panel. small=True: 7 pt text for dense 8-panel grids."""
    n = len(panels)
    nrows, ncols = grid or ((1, n) if n <= 3 else (2, 2))
    with mpl.rc_context({"font.size": 7, "axes.titlesize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7.5} if small else {}):
        fig, axes = figstyle.new_slide(nrows, ncols, height_mm=height_mm)
        for ax, p in zip(axes.ravel(), panels):
            draw(ax, p)
            if xlabel and not small and ax in axes[-1, :]:
                ax.set_xlabel(xlabel)
            if ylabel and not small and nrows == 1 and ax in axes[:, 0]:
                ax.set_ylabel(ylabel)
        if small or nrows > 1:                                       # dense or multi-row grid: one shared label per axis, not one per panel
            fig.supxlabel(xlabel, fontsize=7.5) if xlabel and small else None
            fig.supylabel(ylabel, fontsize=7.5) if ylabel else None
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        if handles:
            fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)
    print("wrote", *figstyle.save_figure(fig, figs_dir, tagged("4f-slides", f"{stem}__{tag}" if tag else stem), png_dpi=300))


def _emit_panels(draw, stem, **kw):
    for tag, outs in SLIDE_GROUPS.items():
        slide_panels(outs, draw, stem, tag, **kw)


def slides_event_studies():
    """TWFE event study (script4a A5) and Callaway-Sant'Anna event-time effects (A6, covariate-adjusted), event times -8 to 8, 95% intervals."""
    a5 = pd.read_csv(out_latest(tables_dir, "4a-designs", "*_A5_event_study.csv")).rename(columns={"beta": "est"})
    cs = pd.read_csv(out_latest(tables_dir, "4a-designs", "*_A6_cs_aggregated.csv"))
    cs = cs[(cs.arm == "covariate-adjusted") & (cs.agg_level == "event_time")].rename(columns={"att": "est"})
    cs = cs[cs.event_time.between(-8, 8)]
    blue = figstyle.PALETTE["blue"]
    for stem, df in (("event_study_twfe", a5), ("event_study_cs", cs)):
        def draw(ax, p, df=df):
            g = df[df.outcome == p].sort_values("event_time")
            ax.axhline(0, color="black", lw=0.5)
            ax.axvline(-0.5, color="black", lw=0.6, ls=":")
            ax.errorbar(g.event_time, g.est, yerr=[g.est - g.ci_lo, g.ci_hi - g.est], fmt="o", ms=3.2, lw=0.8, capsize=1, color=blue)
            ax.set_title(SHORT_OUTCOME[p], loc="left", pad=2)
        _emit_panels(draw, stem, xlabel="Event time (years)", ylabel="Outcome units")


def slides_leads():
    """Outcome leads on first expansion (E2) and first entry (E3) (event-study leads -8 to -2) with the dotted descriptive fits."""
    lc = pd.read_csv(out_latest(tables_dir, "4b-leads", "*_leads_coefficients.csv"))
    fits = _pre_inputs()
    style = {"E2": ("E2 first expansion", figstyle.PALETTE["vermillion"], "o"), "E3": ("E3 first entry", figstyle.PALETTE["black"], "s")}

    def draw(ax, p):
        ax.axhline(0, color="black", lw=0.5)
        for t, (_, c, m) in style.items():
            g = lc[(lc.treatment == t) & (lc.outcome == p)].sort_values("lead")
            x = g.lead + (-0.12 if t == "E2" else 0.12)
            ax.errorbar(x, g.beta, yerr=1.96 * g.se_state, fmt=m, ms=3.2, lw=0.8, capsize=1, color=c)
            _fit_line(ax, fits, [g.lead.min(), g.lead.max()], c, source="lead_coefficients", design=t, variable=p)
        ax.set_title(SHORT_OUTCOME[p], loc="left", pad=2)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=m, ls="", color=c, ms=4, label=l) for l, c, m in style.values()]
    _emit_panels(draw, "pretrends_leads", xlabel="Event time before treatment", ylabel="Coefficient (outcome units)", handles=handles)


def slides_raw():
    """Raw change since the year before treatment, treated versus comparison counties, with dotted pre-period fits (script4b pretrends)."""
    raw = pd.read_csv(out_latest(tables_dir, "4b-pretrends", "*_pretrend_raw_means.csv"))
    fits = _pre_inputs()
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="-", color=figstyle.PALETTE[c], ms=3, label=l) for l, c in (("treated", "vermillion"), ("comparison", "blue"))]
    for d in ("E2", "E3"):
        def draw(ax, p, d=d):
            g = raw[(raw.design == d) & (raw.kind == "outcome") & (raw.variable == p) & (raw.event_time < 0)].sort_values("event_time")
            ax.axhline(0, color="black", lw=0.5)
            for series, colour in (("treated", "vermillion"), ("comparison", "blue")):
                c = figstyle.PALETTE[colour]
                ax.plot(g.event_time, g[series], color=c, lw=1.0, marker="o", ms=2.6)
                _fit_line(ax, fits, [g.event_time.min(), -2], c, source="raw_mean", design=d, variable=p, series=series)
            ax.set_title(SHORT_OUTCOME[p], loc="left", pad=2)
        _emit_panels(draw, f"pretrends_raw_{d}_outcomes", xlabel="Years before treatment", ylabel="Change since year -1", handles=handles)


def slides_controls_pretrends():
    """The 8 selected controls as dependent variables of the E2 event study: pre-period coefficients in SD, dotted fits (dense grid: 7 pt)."""
    from script4_treatment import COVARIATE_ORDER
    lag = pd.read_csv(out_latest(tables_dir, "4b-controls", "*_control_pretrend_lags.csv"))
    ver = pd.read_csv(out_latest(tables_dir, "4b-controls", "*_control_pretrends.csv")).set_index("variable")
    fits, col = _pre_inputs(), figstyle.PALETTE["blue"]

    def draw(ax, c):
        g = lag[(lag.variable == c) & (lag.lag < -1)].sort_values("lag")
        ax.axhline(0, color="black", lw=0.4)
        ax.errorbar(g.lag, g.estimate / g.outcome_sd, yerr=1.96 * g.se / g.outcome_sd, fmt="o", ms=2.4, lw=0.7, capsize=0.8, color=col)
        ax.plot([-1], [0], "o", ms=2.4, mfc="white", color=col, mew=0.7)
        _fit_line(ax, fits, [g.lag.min(), -1], col, source="control_lag_coefficients", variable=c)
        ax.set_xlim(-6.6, -0.4)
        label = str(ver.loc[c, "description"])
        ax.set_title(f"{label[:24]}{'.' if len(label) > 24 else ''}\n{ver.loc[c, 'n_pre_significant']} of {ver.loc[c, 'n_pre_coefs']} sig.", loc="left", pad=2)
    slide_panels(COVARIATE_ORDER[:8], draw, "pretrends_controls", "", grid=(2, 4), small=True, xlabel="Years before first expansion",
                 ylabel="Coefficient (SD)")


def slides_control_coverage():
    """Percent filled, 2015-2020, of the 24 candidate controls: two columns of 12 horizontal bars, coloured by type, selected controls outlined."""
    from designs import CONTROL_TYPE_COLOUR, FILL_THRESHOLD_PCT
    cov = pd.read_csv(out_latest(tables_dir, "1c", "*_control_coverage.csv"))
    cov["order"] = cov.type.map({t: i for i, t in enumerate(CONTROL_TYPE_COLOUR)})
    cov = cov.sort_values(["order", "fill_pct"], ascending=[True, False]).reset_index(drop=True)
    half = (len(cov) + 1) // 2
    with mpl.rc_context({"font.size": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7.5}):
        fig, axes = figstyle.new_slide(1, 2, height_mm=figstyle.SLIDE_HEIGHT_MM)
        for ax, chunk in zip(axes.ravel(), (cov.iloc[:half], cov.iloc[half:])):
            y = np.arange(len(chunk))
            ax.barh(y, chunk.fill_pct, color=[_hex(CONTROL_TYPE_COLOUR[t]) for t in chunk.type], height=0.7,
                    edgecolor=["black" if s else "none" for s in chunk.selected], linewidth=1.0)
            ax.axvline(FILL_THRESHOLD_PCT, color="black", lw=0.8, ls=":")
            ax.set_yticks(y, [v.replace("_per100k", "").replace("_", " ").replace("children in single-parent households", "children, single-parent hh")[:34] for v in chunk.variable])
            ax.set_ylim(len(chunk) - 0.4, -0.6)
            ax.set_xlim(0, 100)
            ax.set_xlabel("Percent filled, 2015-2020")
        from matplotlib.patches import Patch
        handles = [Patch(color=_hex(c), label=t) for t, c in CONTROL_TYPE_COLOUR.items()] + [Patch(facecolor="white", edgecolor="black", label="selected (8)")]
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)
    print("wrote", *figstyle.save_figure(fig, figs_dir, tagged("4f-slides", "control_coverage"), png_dpi=300))


def slides_permutation():
    """Panel a: null distribution of the TWFE coefficient for Poor MH Days under first expansion; panel b: permutation p-values, both designs."""
    IN, TAG_IN = tables_dir, "4c-permutation"

    def newest(pattern):
        files = out_glob(tables_dir, TAG_IN, pattern)
        dates = sorted({os.path.basename(f)[:10] for f in files})
        return pd.concat([pd.read_csv(f) for f in files if os.path.basename(f).startswith(dates[-1])], ignore_index=True)

    pv, nd = newest("*_permutation_pvalues*.csv"), newest("*_null_draws*.csv")
    fig, axes = figstyle.new_slide(1, 2, height_mm=figstyle.SLIDE_HEIGHT_MM)
    ax = axes[0, 0]
    null = nd[(nd.design == EXPANSION) & (nd.outcome == "Poor MH Days")].coef.to_numpy()
    row = pv[(pv.design == EXPANSION) & (pv.outcome == "Poor MH Days")].iloc[0]
    ax.hist(null, bins=40, color="#BBBBBB", edgecolor="white", lw=0.3)
    ax.axvline(row.observed_coef, color=figstyle.PALETTE["vermillion"], lw=1.3)
    ax.set_xlabel("TWFE coefficient (days)")
    ax.set_ylabel("Permutations")
    ax.set_title("Poor MH Days, E2", loc="left", pad=2)
    ax.text(0.03, 0.95, f"Observed {row.observed_coef:.3f}\nNull mean {null.mean():.3f}\np = {row.p_perm_coef:.3f}", transform=ax.transAxes, va="top",
            color=figstyle.PALETTE["vermillion"])
    ax = axes[0, 1]
    outs = list(OUTCOMES)
    for k, (design, colour, label) in enumerate(((EXPANSION, "vermillion", "E2 first expansion"), (ENTRY, "black", "E3 first entry"))):
        sub = pv[pv.design == design].set_index("outcome")
        ys = [i + (-0.15 if k == 0 else 0.15) for i, o in enumerate(outs) if o in sub.index]
        ps = [sub.loc[o, "p_perm_coef"] for o in outs if o in sub.index]
        ax.plot(ps, ys, "o", ms=4.2, color=figstyle.PALETTE[colour], mfc="white", mew=0.9, label=label)
        hit = [i for i, q in enumerate(ps) if q <= 0.05]
        ax.plot([ps[i] for i in hit], [ys[i] for i in hit], "o", ms=4.2, color=figstyle.PALETTE[colour])
    ax.axvline(0.05, color="black", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(0.006, 1.3)
    ax.set_yticks(range(len(outs)), [SHORT_OUTCOME[o] for o in outs])
    ax.set_ylim(len(outs) - 0.4, -0.6)
    ax.set_xlabel("Permutation p-value (log scale)")
    ax.set_title("p-values, all outcomes", loc="left", pad=2)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    print("wrote", *figstyle.save_figure(fig, figs_dir, tagged("4f-slides", "permutation_inference"), png_dpi=300))


def slides_other():
    figstyle.apply_style("slide")
    for fn in (slides_event_studies, slides_leads, slides_raw, slides_controls_pretrends, slides_control_coverage, slides_permutation):
        fn()


SECTIONS = {"triangulation": triangulation, "treatment-by-model": treatment_by_model, "permutation": permutation,
            "pretrends-leads": pretrends_leads, "pretrends-controls": pretrends_controls, "pretrends-raw": pretrends_raw,
            "pretrends-controls-raw": pretrends_controls_raw, "slides": slides, "slides-other": slides_other,
            "slides-talk": slides_talk, "slides-triangulation-three": slides_triangulation_three}
QUICK_SECTIONS = {"treatment-by-model", "permutation"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(SECTIONS), help="sections to run (default: all, in file order)")
    ap.add_argument("--quick", action="store_true", help="read the -quick results of script4d / script4c and tag outputs -quick (no effect on triangulation)")
    args = ap.parse_args()
    for name in args.only or SECTIONS:
        print(f"=== {name}")
        SECTIONS[name](quick=args.quick) if name in QUICK_SECTIONS else SECTIONS[name]()


if __name__ == "__main__":
    main()
