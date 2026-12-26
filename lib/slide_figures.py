#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
slide_figures.py -- the slide canvas, labels and colours shared by 2_core/script4f-core-figures.py and 3_robustness/script4f-robustness-figures.py.

Slide-format figures: 145 x 70 mm canvas, 8 pt text, placed at 1:1 in a 16:9 Beamer frame. Most are drawn twice: `main` = Poor MH Days, Frequent
Mental Distress and Deaths of Despair (1 x 3 panels); `backup` = the crime outcomes (three in the core figures, four in the robustness ones). Output-name tag 4f-slides.
Style:   figstyle.py
"""
import matplotlib as mpl
import numpy as np
import pandas as pd

import figstyle
from packages import figs_dir, tagged
from script4_treatment import REPORT_OUTCOMES

SHORT_OUTCOME = {"Poor MH Days": "Poor MH Days", "Frequent Mental Distress": "Freq. mental distress", "Deaths of Despair": "Deaths of despair",
                 "Aggravated Assault": "Aggravated assault", "Assault, all severities": "Assault, all", "Violence index (partial)": "Violence index",
                 "NIBRS curated total": "NIBRS total"}

ESTIMATOR_COLOUR = {**figstyle.PALETTE, "grey": "#8c8c8c"}
TREATMENTS = ["E2", "E3", "T1", "T3", "T4"]
SHORT_TREATMENT = {"E2": "E2 first expansion", "E3": "E3 first entry", "T1": "T1 presence", "T3": "T3 per 10k", "T4": "T4 log count"}
TREATMENT_COLOUR = {"E2": "vermillion", "E3": "black", "T1": "blue", "T3": "green", "T4": "purple"}   # five hues that stay distinct
MENTAL_OUTCOMES = ["Poor MH Days", "Frequent Mental Distress", "Deaths of Despair"]
CRIME_OUTCOMES = ["Aggravated Assault", "Assault, all severities", "Violence index (partial)", "NIBRS curated total"]
SLIDE_DIR = figs_dir      # output-name tag "4f-slides"
SLIDE_GROUPS = {"main": MENTAL_OUTCOMES, "backup": CRIME_OUTCOMES}
REPORT_GROUPS = {tag: [o for o in outs if o in REPORT_OUTCOMES] for tag, outs in SLIDE_GROUPS.items()}    # core figures: no violence index (D-97)
TALK_OUTCOMES = ["Poor MH Days", "Frequent Mental Distress"]          # deck_research_talk: the two mental-health outcomes only
TALK_TITLES = {"Poor MH Days": "Poor mental health days", "Frequent Mental Distress": "Frequent Mental Distress"}
TALK_ROWS = {"T1": "Presence (0/1)", "T3": "Per 10,000 residents", "T4": "Log(1 + count)", "E2": "First expansion",
             "CS": "Callaway-Sant'Anna"}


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


def _emit(tidy, stem, rows, row_labels, xlabel, groups=SLIDE_GROUPS, **kw):
    for tag, outs in groups.items():
        slide_forest(tidy, outs, rows, row_labels, xlabel, stem, tag, **kw)


def _tidy(panel, row, est, lo, hi, colour, marker="o", series="", filled=None):
    t = pd.DataFrame({"panel": panel, "row": row, "series": series, "est": est, "lo": lo, "hi": hi, "colour": colour, "marker": marker})
    t["filled"] = ((t.lo > 0) | (t.hi < 0)) if filled is None else filled
    return t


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


def _emit_panels(draw, stem, groups=SLIDE_GROUPS, **kw):
    for tag, outs in groups.items():
        slide_panels(outs, draw, stem, tag, **kw)
