#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script4f-core-figures.py -- slide figures of the reported regressions (reads result files, no estimation).

  forest_a2_treatment_grid__{main,backup,talk}   county and year fixed effects, every treatment (A2)
  event_study_twfe__{main,backup}                event study around the first expansion (A5)
  event_study_cs__{main,backup}                  Callaway-Sant'Anna event-time effects, covariate-adjusted (A6)

Reads:   the newest results of 2_core/script4a-core.py (tag 4a-designs)
Writes:  Data/output/figures/<date>_4f-slides_<name>.{pdf,png}; layout and labels in lib/slide_figures.py
Run:     PYTHONHASHSEED=0 python3 2_core/script4f-core-figures.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))    # the shared modules
import figstyle
from packages import out_latest, tables_dir
from slide_figures import (REPORT_GROUPS, SHORT_OUTCOME, SHORT_TREATMENT, TALK_OUTCOMES, TALK_ROWS, TALK_TITLES, TREATMENT_COLOUR, TREATMENTS, _emit,
                           _emit_panels, _hex, _tidy, slide_forest)


def slides_a2_grid():
    g = pd.read_csv(out_latest(tables_dir, "4a-designs", "*_A1_A2_treatment_grid.csv"))
    g = g[(g.registry == "A2") & g.treatment_id.isin(TREATMENTS)]
    colour = g.treatment_id.map(lambda t: _hex(TREATMENT_COLOUR[t]))
    rows = [t for t in TREATMENTS if t in set(g.treatment_id)]
    _emit(_tidy(g.outcome, g.treatment_id, g.beta, g.ci_lo, g.ci_hi, colour), "forest_a2_treatment_grid",
          rows, SHORT_TREATMENT, "Coefficient (outcome units)", key=[(SHORT_TREATMENT[t], _hex(TREATMENT_COLOUR[t])) for t in rows], label_rows=False,
          groups=REPORT_GROUPS)


def slides_a2_grid_talk():
    """The treatment grid for the research talk: two outcomes, rows named in words (no T-codes), so the plot reads without a key."""
    g = pd.read_csv(out_latest(tables_dir, "4a-designs", "*_A1_A2_treatment_grid.csv"))
    rows = ["T1", "T3", "T4", "E2"]
    g = g[(g.registry == "A2") & g.treatment_id.isin(rows)]
    slide_forest(_tidy(g.outcome, g.treatment_id, g.beta, g.ci_lo, g.ci_hi, g.treatment_id.map(lambda t: _hex(TREATMENT_COLOUR[t]))),
                 TALK_OUTCOMES, rows, TALK_ROWS, "Coefficient (outcome units)", "forest_a2_treatment_grid", "talk", titles=TALK_TITLES)


def slides_event_studies():
    """TWFE event study (script4a A5) and Callaway-Sant'Anna event-time effects (A6, covariate-adjusted), event times -8 to 8, 95% intervals."""
    a5 = pd.read_csv(out_latest(tables_dir, "4a-designs", "*_A5_event_study.csv"))
    a5 = a5[a5.registry == "A5"].rename(columns={"beta": "est"})          # the baseline version only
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
        _emit_panels(draw, stem, xlabel="Event time (years)", ylabel="Outcome units", groups=REPORT_GROUPS)


def main():
    figstyle.apply_style("slide")
    for draw_figure in (slides_a2_grid, slides_a2_grid_talk, slides_event_studies):
        draw_figure()


if __name__ == "__main__":
    main()
