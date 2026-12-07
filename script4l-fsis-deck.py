#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script4l-fsis-deck.py -- the FSIS slaughterhouse exhibits of slides/deck_headline.tex (no estimation).

Reads the newest script4k-fsis result files (statefe, spatial, migrant_controls) and writes three AER-style table fragments
(outcomes as columns, coefficient over standard error, no stars) to latex/slides (linked as slides/generated):
  fsis__statefe.tex   state + year FE, S = FSIS slaughter presence (D-84)
  fsis__spatial.tex   Conley SEs and donuts; fsis__spatial_lag.tex spatial lag of the treatment (D-58 settings)
  fsis__migrant.tex   base-year migrant shares x year (D-85 draft)
and links the newest script1d FSIS maps into slides/generated/assets/ under undated names (fsis_map_*.png).
Every number in a table is a cell of a result file; frame wording is in deck_headline.tex.
Run:    PYTHONHASHSEED=0 python3 script4l-fsis-deck.py   (seconds)
"""
import os

import pandas as pd

from packages import keep_previous, latex_dir, maps_dir, out_latest, tables_dir
from script4_treatment import OUTCOMES

SLIDE_OUT = os.path.join(latex_dir, "slides")
ASSETS = os.path.join(SLIDE_OUT, "assets")
TAG = "4k-fsis"
HEAD = {"Poor MH Days": "Poor MH\\\\days", "Frequent Mental Distress": "Freq. mental\\\\distress",
        "Deaths of Despair": "Deaths of\\\\despair", "Aggravated Assault": "Agg.\\\\assault",
        "Assault, all severities": "Assault,\\\\all", "Violence index (partial)": "Violence\\\\index",
        "NIBRS curated total": "NIBRS\\\\total"}
MAPS = {"fsis_map_slaughter_by_year": "fsis_density_Z2_fsis_slaughter_by_year.png",      # script1d map stems -> deck names
        "fsis_map_all_sites_by_year": "fsis_density_Z1_fsis_total_by_year.png",
        "fsis_map_slaughter_change": "first_diff_fsis_slaughter_first_diff_facet.png",
        "fsis_map_first_year": "fsis_entry_first_year_present.png",
        "fsis_map_years_present": "fsis_entry_years_present.png"}
SRC = []


def newest(name):
    f = out_latest(tables_dir, TAG, f"*_{name}")
    SRC.append(os.path.basename(f).replace("_", "\\_"))      # file names go into LaTeX notes
    return pd.read_csv(f)


def num(x, d=3):
    """Fixed decimals; negative sign as a math minus."""
    return "" if pd.isna(x) else f"{x:,.{d}f}".replace("-", "$-$")


def pval(p):
    return "" if pd.isna(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


def header():
    cols = [f"\\shortstack{{{HEAD[o]}}}" for o in OUTCOMES]
    return " & " + " & ".join(cols)


def coef_rows(label, b, se, bracket=None):
    """AER layout: the coefficient on one line, its standard error in parentheses on the next (optional [Conley SE] after it)."""
    r1 = label + " & " + " & ".join(num(v) for v in b)
    r2 = " & " + " & ".join("" if pd.isna(v) else f"({num(v)})" for v in se)
    rows = [r1, r2]
    if bracket is not None:
        rows.append(" & " + " & ".join("" if pd.isna(v) else f"[{num(v)}]" for v in bracket))
    return rows


def text_row(label, vals):
    return label + " & " + " & ".join(vals)


def write_fragment(name, rows, note, size=r"\scriptsize", max_h="0.62"):
    """booktabs tabular, shrunk to the text width when wider, then a source note. An earlier same-name fragment is archived first."""
    k = len(OUTCOMES)
    tab = (f"\\begin{{tabular}}{{@{{}}l{'c' * k}@{{}}}}\n\\toprule\n{header()}\\\\\n\\midrule\n"
           + "\\\\\n".join(rows) + "\\\\\n\\bottomrule\n\\end{tabular}")
    text = ("{\\centering\n\\adjustbox{max width=\\textwidth, max totalheight=" + max_h + "\\textheight}{" + size + "\n" + tab
            + "}\\par}\n\\vspace{-2pt}\n{\\tiny\\baselineskip=6.5pt " + note + "\\par}\n")   # deck loads adjustbox
    os.makedirs(SLIDE_OUT, exist_ok=True)
    path = keep_previous(os.path.join(SLIDE_OUT, name + ".tex"))
    with open(path, "w") as fh:
        fh.write(text)
    print("wrote", path)


def by_outcome(df, col):
    s = df.set_index("outcome")[col]
    return [s.get(o, float("nan")) for o in OUTCOMES]


def frag_statefe():
    d = newest("statefe.csv")
    rows = coef_rows("Slaughter site in county ($S_{it}$)", by_outcome(d, "beta"), by_outcome(d, "se_state"))
    rows += ["\\midrule " + text_row("Controls (8), state FE, year FE", ["Yes"] * len(OUTCOMES)),
             text_row("Years", [str(v) for v in by_outcome(d, "years")]),
             text_row("Counties", [f"{int(v):,}" for v in by_outcome(d, "counties")]),
             text_row("Observations", [f"{int(v):,}" for v in by_outcome(d, "N")]),
             text_row("$R^2$", [num(v) for v in by_outcome(d, "r2")])]
    write_fragment("fsis__statefe", rows, "Standard errors clustered by state in parentheses. $S_{it}$: an FSIS site that slaughters (D-84). "
                   "Source: " + SRC[-1] + "; script4k-fsis.py.", max_h="0.42")


def frag_spatial():
    d = newest("spatial.csv")
    g = lambda spec, term="S": d[(d.spec == spec) & (d.term == term)]
    a, b50, b100 = g("A: state + year FE"), g("B: donut 50 km"), g("B: donut 100 km")
    rows = ["\\multicolumn{8}{@{}l}{\\textit{A. All counties; Conley standard errors (500 km) in brackets}}"]
    rows += coef_rows("$S_{it}$", by_outcome(a, "beta"), by_outcome(a, "se_state"), by_outcome(a, "se_conley_500km"))
    rows += [text_row("Observations", [f"{int(v):,}" for v in by_outcome(a, "N")])]
    for lab, q in (("B. No-plant counties within 50 km of a plant county dropped", b50),
                   ("C. No-plant counties within 100 km of a plant county dropped", b100)):
        rows += ["\\midrule \\multicolumn{8}{@{}l}{\\textit{" + lab + "}}"]
        rows += coef_rows("$S_{it}$", by_outcome(q, "beta"), by_outcome(q, "se_state"))
        rows += [text_row("No-plant counties left", [f"{int(v):,}" for v in by_outcome(q, "no_plant_kept")]),
                 text_row("Observations", [f"{int(v):,}" for v in by_outcome(q, "N")])]
    rows += ["\\midrule " + text_row("Controls (8), state FE, year FE", ["Yes"] * len(OUTCOMES))]
    write_fragment("fsis__spatial", rows, "State-clustered standard errors in parentheses; Conley (Bartlett) in brackets. "
                   "Source: " + SRC[-1] + "; script4k-fsis.py (D-58).", max_h="0.50")
    cs, cw = g("C: spatial lag"), g("C: spatial lag", "WS")
    rows = coef_rows("Slaughter site in county ($S_{it}$)", by_outcome(cs, "beta"), by_outcome(cs, "se_state"))
    rows += coef_rows("Share of counties within 100 km with one ($WS_{it}$)", by_outcome(cw, "beta"), by_outcome(cw, "se_state"))
    rows += ["\\midrule " + text_row("Controls (8), state FE, year FE", ["Yes"] * len(OUTCOMES)),
             text_row("Observations", [f"{int(v):,}" for v in by_outcome(cs, "N")])]
    write_fragment("fsis__spatial_lag", rows, "State-clustered standard errors in parentheses. Plants counted in every U.S.\\ county. "
                   "Source: " + SRC[-1] + "; script4k-fsis.py (D-58).", max_h="0.40")


def frag_migrant():
    d = newest("migrant_controls.csv")
    pick = {"(1)": "Control set of 8 (yearly \\% Hispanic)", "(5)": "2000 \\% Hispanic $\\times$ year, instead",
            "(7)": "2000 \\% foreign born $\\times$ year, instead"}
    rows = []
    for k, lab in pick.items():
        q = d[d.spec.str.startswith(k)]
        rows += coef_rows(f"{k} {lab}", by_outcome(q, "b_S"), by_outcome(q, "se_S"))
    for k, lab in (("(5)", "Joint test, 2000 \\% Hispanic $\\times$ year, $p$"), ("(7)", "Joint test, 2000 \\% foreign born $\\times$ year, $p$")):
        q = d[d.spec.str.startswith(k)]
        rows.append(("\\midrule " if k == "(5)" else "") + text_row(lab, [pval(v) for v in by_outcome(q, "h0yr_p")]))
    q = d[d.spec.str.startswith("(1)")]
    rows += ["\\midrule " + text_row("Controls, state FE, year FE", ["Yes"] * len(OUTCOMES)),
             text_row("Observations", [f"{int(v):,}" for v in by_outcome(q, "N")])]
    write_fragment("fsis__migrant", rows, "Coefficient on $S_{it}$, 2011--2023. (5), (7): the yearly \\% Hispanic replaced by the county's 2000 "
                   "share (Census 2000) $\\times$ year dummies; joint test $F(k, G-1)$. State-clustered SEs. D-85 draft. "
                   "Source: " + SRC[-1] + "; script4k-fsis.py.", max_h="0.42")


def link_maps():
    """Undated links in slides/generated/assets to the newest script1d map of each kind (the deck never names a date)."""
    os.makedirs(ASSETS, exist_ok=True)
    for name, stem in MAPS.items():
        src = out_latest(maps_dir, "1d", f"*_{stem}")
        dst = os.path.join(ASSETS, name + ".png")
        if os.path.islink(dst):
            os.remove(dst)                                   # a link, not an output: re-pointing it loses nothing
        elif os.path.exists(dst):
            keep_previous(dst)
        os.symlink(src, dst)
        print("linked", name, "->", os.path.basename(src))


def main():
    frag_statefe()
    frag_spatial()
    frag_migrant()
    link_maps()


if __name__ == "__main__":
    main()
