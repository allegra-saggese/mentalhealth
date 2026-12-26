#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script4e-fsis-tables.py -- LaTeX tables and deck fragments for the slaughterhouse (FSIS) results (no estimation).

Sections (default: both, in this order; select with --only):
  tables     tab_A4, tab_A4_crime (reported treatments), the same two with the count T2 (_all_treatments), tab_vif_A4
  fsis-deck  slide fragments in Data/output/latex/slides and links to the newest maps, for slides/deck_research_talk.tex
Reads:   tables: 4_extensions/script4a-dairy-fsis.py. fsis-deck: the newest results of script4k-fsis.py, script4a-robustness.py (species),
         script4c-inference.py (wild; power for both schemes), script4g-spillovers.py, script4b-diagnostics.py, and the maps of script1d-maps.py
Writes:  Data/output/latex/tables/*.tex, Data/output/latex/slides/*.tex, tables/<date>_4e-fsis-deck_*.csv
Run:     PYTHONHASHSEED=0 python3 4_extensions/script4e-fsis-tables.py [--only tables|fsis-deck]
"""
import argparse
import glob
import os
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))    # the shared modules
from designs import OUTCOME_WINDOWS, species_treatments
from latex_tables import SLIDE_OUT, T4A, TAB, TCOL, coef, latest, save, se, vif_table, write_table_documents
from main_regressions import design_results
from packages import db_data, keep_previous, maps_dir, out_file, out_latest, tables_dir
from script4_treatment import COVARIATE_ORDER, OUTCOMES, REPORT_OUTCOMES, REPORT_TREATMENTS, load_panel

TODAY = date.today().strftime("%Y-%m-%d")

# =============================================================== section tables
A4_MH    = ["Poor MH Days", "Frequent Mental Distress"]
A4_CRIME = ["Aggravated Assault", "Assault, all severities", "Violence index (partial)", "NIBRS curated total"]   # D-94 addendum
A4_HEAD  = {"Poor MH Days": "Poor MH days", "Frequent Mental Distress": r"Freq.\ mental distress",
            "Aggravated Assault": r"Agg.\ assault", "Assault, all severities": "Assault, all", "Violence index (partial)": "Violence index",
            "NIBRS curated total": "NIBRS total"}


def a4_table(a4, tids, outs=A4_MH):
    """A4: one column per outcome and treatment, with the dairy term, the plant term and their product."""
    cols = [(o, t) for o in outs for t in tids]
    n, n_out = len(tids), len(outs)
    L = [r"\begin{tabular}{l*{%d}{c}}" % (n_out * n), r"\toprule",
         r" & " + " & ".join(r"\multicolumn{%d}{c}{%s}" % (n, A4_HEAD[o]) for o in outs) + r" \\",
         "".join(r"\cmidrule(lr){%d-%d}" % (2 + j * n, 1 + (j + 1) * n) for j in range(n_out)),
         r"Dairy measure $D$: & " + " & ".join(tids * n_out) + r" \\",
         r" & " + " & ".join(f"({i})" for i in range(1, n_out * n + 1)) + r" \\", r"\midrule"]
    R = {k: [] for k in ["b1", "s1", "b2", "s2", "b3", "s3"]}
    for o, t in cols:
        r = a4[(a4.outcome == o) & (a4.treatment_id == t)].iloc[0]
        d = 3 if o == "Poor MH Days" else 1          # crime and FMD rates per 100,000: one decimal
        for k, pre in [("1", f"cond_{TCOL[t]}"), ("2", "cond_any_fsis")]:
            R["b" + k].append(coef(r.get(pre + "_beta"), r.get(pre + "_p"), d))
            R["s" + k].append(se(r.get(pre + "_se", np.nan), d))
        R["b3"].append(coef(r.beta, r.p_state, d)); R["s3"].append(se(r.se_state, d))
    rN = [a4[a4.outcome == o].iloc[0] for o in outs]
    yes = " & ".join(["Yes"] * (n_out * n))
    L += [r"$D$ ($\beta_1$) & " + " & ".join(R["b1"]) + r" \\", " & " + " & ".join(R["s1"]) + r" \\",
          r"FSIS plant, $F$ ($\beta_2$) & " + " & ".join(R["b2"]) + r" \\", " & " + " & ".join(R["s2"]) + r" \\",
          r"$D \times F$ ($\beta_3$) & " + " & ".join(R["b3"]) + r" \\", " & " + " & ".join(R["s3"]) + r" \\",
          r"\midrule",
          "Observations & " + " & ".join(f"{int(r.N):,}" for r in rN for _ in range(n)) + r" \\",
          "Counties & " + " & ".join(f"{int(r.n_counties):,}" for r in rN for _ in range(n)) + r" \\",
          "Switching counties & " + " & ".join(f"{int(a4[(a4.outcome==o)&(a4.treatment_id==t)].n_switchers.iloc[0]):,}" for o, t in cols) + r" \\",
          "Controls & " + yes + r" \\", "County FE & " + yes + r" \\", "Year FE & " + yes + r" \\",
          r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def fsis_tables():
    os.makedirs(TAB, exist_ok=True)
    written = []
    a4 = latest(T4A, "*_A4_fsis_interaction.csv")
    if a4 is None:
        raise SystemExit("No A4 results found: run 4_extensions/script4a-dairy-fsis.py first.")
    written.append(save("tab_A4.tex", a4_table(a4, [t for t in TCOL if t in REPORT_TREATMENTS])))   # reported
    written.append(save("tab_A4_all_treatments.tex", a4_table(a4, list(TCOL))))                     # robustness
    written.append(save("tab_A4_crime.tex", a4_table(a4, [t for t in TCOL if t in REPORT_TREATMENTS], [o for o in A4_CRIME if o in REPORT_OUTCOMES])))   # reported (D-94, D-97)
    written.append(save("tab_A4_crime_all_treatments.tex", a4_table(a4, list(TCOL), A4_CRIME)))                  # robustness (D-94)
    vif = design_results("VIF_audit")
    written.append(save("tab_vif_A4.tex", vif_table(vif, "A4", ["Poor MH Days", "Frequent Mental Distress"],
                        ["T1", "T2", "T3", "T4"], " & Poor MH days & Freq.\\ mental distress \\\\\n & (1) & (2) \\\\\n\\midrule")))
    print("written:", written)
    write_table_documents()


# =============================================================================
# fsis-deck  (was script4l-fsis-deck.py; code moved unchanged, renames: main->section_fsis_deck, TAG->DECK_TAG)
# script4l-fsis-deck.py -- table fragments and map links for the slide decks (no estimation).
# =============================================================================
ASSETS = os.path.join(SLIDE_OUT, "assets")
DECK_TAG = "4k-fsis"
HEAD = {"Poor MH Days": "Poor MH\\\\days", "Frequent Mental Distress": "Freq. mental\\\\distress",
        "Deaths of Despair": "Deaths of\\\\despair", "Aggravated Assault": "Agg.\\\\assault",
        "Assault, all severities": "Assault,\\\\all", "Violence index (partial)": "Violence\\\\index",
        "NIBRS curated total": "NIBRS\\\\total"}


MAPS = {"fsis_map_slaughter_by_year": "fsis_density_Z2_fsis_slaughter_by_year.png",      # script1d map stems -> deck names
        "fsis_map_all_sites_by_year": "fsis_density_Z1_fsis_total_by_year.png",
        "fsis_map_slaughter_change": "first_diff_fsis_slaughter_first_diff_facet.png",
        "fsis_map_first_year": "fsis_entry_first_year_present.png",
        "fsis_map_years_present": "fsis_entry_years_present.png",
        "cafo_species_2007_2012": "cafo_species_2007_2012.png"}


SRC = []


def newest(name, tag=None):
    """Newest result table of `tag` (default this script's own tag); its file name is recorded for the LaTeX source notes."""
    f = out_latest(tables_dir, tag or DECK_TAG, f"*_{name}")
    SRC.append(os.path.basename(f).replace("_", "\\_"))      # file names go into LaTeX notes
    return pd.read_csv(f)


def num(x, d=3):
    """Fixed decimals; negative sign as a math minus."""
    return "" if pd.isna(x) else f"{x:,.{d}f}".replace("-", "$-$")


def pval(p):
    return "" if pd.isna(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


def header(cols=None, label_col=True):
    """Column heads; label_col adds the empty head over the row-label column."""
    cols = cols or [HEAD[o] for o in OUTCOMES]
    return (" & " if label_col else "") + " & ".join(f"\\shortstack{{{c}}}" for c in cols)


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


def write_fragment(name, rows, note, size=r"\scriptsize", max_h="0.62", cols=None, align=None, dv=None, hl=None, colw=None):
    """booktabs tabular, shrunk to the text width when wider, then a note. An earlier same-name fragment is archived first.
    dv: a dependent-variable line spanning the data columns, above the column heads. hl: 0-based index of a data column
    shaded with the deck's colour `colhl` (the deck loads colortbl and defines colhl). colw: equal fixed width for every
    data column (e.g. "2.1cm"), so a wide header spanning them does not push its extra width into the last column."""
    k = len(cols or OUTCOMES)
    spec = list(align or "l" + "c" * k)
    if colw is not None:
        spec = [spec[0]] + [f">{{\\centering\\arraybackslash}}p{{{colw}}}"] * k
    if hl is not None:
        c = spec[hl + 1]
        spec[hl + 1] = (">{\\columncolor{colhl}" + c[2:]) if c.startswith(">{") else (">{\\columncolor{colhl}}" + c)
    top = "" if dv is None else f" & \\multicolumn{{{k}}}{{c}}{{{dv}}}\\\\\n\\cmidrule(l){{2-{k + 1}}}\n"
    tab = (f"\\begin{{tabular}}{{@{{}}{''.join(spec)}@{{}}}}\n\\toprule\n{top}{header(cols, align is None)}\\\\\n\\midrule\n"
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
    write_fragment("narr__migrant", rows, "Coefficient on $S_{it}$ (the county has a slaughter site that year), 2011--2023; each column "
                   "is the dependent variable. (5), (7): the yearly \\% Hispanic replaced by the county's 2000 share (Census 2000) "
                   "$\\times$ year dummies; joint test $F(k, G-1)$. Standard errors clustered by state.", max_h="0.42")


SPECIES_COLS = ["dairy", "beef", "hogs", "chickens"]
SPECIES_SHOW = ["beef", "hogs", "chickens", "dairy"]   # deck column order: dairy last and shaded, the column the talk is about
FMD = "Frequent Mental Distress"
DV_FMD = "Dependent variable: Frequent Mental Distress per 100,000 adults"
CTRL_SOURCE = {"median_household_income": "Median household income (SAIPE)", "unemployment_per100k": "Unemployment rate (BLS LAUS)",
               "%_65_and_older": "Share aged 65+ (Census PEP)", "%_hispanic": "Share Hispanic (Census PEP)",
               "%_below_18_years_of_age": "Share under 18 (Census PEP)", "children_in_poverty_per100k": "Child poverty rate (SAIPE)",
               "%_asian_aian_nhpi": "Share Asian, AIAN or NHPI (Census PEP)", "%_black": "Share Black (Census PEP)"}


SUPERSEDED_TAGS = ("4a-fsis", "4k-fsis-large", "4l-fsis-cz", "4m-fsis-clean", "4n-fsis-ctrl", "qa-cs-crosscheck")   # pre-D-84 FSIS designs, QA
FAMILIES = [   # (label, tag prefixes); the first matching family takes a file
    ("Main designs: 4 treatments $\\times$ 7 outcomes; TWFE, event studies, LP-DiD, Callaway--Sant'Anna", ("4a-designs", "4a-robustness", "4a-dairy-fsis", "4a-cohorts")),
    ("Other staggered-timing estimators (Sun--Abraham, dCDH, imputation, stacked)", ("4d-",)),
    ("Species and size: dairy, beef, hogs, chickens; large and all sizes", ("4a-species",)),
    ("Control choice: control-set sweep, covariate sequence, control pre-trends, balance", ("4b-control-set", "4b-controls", "4b-covariate", "4b-balance")),
    ("Pre-trends: lead tests, Callaway--Sant'Anna event time", ("4b-leads", "4g-cs-pretrends")),
    ("Spatial: Conley errors, donuts, spatial Durbin, Gaussian process", ("4g-", "4h-")),
    ("Inference: wild cluster bootstrap, multiple-testing families", ("4c-wild",)),
    ("Measurement: 2016 data break, outcome smoothing", ("4j-", "4a-windows", "4b-outcome")),
    ("Comparison groups", ("4p-", "4b-control-groups")),
    ("Slaughterhouses: presence, spatial, migrant controls, CAFO interaction", ("4k-fsis",)),
]
EST_COLS = ("estimate", "beta", "coef", "b_S", "b_SxlogC", "est", "att", "Estimate")


def coef_cell(b, se):
    return num(b), f"({num(se)})"


def frag_cafo_species(treat, name, label):
    """Frequent Mental Distress on one treatment, large operations, one column per species (county + year FE)."""
    d = newest("species_results.csv", "4a-species")
    sd = newest("outcome_within_sd.csv", "4a-species").set_index("Unnamed: 0")["within_county_sd"][FMD]
    q = d[(d.outcome == FMD) & (d.scope == "large") & (d.estimator == treat)].set_index("species").reindex(SPECIES_SHOW)
    rows = coef_rows(label, q["estimate"], q["se"])
    rows += [text_row("$p$-value (state-clustered)", [pval(v) for v in q["p"]]),
             text_row("Coefficient / within-county SD", [num(v / sd, 3) for v in q["estimate"]]),
             "\\midrule " + text_row("Counties whose treatment changes", [f"{int(v):,}" for v in q["n_switchers"]]),
             text_row("Controls (8), county FE, year FE", ["Yes"] * 4)]
    if treat == "T4":
        rows.append(text_row("Log population", ["Yes"] * 4))
    rows.append(text_row("Observations (county-years)", [f"{int(v):,}" for v in q["N"]]))
    write_fragment(name, rows, f"County Health Rankings, 2016--2023. Large operations of each species. Standard errors clustered by "
                   f"state in parentheses. Within-county SD = {sd:,.0f}.",
                   max_h="0.45", cols=[c.capitalize() for c in SPECIES_SHOW], dv=DV_FMD, hl=3, colw="2.1cm")


def frag_cafo_outcomes():
    """Large dairy, the three mental-health outcomes, log count and first expansion (the reported A2 cells)."""
    d = newest("exploratory_family.csv", "4c-wild")
    outs = ["Poor MH Days", FMD]
    rows = []
    for t, lab in (("T4", "Log(1 + large dairies)"), ("E2", "First expansion of large dairies")):
        q = d[d.treatment_id == t].set_index("outcome").reindex(outs)
        rows += coef_rows(lab, q["beta"], q["se_state"])
        rows.append(text_row("\\quad $p$-value", [pval(v) for v in q["p_state"]]))
    q = d[d.treatment_id == "E2"].set_index("outcome").reindex(outs)
    rows += ["\\midrule " + text_row("Controls (8), county FE, year FE", ["Yes"] * len(outs)),
             text_row("Observations (county-years)", [f"{int(v):,}" for v in q["N"]])]
    write_fragment("narr__cafo_outcomes", rows, "Each coefficient is a separate regression; the log-count regressions also control for log "
                   "population. Standard errors clustered by state. County Health Rankings.", max_h="0.45",
                   cols=["Poor mental health\\\\days per month", "Frequent mental distress\\\\per 100,000 adults"],
                   dv="Dependent variable")


def frag_robust():
    """Large dairy, Frequent Mental Distress: the checks a referee asks for, log count and first expansion side by side."""
    w = newest("confirmatory_family.csv", "4c-wild").query("outcome == @FMD").set_index("treatment_id")
    c = newest("conley_results.csv", "4g-conley").query("outcome == @FMD").set_index("treatment_id")
    dn = newest("donut_results.csv", "4g-donut").query("outcome == @FMD and design == 'E2' and radius_km == 100")
    lt = newest("leads_joint_tests.csv", "4b-leads").query("outcome == @FMD").set_index("treatment")
    sp = newest("species_results.csv", "4a-species").query("outcome == @FMD and species == 'dairy' and scope == 'large'")
    cs = sp[sp.estimator == "CS"].iloc[0]
    don = dn[dn.estimator == "TWFE"].iloc[0]
    T = ["T4", "E2"]
    rows = coef_rows("TWFE, state-clustered (reported)", [w.loc[t, "beta"] for t in T], [w.loc[t, "se_state"] for t in T])
    rows += [text_row("\\quad $p$-value", [pval(w.loc[t, "p_state"]) for t in T]),
             "\\midrule " + text_row("Wild cluster bootstrap $p$ (Webb, 9,999)", [pval(w.loc[t, "p_wild"]) for t in T]),
             text_row("Holm $p$ over the 8 confirmatory tests", [pval(w.loc[t, "p_holm_over_8"]) for t in T]),
             text_row("Conley (500 km) $p$", [pval(c.loc[t, "p_conley_500km"]) for t in T]),
             text_row("Joint test of the leads, $p$", [pval(lt.loc[t, "joint_p"]) for t in T]),
             text_row("Callaway--Sant'Anna, covariates", ["", f"{num(cs['estimate'])} ({num(cs['se'])})"]),
             text_row("Nearby untreated counties dropped (100 km)", ["", f"{num(don['estimate'])} ({num(don['se'])})"]),
             "2016 data break & \\multicolumn{2}{c}{not testable: the series starts in 2016}"]
    write_fragment("narr__robust", rows, "Large dairy operations (500 or more milk cows). Standard errors clustered by state.",
                   max_h="0.38", cols=["Log(1 + count)", "First expansion"], dv=DV_FMD, colw="3.2cm")


def frag_interaction():
    d = newest("interaction_cafo.csv")
    meas = ["Any CAFO", "Large CAFO", "Large dairy CAFO", "Large beef CAFO"]
    q = d[d.outcome == FMD].set_index("cafo_measure").reindex(meas)
    rows = coef_rows("Slaughter site ($S$)", q["b_S"], q["se_S"])
    rows += coef_rows("Log(1 + CAFOs) ($L$)", q["b_logC"], q["se_logC"])
    rows += coef_rows("$S \\times L$", q["b_SxlogC"], q["se_SxlogC"])
    rows += [text_row("\\quad $p$-value ($S \\times L$)", [pval(v) for v in q["p_SxlogC"]]),
             "\\midrule " + text_row("Controls (8), state FE, year FE", ["Yes"] * 4),
             text_row("Observations (county-years)", [f"{int(v):,}" for v in q["N"]])]
    write_fragment("narr__interaction", rows, "County Health Rankings, 2016--2023. $S$: the county has a slaughter site that year; "
                   "$L$: log(1 + count) of the CAFO measure in the column heading (any CAFO: every size, cattle, hogs and chickens). "
                   "Standard errors clustered by state.", max_h="0.44",
                   cols=["Any\\\\CAFO", "Large\\\\CAFO", "Large\\\\dairy", "Large\\\\beef"], dv=DV_FMD, hl=3,
                   colw="2.1cm")
    rows = []
    for o in OUTCOMES:
        q = d[d.outcome == o].set_index("cafo_measure").reindex(meas)
        rows += coef_rows(o, q["b_SxlogC"], q["se_SxlogC"])
    write_fragment("narr__interaction_all", rows, "Coefficient on $S \\times \\log(1+C)$; each row is the dependent variable, each "
                   "column the CAFO measure. Same model as the main slide. Standard errors clustered by state.", max_h="0.62",
                   cols=["Any\\\\CAFO", "Large\\\\CAFO", "Large\\\\dairy", "Large\\\\beef"])


def frag_controls():
    pt = newest("control_pretrends.csv", "4b-controls").set_index("variable")
    rows = []
    for v in COVARIATE_ORDER[:8]:
        r = pt.loc[v]
        rows.append(f"{CTRL_SOURCE[v]} & {r['causal_role']} & {int(r['n_pre_significant'])} of {int(r['n_pre_coefs'])} & {r['verdict']}")
    write_fragment("narr__controls", rows, "Each control as the dependent variable in the first-expansion event study; a lead is significant "
                   "at 5\\% (state-clustered). Fails = two or more significant leads. Source: " + SRC[-1] + "; script4b-diagnostics.py.",
                   max_h="0.42", cols=["Control (source)", "Role", "Leads significant", "Pre-trend"], align="llcl")


def frag_analysis():
    """Number of estimates in the newest result file of each kind, by family (superseded FSIS designs and QA files left out)."""
    pat = re.compile(r"^(\d{4}-\d{2}-\d{2})_([^_]+)_(.+)\.csv$")
    newest_f = {}
    for f in glob.glob(os.path.join(tables_dir, "*.csv")):
        m = pat.match(os.path.basename(f))
        if not m:
            continue
        key = (m.group(2), m.group(3))
        if key not in newest_f or m.group(1) > newest_f[key][0]:
            newest_f[key] = (m.group(1), f)
    count = {lab: 0 for lab, _ in FAMILIES}
    other = perm = 0
    for (tag, desc), (_, f) in newest_f.items():
        if tag.startswith(SUPERSEDED_TAGS) or (tag == "4a-designs" and "fsis_interaction" in desc):
            continue
        try:
            d = pd.read_csv(f, low_memory=False)
        except pd.errors.EmptyDataError:
            continue
        col = next((c for c in EST_COLS if c in d.columns), None)
        if col is None:
            continue
        n = int(d[col].notna().sum())
        if tag.startswith("4c-permutation"):
            perm += n
            continue
        fam = next((lab for lab, pre in FAMILIES if tag.startswith(pre)), None)
        if fam is None:
            other += n
        else:
            count[fam] += n
    rows = [f"{lab} & {n:,}" for lab, n in count.items() if n > 0]
    if other:
        rows.append(f"Other checks & {other:,}")
    rows.append(f"\\midrule Total estimated coefficients & {sum(count.values()) + other:,}")
    rows.append(f"Placebo re-estimations, random treatment timing (permutation) & {perm:,}")
    out = out_file(tables_dir, "4e-fsis-deck", f"{TODAY}_analysis_inventory.csv")
    pd.DataFrame({"family": list(count) + ["other", "permutation draws"], "n": list(count.values()) + [other, perm]}).to_csv(out, index=False)
    write_fragment("narr__analysis", rows, "Rows with an estimate in the newest result file of each kind under Data/output/tables "
                   "(event-time and group-time cells counted one by one). Pre-2026-12-04 FSIS designs and QA cross-checks left out. "
                   "Script4l-fsis-deck.py; " + os.path.basename(out).replace("_", "\\_") + ".", max_h="0.60",
                   cols=["Family", "Estimates"], align="lr")


def frag_fsis2017():
    """2017 FSIS sites that slaughter (D-84 rule), by slaughter-volume size group and species; counts only."""
    f = sorted(x for x in glob.glob(os.path.join(db_data, "clean", "**", "*_fsis_establishment_year_fips_size_type_interim_filled.csv"),
                                    recursive=True) if "_archive" not in x)[-1]
    keep = ["year", "fips_code", "type_primary_slaughter", "size_slaughter_group", "slaughter_cattle", "slaughter_hog",
            "slaughter_chicken", "slaughter_other_poultry", "slaughter_other_meat"]
    d = pd.read_csv(f, usecols=keep, low_memory=False)
    s = d[(d.year == 2017) & (d.type_primary_slaughter == 1)].copy()
    s["size"] = s["size_slaughter_group"].fillna("missing")
    sp = {"Cattle": "slaughter_cattle", "Hogs": "slaughter_hog", "Chickens": "slaughter_chicken",
          "Other poultry": "slaughter_other_poultry", "Other meat": "slaughter_other_meat"}
    lab = {"small": "Small (codes 1--2)", "medium": "Medium (code 3)", "large": "Large (codes 4--5)", "missing": "Size code missing"}
    tab = []
    for k in ["small", "medium", "large", "missing", "all"]:
        g = s if k == "all" else s[s["size"] == k]
        tab.append(dict(size=k, sites=len(g), counties=g["fips_code"].nunique(), **{n: int(g[c].sum()) for n, c in sp.items()}))
    t = pd.DataFrame(tab)
    out = out_file(tables_dir, "4e-fsis-deck", f"{TODAY}_fsis2017_sites.csv")
    t.to_csv(out, index=False)
    print(t.to_string(index=False))
    rows = [("\\midrule All sites" if r["size"] == "all" else lab[r["size"]]) + " & " + f"{r['sites']:,} & {r['counties']:,} & "
            + " & ".join(f"{r[n]:,}" for n in sp) for _, r in t.iterrows()]
    write_fragment("narr__fsis2017", rows, "FSIS sites that slaughter in 2017 (slaughter only, or slaughter and processing; D-84). Size: FSIS "
                   "slaughter-volume code (D-71). Species columns overlap: a site that slaughters several species is counted in each. "
                   "Counts only. Script4l-fsis-deck.py; " + os.path.basename(out).replace("_", "\\_") + ".", max_h="0.45",
                   cols=["Size group", "Sites", "Counties"] + list(sp), align="lrrrrrrr")


DATA_ROWS = [   # (source, label, panel column, window) -- windows: designs.OUTCOME_WINDOWS; CAFO counts from 2002 (D-34)
    ("USDA Census of Agriculture", "Any CAFO, all sizes", "bin_sum_cafo", (2002, 2023)),
    ("USDA Census of Agriculture", "Large CAFO", "large_cafo", (2002, 2023)),
    ("USDA Census of Agriculture", "Large dairy CAFO", "cafo_dairy_large", (2002, 2023)),
    ("USDA Census of Agriculture", "Large beef CAFO", "cafo_beef_large", (2002, 2023)),
    ("County Health Rankings", "Poor MH Days", OUTCOMES["Poor MH Days"], OUTCOME_WINDOWS["Poor MH Days"]),
    ("County Health Rankings", "Frequent Mental Distress", OUTCOMES["Frequent Mental Distress"],
     OUTCOME_WINDOWS["Frequent Mental Distress"]),
    ("CDC WONDER", "Deaths of despair", OUTCOMES["Deaths of Despair"], OUTCOME_WINDOWS["Deaths of Despair"]),
    ("SAIPE, BLS LAUS, Census PEP", "The control set (all 8)", None, (2002, 2023)),
]


def frag_data_sources():
    """Coverage of each data source in the rural panel: years observed, counties and county-years with a value, share of the
    window's county-years. Counted from load_panel() (D-34 fill applied), so the counts are those the estimation scripts see."""
    p = load_panel()
    tab = []
    for src, lab, col, (y0, y1) in DATA_ROWS:
        w = p[p.year.between(y0, y1)]
        has = w[COVARIATE_ORDER[:8]].notna().all(axis=1) if col is None else w[col].notna()
        yrs = w.loc[has, "year"]
        pos = "" if col is None or "CAFO" not in lab else int(w.loc[w[col] > 0, "fips"].nunique())
        tab.append(dict(source=src, variable=lab, column=col or "+".join(COVARIATE_ORDER[:8]), window=f"{y0}-{y1}",
                        first_year=int(yrs.min()), last_year=int(yrs.max()), counties=int(w.loc[has, "fips"].nunique()),
                        county_years=int(has.sum()), window_county_years=len(w), counties_ever_positive=pos))
    t = pd.DataFrame(tab)
    t["share"] = t.county_years / t.window_county_years
    out = out_file(tables_dir, "4e-fsis-deck", f"{TODAY}_data_sources_coverage.csv")
    t.to_csv(out, index=False)
    print(t.drop(columns="column").to_string(index=False))
    rows, last = [], None
    for _, r in t.iterrows():
        lead = ("" if last is None else "\\midrule ") + f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{r['source']}}}}}\\\\\n"
        rows.append((lead if r["source"] != last else "") + f"\\quad {r['variable']} & {r['window'].replace('-', '--')} & "
                    f"{r['first_year']}--{r['last_year']} & {r['counties']:,} & {r['county_years']:,} & {100 * r['share']:.1f}\\% & "
                    + ("" if r["counties_ever_positive"] == "" else f"{int(r['counties_ever_positive']):,}"))
        last = r["source"]
    write_fragment("narr__data_sources", rows, f"Rural panel: {p.fips.nunique():,} counties, {p.year.min()}--{p.year.max()}, "
                   f"{len(p):,} county-years (NCHS classes 3--6). A county-year counts when the variable is not missing. CAFO counts: "
                   "census waves 2002--2022 carried forward to the following years; a missing count is 0 from 2002 (D-34, D-53). "
                   "Script4l-fsis-deck.py; " + os.path.basename(out).replace("_", "\\_") + ".", max_h="0.62",
                   cols=["Source and variable", "Window", "Years\\\\observed", "Counties", "County-\\\\years", "Share of\\\\window",
                         "Counties\\\\ever $>0$"], align="llcrrrr")


def frag_switchers():
    """Who identifies the first-expansion estimate: the Frequent Mental Distress sample of the large-dairy E2 regression
    (script4a species section), split by the census wave of each county's first expansion. Rebuilt with the same complete-case
    rule as script4a.one_task, then counties observed once are dropped as pyfixest does (singletons in the county effect);
    the total and the switcher count are checked against the reported result file before anything is written."""
    p = load_panel().sort_values(["fips", "year"]).reset_index(drop=True)
    tr = species_treatments(p, "dairy", ["large"])
    ocol = OUTCOMES[FMD]
    d = pd.concat([p[["fips", "year", ocol] + COVARIATE_ORDER[:8]], tr[["E2", "add_year"]]], axis=1)
    d = d.dropna(subset=[ocol, "E2"] + COVARIATE_ORDER[:8])
    d = d[d.groupby("fips")["year"].transform("size") > 1]
    rep = newest("species_results.csv", "4a-species")
    rep = rep[(rep.outcome == FMD) & (rep.scope == "large") & (rep.species == "dairy") & (rep.estimator == "E2")].iloc[0]
    nsw = int((d.groupby("fips")["E2"].nunique() > 1).sum())
    assert len(d) == rep["N"] and nsw == rep["n_switchers"], (len(d), rep["N"], nsw, rep["n_switchers"])
    y0, y1 = int(d.year.min()), int(d.year.max())
    c = d.groupby("fips").agg(wave=("add_year", "first"), n=("year", "size"))
    c["wave"] = c["wave"].fillna(0).astype(int)
    tab = c.groupby("wave").agg(counties=("n", "size"), county_years=("n", "sum")).reset_index()
    tab["role"] = ["never" if w == 0 else ("switcher" if y0 < w <= y1 else "treated before window") for w in tab.wave]
    out = out_file(tables_dir, "4e-fsis-deck", f"{TODAY}_switchers_dairy_e2_fmd.csv")
    tab.to_csv(out, index=False)
    print(tab.to_string(index=False))
    lab = {"never": "Never expanded", "switcher": "Switches inside the window", "treated before window": "Treated all window"}
    rows = []
    for _, r in tab.iterrows():
        g = "No expansion, 2002--2022" if r.wave == 0 else f"First expansion in {r.wave}"
        rows.append(f"{g} & {lab[r.role]} & {r.counties:,} & {r.county_years:,}")
    sw = tab[tab.role == "switcher"]
    rows.append(f"\\midrule Switchers (treatment changes, {y0}--{y1}) & & {sw.counties.sum():,} & {sw.county_years.sum():,}")
    rows.append(f"Estimation sample & & {tab.counties.sum():,} & {tab.county_years.sum():,}")
    write_fragment("narr__switchers", rows, f"Frequent Mental Distress sample of the first-expansion regression for large dairy "
                   f"operations (500 or more milk cows), {y0}--{y1}: complete cases on the outcome and the control set; counties "
                   "observed once dropped. First expansion: the first census wave at which a county's count of large dairies rises; "
                   "the county is treated from then on. Totals equal the regression on the first-expansion slide.", max_h="0.44",
                   cols=["County group", "Treatment in the window", "Counties", "County-years"], align="llrr")


def frag_power():
    """Power of the large-dairy first-expansion design for Frequent Mental Distress: the power-section (4c-power) result files as one
    table (no estimation here). Column 1 is the analytic formula (decomposition file). Columns 2 and 3 are the two placebo
    simulations (summary files): first-expansion years reassigned within state across all sample counties, and across
    never-expanded counties only. Simulated minimum detectable effects sit on the power section's grid of 10 per 100,000."""
    dec = newest("decomposition.csv", "4c-power").iloc[0]
    st = newest("summary.csv", "4c-power").iloc[0]
    cl = newest("summary_clean.csv", "4c-power").iloc[0]
    assert st.scheme == "state" and cl.scheme == "clean" and st.draws == cl.draws
    assert abs(st.estimate - dec.estimate) < 1e-6 and abs(st.se - dec.se_clustered) < 1e-6      # all three files describe one regression

    def both(col, d):
        return f"{num(st[col], d)} & {num(cl[col], d)}"

    rows = [f"Minimum detectable effect, 80\\% power & {num(dec.mde80, 0)} & {both('mde80_clustered', 0)}",
            f"\\quad with the size-corrected critical value & & {both('mde80_size_corrected', 0)}",
            f"Power at the estimate ({num(st.estimate, 0)}) & {num(dec.power_normal_approx_at_estimate)} & {both('power_at_estimate_clustered', 3)}",
            f"\\quad with the size-corrected critical value & & {both('power_at_estimate_size_corrected', 3)}",
            f"Switchers needed for a minimum detectable effect of {num(st.estimate, 0)} & {num(dec.switchers_needed_for_mde_eq_estimate, 0)} & & ",
            f"\\midrule Critical value, clustered $t$ ({int(st.states) - 1} df) & {num(st.crit_t)} & {both('crit_t', 3)}",
            f"Critical value, size-corrected & & {both('crit_size_corrected', 3)}",
            f"Mean placebo estimate (true effect zero) & & {both('placebo_bias_mean_b0', 1)}",
            f"SD of placebo estimates & & {both('placebo_sd_b0', 1)}",
            f"Rejection rate at a true effect of zero, placebo not centred & & {both('rejection_rate_uncentred_delta0', 3)}",
            f"Share of placebo estimates at or above the estimate & & {both('p_placebo_one_sided', 3)}",
            f"\\midrule Switcher counties (mean over draws) & {int(dec.switcher_counties):,} & {both('switchers_placebo_mean', 1)}",
            f"Placebo draws & & {int(st.draws):,} & {int(cl.draws):,}"]
    write_fragment("narr__power", rows, f"Large dairy operations, first expansion, Frequent Mental Distress per 100,000 adults. Reported "
                   f"regression: {num(st.estimate)} ({num(st.se)}), {int(st.N):,} county-years, {int(dec.counties):,} counties, "
                   f"{int(st.states)} states. Analytic: $(t_{{0.975}} + t_{{0.80}}) \\times$ SE, and power from the same $t$ distribution. "
                   "Simulation: each draw reassigns the observed first-expansion years within state, across all sample counties "
                   "(column 2) or across never-expanded counties only, estimated on those counties (column 3). Power is the share of "
                   "centred placebo draws, shifted by the effect, that reject at 5\\%, on a grid of 10 per 100,000. Size-corrected: the "
                   "critical value is the 95th percentile of the centred placebo $|t|$. Switchers needed: assumes the SE falls with the "
                   "square root of the number of switchers. script4c-inference.py --only power.", max_h="0.60",
                   cols=["", "Analytic\\\\formula", "Placebo timing,\\\\all sample counties", "Placebo timing,\\\\never-expanded counties"],
                   align="lccc")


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


def section_fsis_deck():
    frag_statefe()
    frag_spatial()
    frag_migrant()
    frag_cafo_species("T4", "narr__cafo_t4", "Log(1 + large operations)")
    frag_cafo_species("E2", "narr__cafo_e2", "First expansion of large operations")
    frag_cafo_outcomes()
    frag_robust()
    frag_interaction()
    frag_controls()
    frag_analysis()
    frag_fsis2017()
    frag_data_sources()
    frag_switchers()
    frag_power()
    link_maps()


SECTIONS = {"tables": fsis_tables, "fsis-deck": section_fsis_deck}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(SECTIONS), help="sections to run (default: both)")
    for name in ap.parse_args().only or SECTIONS:
        print(f"=== {name}")
        SECTIONS[name]()


if __name__ == "__main__":
    main()
