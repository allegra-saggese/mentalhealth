#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
latex_tables.py -- the layout of the regression tables, written once for the core, robustness and slaughterhouse table scripts (no estimation).

  2_core/script4e-core-tables.py               the reported tables: A2, the A5 pre-trend test, A6
  3_robustness/script4e-robustness-tables.py   the same tables for the specifications outside the reported set
  4_extensions/script4e-fsis-tables.py         A4 (large dairy x slaughterhouse) and the slaughterhouse deck
Each script saves its fragments in Data/output/latex/tables/ and then calls write_table_documents(), which puts every fragment found there into
_BODY_regressions.tex (reported), _BODY_robustness.tex and REGRESSION_TABLES.tex/.pdf. The .tex names are fixed because LaTeX \\input's them.
"""
import math
import os
import subprocess

import numpy as np
import pandas as pd

from designs import FSIS_WINDOW
from estimators import INCLUDE_LPDID                      # False: no LP-DiD tables or columns (D-57)
from packages import out_glob, pinned_panel, tables_dir
from script4_treatment import LATEX_OUT, OUTCOMES, REPORT_CS_ARM

OUT = LATEX_OUT                           # output/latex (packages.latex_dir)
TAB = os.path.join(LATEX_OUT, "tables")
SLIDE_OUT = os.path.join(OUT, "slides")
T4A = "4a-designs"                        # output-name tag of the reported regressions (script4a-core.py)


def latest(tag, pat):
    """Newest result file written under `tag` (packages.py naming) matching `pat`, or None."""
    f = out_glob(tables_dir, tag, pat)
    return pd.read_csv(f[-1]) if f else None


def panel_date():
    """Date in the file name of the newest analysis panel (the panel every result file here was run on)."""
    return os.path.basename(pinned_panel("panel"))[:10]


# =============================================================== labels and number formats
OUTS = list(OUTCOMES)                     # the seven outcomes; the reported tables show REPORT_OUTCOMES (D-97)


DEC = {"Poor MH Days": 3, "Frequent Mental Distress": 1, "Deaths of Despair": 3,
       "Aggravated Assault": 2, "Assault, all severities": 2,
       "Violence index (partial)": 2, "NIBRS curated total": 2}


COLUMN = {"Poor MH Days": ("Poor MH", "days"), "Frequent Mental Distress": (r"Freq.\ mental", "distress"), "Deaths of Despair": ("Deaths of", "despair"),
          "Aggravated Assault": ("Agg.", "assault"), "Assault, all severities": ("Assault,", "all sev."),
          "Violence index (partial)": ("Violence", "(partial)"), "NIBRS curated total": ("NIBRS", "total")}


def head(outs):
    """Column heads of a table with one column per outcome: mental health (2), mortality (1), then the crime outcomes in `outs`."""
    n = len(outs)
    return "\n".join([r" & \multicolumn{2}{c}{Mental health} & Mortality & \multicolumn{%d}{c}{Arrests per 100{,}000} \\" % (n - 3),
                      r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-%d}" % (n + 1),
                      " & " + " & ".join(COLUMN[o][0] for o in outs) + r" \\", " & " + " & ".join(COLUMN[o][1] for o in outs) + r" \\",
                      " & " + " & ".join(f"({k})" for k in range(1, n + 1)) + r" \\", r"\midrule"])


# Panel letters are assigned when a table is built, so a table restricted to the
# reported treatments is lettered A, B, C, D rather than skipping T2's letter.
PANELS = [("T1", "Presence of a large dairy CAFO (T1)", "Large dairy CAFO (0/1)"),
          ("T2", "Count of large dairy CAFOs (T2)", "Number of large dairy CAFOs"),
          ("T3", "Large dairy CAFOs per 10,000 residents (T3)", "Large dairy CAFOs per 10,000"),
          ("T4", r"$\log(1+\text{count})$ (T4)", r"$\log(1+$large dairy CAFOs$)$"),
          ("E2", "First gain of a large dairy CAFO, absorbing (E2)", "Post first gain (0/1)")]


STARNOTE = r"$^{***}p<0.01$, $^{**}p<0.05$, $^{*}p<0.10$"


def st(p):
    return "" if pd.isna(p) else "^{***}" if p < .01 else "^{**}" if p < .05 else "^{*}" if p < .10 else ""


def coef(b, p, d):
    if pd.isna(b):
        return ""
    sign = "$-$" if b < 0 else ""
    return f"{sign}{abs(b):,.{d}f}" + (f"$\\mkern-2mu{st(p)}$" if st(p) else "")


def se(x, d):
    return "" if pd.isna(x) else f"({x:,.{d}f})"


def pnorm(b, s):
    return math.erfc(abs(b / s) / math.sqrt(2)) if (pd.notna(s) and s > 0) else np.nan


def save(name, body):
    with open(os.path.join(TAB, name), "w") as f:
        f.write(body)
    return name


TCOL = {"T1": "tr_e1_lg_bin", "T2": "tr_i3_lg_count", "T3": "tr_i4_lg_p10k", "T4": "tr_c3_log_lg"}
TLAB = {"T1": "T1 presence", "T2": "T2 count", "T3": "T3 per 10,000", "T4": r"T4 $\log(1+$count$)$", "E2": "E2 absorbing"}

ASSAULT_NOTE = " Assault, all severities, is aggravated assault, simple assault and intimidation."
NOTES = {
 "tab_A2.tex": ("Large dairy CAFOs and county outcomes: two-way fixed effects (A2)",
   "Each coefficient is from a separate regression of the column outcome on the panel's treatment, county and year fixed effects and the step-8 controls (median household income, unemployment, \\% 65 and older, \\% Hispanic, \\% below 18, children in poverty, \\% Asian/AIAN/NHPI, \\% Black). T4 also includes log population. Only switching counties identify the coefficient." + ASSAULT_NOTE + " Standard errors clustered by state in parentheses."),
 "tab_A2_all_treatments.tex": ("ROBUSTNESS. Two-way fixed effects, all treatments including the count T2 (A2)",
   "As the A2 table, with the raw count of large dairy CAFOs (T2) added. T2 and T4 include log population. Not in the reported set."),
 "tab_A1.tex": ("ROBUSTNESS. Large dairy CAFOs and county outcomes: pooled with state fixed effects (A1)",
   "As the A2 table, with state rather than county fixed effects. Standard errors clustered by state in parentheses."),
 "tab_A4.tex": (f"Dairy CAFOs, slaughterhouses and mental health, {FSIS_WINDOW[0]}--{FSIS_WINDOW[1]} (A4)",
   f"Each column is one regression of the outcome on dairy measure $D$, FSIS-plant indicator $F$ and $D\\times F$, with county and year fixed effects and step-8 controls, {FSIS_WINDOW[0]}--{FSIS_WINDOW[1]}, each outcome over its own years (D-94). Standard errors clustered by state in parentheses."),
 "tab_A5_pretrend.tex": ("Event-study pre-trend tests (A5)",
   "Pre-period event-study coefficients ($e<-1$) significant at 5\\%, state-clustered. The second row per outcome adds 2000 log population interacted with year. The placebo uses log population as the outcome."),
 "tab_A6_both_arms.tex": ("ROBUSTNESS. Callaway--Sant'Anna, unconditional and covariate-adjusted arms (A6)",
   "As the A6 table, adding the unconditional arm: parallel trends assumed with no covariates. Not in the reported set."),
 "tab_A4_all_treatments.tex": ("ROBUSTNESS. Dairy CAFOs, slaughterhouses and mental health, all treatments (A4)",
   "As the A4 table, with the count T2 added. Not in the reported set."),
 "tab_A4_crime.tex": (f"Dairy CAFOs, slaughterhouses and crime, {FSIS_WINDOW[0]}--{FSIS_WINDOW[1]} (A4)",
   f"As the A4 mental-health table, for the NIBRS crime outcomes (arrests per 100,000), each over its own years inside {FSIS_WINDOW[0]}--{FSIS_WINDOW[1]}, ending 2021 (D-94).{ASSAULT_NOTE} Standard errors clustered by state in parentheses."),
 "tab_A4_crime_all_treatments.tex": ("ROBUSTNESS. Dairy CAFOs, slaughterhouses and crime, all treatments (A4)",
   "As the A4 crime table, with the count T2 added. Not in the reported set."),
 "tab_A6.tex": ("Two-way fixed effects versus Callaway--Sant'Anna, absorbing treatment E2 (A6)",
   "All rows use E2. CS: cohort-size-weighted average of post-treatment ATT$(g,t)$ with not-yet- and never-treated controls; standard errors from a 300-replication state cluster bootstrap." + ASSAULT_NOTE),
 "tab_A7_lpdid.tex": ("LP-DiD, absorbing treatment E2 (A7)",
   "Each cell is one stacked regression of $Y_{t+h}-Y_{t-1}$ on a newly-treated indicator with event-year fixed effects and step-8 controls at $t-1$, on newly treated and clean (not-yet- and never-treated) counties. $h<-1$ are pre-trend tests. Standard errors clustered by state."),
 "tab_A2_conley.tex": ("Spatial standard errors for A2",
   "Conley standard errors with a Bartlett kernel within year at the stated cutoff, plus serial correlation within county."),
}
MAIN_TABLES   = ["tab_A2.tex", "tab_A4.tex", "tab_A4_crime.tex", "tab_A5_pretrend.tex", "tab_A6.tex"]
ROBUST_TABLES = ["tab_A2_all_treatments.tex", "tab_A1.tex", "tab_A4_all_treatments.tex", "tab_A4_crime_all_treatments.tex",
                 "tab_A6_both_arms.tex", "tab_A7_lpdid.tex", "tab_A2_conley.tex"]
if not INCLUDE_LPDID:
    ROBUST_TABLES = [t for t in ROBUST_TABLES if "lpdid" not in t]
# The pre-trend table with the population versions needs the robustness results; until those exist the documents show the baseline rows alone.
FALLBACK = {"tab_A5_pretrend.tex": "tab_A5_pretrend_baseline.tex"}
NOTES["tab_A5_pretrend_baseline.tex"] = (NOTES["tab_A5_pretrend.tex"][0], "Pre-period event-study coefficients ($e<-1$) significant at 5\\%, state-clustered.")


# =============================================================== table bodies
def twfe_table(grid, reg, fe_county, panels=None, outs=OUTS):
    """A1 or A2: one panel per treatment, one column per outcome."""
    d = grid[grid.registry == reg]
    PN = PANELS if panels is None else [x for x in PANELS if x[0] in panels]
    PN = [(t, f"Panel {chr(65 + i)}. {title}", lab) for i, (t, title, lab) in enumerate(PN)]
    L = [r"\begin{tabular}{l*{%d}{c}}" % len(outs), r"\toprule", head(outs)]
    for i, (t, title, lab) in enumerate(PN):
        r = d[d.treatment_id == t].set_index("outcome")
        L.append(f"\\multicolumn{{{len(outs) + 1}}}{{l}}{{\\textit{{{title}}}}} \\\\")
        L.append(lab + " & " + " & ".join(coef(r.loc[o, "beta"], r.loc[o, "p_state"], DEC[o]) if o in r.index else "" for o in outs) + r" \\")
        L.append(" & " + " & ".join(se(r.loc[o, "se_state"], DEC[o]) if o in r.index else "" for o in outs) + r" \\")
        L.append("Switching counties & " + " & ".join(f"{int(r.loc[o,'n_switchers']):,}" if o in r.index else "" for o in outs) + r" \\")
        if i < len(PN) - 1:
            L.append(r"\addlinespace")
    r = d[d.treatment_id == "T1"].set_index("outcome")
    yes, no = " & ".join(["Yes"] * len(outs)), " & ".join(["No"] * len(outs))
    L += [r"\midrule",
          "Observations & " + " & ".join(f"{int(r.loc[o,'N']):,}" for o in outs) + r" \\",
          "Counties & " + " & ".join(f"{int(r.loc[o,'n_counties']):,}" for o in outs) + r" \\",
          "State clusters & " + " & ".join(f"{int(r.loc[o,'n_states'])}" for o in outs) + r" \\",
          "Controls & " + yes + r" \\",
          "County FE & " + (yes if fe_county else no) + r" \\",
          "State FE & " + (no if fe_county else yes) + r" \\",
          "Year FE & " + yes + r" \\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def a5_pretrend_table(a5, outs=OUTS):
    """A5: number of pre-period coefficients significant at 5%, for every version of the event study found in `a5`."""
    reg_lab = {"A5": "Baseline", "A5_popbase": r"+ log pop.\ (2000) $\times$ year"}
    L = [r"\begin{tabular}{llccc}", r"\toprule",
         r"Outcome & Specification & Pre-period coefs & Significant at 5\% & Min $p$ \\", r"\midrule"]
    for o in outs:
        for reg in ["A5", "A5_popbase"]:
            pre = a5[(a5.registry == reg) & (a5.outcome == o) & (a5.event_time < -1)]
            if pre.empty:
                continue
            L.append(f"{o if reg == 'A5' else ''} & {reg_lab[reg]} & {len(pre)} & "
                     f"{int((pre.p_state < .05).sum())} & {pre.p_state.min():.3f} \\\\")
    pre = a5[(a5.registry == "A5_logpop") & (a5.event_time < -1)]
    if len(pre):
        L += [r"\midrule", f"Log population (placebo) & No controls & {len(pre)} & "
              f"{int((pre.p_state < .05).sum())} & {pre.p_state.min():.3f} \\\\"]
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def a6_table(a6, grid, arms, outs=OUTS):
    """A6: fixed effects next to Callaway-Sant'Anna, one row pair per arm in `arms`."""
    ov = a6[a6.agg_level == "overall_ATT"].copy()
    ov["p"] = [pnorm(b, s) for b, s in zip(ov.att, ov.se_state)]
    d2 = grid[(grid.registry == "A2") & (grid.treatment_id == "E2")].set_index("outcome")
    L = [r"\begin{tabular}{l*{%d}{c}}" % len(outs), r"\toprule", head(outs),
         "TWFE (county $+$ year FE) & " + " & ".join(coef(d2.loc[o, "beta"], d2.loc[o, "p_state"], DEC[o]) for o in outs) + r" \\",
         " & " + " & ".join(se(d2.loc[o, "se_state"], DEC[o]) for o in outs) + r" \\ \addlinespace"]
    for arm, lab in [("unconditional", "Callaway--Sant'Anna, unconditional"),
                     ("covariate-adjusted", "Callaway--Sant'Anna, covariate-adjusted")]:
        if arm not in arms:
            continue
        x = ov[ov.arm == arm].set_index("outcome")
        L.append(lab + " & " + " & ".join(coef(x.loc[o, "att"], x.loc[o, "p"], DEC[o]) if o in x.index else "" for o in outs) + r" \\")
        L.append(" & " + " & ".join(se(x.loc[o, "se_state"], DEC[o]) if o in x.index else "" for o in outs) + r" \\ \addlinespace")
    x = ov[ov.arm == REPORT_CS_ARM].set_index("outcome")
    L += [r"\midrule",
          "Observations (TWFE) & " + " & ".join(f"{int(d2.loc[o,'N']):,}" for o in outs) + r" \\",
          "Switching counties (TWFE) & " + " & ".join(f"{int(d2.loc[o,'n_switchers']):,}" for o in outs) + r" \\",
          "Cohorts used (CS) & " + " & ".join(f"{int(x.loc[o,'n_cohorts'])}" if o in x.index else "" for o in outs) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def vif_table(vif, model, outs, treats, head, show_treat=True):
    """Largest variance inflation factor per treatment and outcome; the treatment's own in parentheses."""
    d = vif[vif.model == model]
    L = [r"\begin{tabular}{l*{%d}{c}}" % len(outs), r"\toprule", head]
    for t in treats:
        r = d[d.treatment_id == t].set_index("outcome")
        L.append(TLAB[t] + " & " + " & ".join(f"{r.loc[o,'vif_max']:.2f}" if o in r.index else "" for o in outs) + r" \\")
        if show_treat:
            L.append(" & " + " & ".join(f"({r.loc[o,'vif_treat']:.2f})" if o in r.index else "" for o in outs) + r" \\")
    L += [r"\midrule", "Max VIF in table & \\multicolumn{%d}{c}{%.2f}" % (len(outs), d.vif_max.max()) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


# =============================================================== documents
def float_block(names):
    out = []
    for name in names:
        if not os.path.exists(os.path.join(TAB, name)):
            continue
        cap, note = NOTES[name]
        out.append("\\begin{table}[p]\\centering\n\\caption{%s}\n\\adjustbox{max width=\\linewidth}{\\input{tables/%s}}\n"
                   "\\par\\vspace{4pt}\\begin{minipage}{\\linewidth}\\footnotesize\\textit{Notes:} %s %s.\\end{minipage}\\end{table}\n"
                   % (cap, name, note, STARNOTE))
    return out


def write_table_documents():
    """The two _BODY_ files and REGRESSION_TABLES.tex/.pdf, from the fragments found in the tables folder."""
    main_tables = [t if os.path.exists(os.path.join(TAB, t)) else FALLBACK.get(t, t) for t in MAIN_TABLES]
    body, body_robust = float_block(main_tables), float_block(ROBUST_TABLES)
    # _BODY_regressions.tex = REPORTED exhibits only (this is what the appendix section inputs).
    open(os.path.join(LATEX_OUT, "_BODY_regressions.tex"), "w").write("\n".join(body))
    open(os.path.join(LATEX_OUT, "_BODY_robustness.tex"), "w").write("\n".join(body_robust))
    doc = ("\\documentclass[11pt]{article}\n\\usepackage[margin=1in]{geometry}\n\\usepackage{booktabs,amsmath,caption,adjustbox}\n"
           "\\captionsetup{labelfont=bf,font=small,skip=6pt}\n\\begin{document}\n" + "\n".join(body)
           + "\n\\clearpage\n\\section*{Robustness: specifications outside the reported set}\n" + "\n".join(body_robust)
           + "\\end{document}\n")
    dp = os.path.join(LATEX_OUT, "REGRESSION_TABLES.tex")
    open(dp, "w").write(doc)
    try:
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "REGRESSION_TABLES.tex"], cwd=LATEX_OUT,
                       capture_output=True, timeout=120)
        print("compiled:", os.path.join(LATEX_OUT, "REGRESSION_TABLES.pdf"))
    except Exception as e:
        print("pdflatex not run:", e)
