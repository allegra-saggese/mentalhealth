#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script4e-robustness-tables.py -- LaTeX tables of the specifications next to the reported ones (no estimation).

  tab_A1 (and _p1, _p2)      state instead of county fixed effects          tab_A2_all_treatments   A2 with the count T2 added
  tab_A2_conley              A2 with Conley spatial standard errors          tab_A6_both_arms        A6 with the arm without covariates
  tab_A5_pretrend            pre-trend test with the population versions    tab_vif_A1              variance inflation factors
  tab_A7_lpdid               LP-DiD, only when estimators.INCLUDE_LPDID is True (D-57)

Reads:   the newest results of 2_core/script4a-core.py and 3_robustness/script4a-robustness.py --only designs
Writes:  Data/output/latex/tables/*.tex, and through lib/latex_tables.py _BODY_regressions.tex, _BODY_robustness.tex, REGRESSION_TABLES.tex/.pdf
Run:     PYTHONHASHSEED=0 python3 3_robustness/script4e-robustness-tables.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))    # the shared modules
from estimators import INCLUDE_LPDID                      # False: no LP-DiD table (D-57)
from latex_tables import (DEC, OUTS, T4A, TAB, TLAB, a5_pretrend_table, a6_table, coef, head, latest, save, se, twfe_table, vif_table,
                          write_table_documents)
from main_regressions import design_results
from script4_treatment import REPORT_OUTCOMES


def lp_table(df_, horizons, arm):
    L = [r"\begin{tabular}{l*{7}{c}}", r"\toprule", head(OUTS)]
    for h in horizons:
        r = df_[(df_.arm == arm) & (df_.h == h)].set_index("outcome")
        lab = f"$h={h}$" if h < 0 else f"$h=+{h}$" if h > 0 else "$h=0$"
        L.append(lab + " & " + " & ".join(coef(r.loc[o, "beta"], r.loc[o, "p"], DEC[o]) if o in r.index else "" for o in OUTS) + r" \\")
        L.append(" & " + " & ".join(se(r.loc[o, "se"], DEC[o]) if o in r.index else "" for o in OUTS) + r" \\")
    r = df_[(df_.arm == arm) & (df_.h == 0)].set_index("outcome")
    L += [r"\midrule",
          "Treated counties ($h=0$) & " + " & ".join(f"{int(r.loc[o,'n_treated']):,}" if o in r.index else "" for o in OUTS) + r" \\",
          "Clean controls ($h=0$) & " + " & ".join(f"{int(r.loc[o,'n_control']):,}" if o in r.index else "" for o in OUTS) + r" \\",
          "Event-year FE & " + " & ".join(["Yes"] * 7) + r" \\",
          "Controls at $t-1$ & " + " & ".join(["Yes" if arm != "no controls" else "No"] * 7) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def main():
    os.makedirs(TAB, exist_ok=True)
    grid, a5, a6, vif = (design_results(t) for t in ("A1_A2_treatment_grid", "A5_event_study", "A6_cs_aggregated", "VIF_audit"))
    if grid is None or "A1" not in set(grid.registry):
        raise SystemExit("No robustness results found: run 3_robustness/script4a-robustness.py --only designs first.")
    written = [save("tab_A2_all_treatments.tex", twfe_table(grid, "A2", True)), save("tab_A1.tex", twfe_table(grid, "A1", False))]
    for k, pn in [("p1", ["T1", "T2", "T3"]), ("p2", ["T4", "E2"])]:
        written.append(save(f"tab_A1_{k}.tex", twfe_table(grid, "A1", False, pn)))
    written.append(save("tab_A5_pretrend.tex", a5_pretrend_table(a5, REPORT_OUTCOMES)))
    written.append(save("tab_A6_both_arms.tex", a6_table(a6, grid, ["unconditional", "covariate-adjusted"])))
    a7 = latest(T4A, "*_A7_lpdid.csv")
    if INCLUDE_LPDID and a7 is not None and len(a7):
        written.append(save("tab_A7_lpdid.tex", lp_table(a7, [-5, -3, -2, 0, 2, 5], "step-8 at t-1")))
    written.append(save("tab_vif_A1.tex", vif_table(vif, "A1", OUTS, ["T1", "T2", "T3", "T4", "E2"], head(OUTS))))
    con = latest(T4A, "*_A2_conley_se.csv")
    if con is not None and grid is not None:
        L = [r"\begin{tabular}{l*{7}{c}}", r"\toprule", head(OUTS)]
        for t in ["T1", "E2"]:
            g = grid[(grid.registry == "A2") & (grid.treatment_id == t)].set_index("outcome")
            c = con[con.treatment_id == t].set_index("outcome")
            L.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{TLAB[t]}}}}} \\\\")
            L.append(r"$\hat\beta$ & " + " & ".join(f"{g.loc[o,'beta']:,.{DEC[o]}f}" for o in OUTS) + r" \\")
            for lab, colname in [("State cluster", "se_state"), ("Conley 100 km", "se_conley_100km"),
                                 ("Conley 250 km", "se_conley_250km"), ("Conley 500 km", "se_conley_500km")]:
                src = g if colname == "se_state" else c
                L.append(lab + " & " + " & ".join(se(src.loc[o, colname], DEC[o]) if o in src.index else "" for o in OUTS) + r" \\")
            L.append(r"\addlinespace")
        L += [r"\bottomrule", r"\end{tabular}"]
        written.append(save("tab_A2_conley.tex", "\n".join(L)))
    print("written:", written)
    write_table_documents()


if __name__ == "__main__":
    main()
