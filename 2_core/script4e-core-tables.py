#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script4e-core-tables.py -- LaTeX tables of the reported regressions (no estimation).

  tab_A2                     county and year fixed effects, reported treatments (tab_A2_p1 and _p2: the same table in two halves)
  tab_A5_pretrend_baseline   pre-trend test of the event study, baseline version
  tab_A6                     fixed effects next to covariate-adjusted Callaway-Sant'Anna
  tab_vif_A2, tab_vif_A5     variance inflation factors

Reads:   the newest results of 2_core/script4a-core.py (tag 4a-designs)
Writes:  Data/output/latex/tables/*.tex, and through lib/latex_tables.py _BODY_regressions.tex, _BODY_robustness.tex, REGRESSION_TABLES.tex/.pdf
Run:     PYTHONHASHSEED=0 python3 2_core/script4e-core-tables.py
Notes:   the reported set is REPORT_* in lib/script4_treatment.py (D-32); the violence index is in the robustness tables (D-97).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))    # the shared modules
from latex_tables import T4A, TAB, a5_pretrend_table, a6_table, head, save, twfe_table, vif_table, write_table_documents
from main_regressions import design_results
from script4_treatment import REPORT_CS_ARM, REPORT_OUTCOMES, REPORT_TREATMENTS


def main():
    os.makedirs(TAB, exist_ok=True)
    grid, a5, a6, vif = (design_results(t, tags=[T4A]) for t in ("A1_A2_treatment_grid", "A5_event_study", "A6_cs_aggregated", "VIF_audit"))
    if any(t is None for t in (grid, a5, a6, vif)):
        raise SystemExit("No results of the reported regressions found: run 2_core/script4a-core.py first.")
    rep_t = [t for t in ["T1", "T2", "T3", "T4", "E2"] if t in REPORT_TREATMENTS]
    half = (len(rep_t) + 1) // 2
    written = [save("tab_A2.tex", twfe_table(grid, "A2", True, rep_t, REPORT_OUTCOMES))]
    for k, pn in [("p1", rep_t[:half]), ("p2", rep_t[half:])]:
        written.append(save(f"tab_A2_{k}.tex", twfe_table(grid, "A2", True, pn, REPORT_OUTCOMES)))
    written.append(save("tab_A5_pretrend_baseline.tex", a5_pretrend_table(a5[a5.registry == "A5"], REPORT_OUTCOMES)))
    written.append(save("tab_A6.tex", a6_table(a6, grid, [REPORT_CS_ARM], REPORT_OUTCOMES)))
    written.append(save("tab_vif_A2.tex", vif_table(vif, "A2", REPORT_OUTCOMES, ["T1", "T2", "T3", "T4", "E2"], head(REPORT_OUTCOMES))))
    written.append(save("tab_vif_A5.tex", vif_table(vif, "A5", REPORT_OUTCOMES, ["E2"], head(REPORT_OUTCOMES), show_treat=False)))
    print("written:", written)
    write_table_documents()


if __name__ == "__main__":
    main()
