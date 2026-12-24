---
paths:
  - "**/script*.py"
  - "METHODS.md"
  - "README.md"
---

# Single Source of Truth

**One definition per thing; everything else is derived.**

```
raw data (Dropbox, never edited)
  -> 0_data/script0a-0e (clean)  -> 0_data/script0f (panel)  -> lib/script4_treatment.py (treatments, sample, outcomes, controls)
  -> estimation scripts (2_core, 3_robustness, 4_extensions)  -> result CSVs in Data/output/
  -> exhibit scripts (script4e-*, script4f-*, 5_documents)  -> tables and figures  -> manuscript
```

## Where each thing is defined

| Thing | Authoritative file |
|-------|--------------------|
| Treatments, sample, outcomes, control set, `REPORT_*` | `lib/script4_treatment.py` |
| Estimator equations and definitions | `METHODS.md` |
| Estimator code (TWFE, event study, Callaway-Sant'Anna) | `lib/estimators.py`, `lib/designs.py` |
| The regressions run by both core and robustness; joining their result files | `lib/main_regressions.py` |
| Paths and directories | `lib/packages.py` |
| FIPS, loaders, per-capita transform | `lib/functions.py` |
| Why each control/decision is what it is | `docs/plans/CONTROL-DECISION-REGISTER.md` |
| Which script ran on which panel | `docs/plans/*MODEL-RUN-STATE.md` |
| Figure and table style | `lib/figstyle.py`, `lib/slide_figures.py`, `lib/latex_tables.py` and `figure-and-table-standards.md` |

## Rules

- **Never edit a derived artifact by hand** (a result CSV, a table fragment, a figure). Change the source, rerun, regenerate.
- **Exhibit scripts do not estimate.** They read the newest result file; if a number is missing, the estimation script gets the change.
- **Change a definition in one place** and run [`/blast-radius`](../skills/blast-radius/SKILL.md) over every consumer before and after (every `script4*` imports from `script4_treatment.py`).
- **A duplicated copy is a defect to schedule, not to extend** (for example estimation logic repeated between stage-4 scripts, scheduled for the script consolidation).
- When documentation and code disagree, the code that produced the reported number wins; fix the documentation and note it in the decision register.
