"""script4c-inference.py -- inference for the cohort and confirmatory-family results: wild bootstrap and permutation tests.

Merges the former script4z-inference.py (D-42, D-43) and script4ze-permutation-inference.py (D-47); the code of each is
moved unchanged into one function. Tools are in inference_tools.py; the sample builder is designs.usable_sample.

Sections (select with --only; default runs both, `wild` first):
  wild         run_wild()         confirmatory family F1 = Poor MH Days and Frequent Mental Distress x {T1, T3, T4, E2}:
                                  TWFE, county + year FE, the pre-committed 8 controls, state clusters. Wild cluster
                                  bootstrap-t (null imposed, Webb weights), Holm over all 8 p-values, Romano-Wolf step-down
                                  within each outcome. Exploratory family F2 = all 28 reported A2 cells: Benjamini-Hochberg
                                  on the analytic p-values.
                                  Reads script4a's A2 grid (checked: this section reproduces it exactly).
                                  Writes Data/output/tables/YYYY-MM-DD_4c-wild_{confirmatory_family,exploratory_family,
                                  bootstrap_correlation}.csv       (--quick: tag 4c-wild-quick, 499 draws)
  permutation  run_permutation()  TWFE coefficient of the cohort designs (first expansion E2, first entry E3), all 7
                                  outcomes: first-treated years shuffled WITHIN each state, never-treated counties fixed;
                                  p = (1 + #{|null| >= |observed|}) / (1 + draws). Tests the sharp null of no effect.
                                  Reads the `wild` section's confirmatory family (tag 4c-wild, shown for reference) and
                                  script4d estimators' overall estimates (tag 4d-estimators) (the observed coefficient is checked to 1e-6).
                                  Writes Data/output/tables/YYYY-MM-DD_4c-permutation_{permutation_pvalues,null_draws}[_<design>].csv
                                  (--quick: tag 4c-permutation-quick, 49 draws, first outcome only)

Run:     PYTHONHASHSEED=0 python3 3_robustness/script4c-inference.py [--only wild|permutation|power] [--quick] [--design expansion|entry] [--draws N --scheme state|clean --decomposition-only]
         --design applies to `permutation` only (run the two designs as two processes in a full run).
Runtime: `wild` about a minute per bootstrap at 9,999 draws (8 bootstraps); `permutation` about 0.12 s per draw,
         2,000 draws x 7 outcomes x 2 designs is roughly an hour.
  power        run_power()        placebo power simulation of the large-dairy first-expansion design, Frequent Mental Distress (D-87 draft):
                                  first-expansion years shuffled within state, real outcome kept, power curve, MDE at 80%, size (was script4m-power.py;
                                  tag 4c-power; run only with --only power; 1,000 draws about 5 minutes)

Seeds:   wild 20261022; permutation 20261023 (one stream per design x outcome cell, order-independent); power 20261206.
"""
import argparse
import os
import warnings
from datetime import date

import numpy as np
import pandas as pd
import pyfixest as pf

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))    # the shared modules
import inference_tools as it
from designs import load_designs, usable_sample
from estimators import clean as _clean
from packages import out_file, out_latest
from script4_treatment import (
    load_panel, OUTCOMES, CORE_TREATMENTS, SPEC_EXTRA_REGRESSORS, COVARIATE_ORDER, tables_dir,
)
import matplotlib
matplotlib.use("Agg")
from scipy.stats import t as t_dist
import figstyle
from designs import species_treatments
from packages import figs_dir

SECTIONS = ("wild", "permutation", "power")
CONTROLS = COVARIATE_ORDER[:8]                    # pre-committed (D-16, D-31)
TOLERANCE = 1e-6                                  # replication-protocol: estimates and p-values at a fixed seed
TODAY = date.today().strftime("%Y-%m-%d")

# --- wild section constants (former script4z)
WILD_SEED = 20261022
WILD_WEIGHTS = "webb"                             # six-point weights: state sizes are very uneven
FAMILY_OUTCOMES = ["Poor MH Days", "Frequent Mental Distress"]
FAMILY_TREATMENTS = ["T1", "T3", "T4", "E2"]
TREATMENT_COLUMN = {**{t: CORE_TREATMENTS[t] for t in ("T1", "T3", "T4")}, "E2": "tr_e2_add_absorb"}

# --- permutation section constants (former script4ze)
PERM_SEED = 20261023
XCOLS = [f"x{i + 1}" for i in range(len(CONTROLS))]
FORMULA = "y ~ D + " + " + ".join(XCOLS) + " | fips + year"


# =====================================================================================================================
# Section `wild` -- former script4z-inference.py
# =====================================================================================================================
def prepare(df, columns):
    """Complete cases on `columns`, with names cleaned for formulas (as in script4a)."""
    columns = list(dict.fromkeys(columns))
    sub = df[columns].dropna().copy().reset_index(drop=True)
    # wildboottest compiles with numba and fails on an object-dtype cluster column; integer codes give the same clusters
    sub["state_fips"] = pd.factorize(sub["state_fips"])[0]
    return sub.rename(columns={c: _clean(c) for c in columns})


def run_wild(quick):
    SEED, WEIGHTS = WILD_SEED, WILD_WEIGHTS
    REPS = 499 if quick else 9999
    OUT, TAG = tables_dir, "4c-wild" + ("-quick" if quick else "")    # output-name tag (packages.py); was folder script4z

    print("=" * 78)
    print(f"script4z -- inference for the confirmatory family   reps={REPS}  weights={WEIGHTS}  seed={SEED}")
    print("=" * 78)
    df = load_panel()
    print(f"panel: {os.path.basename(df.attrs['panel_path'])}  {len(df):,} rows, {df.fips.nunique():,} counties")

    grid = pd.read_csv(out_latest(tables_dir, "4a-designs", "*_A1_A2_treatment_grid.csv"))
    a2 = grid[grid.registry == "A2"].set_index(["treatment_id", "outcome"])

    rows, boot_corr = [], []
    for okey in FAMILY_OUTCOMES:
        ocol = OUTCOMES[okey]
        t_obs, t_boot, samples, fits = {}, {}, {}, {}
        for tid in FAMILY_TREATMENTS:
            tcol, extra = TREATMENT_COLUMN[tid], SPEC_EXTRA_REGRESSORS.get(tid, [])
            sub = prepare(df, ["fips", "year", "state_fips", ocol, tcol] + list(extra) + CONTROLS)
            names = [_clean(c) for c in [tcol] + list(extra) + CONTROLS]
            fit = pf.feols(f"{_clean(ocol)} ~ " + " + ".join(names) + " | fips + year", data=sub,
                           vcov={"CRV1": "state_fips"})
            tidy = fit.tidy().loc[_clean(tcol)]
            ref = a2.loc[(tid, okey)]
            # the self-check: this script must reproduce script4a's A2 coefficient and p-value exactly
            assert np.isclose(tidy["Estimate"], ref["beta"], rtol=TOLERANCE, atol=1e-8), f"beta differs: {tid} {okey}"
            assert np.isclose(tidy["Pr(>|t|)"], ref["p_state"], rtol=TOLERANCE, atol=1e-8), f"p differs: {tid} {okey}"
            res = it.wild_cluster_test(fit, _clean(tcol), reps=REPS, seed=SEED, weights_type=WEIGHTS)
            t_obs[tid], t_boot[tid], samples[tid] = res["t"], res["t_boot"], sub[["fips", "year"]]
            fits[tid] = {"beta": tidy["Estimate"], "se_state": tidy["Std. Error"], "p_state": tidy["Pr(>|t|)"],
                         "N": int(fit._N), "p_wild": res["p"], "n_switchers": ref["n_switchers"]}
            print(f"  {okey:26s} {tid}: beta {tidy['Estimate']:9.4f}  analytic p {tidy['Pr(>|t|)']:.4f}  "
                  f"wild p {res['p']:.4f}   (reproduces script4a)")

        same_sample = all(samples[t].equals(samples[FAMILY_TREATMENTS[0]]) for t in FAMILY_TREATMENTS)
        t_matrix = np.column_stack([t_boot[t] for t in FAMILY_TREATMENTS])
        corr = np.corrcoef(t_matrix, rowvar=False)
        print(f"  {okey}: identical sample across the four treatments: {same_sample}; "
              f"smallest correlation between bootstrap t-statistics {corr[np.triu_indices(4, 1)].min():.2f}")
        for i, a in enumerate(FAMILY_TREATMENTS):
            for j, b in enumerate(FAMILY_TREATMENTS):
                if j > i:
                    boot_corr.append({"outcome": okey, "treatment_a": a, "treatment_b": b, "correlation": corr[i, j]})
        rw = (it.romano_wolf([t_obs[t] for t in FAMILY_TREATMENTS], t_matrix) if same_sample
              else np.full(len(FAMILY_TREATMENTS), np.nan))
        for k, tid in enumerate(FAMILY_TREATMENTS):
            rows.append({"outcome": okey, "treatment_id": tid, "treatment_column": TREATMENT_COLUMN[tid],
                         **fits[tid], "t_wild": t_obs[tid], "p_romano_wolf_within_outcome": rw[k],
                         "same_sample_across_treatments": same_sample, "reps": REPS, "weights_type": WEIGHTS,
                         "seed": SEED})

    conf = pd.DataFrame(rows)
    conf["p_holm_over_8"] = it.holm(conf.p_wild.to_numpy())
    conf["family"] = "F1 confirmatory (D-42)"
    conf.to_csv(out_file(tables_dir, TAG, f"{TODAY}_confirmatory_family.csv"), index=False)
    pd.DataFrame(boot_corr).to_csv(out_file(tables_dir, TAG, f"{TODAY}_bootstrap_correlation.csv"), index=False)

    expl = grid[(grid.registry == "A2") & grid.treatment_id.isin(FAMILY_TREATMENTS)][
        ["treatment_id", "outcome", "beta", "se_state", "p_state", "N", "n_switchers"]].reset_index(drop=True)
    expl["p_bh_over_28"] = it.benjamini_hochberg(expl.p_state.to_numpy())
    expl["family"] = "F2 exploratory (all reported A2 cells)"
    expl.to_csv(out_file(tables_dir, TAG, f"{TODAY}_exploratory_family.csv"), index=False)

    pd.set_option("display.width", 200)
    show = ["outcome", "treatment_id", "beta", "p_state", "p_wild", "p_holm_over_8", "p_romano_wolf_within_outcome"]
    print("\nF1 confirmatory family (8 tests):")
    print(conf[show].round(4).to_string(index=False))
    print(f"\nF2 exploratory family ({len(expl)} cells): significant at 5%  unadjusted {int((expl.p_state < .05).sum())},"
          f"  Benjamini-Hochberg {int((expl.p_bh_over_28 < .05).sum())}")
    print(f"\nwrote {OUT}/{TODAY}_{TAG}_*.csv")


# =====================================================================================================================
# Section `permutation` -- former script4ze-permutation-inference.py
# =====================================================================================================================
def twfe(d):
    """TWFE coefficient and state-clustered t-statistic on the treatment dummy."""
    t = pf.feols(FORMULA, data=d, vcov={"CRV1": "state_fips"}).tidy().loc["D"]
    return float(t["Estimate"]), float(t["t value"])


def run_permutation(quick, only_design):
    warnings.filterwarnings("ignore")
    ONLY_DESIGN = only_design
    DRAWS = 49 if quick else 2000
    SEED = PERM_SEED
    OUT, TAG = tables_dir, "4c-permutation" + ("-quick" if quick else "")    # was folder script4ze

    print("=" * 78)
    print(f"script4ze -- permutation inference   draws={DRAWS}  seed={SEED}  scheme: first-treated years shuffled within state")
    print("=" * 78)
    _df, DESIGNS, _poly, _counts = load_designs()
    if ONLY_DESIGN:
        DESIGNS = {k: v for k, v in DESIGNS.items() if k.startswith("first " + ONLY_DESIGN)}
    outcomes = dict(list(OUTCOMES.items())[:1]) if quick else OUTCOMES
    tri = pd.read_csv(out_latest(tables_dir, "4d-estimators", "*_overall_estimates.csv"))
    tri = tri[tri.estimator == "TWFE (static, reference)"].set_index(["design", "outcome"])
    wild = pd.read_csv(out_latest(tables_dir, "4c-wild", "*_confirmatory_family.csv"))
    wild = wild[wild.treatment_id == "E2"].set_index("outcome")

    rows, draws_out = [], []
    for di, (dname, D) in enumerate(DESIGNS.items()):
        for oi, (okey, ocol) in enumerate(outcomes.items()):
            d = usable_sample(D["data"], ocol, D["treat"], D["cohort"], CONTROLS)
            obs_b, obs_t = twfe(d)
            ref = tri.loc[(dname, okey)]
            assert np.isclose(obs_b, ref["est"], rtol=TOLERANCE, atol=1e-8), f"observed TWFE differs from script4za: {dname} {okey}"
            county = d.drop_duplicates("fips").set_index("fips")[["cohort", "state_fips"]]
            treated = county[county.cohort.notna()]
            shuffleable = int((treated.groupby("state_fips").cohort.nunique() > 1).sum())
            rng = np.random.default_rng(np.random.SeedSequence([SEED, di, oi]))         # one stream per cell: order-independent
            null_b, null_t = np.empty(DRAWS), np.empty(DRAWS)
            for b in range(DRAWS):
                perm = it.permute_cohorts(county.cohort, county.state_fips, rng)
                dd = d.assign(D=((d.year >= d.fips.map(perm)) & d.fips.map(perm).notna()).astype(float))
                null_b[b], null_t[b] = twfe(dd)
            p_b, p_t = it.permutation_pvalue(obs_b, null_b), it.permutation_pvalue(obs_t, null_t)
            rows.append({"design": dname, "outcome": okey, "observed_coef": obs_b, "observed_t": obs_t, "p_perm_coef": p_b,
                         "p_perm_t": p_t, "draws": DRAWS, "seed": SEED, "treated_counties": len(treated), "counties": len(county),
                         "states_with_shuffle": shuffleable, "null_sd": float(null_b.std()),
                         "p_wild_bootstrap_other_sample": float(wild.loc[okey, "p_wild"]) if dname == "first expansion" and okey in wild.index else np.nan})
            draws_out.append(pd.DataFrame({"design": dname, "outcome": okey, "draw": np.arange(DRAWS), "coef": null_b, "t": null_t}))
            print(f"  {dname:16s} {okey:26s} coef {obs_b:+.4g} (t {obs_t:+.2f})  null sd {null_b.std():.3g}  p_perm {p_b:.4f} (t: {p_t:.4f})  "
                  f"{len(treated)} treated, {shuffleable} shufflable states", flush=True)

    tag = f"_{ONLY_DESIGN}" if ONLY_DESIGN else ""
    pd.DataFrame(rows).to_csv(out_file(tables_dir, TAG, f"{TODAY}_permutation_pvalues{tag}.csv"), index=False)
    pd.concat(draws_out).to_csv(out_file(tables_dir, TAG, f"{TODAY}_null_draws{tag}.csv"), index=False)
    print(f"\n{len(rows)} cells written to {OUT}")




# =============================================================================
# power  (was script4m-power.py; code moved unchanged, renames: main->run_power, SEED->POWER_SEED, FORMULA->POWER_FORMULA)
# script4m-power.py -- power of the large-dairy first-expansion design for Frequent Mental Distress, by placebo simulation (D-87 draft).
# =============================================================================
POWER_SEED = 20261206
POWER_TAG = "4c-power"
FMD = "Frequent Mental Distress"
DELTAS = np.arange(0, 401, 10)          # effect sizes simulated, per 100,000
ALPHA, TARGET = 0.05, 0.80
RTOL = 1e-6                              # replication-protocol tolerance for the reproduction check


def build_sample():
    """The species-section E2 sample for Frequent Mental Distress: complete cases, counties observed once dropped (as pyfixest does)."""
    p = load_panel().sort_values(["fips", "year"]).reset_index(drop=True)
    tr = species_treatments(p, "dairy", ["large"])
    d = pd.concat([p[["fips", "year", "state_fips", OUTCOMES[FMD]] + CONTROLS], tr[["E2", "add_year"]]], axis=1)
    d = d.dropna(subset=[OUTCOMES[FMD], "E2"] + CONTROLS)
    d = d[d.groupby("fips")["year"].transform("size") > 1].reset_index(drop=True)
    d = d.rename(columns={OUTCOMES[FMD]: "y", **{c: f"x{i + 1}" for i, c in enumerate(CONTROLS)}})
    return d


POWER_FORMULA = "y ~ D + " + " + ".join(f"x{i + 1}" for i in range(len(CONTROLS))) + " | fips + year"


def fit(d):
    m = pf.feols(POWER_FORMULA, data=d, vcov={"CRV1": "state_fips"})
    t = m.tidy().loc["D"]
    return float(t["Estimate"]), float(t["Std. Error"]), float(t["Pr(>|t|)"]), int(m._N)


def placebo_dummy(d, county, rng):
    """Shuffle the county first-expansion years within each state; rebuild the absorbing dummy year >= cohort."""
    shuffled = county.groupby("state_fips")["add_year"].transform(lambda s: rng.permutation(s.to_numpy()))
    cohort = d["fips"].map(shuffled)
    return (cohort.notna() & (d["year"] >= cohort)).astype(float)


def placebo_clean(d, county, rng):
    """Scheme 'clean' (added after the first run, D-87 addendum): each state's real cohort years go to a random subset of that state's
    never-expanded counties; the sample is never-expanded counties only, so no real effect can enter a placebo estimate."""
    never = county[county.add_year.isna()]
    treated = county[county.add_year.notna()]
    cohort = pd.Series(np.nan, index=never.index)
    for st, g in never.groupby("state_fips"):
        yrs = treated.loc[treated.state_fips == st, "add_year"].to_numpy()
        k = min(len(yrs), len(g))
        if k:
            cohort.loc[rng.choice(g.index.to_numpy(), size=k, replace=False)] = rng.permutation(yrs)[:k]
    c = d["fips"].map(cohort)
    return (c.notna() & (d["year"] >= c)).astype(float)


def decompose(d, b, se_cl, n_states):
    """Why the SE is what it is. Power formula: MDE = (t_{1-alpha/2} + t_{power}) x SE, with t on G - 1 df. By Frisch-Waugh-Lovell,
    b = cov(y~, D~) / var(D~), where ~ means residualised on the county and year effects and the controls, so
        SE_iid = sd(e) / (sqrt(N) x sd(D~))          (e = regression residual)
        SE_clustered = SE_iid x sqrt(design effect)   (correlation of errors and treatment within a state)
    The parts: N (sample size), sd(e) (outcome noise left after the effects and controls), sd(D~) (treatment variation left
    after the effects: only switchers have any), and the design effect. Switchers needed for MDE = estimate assume the SE
    scales with 1 / sqrt(switchers), holding the other parts fixed (an approximation)."""
    xs = " + ".join(f"x{i + 1}" for i in range(len(CONTROLS)))
    d_res = pf.feols(f"D ~ {xs} | fips + year", data=d).resid()
    m = pf.feols(POWER_FORMULA, data=d, vcov="iid")
    e, se_iid = m.resid(), float(m.tidy().loc["D", "Std. Error"])
    n = len(d)
    se_formula = float(np.std(e) / (np.sqrt(n) * np.std(d_res)))
    mult = t_dist.ppf(1 - ALPHA / 2, n_states - 1) + t_dist.ppf(TARGET, n_states - 1)
    sw = d.groupby("fips")["D"].transform("nunique") > 1
    out = {"N": n, "counties": d.fips.nunique(), "switcher_counties": int(d.loc[sw, "fips"].nunique()),
           "switcher_county_years": int(sw.sum()), "sd_y_raw": float(d.y.std()), "sd_residual_e": float(np.std(e)),
           "sd_D_raw": float(d.D.std()), "sd_D_residualised": float(np.std(d_res)),
           "share_D_variance_left": float(np.var(d_res) / np.var(d.D)), "se_formula_no_dof": se_formula,
           "se_iid": se_iid, "se_clustered": se_cl, "design_effect": (se_cl / se_iid) ** 2, "t_multiplier": mult,
           "mde80": mult * se_cl, "estimate": b, "power_normal_approx_at_estimate":
               float(t_dist.sf(t_dist.ppf(1 - ALPHA / 2, n_states - 1) - b / se_cl, n_states - 1)),
           "switchers_needed_for_mde_eq_estimate": float(sw.groupby(d.fips).first().sum() * (mult * se_cl / b) ** 2)}
    dec = pd.DataFrame([out])
    dec.to_csv(out_file(tables_dir, POWER_TAG, f"{TODAY}_decomposition.csv"), index=False)
    print("variance decomposition\n" + dec.T.to_string(header=False))
    return dec


def run_power(draws, scheme, only=None):
    global SUF
    SUF = "" if scheme == "state" else f"_{scheme}"
    rng = np.random.default_rng(POWER_SEED)
    d = build_sample()
    n_states = d["state_fips"].nunique()
    crit = t_dist.ppf(1 - ALPHA / 2, n_states - 1)                       # pyfixest CRV1 inference: t with G - 1 df

    # reproduction check against the reported regression (slide 8)
    rep = pd.read_csv(out_latest(tables_dir, "4a-species", "*species_results.csv"))
    rep = rep[(rep.outcome == FMD) & (rep.scope == "large") & (rep.species == "dairy") & (rep.estimator == "E2")].iloc[0]
    d["D"] = d["E2"]
    b, se, p, n = fit(d)
    nsw = int((d.groupby("fips")["D"].nunique() > 1).sum())
    print(f"reported  b={rep['estimate']:.4f} se={rep['se']:.4f} N={int(rep['N'])} switchers={int(rep['n_switchers'])}")
    print(f"rebuilt   b={b:.4f} se={se:.4f} N={n} switchers={nsw}  states={n_states}  p={p:.4f}")
    assert n == rep["N"] and nsw == rep["n_switchers"]
    assert np.isclose(b, rep["estimate"], rtol=RTOL) and np.isclose(se, rep["se"], rtol=RTOL)
    p_formula = 2 * t_dist.sf(abs(b / se), n_states - 1)
    assert np.isclose(p, p_formula, rtol=1e-4), (p, p_formula)            # the rejection rule below matches pyfixest's p-value
    decompose(d, b, se, n_states)
    if only == "decomposition":
        return

    county = d.groupby("fips").agg(state_fips=("state_fips", "first"), add_year=("add_year", "first"))
    if scheme == "clean":
        d = d[d["fips"].map(county.add_year).isna()].reset_index(drop=True)
        print(f"scheme clean: {d.fips.nunique():,} never-expanded counties, {len(d):,} county-years")
    rows = []
    for i in range(draws):
        d["D"] = placebo_clean(d, county, rng) if scheme == "clean" else placebo_dummy(d, county, rng)
        b0, se0, _, _ = fit(d)
        sw = int((d.groupby("fips")["D"].nunique() > 1).sum())
        if i == 0:                                                          # exact-shift check: y + delta*D moves b by delta, SE unchanged
            dd = d.assign(y=d["y"] + 150.0 * d["D"])
            b1, se1, _, _ = fit(dd)
            assert np.isclose(b1, b0 + 150.0, rtol=RTOL) and np.isclose(se1, se0, rtol=RTOL), (b0, b1, se0, se1)
            print(f"draw 1 shift check: b0={b0:.3f} b(+150)={b1:.3f} se0={se0:.3f} se(+150)={se1:.3f}")
        rows.append({"draw": i + 1, "b0": b0, "se0": se0, "switchers": sw})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1} draws", flush=True)
    dr = pd.DataFrame(rows)
    dr.to_csv(out_file(tables_dir, POWER_TAG, f"{TODAY}_draws{SUF}.csv"), index=False)

    # Placebo estimates are not centred on zero (D-87 addendum): same-state counties given the same timing show a positive
    # "effect" from state-level trends. Power is computed on the centred draws (noise only, e = b0 - mean b0); the mean is
    # reported separately as the placebo bias, and the estimate's position in the raw placebo distribution as a p-value.
    e = dr.b0 - dr.b0.mean()
    crit_sc = float(np.quantile((e / dr.se0).abs(), 1 - ALPHA))            # size-corrected critical value, centred draws

    def power_at(x, c):
        return float(((e + x).abs() / dr.se0 > c).mean())

    curve = pd.DataFrame({"delta": DELTAS,
                          "power_clustered": [power_at(dl, crit) for dl in DELTAS],
                          "power_size_corrected": [power_at(dl, crit_sc) for dl in DELTAS]})
    curve.to_csv(out_file(tables_dir, POWER_TAG, f"{TODAY}_curve{SUF}.csv"), index=False)

    sd = float(pd.read_csv(out_latest(tables_dir, "4a-species", "*outcome_within_sd.csv")).set_index("Unnamed: 0").loc[FMD, "within_county_sd"])

    def mde(col):
        hit = curve.loc[curve[col] >= TARGET, "delta"]
        return float(hit.iloc[0]) if len(hit) else np.nan

    summ = pd.DataFrame([{
        "scheme": scheme, "draws": draws, "seed": POWER_SEED, "N": n, "switchers_reported": nsw,
        "switchers_placebo_mean": dr.switchers.mean(), "states": n_states, "estimate": b, "se": se, "within_county_sd": sd,
        "placebo_bias_mean_b0": dr.b0.mean(), "placebo_sd_b0": dr.b0.std(), "share_b0_positive": float((dr.b0 > 0).mean()),
        "p_placebo_one_sided": (1 + int((dr.b0 >= b).sum())) / (1 + draws), "mean_se0": dr.se0.mean(),
        "rejection_rate_uncentred_delta0": float((dr.b0.abs() / dr.se0 > crit).mean()), "crit_t": crit,
        "crit_size_corrected": crit_sc, "mde80_clustered": mde("power_clustered"), "mde80_size_corrected": mde("power_size_corrected"),
        "mde80_analytic": (t_dist.ppf(1 - ALPHA / 2, n_states - 1) + t_dist.ppf(TARGET, n_states - 1)) * se,
        "power_at_estimate_clustered": power_at(b, crit), "power_at_estimate_size_corrected": power_at(b, crit_sc)}])
    summ.to_csv(out_file(tables_dir, POWER_TAG, f"{TODAY}_summary{SUF}.csv"), index=False)
    print(summ.T.to_string(header=False))

    figstyle.apply_style()
    fig, ax = figstyle.new_figure("single", height_mm=60)
    ax.plot(curve.delta, curve.power_clustered, label="State-clustered t-test", marker="o", markevery=5)
    ax.plot(curve.delta, curve.power_size_corrected, label="Size-corrected (placebo critical value)", linestyle="--")
    ax.axhline(TARGET, color=figstyle.PALETTE["black"], linewidth=0.5, linestyle=":")
    ax.axvline(b, color=figstyle.PALETTE["black"], linewidth=0.5)
    ax.annotate(f"estimate {b:.0f}", (b, 0.97), xytext=(3, 0), textcoords="offset points", fontsize=6, va="top")
    ax.set_xlabel("True effect, Frequent Mental Distress per 100,000 adults")
    ax.set_ylabel("Power (share of centred draws rejecting at 5%)")
    ax.set_ylim(0, 1)
    ax.legend(loc="center right")
    pdf, png = figstyle.save_figure(fig, figs_dir, f"{POWER_TAG}_curve{SUF}")
    print("wrote", pdf, png)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", choices=SECTIONS, help="run one section (default: wild and permutation, wild first; `power` only when named)")
    parser.add_argument("--quick", action="store_true", help="wild: 499 draws; permutation: 49 draws, first outcome; outputs tagged *-quick")
    parser.add_argument("--design", choices=("expansion", "entry"), help="permutation only: one design")
    parser.add_argument("--draws", type=int, default=1000, help="power only: placebo draws")
    parser.add_argument("--scheme", choices=["state", "clean"], default="state",
                        help="power only. state: shuffle cohort years within state over all sample counties (D-87); "
                             "clean: assign them within state to never-expanded counties only (D-87 addendum)")
    parser.add_argument("--decomposition-only", action="store_true", help="power only: the variance decomposition, no draws")
    args = parser.parse_args()
    if args.only in (None, "wild"):
        run_wild(args.quick)
    if args.only in (None, "permutation"):
        run_permutation(args.quick, args.design)
    if args.only == "power":
        run_power(args.draws, args.scheme, "decomposition" if args.decomposition_only else None)


if __name__ == "__main__":
    main()
