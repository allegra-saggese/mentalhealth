#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
script4m-power.py -- power of the large-dairy first-expansion design for Frequent Mental Distress, by placebo simulation (D-87 draft).

Design simulated: the regression on the deck's first-expansion slide (script4a species section): Frequent Mental Distress per 100,000 on
E2 (first expansion of large dairies, absorbing), the control set of 8, county + year FE, SE clustered by state. Within each state the
observed county first-expansion years (never included) are shuffled across that state's sample counties; the real outcome is kept. One
fit per draw: a constant effect delta added to placebo-treated county-years shifts the estimate by exactly delta and leaves the SE
unchanged (checked on draw 1). Placebo draws are not centred on zero (state-level trends), so power(delta) uses the centred draws\n(b0 - mean b0 + delta) / SE0; the mean of b0 is reported as the placebo bias.
Reads:  panel via script4_treatment.load_panel(); the reported species result (4a-species) for the reproduction check
Writes: Data/output/tables/<date>_4m-power_draws.csv, <date>_4m-power_curve.csv, <date>_4m-power_summary.csv;
        Data/output/figures/<date>_4m-power_curve.pdf/.png
Run:    PYTHONHASHSEED=0 python3 script4m-power.py [--draws N] [--scheme state|clean] [--only decomposition]   (1,000 draws: ~5 min)
        Every run first writes <date>_4m-power_decomposition.csv: the analytic power formula and the parts of the SE.
        --scheme clean (added after the first run): placebo timing among never-expanded counties only; outputs carry "_clean".
Limits: constant, immediate effect; placebo counties are random rural counties of the same state, not dairy counties.
"""
import warnings; warnings.filterwarnings("ignore")
import argparse
from datetime import date

import numpy as np
import pandas as pd
import pyfixest as pf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t as t_dist

import figstyle
from designs import species_treatments
from packages import figs_dir, out_file, out_latest, tables_dir
from script4_treatment import COVARIATE_ORDER, OUTCOMES, load_panel

SEED = 20261206
TAG = "4m-power"
TODAY = date.today().strftime("%Y-%m-%d")
FMD = "Frequent Mental Distress"
CONTROLS = COVARIATE_ORDER[:8]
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


FORMULA = "y ~ D + " + " + ".join(f"x{i + 1}" for i in range(len(CONTROLS))) + " | fips + year"


def fit(d):
    m = pf.feols(FORMULA, data=d, vcov={"CRV1": "state_fips"})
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
    m = pf.feols(FORMULA, data=d, vcov="iid")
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
    dec.to_csv(out_file(tables_dir, TAG, f"{TODAY}_decomposition.csv"), index=False)
    print("variance decomposition\n" + dec.T.to_string(header=False))
    return dec


def main(draws, scheme, only=None):
    global SUF
    SUF = "" if scheme == "state" else f"_{scheme}"
    rng = np.random.default_rng(SEED)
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
    dr.to_csv(out_file(tables_dir, TAG, f"{TODAY}_draws{SUF}.csv"), index=False)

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
    curve.to_csv(out_file(tables_dir, TAG, f"{TODAY}_curve{SUF}.csv"), index=False)

    sd = float(pd.read_csv(out_latest(tables_dir, "4a-species", "*outcome_within_sd.csv")).set_index("Unnamed: 0").loc[FMD, "within_county_sd"])

    def mde(col):
        hit = curve.loc[curve[col] >= TARGET, "delta"]
        return float(hit.iloc[0]) if len(hit) else np.nan

    summ = pd.DataFrame([{
        "scheme": scheme, "draws": draws, "seed": SEED, "N": n, "switchers_reported": nsw,
        "switchers_placebo_mean": dr.switchers.mean(), "states": n_states, "estimate": b, "se": se, "within_county_sd": sd,
        "placebo_bias_mean_b0": dr.b0.mean(), "placebo_sd_b0": dr.b0.std(), "share_b0_positive": float((dr.b0 > 0).mean()),
        "p_placebo_one_sided": (1 + int((dr.b0 >= b).sum())) / (1 + draws), "mean_se0": dr.se0.mean(),
        "rejection_rate_uncentred_delta0": float((dr.b0.abs() / dr.se0 > crit).mean()), "crit_t": crit,
        "crit_size_corrected": crit_sc, "mde80_clustered": mde("power_clustered"), "mde80_size_corrected": mde("power_size_corrected"),
        "mde80_analytic": (t_dist.ppf(1 - ALPHA / 2, n_states - 1) + t_dist.ppf(TARGET, n_states - 1)) * se,
        "power_at_estimate_clustered": power_at(b, crit), "power_at_estimate_size_corrected": power_at(b, crit_sc)}])
    summ.to_csv(out_file(tables_dir, TAG, f"{TODAY}_summary{SUF}.csv"), index=False)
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
    pdf, png = figstyle.save_figure(fig, figs_dir, f"{TAG}_curve{SUF}")
    print("wrote", pdf, png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--scheme", choices=["state", "clean"], default="state",
                    help="state: shuffle cohort years within state over all sample counties (D-87); "
                         "clean: assign them within state to never-expanded counties only (D-87 addendum)")
    ap.add_argument("--only", choices=["decomposition"], help="the variance decomposition only (no draws)")
    a = ap.parse_args()
    main(a.draws, a.scheme, a.only)
