"""ARCHIVED 2026-12-07 from script4g-spillovers.py (section `interaction`, D-60). Not run.
Superseded by script4k-fsis.py --only interaction (FSIS slaughter presence x log(1 + CAFO count), D-86 draft). Kept verbatim as the record;
its outputs (tag 4g-interaction) are unchanged in Data/output. To run it again it must be pasted back into script4g-spillovers.py, which
defines df, geo, D, CAFO_LABEL, FSIS_COLUMN, FSIS_WINDOW, DIVISION, CONLEY_KM, fit_twfe, coef_row, conley_se, cell, tags, stem and clean."""

# ------------------------------------------------------------------------------------------------------------- slaughterhouse x CAFO
def section_interaction(df, geo, D, quick):
    """FSIS x baseline CAFO intensity: y_it = a_i + d_t + b*S_it + g*(S_it x B_i) + X_it'c + e_it. S_it: yearly FSIS, plant present (0/1) or plant
    count (2017-2023; the script4a fsis measure). B_i: the CAFO type's operation count in the 2017 census wave for the scope of the run, as an
    any-operation flag or log(1 + count); fixed over time, so county effects absorb it and g is identified from FSIS year-to-year changes.
    Reported: b and g with state-clustered errors, Conley errors (100/250/500 km), and b and g with Census division x year effects."""
    if CAFO_LABEL[0] == "fsis":
        print("  interaction needs a CAFO type (--cafo dairy|beef|cattle|hogs|chickens|aggregate); skipped for fsis"); return
    f, _ = fsis_designs(df, check=False)
    fs = f[["fips", "year", FSIS_COLUMN]].assign(S_count=np.where(f.year.between(*FSIS_WINDOW), f[FSIS_COLUMN].fillna(0), np.nan))
    fs["S_present"] = (fs["S_count"] > 0).astype(float).where(fs["S_count"].notna())
    base = df[df.year == 2017].set_index("fips")["_cafo_count"]
    d = df.merge(fs[["fips", "year", "S_count", "S_present"]], on=["fips", "year"], how="left")
    d["B_any"] = d["fips"].map((base > 0).astype(float).where(base.notna()))
    d["B_log"] = d["fips"].map(np.log1p(base))
    d = d.merge(geo, on="fips", how="inner")
    d["division"] = d["state_fips"].map(DIVISION)
    rows = []
    for sname in ("S_present", "S_count"):
        for bname in ("B_any", "B_log"):
            d[f"{sname}_x_{bname}"] = d[sname] * d[bname]
            for okey, ocol in list(OUTCOMES.items())[: 1 if quick else None]:
                with cell("interaction", s=sname, b=bname, outcome=okey):
                    ix = f"{sname}_x_{bname}"
                    need = ["fips", "year", "state_fips", "division", "lat", "lon", ocol, sname, bname, ix] + CONTROLS
                    sub = d[need].dropna().rename(columns={c: clean(c) for c in need if c not in ("fips", "year", "state_fips", "division", "lat", "lon")}).reset_index(drop=True)
                    if len(sub) < 200:
                        raise ValueError(f"only {len(sub)} complete rows")
                    sw = int((sub.groupby("fips")[sname].nunique() > 1).sum())
                    if sw < 20:
                        raise ValueError(f"only {sw} counties with a changing FSIS measure")
                    fml = f"{clean(ocol)} ~ {sname} + {ix} + " + " + ".join(clean(c) for c in CONTROLS) + " | fips + year"
                    m = fit_twfe(sub, fml)
                    bS, sS, pS = coef_row(m, sname)
                    bG, sG, pG = coef_row(m, ix)
                    rec = {"outcome": okey, "S": sname, "B": bname, "N": int(m._N), "counties": int(sub.fips.nunique()), "fsis_switchers": sw,
                           "share_B_positive": float((sub.drop_duplicates("fips")[bname] > 0).mean()),
                           "beta_S": bS, "se_S": sS, "p_S": pS, "beta_SxB": bG, "se_SxB": sG, "p_SxB": pG}
                    mh = fit_twfe(sub, fml, vcov="hetero", keep_singletons=True)
                    if mh._N == len(sub):
                        for km in CONLEY_KM:
                            for lab, nm, b_ in (("S", sname, bS), ("SxB", ix, bG)):
                                se = conley_se(mh, sub, nm, sub["lat"].values, sub["lon"].values, cutoff_km=km)
                                rec[f"se_conley_{km}km_{lab}"], rec[f"p_conley_{km}km_{lab}"] = se, float(2 * norm.sf(abs(b_ / se)))
                    sub["div_year"] = sub["division"].astype(str) + "_" + sub["year"].astype(str)
                    md = fit_twfe(sub, fml.replace("| fips + year", "| fips + div_year"))
                    rec["beta_S_divyear"], rec["se_S_divyear"], rec["p_S_divyear"] = coef_row(md, sname)
                    rec["beta_SxB_divyear"], rec["se_SxB_divyear"], rec["p_SxB_divyear"] = coef_row(md, ix)
                    rows.append(rec)
        print(f"  interaction {sname} done")
    out = pd.DataFrame(rows)
    out.to_csv(out_file(tables_dir, tags("interaction", quick), stem("interaction_results")), index=False)
    print(out[["outcome", "S", "B", "N", "fsis_switchers", "beta_S", "p_S", "beta_SxB", "p_SxB", "p_conley_250km_SxB", "p_SxB_divyear"]].round(3).to_string(index=False))
    # self-checks on the first cell: (1) Conley at 0.001 km equals the county-clustered error of g; (2) shuffling B across counties leaves g near zero
    ocol, sname, bname = list(OUTCOMES.values())[0], "S_present", "B_any"
    ix = f"{sname}_x_{bname}"
    need = ["fips", "year", "state_fips", ocol, sname, ix] + CONTROLS
    sub = d[need + ["lat", "lon"]].dropna().rename(columns={c: clean(c) for c in need if c not in ("fips", "year", "state_fips")}).reset_index(drop=True)
    fml = f"{clean(ocol)} ~ {sname} + {ix} + " + " + ".join(clean(c) for c in CONTROLS) + " | fips + year"
    mh = fit_twfe(sub, fml, vcov="hetero", keep_singletons=True)
    mc = pf.feols(fml, data=sub, vcov={"CRV1": "fips"}, fixef_rm="none", ssc=pf.ssc(adj=False, cluster_adj=False))
    tiny, ref = conley_se(mh, sub, ix, sub["lat"].values, sub["lon"].values, cutoff_km=0.001), float(mc.se()[ix])
    print(f"  self-check 1: Conley at 0.001 km {tiny:.6g} vs county-clustered {ref:.6g} for the interaction  ->  {'ok' if abs(tiny - ref) < 1e-6 * ref else 'DIFFERS'}")
    rng = np.random.default_rng(SEED)
    counties = sub.drop_duplicates("fips")[["fips"]].copy()
    Bmap = d.drop_duplicates("fips").set_index("fips")[bname]
    rej = []
    for _ in range(30 if quick else 200):
        shuf = pd.Series(rng.permutation(Bmap.reindex(counties.fips).values), index=counties.fips)
        s2 = sub.assign(_B=sub.fips.map(shuf))
        s2[ix] = s2[sname] * s2["_B"]
        rej.append(coef_row(fit_twfe(s2, fml), ix)[2] < 0.05)
    print(f"  self-check 2: shuffling B across counties, the interaction is significant at 5% in {100 * np.mean(rej):.1f}% of {len(rej)} draws (5% expected)")


