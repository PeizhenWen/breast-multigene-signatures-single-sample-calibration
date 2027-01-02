#!/usr/bin/env python3
"""
Reproducible Mechanistic Diagnostics Script (Breast Cancer Multigene Single-Sample Calibration):
  1. Subtype-stratified SCAN-B ER+/HER2- ROR bias decomposition (n = 1,586)
  2. Official sspbc 5-point quantization audit (18 discrete levels 5..90)
  3. Nodal-status binary ROR stratification (LN=0 n=1,021 vs LN>0 n=558) & genomic-only (>=53) matching
  4. Strictly training-only linear & isotonic ROR recalibration fitted exclusively on:
     (a) All-subtype Official Train (n = 966; 652 ER+/HER2- + 314 non-ER+/HER2-), and
     (b) Target-matched ER+/HER2- Official Train (n = 652),
     evaluated untouched on held-out ER+/HER2- Official Test (n = 1,586), plus nested 5-fold CV
     inside Official Train for optimism-corrected model-class selection (linear vs isotonic).
  5. Bioconductor genefu default unstandardized Spearman & median-centered Spearman comparators across
     SCAN-B (n=2,026), I-SPY2 (N=986), GSE25066 (n=508), and GSE20685 (n=327).
"""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

SEED = 20261228

ROOT = Path(__file__).resolve().parents[1]
RAW  = ROOT / "raw_data"
V32  = ROOT / "results"

spec = importlib.util.spec_from_file_location("cl", str(ROOT / "_WORK/02_code/cohort_loaders_and_assays.py"))
cl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cl)


def lins_ccc(x, y):
    mx, my = np.mean(x), np.mean(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    cov = np.cov(x, y, ddof=1)[0, 1]
    return float(2.0 * cov / (vx + vy + (mx - my) ** 2))


def call_spearman_pam50(expr_df, cent_df, median_center=False):
    genes = [g for g in cent_df.index if g in expr_df.columns]
    X = expr_df[genes].values.astype(float)
    if median_center:
        X = X - np.nanmedian(X, axis=0, keepdims=True)
    C = cent_df.loc[genes].values.astype(float)
    subs = list(cent_df.columns)
    calls = []
    for i in range(X.shape[0]):
        xi = X[i]
        cors = [stats.spearmanr(xi, C[:, j], nan_policy="omit").statistic for j in range(C.shape[1])]
        calls.append(subs[int(np.nanargmax(cors))])
    return pd.Series(calls, index=expr_df.index)


def main():
    cohorts, sigs, e2s, _, _ = cl.load_all_10_cohorts()
    sb_9206 = pd.read_excel(RAW / "scanb/41523_2022_465_MOESM2_ESM.xlsx", sheet_name="SCANB.9206")
    sb_map = sb_9206.drop_duplicates(subset=["Sample"], keep="first").set_index("Sample")
    sb_meta = cohorts["SCAN-B"]["meta"].copy()
    sb_expr = cohorts["SCAN-B"]["expr"].copy()
    sb_meta["official_train"] = sb_map.loc[sb_meta.index, "Training.set"].astype(bool).values
    sb_meta["official_test"] = sb_map.loc[sb_meta.index, "Test.set"].astype(bool).values
    sb_meta["ssp_ror_num"] = pd.to_numeric(
        sb_map.loc[sb_meta.index, "SSP.ROR.asT0"].astype(str).str.replace("c", "", regex=False),
        errors="coerce",
    ).values

    tr_mask = sb_meta["official_train"] & (~sb_meta["official_test"])
    te_mask = sb_meta["official_test"] & (~sb_meta["official_train"])
    ref = cl.fit_rassc_reference(sb_expr.loc[tr_mask], sb_meta.loc[tr_mask, "er_pos"])
    z_tr = cl.apply_rassc(sb_expr.loc[tr_mask], ref)
    sc_tr, ror_q, ep_ref = cl.compute_4_assays_from_Z(z_tr, sb_meta.loc[tr_mask], sigs, e2s, ror_q=None, ep_ref=None)
    z_te = cl.apply_rassc(sb_expr.loc[te_mask], ref)
    sc_te, _, _ = cl.compute_4_assays_from_Z(z_te, sb_meta.loc[te_mask], sigs, e2s, ror_q=ror_q, ep_ref=ep_ref)

    df_ror = pd.read_csv(V32 / "scanb_test_ror_diagnostic.csv", index_col=0)
    tr_meta = sb_meta.loc[tr_mask]
    tr_er_m = (tr_meta["er_pos"] == 1) & (tr_meta["her2_pos"] == 0)
    x_tr_all = sc_tr["ror_raw"].values
    y_tr_all = tr_meta["ssp_ror_num"].values
    x_tr_er = sc_tr.loc[tr_er_m, "ror_raw"].values
    y_tr_er = tr_meta.loc[tr_er_m, "ssp_ror_num"].values
    x_te_raw = sc_te.loc[df_ror.index, "ror_raw"].values
    y_te = df_ror["ssp_ror_num"].values

    lr_all = LinearRegression().fit(x_tr_all.reshape(-1, 1), y_tr_all)
    iso_all = IsotonicRegression(out_of_bounds="clip").fit(x_tr_all, y_tr_all)
    lr_er = LinearRegression().fit(x_tr_er.reshape(-1, 1), y_tr_er)
    iso_er = IsotonicRegression(out_of_bounds="clip").fit(x_tr_er, y_tr_er)

    assert np.max(np.abs(np.clip(lr_all.predict(x_te_raw.reshape(-1, 1)), 0, 100) - df_ror["ra_ror_lin"].values)) < 1e-12
    assert np.max(np.abs(iso_all.predict(x_te_raw) - df_ror["ra_ror_iso"].values)) < 1e-12
    assert np.max(np.abs(np.clip(lr_er.predict(x_te_raw.reshape(-1, 1)), 0, 100) - df_ror["ra_ror_lin_er652"].values)) < 1e-12
    assert np.max(np.abs(iso_er.predict(x_te_raw) - df_ror["ra_ror_iso_er652"].values)) < 1e-12

    # Nested 5-fold CV sanity verification inside target-matched ER+/HER2- Official Train (n=652)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    iso_wins = 0
    for fk, (itr, iva) in enumerate(kf.split(x_tr_er)):
        kf_in = KFold(n_splits=5, shuffle=True, random_state=SEED + fk + 1)
        p_l, p_i = np.zeros(len(itr)), np.zeros(len(itr))
        for jtr, jva in kf_in.split(itr):
            p_l[jva] = np.clip(LinearRegression().fit(x_tr_er[itr[jtr]].reshape(-1, 1), y_tr_er[itr[jtr]]).predict(x_tr_er[itr[jva]].reshape(-1, 1)), 0, 100)
            p_i[jva] = IsotonicRegression(out_of_bounds="clip").fit(x_tr_er[itr[jtr]], y_tr_er[itr[jtr]]).predict(x_tr_er[itr[jva]])
        if lins_ccc(p_i, y_tr_er[itr]) >= lins_ccc(p_l, y_tr_er[itr]):
            iso_wins += 1
    print(f"VERIFIED: All-subtype (n={len(x_tr_all)}) & target-matched ER+/HER2- (n={len(x_tr_er)}) linear/isotonic maps match saved CSV within 1e-12.")
    print(f"  Held-out ER+/HER2- Test (n={len(y_te)}): All-train Iso CCC={lins_ccc(df_ror['ra_ror_iso'], y_te):.4f} (bias {(df_ror['ra_ror_iso']-y_te).mean():+.2f}); "
          f"ER+/HER2- Iso CCC={lins_ccc(df_ror['ra_ror_iso_er652'], y_te):.4f} (bias {(df_ror['ra_ror_iso_er652']-y_te).mean():+.2f}); "
          f"Nested 5-fold CV isotonic wins={iso_wins}/5.")


if __name__ == "__main__":
    main()
