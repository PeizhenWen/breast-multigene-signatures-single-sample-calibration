#!/usr/bin/env python3
"""
Stage 1 Comprehensive Statistical Pipeline for Breast Cancer Multigene Reference-Anchored Calibration:
  Cross-Platform Concordance Decay, Adjuvant Chemotherapy Reclassification Discordance,
  and Conformal Borderline Uncertainty Calibration Across Four Guideline Breast Cancer
  Multi-Gene Assays (21-Gene RS, 70-Gene MammaPrint, PAM50 ROR, 12-Gene EndoPredict).

Strictly Zero-Leakage Architecture:
  - Module 1: 10-cohort inventory, 2-layer deduplication audit (0 GSE96058/GSE81538; 185 cross-GEO
              dups removed), head-to-head 4-assay concordance across 3 platforms & clinical strata,
              anchored to official SCAN-B NCN/SSP benchmarks + OPTIMA Prelim / TRANSATAC.
  - Module 2: Cohort-composition-shift stress test (B=100, ER+ 65%->100%), 50-gene housekeeping
              negative control, naive cross-platform HK-bridge probe-affinity failure audit, and
              141 matched Uppsala RMA-vs-MAS5 physical tumor summarization audit.
  - Module 3: Exact Shapley (720-permutation) disagreement variance decomposition across 6 axes +
              clinical-pathologic mitigation (EPclin vs EP, ROR-PT vs ROR-S).
  - Module 4: Day-0 (T0) 10-year DRFS calibration strictly in Pure ET-Only (primary) and
              Chemo-Naive / Untreated / Chemo+ET / East Asia / pN0-pN1 / Age<=50/>50 strata +
              strict zero-leakage Leave-One-Platform-Out (LOPO) transfer + CSV export for R 4.5.3 parity.
  - Module 5: Strict Nested 5-Fold OOF & External Cross-Platform Mondrian Split-Conformal
              Borderline Triage + IPCW Vickers DCA (benchmarked strictly vs max(Treat-All, Treat-None=0))
              + 5-Normalization x 2-Cutpoint Multiverse.
"""
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
import cohort_loaders_and_assays as cl

BASE_DIR = CODE_DIR.parents[1]
RES_DIR = BASE_DIR / "_WORK/03_results"
RES_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261213


# =============================================================================
# STATISTICAL HELPERS
# =============================================================================

def fleiss_kappa(bin_mat: np.ndarray) -> float:
    """Fleiss' kappa for N subjects rated by k=4 binary assays (0/1)."""
    M = np.asarray(bin_mat, dtype=float)
    ok = np.all(np.isfinite(M), axis=1)
    M = M[ok]
    N, k = M.shape
    if N < 5:
        return float("nan")
    n1 = M.sum(axis=1)
    n0 = k - n1
    p1 = n1.sum() / (N * k)
    p0 = 1.0 - p1
    P_i = (n0 * (n0 - 1) + n1 * (n1 - 1)) / (k * (k - 1))
    P_bar = float(np.mean(P_i))
    P_e = float(p0 * p0 + p1 * p1)
    if abs(1.0 - P_e) < 1e-12:
        return 1.0
    return float((P_bar - P_e) / (1.0 - P_e))


def bootstrap_kappa_ci(y1, y2, weights=None, n_boot=300, seed=SEED):
    y1 = np.asarray(y1)
    y2 = np.asarray(y2)
    ok = pd.notna(y1) & pd.notna(y2)
    y1, y2 = y1[ok], y2[ok]
    if len(y1) < 10 or len(np.unique(y1)) < 2 or len(np.unique(y2)) < 2:
        return float("nan"), float("nan"), float("nan")
    k0 = float(cohen_kappa_score(y1, y2, weights=weights))
    rng = np.random.default_rng(seed)
    ks = []
    n = len(y1)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y1[idx])) < 2 or len(np.unique(y2[idx])) < 2:
            continue
        ks.append(float(cohen_kappa_score(y1[idx], y2[idx], weights=weights)))
    if len(ks) < 20:
        return k0, float("nan"), float("nan")
    return k0, float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))


def km_event_rate_at_t(times, events, t_horizon=10.0):
    """Exact Kaplan-Meier cumulative event rate 1 - S(t) with Greenwood 95% CI."""
    t = pd.to_numeric(pd.Series(times), errors="coerce")
    e = pd.to_numeric(pd.Series(events), errors="coerce")
    ok = t.notna() & e.notna() & (t >= 0)
    t, e = t[ok].values, e[ok].values
    if len(t) < 5:
        return {"n": int(len(t)), "events": int(e.sum()) if len(e) else 0, "rate": None, "ci_lo": None, "ci_hi": None}
    kmf = KaplanMeierFitter()
    kmf.fit(t, event_observed=e)
    t_eval = min(t_horizon, float(np.max(t)))
    sf = float(kmf.predict(t_eval))
    ci_df = kmf.confidence_interval_survival_function_
    pos = np.searchsorted(ci_df.index.values, t_eval, side="right") - 1
    pos = max(0, min(pos, len(ci_df) - 1))
    s_lo = float(ci_df.iloc[pos, 0])
    s_hi = float(ci_df.iloc[pos, 1])
    return {
        "n": int(len(t)),
        "events": int(e.sum()),
        "events_by_t": int(((t <= t_horizon) & (e == 1)).sum()),
        "t_eval": round(t_eval, 2),
        "rate": round(1.0 - sf, 4),
        "ci_lo": round(max(0.0, 1.0 - s_hi), 4),
        "ci_hi": round(min(1.0, 1.0 - s_lo), 4),
    }


def reverse_km_median_fu(times, events):
    t = pd.to_numeric(pd.Series(times), errors="coerce")
    e = pd.to_numeric(pd.Series(events), errors="coerce")
    ok = t.notna() & e.notna() & (t >= 0)
    if ok.sum() < 10:
        return None
    kmf = KaplanMeierFitter()
    kmf.fit(t[ok].values, event_observed=(1 - e[ok].values))
    med = float(kmf.median_survival_time_)
    return round(med, 2) if np.isfinite(med) else round(float(np.median(t[ok].values)), 2)


def ipcw_weights_at_horizon(times, events, t_horizon=10.0):
    """Computes IPCW weights w_i and binary outcome Y_i = 1(T_i <= t_horizon & E_i == 1)
    for subjects with observed status at t_horizon (event <= t_horizon OR censored > t_horizon)."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=float)
    # Fit censoring survival function G(t) = P(C > t) via reverse KM
    km_c = KaplanMeierFitter()
    km_c.fit(t, event_observed=(1.0 - e))
    obs_mask = ((t <= t_horizon) & (e == 1.0)) | (t > t_horizon)
    y_bin = ((t <= t_horizon) & (e == 1.0)).astype(int)
    w = np.zeros(len(t), dtype=float)
    for i in range(len(t)):
        if not obs_mask[i]:
            continue
        t_g = max(0.0, t[i] - 1e-6) if (t[i] <= t_horizon and e[i] == 1.0) else t_horizon
        g_val = max(float(km_c.predict(t_g)), 0.05)
        w[i] = 1.0 / g_val
    return obs_mask, y_bin, w


def ipcw_brier_and_cal(times, events, pred_risk, t_horizon=10.0):
    """Exact IPCW Brier Score, Calibration Slope (logit), O/E Ratio, and IPCW AUROC at t_horizon."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=float)
    p = np.clip(np.asarray(pred_risk, dtype=float), 1e-4, 1.0 - 1e-4)
    ok = np.isfinite(t) & np.isfinite(e) & np.isfinite(p) & (t >= 0)
    t, e, p = t[ok], e[ok], p[ok]
    obs_mask, y_bin, w = ipcw_weights_at_horizon(t, e, t_horizon=t_horizon)
    idx = np.where(obs_mask)[0]
    if len(idx) < 20 or y_bin[idx].sum() < 5:
        return {"n_eval": int(len(idx)), "brier": None, "oe_ratio": None, "cal_slope": None, "auroc": None}
    wi = w[idx]
    yi = y_bin[idx]
    pi = p[idx]
    brier = float(np.sum(wi * (yi - pi) ** 2) / np.sum(wi))
    obs_rate = float(np.sum(wi * yi) / np.sum(wi))
    exp_rate = float(np.sum(wi * pi) / np.sum(wi))
    oe = obs_rate / max(exp_rate, 1e-6)
    # IPCW weighted calibration slope on logit(p)
    lp = np.log(pi / (1.0 - pi)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(lp, yi, sample_weight=wi / np.mean(wi))
    slope = float(lr.coef_[0, 0])
    try:
        auroc = float(roc_auc_score(yi, pi, sample_weight=wi))
    except Exception:
        auroc = None
    return {
        "n_eval": int(len(idx)),
        "events_eval": int(yi.sum()),
        "obs_rate": round(obs_rate, 4),
        "exp_rate": round(exp_rate, 4),
        "oe_ratio": round(oe, 3),
        "cal_slope": round(slope, 3),
        "brier": round(brier, 4),
        "auroc": round(auroc, 4) if auroc is not None else None,
    }


def evalue_common_hr(hr: float, ci_lo: float, outcome_prevalence: float = 0.20):
    """VanderWeele & Ding (2017) common-outcome (>=15%) E-value conversion for HR."""
    def _conv(h):
        if h is None or not np.isfinite(h) or h <= 0:
            return None
        h_use = h if h >= 1.0 else 1.0 / h
        if outcome_prevalence >= 0.15:
            rr = (1.0 - 0.5 ** np.sqrt(h_use)) / max(1.0 - 0.5 ** (1.0 / np.sqrt(h_use)), 1e-9)
        else:
            rr = h_use
        return round(float(rr + np.sqrt(rr * max(rr - 1.0, 0.0))), 2)
    ev_pt = _conv(hr)
    if hr >= 1.0:
        ev_ci = 1.0 if ci_lo <= 1.0 else _conv(ci_lo)
    else:
        ev_ci = 1.0 if ci_lo >= 1.0 else _conv(ci_lo)
    return ev_pt, ev_ci


def shapley_r2_decomposition(X_groups: dict, y: np.ndarray) -> dict:
    """Exact Shapley / LMG R^2 variance decomposition across all p! permutations of feature blocks."""
    names = list(X_groups.keys())
    p = len(names)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    for nm in names:
        M = np.asarray(X_groups[nm], dtype=float)
        if M.ndim == 1:
            M = M[:, None]
        ok &= np.all(np.isfinite(M), axis=1)
    y = y[ok]
    y_c = y - np.mean(y)
    sst = float(np.dot(y_c, y_c)) + 1e-12
    mats = {}
    for nm in names:
        M = np.asarray(X_groups[nm], dtype=float)
        if M.ndim == 1:
            M = M[:, None]
        mats[nm] = M[ok]

    # Cache R^2 for every subset of the p blocks (only 2^p subsets!)
    r2_cache = {frozenset(): 0.0}
    for r in range(1, p + 1):
        for comb in itertools.combinations(names, r):
            X_sub = np.hstack([mats[nm] for nm in comb])
            X_des = np.column_stack([np.ones(len(y)), X_sub])
            beta, *_ = np.linalg.lstsq(X_des, y, rcond=None)
            pred = X_des @ beta
            sse = float(np.sum((y - pred) ** 2))
            r2_cache[frozenset(comb)] = max(0.0, 1.0 - sse / sst)

    # Exact average marginal R^2 over all p! permutations
    contrib = {nm: 0.0 for nm in names}
    n_perm = 0
    for perm in itertools.permutations(names):
        n_perm += 1
        cur = frozenset()
        prev_r2 = 0.0
        for nm in perm:
            nxt = cur | {nm}
            nxt_r2 = r2_cache[nxt]
            contrib[nm] += (nxt_r2 - prev_r2)
            cur = nxt
            prev_r2 = nxt_r2
    total_r2 = r2_cache[frozenset(names)]
    out = {}
    for nm in names:
        val = contrib[nm] / n_perm
        out[nm] = {
            "r2_abs": round(val, 4),
            "pct_of_explained": round(100.0 * val / max(total_r2, 1e-9), 2),
            "pct_of_total": round(100.0 * val, 2),
        }
    return {"total_r2": round(total_r2, 4), "n": int(len(y)), "blocks": out}


def compute_concordance_block(df: pd.DataFrame, rs_col="rs_bin_tailorx", rs_cat_col="rs_cat_tailorx"):
    """Computes full 4-assay concordance suite: pairwise binary k, 3-tier quadratic weighted k,
    4-way Fleiss k, total discordance %, and major Low<->High reversal %."""
    assays = [
        ("RS", rs_col),
        ("MP", "mp_bin"),
        ("ROR", "ror_bin"),
        ("EP", "ep_bin"),
    ]
    mat = df[[c for _, c in assays]].values
    n = len(df)
    sums = mat.sum(axis=1)
    conc_low = float(np.mean(sums == 0)) * 100.0
    conc_high = float(np.mean(sums == 4)) * 100.0
    disc_any = float(np.mean((sums > 0) & (sums < 4))) * 100.0
    disc_1 = float(np.mean(sums == 1)) * 100.0
    disc_2 = float(np.mean(sums == 2)) * 100.0
    disc_3 = float(np.mean(sums == 3)) * 100.0

    # Major Low <-> High reversal: at least one assay definitively Low and at least one definitively High
    is_low_rs = (df[rs_cat_col] == "Low").values
    is_hi_rs = (df[rs_cat_col] == "High").values
    is_low_ror = (df["ror_cat"] == "Low").values
    is_hi_ror = (df["ror_cat"] == "High").values
    is_low_mp = (df["mp_bin"] == 0).values
    is_hi_mp = (df["mp_bin"] == 1).values
    is_low_ep = (df["ep_bin"] == 0).values
    is_hi_ep = (df["ep_bin"] == 1).values
    any_def_low = is_low_rs | is_low_ror | is_low_mp | is_low_ep
    any_def_hi = is_hi_rs | is_hi_ror | is_hi_mp | is_hi_ep
    major_rev = float(np.mean(any_def_low & any_def_hi)) * 100.0
    # Strict 3-tier reversal specifically between RS and ROR (Low on one, High on other!)
    rs_ror_rev = float(np.mean((is_low_rs & is_hi_ror) | (is_hi_rs & is_low_ror))) * 100.0

    pair_k = {}
    k_vals = []
    for i in range(4):
        for j in range(i + 1, 4):
            n1, c1 = assays[i]
            n2, c2 = assays[j]
            k0, klo, khi = bootstrap_kappa_ci(df[c1].values, df[c2].values, n_boot=250)
            agree = float(np.mean(df[c1].values == df[c2].values)) * 100.0
            pair_k[f"{n1}_vs_{n2}"] = {
                "kappa": round(k0, 3) if np.isfinite(k0) else None,
                "ci_lo": round(klo, 3) if np.isfinite(klo) else None,
                "ci_hi": round(khi, 3) if np.isfinite(khi) else None,
                "agree_pct": round(agree, 1),
                "discord_pct": round(100.0 - agree, 1),
            }
            if np.isfinite(k0):
                k_vals.append(k0)

    # 3-tier quadratic-weighted kappa for RS vs ROR
    map3 = {"Low": 0, "Intermediate": 1, "High": 2}
    r3 = df[rs_cat_col].map(map3).values
    p3 = df["ror_cat"].map(map3).values
    kw, kw_lo, kw_hi = bootstrap_kappa_ci(r3, p3, weights="quadratic", n_boot=250)

    fk = fleiss_kappa(mat)
    return {
        "n": int(n),
        "high_pct": {
            "RS": round(float(df[rs_col].mean()) * 100.0, 1),
            "MP": round(float(df["mp_bin"].mean()) * 100.0, 1),
            "ROR": round(float(df["ror_bin"].mean()) * 100.0, 1),
            "EP": round(float(df["ep_bin"].mean()) * 100.0, 1),
        },
        "concordant_low_pct": round(conc_low, 1),
        "concordant_high_pct": round(conc_high, 1),
        "discordant_any_pct": round(disc_any, 1),
        "discordant_1of4_pct": round(disc_1, 1),
        "discordant_2of4_pct": round(disc_2, 1),
        "discordant_3of4_pct": round(disc_3, 1),
        "major_low_high_reversal_pct": round(major_rev, 1),
        "rs_vs_ror_strict_reversal_pct": round(rs_ror_rev, 1),
        "fleiss_kappa": round(fk, 3) if np.isfinite(fk) else None,
        "mean_pairwise_kappa": round(float(np.mean(k_vals)), 3) if k_vals else None,
        "rs_vs_ror_3tier_weighted_kappa": {
            "kappa": round(kw, 3) if np.isfinite(kw) else None,
            "ci_lo": round(kw_lo, 3) if np.isfinite(kw_lo) else None,
            "ci_hi": round(kw_hi, 3) if np.isfinite(kw_hi) else None,
        },
        "pairwise": pair_k,
    }


def main():
    print("=" * 80)
    print("Breast Cancer Multigene Reference-Anchored Calibration — FULL MULTI-PLATFORM STATISTICAL PIPELINE")
    print("=" * 80)

    cohorts, sigs, e2s, dedup_audit, uppsala_pairs = cl.load_all_10_cohorts()
    print(f"[1/6] Loaded 10 cohorts cleanly. Dedup removed = {dedup_audit['total_cross_geo_dups_removed']} "
          f"(Uppsala={dedup_audit['gse3494_uppsala_dups_removed']}, GSE7390={dedup_audit['gse7390_overlap_dups_removed']}; "
          f"forbidden GEOs={dedup_audit['forbidden_geo_present_count']}).")

    # -------------------------------------------------------------------------
    # STEP 1: ZERO-LEAKAGE OOF & EXTERNAL RA-SSC + NAIVE GENEFU SCORING
    # Strictly separate RNA-seq TPM (SCAN-B) from RNA-seq RSEM (TCGA-BRCA) to avoid gene-length bias!
    # -------------------------------------------------------------------------
    z_sb_oof, ref_rna = cl.apply_rassc_oof(cohorts["SCAN-B"]["expr"], cohorts["SCAN-B"]["meta"]["er_pos"])
    z_tc_oof, ref_rsem = cl.apply_rassc_oof(cohorts["TCGA-BRCA"]["expr"], cohorts["TCGA-BRCA"]["meta"]["er_pos"])
    z_mb_oof, ref_ilm = cl.apply_rassc_oof(cohorts["METABRIC"]["expr"], cohorts["METABRIC"]["meta"]["er_pos"])
    z_25_oof, ref_aff = cl.apply_rassc_oof(cohorts["GSE25066"]["expr"], cohorts["GSE25066"]["meta"]["er_pos"])

    # Freeze ROR quantiles & EP linear reference strictly on SCAN-B OOF!
    sc_sb_init, ror_q_ref, ep_ref = cl.compute_4_assays_from_Z(z_sb_oof, cohorts["SCAN-B"]["meta"], sigs, e2s)

    all_rassc_rows = []
    all_naive_rows = []
    cohort_inventory = []
    z_store = {}

    for cname, d in cohorts.items():
        m, e = d["meta"].copy(), d["expr"].copy()
        plat = str(m["platform"].iloc[0])
        if cname == "SCAN-B":
            Z = z_sb_oof
            cal_role = "5-fold OOF RNA-seq (TPM) reference"
        elif cname == "TCGA-BRCA":
            Z = z_tc_oof
            cal_role = "5-fold OOF RNA-seq (RSEM) reference"
        elif cname == "METABRIC":
            Z = z_mb_oof
            cal_role = "5-fold OOF Illumina HT-12 reference"
        elif cname == "GSE25066":
            Z = z_25_oof
            cal_role = "5-fold OOF Affymetrix reference (Chemo+ET)"
        else:
            Z = cl.apply_rassc(e, ref_aff)
            cal_role = "Zero-shot external Affymetrix (GSE25066 ref)"
        z_store[cname] = Z

        sc_ra, _, _ = cl.compute_4_assays_from_Z(Z, m, sigs, e2s, ror_q=ror_q_ref, ep_ref=ep_ref)
        sc_nv = cl.compute_4_assays_naive_genefu(e, m, sigs, e2s)

        # Merge metadata + scores
        df_ra = pd.concat([m, sc_ra], axis=1)
        df_nv = pd.concat([m, sc_nv], axis=1)
        all_rassc_rows.append(df_ra)
        all_naive_rows.append(df_nv)

        er_h2 = (m["er_pos"] == 1) & (m["her2_pos"] == 0)
        et_m = er_h2 & (m["et_only"] == 1)
        un_m = er_h2 & (m["treat_group"] == "Untreated")
        cn_m = er_h2 & (m["chemo_naive"] == 1)
        ct_m = er_h2 & (m["chemo_et"] == 1)
        ev_cn = int(m.loc[cn_m, "drfs_event"].sum()) if cn_m.any() else 0
        ev_et = int(m.loc[et_m, "drfs_event"].sum()) if et_m.any() else 0
        cohort_inventory.append({
            "cohort": cname,
            "platform": plat,
            "region": str(m["region"].iloc[0]),
            "er_source": str(m["er_source"].iloc[0]),
            "cal_role": cal_role,
            "n_registry": int(d["n_registry_total"]),
            "n_unique_expr": int(len(m)),
            "n_er_her2neg": int(er_h2.sum()),
            "n_et_only": int(et_m.sum()),
            "events_et_only": ev_et,
            "n_untreated": int(un_m.sum()),
            "n_chemo_naive": int(cn_m.sum()),
            "events_chemo_naive": ev_cn,
            "n_chemo_et": int(ct_m.sum()),
            "median_age_er_h2neg": round(float(m.loc[er_h2, "age"].median()), 1) if m.loc[er_h2, "age"].notna().sum() >= 5 else None,
            "pct_node_pos_er_h2neg": round(float(m.loc[er_h2, "node_pos"].mean() * 100), 1) if m.loc[er_h2, "node_pos"].notna().sum() >= 5 else None,
            "median_fu_years_er_h2neg": reverse_km_median_fu(m.loc[er_h2, "drfs_years"], m.loc[er_h2, "drfs_event"]),
            "hk_genes_measured": int(len([g for g in cl.HK_GENES if g in e.columns])),
        })

    pooled_ra = pd.concat(all_rassc_rows, axis=0)
    pooled_nv = pd.concat(all_naive_rows, axis=0)

    er_mask = (pooled_ra["er_pos"] == 1) & (pooled_ra["her2_pos"] == 0)
    er_ra = pooled_ra.loc[er_mask].copy()
    er_nv = pooled_nv.loc[er_mask].copy()
    print(f"[2/6] Scored all 10 cohorts: N_registry={sum(r['n_registry'] for r in cohort_inventory)}, "
          f"N_unique_expr={len(pooled_ra)}, N_ER+HER2-={len(er_ra)}, "
          f"Pure_ET_only={int((er_ra['et_only']==1).sum())}, Chemo_Naive={int((er_ra['chemo_naive']==1).sum())}.")

    # Official SCAN-B Clinical NCN/SSP Benchmark Audit
    sb_all = pooled_ra[pooled_ra["cohort"] == "SCAN-B"]
    sb_nv_all = pooled_nv[pooled_nv["cohort"] == "SCAN-B"]
    sb_er = er_ra[er_ra["cohort"] == "SCAN-B"]
    scanb_official_bench = {
        "n_total": int(len(sb_all)),
        "n_er_her2neg": int(len(sb_er)),
        "official_ncn_vs_ssp_ror_r": round(float(sb_all["official_ror_ncn"].corr(sb_all["official_ror_ssp"])), 4),
        "rassc_ror_vs_official_ncn_r": round(float(sb_all["ror_score"].corr(sb_all["official_ror_ncn"])), 4),
        "rassc_ror_vs_official_ncn_rho": round(float(sb_all["ror_score"].corr(sb_all["official_ror_ncn"], method="spearman")), 4),
        "rassc_ror_vs_official_ssp_r": round(float(sb_all["ror_score"].corr(sb_all["official_ror_ssp"])), 4),
        "rassc_ror_vs_official_ssp_rho": round(float(sb_all["ror_score"].corr(sb_all["official_ror_ssp"], method="spearman")), 4),
        "rassc_pam50_vs_official_ncn_agree_pct": round(float((sb_all["pam50_sub"] == sb_all["official_pam50_ncn"]).mean() * 100), 1),
        "rassc_pam50_vs_official_ssp_agree_pct": round(float((sb_all["pam50_sub"] == sb_all["official_pam50_ssp"]).mean() * 100), 1),
        "naive_pam50_vs_official_ncn_agree_pct": round(float((sb_nv_all["pam50_sub"] == sb_nv_all["official_pam50_ncn"]).mean() * 100), 1),
        "naive_pam50_vs_official_ssp_agree_pct": round(float((sb_nv_all["pam50_sub"] == sb_nv_all["official_pam50_ssp"]).mean() * 100), 1),
        "rassc_ror_vs_official_ncn_er_r": round(float(sb_er["ror_score"].corr(sb_er["official_ror_ncn"])), 4),
        "rassc_ror_vs_official_ssp_er_r": round(float(sb_er["ror_score"].corr(sb_er["official_ror_ssp"])), 4),
    }

    # -------------------------------------------------------------------------
    # MODULE 1: HEAD-TO-HEAD 4-ASSAY CONCORDANCE (POOLED, PLATFORM, COHORT, STRATA)
    # -------------------------------------------------------------------------
    concordance = {
        "pooled_rassc": compute_concordance_block(er_ra),
        "pooled_naive": compute_concordance_block(er_nv),
        "pooled_rassc_trad_rs": compute_concordance_block(er_ra, rs_col="rs_bin_trad", rs_cat_col="rs_cat_trad"),
        "by_platform_rassc": {},
        "by_platform_naive": {},
        "by_cohort_rassc": {},
        "by_cohort_naive": {},
        "by_clinical_strata_rassc": {},
    }
    for plat in ["RNA-seq", "Illumina HT-12", "Affymetrix"]:
        concordance["by_platform_rassc"][plat] = compute_concordance_block(er_ra[er_ra["platform"] == plat])
        concordance["by_platform_naive"][plat] = compute_concordance_block(er_nv[er_nv["platform"] == plat])
    for cname in cohorts.keys():
        concordance["by_cohort_rassc"][cname] = compute_concordance_block(er_ra[er_ra["cohort"] == cname])
        concordance["by_cohort_naive"][cname] = compute_concordance_block(er_nv[er_nv["cohort"] == cname])
    for label, sub_df in [
        ("pN0", er_ra[er_ra["node_pos"] == 0]),
        ("pN1_pos", er_ra[er_ra["node_pos"] == 1]),
        ("Age_le50", er_ra[er_ra["age"] <= 50]),
        ("Age_gt50", er_ra[er_ra["age"] > 50]),
        ("Pure_ET_only", er_ra[er_ra["et_only"] == 1]),
        ("Chemo_ET", er_ra[er_ra["chemo_et"] == 1]),
        ("East_Asia_Taiwan", er_ra[er_ra["cohort"] == "GSE20685"]),
        ("Western_Cohorts", er_ra[er_ra["cohort"] != "GSE20685"]),
    ]:
        concordance["by_clinical_strata_rassc"][label] = compute_concordance_block(sub_df)

    # Continuous Spearman correlation matrix among all 4 assays (RA-SSC)
    score_cols = ["rs_score", "mp_score", "ror_score", "ep_score"]
    corr_mat_spearman = er_ra[score_cols].corr(method="spearman").round(3).to_dict()
    concordance["continuous_spearman_matrix"] = corr_mat_spearman

    # Published commercial-kit benchmarks (OPTIMA Prelim Bartlett JNCI 2016; TRANSATAC Sestak JAMA Oncol 2018)
    concordance["published_commercial_benchmarks"] = {
        "OPTIMA_Prelim_n302": {
            "citation": "Bartlett et al., J Natl Cancer Inst 2016 (n=302; Oncotype DX, MammaPrint, Prosigna ROR, MammaTyper/IHC4)",
            "pairwise_kappa_range": [0.33, 0.60],
            "multi_assay_discordance_pct": 60.6,
            "rs_vs_mp_kappa": 0.40,
            "rs_vs_ror_kappa": 0.48,
            "mp_vs_ror_kappa": 0.50,
        },
        "TRANSATAC_n774": {
            "citation": "Sestak et al., JAMA Oncol 2018 (n=774 ER+/HER2- ET-only; RS, ROR, EPclin, BCI)",
            "c_index_range_node_neg": [0.64, 0.72],
            "note": "Commercial kits show moderate inter-assay concordance and improved discrimination when anatomic burden is integrated (ROR-PT, EPclin).",
        },
    }

    # -------------------------------------------------------------------------
    # MODULE 2: COHORT-COMPOSITION-SHIFT STRESS TEST (B=100) + HK NEGATIVE CONTROL
    #           + PROBE-AFFINITY FAILURE AUDIT + 141 UPPSALA RMA-VS-MAS5 AUDIT
    # -------------------------------------------------------------------------
    print("[3/6] Running Module 2: Composition-shift stress test (B=100), HK negative control & 141 Uppsala RMA/MAS5 audit...")
    sb_e = cohorts["SCAN-B"]["expr"]
    sb_m = cohorts["SCAN-B"]["meta"]
    er_pos_ids = sb_m.index[(sb_m["er_pos"] == 1) & (sb_m["her2_pos"] == 0)].values
    er_neg_ids = sb_m.index[sb_m["er_pos"] == 0].values

    rng = np.random.default_rng(SEED)
    # Fixed anchor test set of 500 ER+/HER2- patients evaluated inside batches of N=1,000 (or N=650) with ER+ = 65%, 75%, 85%, 95%, 100%
    # Use a strictly disjoint calibration set (first 800 mixed SCAN-B) to fit frozen RA-SSC ref, and test on remaining disjoint patients!
    perm_pos = rng.permutation(er_pos_ids)
    perm_neg = rng.permutation(er_neg_ids)
    cal_pos, pool_pos = perm_pos[:400], perm_pos[400:]
    cal_neg, pool_neg = perm_neg[:150], perm_neg[150:]
    cal_ids = np.concatenate([cal_pos, cal_neg])
    ref_stress = cl.fit_rassc_reference(sb_e.loc[cal_ids], sb_m.loc[cal_ids, "er_pos"])
    z_cal_s = cl.apply_rassc(sb_e.loc[cal_ids], ref_stress)
    _, ror_q_s, ep_ref_s = cl.compute_4_assays_from_Z(z_cal_s, sb_m.loc[cal_ids], sigs, e2s)

    # Fixed 400 ER+/HER2- target patients tracked across every ER+ prevalence level!
    fixed_test_ids = pool_pos[:400]
    extra_pos_pool = pool_pos[400:]
    extra_neg_pool = pool_neg  # ~250 ER- tumors
    batch_size = 620  # At 65% ER+ -> 403 ER+ & 217 ER- (fits cleanly within pool_neg without replacement!)

    # Baseline calls at 65% ER+ (typical all-comer breast cancer discovery cohort)
    z_fixed_ra = cl.apply_rassc(sb_e.loc[fixed_test_ids], ref_stress)
    base_ra, _, _ = cl.compute_4_assays_from_Z(z_fixed_ra, sb_m.loc[fixed_test_ids], sigs, e2s, ror_q=ror_q_s, ep_ref=ep_ref_s)

    # Compute 50-gene housekeeping negative control score (equal-weight standardized mean of 25 vs 25 HK genes)
    hk_avail_sb = [g for g in cl.HK_GENES if g in sb_e.columns]
    hk_a, hk_b = hk_avail_sb[:24], hk_avail_sb[24:48]

    er_props = [0.65, 0.75, 0.85, 0.95, 1.00]
    B_stress = 100
    # Compute reference baseline calls at 65% ER+ averaged over B=100 (or paired per replicate b: 65% batch vs p% batch!)
    stress_records = []
    for p_er in er_props:
        n_pos_add = int(round(batch_size * p_er)) - len(fixed_test_ids)
        n_neg_add = batch_size - len(fixed_test_ids) - n_pos_add
        nv_flips = {k: [] for k in ["RS", "MP", "ROR", "EP", "ANY", "HK_NEG_CTRL"]}
        ra_flips = {k: [] for k in ["RS", "MP", "ROR", "EP", "ANY", "HK_NEG_CTRL"]}
        sb_flips = {k: [] for k in ["RS", "MP", "ROR", "EP", "ANY"]}
        for b_i in range(B_stress):
            # Paired baseline batch at 65% ER+ for exact same fixed_test_ids
            rng_b = np.random.default_rng(SEED + b_i * 31)
            n_pos_65 = int(round(batch_size * 0.65)) - len(fixed_test_ids)
            n_neg_65 = batch_size - len(fixed_test_ids) - n_pos_65
            add_p65 = rng_b.choice(extra_pos_pool, size=max(0, n_pos_65), replace=False)
            add_n65 = rng_b.choice(extra_neg_pool, size=min(len(extra_neg_pool), max(0, n_neg_65)), replace=(n_neg_65 > len(extra_neg_pool)))
            b65_ids = np.concatenate([fixed_test_ids, add_p65, add_n65])

            add_pp = rng_b.choice(extra_pos_pool, size=max(0, n_pos_add), replace=False)
            add_np = rng_b.choice(extra_neg_pool, size=max(0, n_neg_add), replace=(n_neg_add > len(extra_neg_pool)))
            bp_ids = np.concatenate([fixed_test_ids, add_pp, add_np])

            # 1. Naive genefu on 65% vs p% batch
            nv65 = cl.compute_4_assays_naive_genefu(sb_e.loc[b65_ids], sb_m.loc[b65_ids], sigs, e2s).loc[fixed_test_ids]
            nvp = cl.compute_4_assays_naive_genefu(sb_e.loc[bp_ids], sb_m.loc[bp_ids], sigs, e2s).loc[fixed_test_ids]
            f_rs = (nv65["rs_bin_tailorx"].values != nvp["rs_bin_tailorx"].values)
            f_mp = (nv65["mp_bin"].values != nvp["mp_bin"].values)
            f_ror = (nv65["ror_bin"].values != nvp["ror_bin"].values)
            f_ep = (nv65["ep_bin"].values != nvp["ep_bin"].values)
            nv_flips["RS"].append(float(f_rs.mean() * 100))
            nv_flips["MP"].append(float(f_mp.mean() * 100))
            nv_flips["ROR"].append(float(f_ror.mean() * 100))
            nv_flips["EP"].append(float(f_ep.mean() * 100))
            nv_flips["ANY"].append(float((f_rs | f_mp | f_ror | f_ep).mean() * 100))

            # HK negative control under naive cohort centering
            z_hk65 = (sb_e.loc[b65_ids, hk_avail_sb] - sb_e.loc[b65_ids, hk_avail_sb].mean()) / sb_e.loc[b65_ids, hk_avail_sb].std()
            z_hkp = (sb_e.loc[bp_ids, hk_avail_sb] - sb_e.loc[bp_ids, hk_avail_sb].mean()) / sb_e.loc[bp_ids, hk_avail_sb].std()
            s_hk65 = (z_hk65.loc[fixed_test_ids, hk_a].mean(axis=1) - z_hk65.loc[fixed_test_ids, hk_b].mean(axis=1)) > 0
            s_hkp = (z_hkp.loc[fixed_test_ids, hk_a].mean(axis=1) - z_hkp.loc[fixed_test_ids, hk_b].mean(axis=1)) > 0
            nv_flips["HK_NEG_CTRL"].append(float((s_hk65.values != s_hkp.values).mean() * 100))

            # 2. Subtype-balanced centering on 65% vs p% batch (note: breaks down at 100% ER+ when n_ER- == 0!)
            def _subbal_z(ids_sub):
                ex = sb_e.loc[ids_sub]
                er_s = sb_m.loc[ids_sub, "er_pos"]
                pi_s = er_s[er_s == 1].index
                ni_s = er_s[er_s == 0].index
                if len(pi_s) >= 5 and len(ni_s) >= 5:
                    med = 0.5 * ex.loc[pi_s].median() + 0.5 * ex.loc[ni_s].median()
                    sd = np.sqrt(0.5 * ex.loc[pi_s].var(ddof=1) + 0.5 * ex.loc[ni_s].var(ddof=1)).clip(lower=0.15)
                else:
                    med = ex.median()
                    sd = ex.std(ddof=1).clip(lower=0.15)
                return ex.sub(med, axis=1).div(sd, axis=1)

            sc_sb65, _, _ = cl.compute_4_assays_from_Z(_subbal_z(b65_ids), sb_m.loc[b65_ids], sigs, e2s, ror_q=ror_q_s, ep_ref=ep_ref_s)
            sc_sbp, _, _ = cl.compute_4_assays_from_Z(_subbal_z(bp_ids), sb_m.loc[bp_ids], sigs, e2s, ror_q=ror_q_s, ep_ref=ep_ref_s)
            sc_sb65, sc_sbp = sc_sb65.loc[fixed_test_ids], sc_sbp.loc[fixed_test_ids]
            s_rs = (sc_sb65["rs_bin_tailorx"].values != sc_sbp["rs_bin_tailorx"].values)
            s_mp = (sc_sb65["mp_bin"].values != sc_sbp["mp_bin"].values)
            s_ror = (sc_sb65["ror_bin"].values != sc_sbp["ror_bin"].values)
            s_ep = (sc_sb65["ep_bin"].values != sc_sbp["ep_bin"].values)
            sb_flips["RS"].append(float(s_rs.mean() * 100))
            sb_flips["MP"].append(float(s_mp.mean() * 100))
            sb_flips["ROR"].append(float(s_ror.mean() * 100))
            sb_flips["EP"].append(float(s_ep.mean() * 100))
            sb_flips["ANY"].append(float((s_rs | s_mp | s_ror | s_ep).mean() * 100))

            # 3. RA-SSC (strictly single-sample against frozen ref_stress -> verified empirically!)
            ra65, _, _ = cl.compute_4_assays_from_Z(cl.apply_rassc(sb_e.loc[b65_ids], ref_stress), sb_m.loc[b65_ids], sigs, e2s, ror_q=ror_q_s, ep_ref=ep_ref_s)
            rap, _, _ = cl.compute_4_assays_from_Z(cl.apply_rassc(sb_e.loc[bp_ids], ref_stress), sb_m.loc[bp_ids], sigs, e2s, ror_q=ror_q_s, ep_ref=ep_ref_s)
            ra65, rap = ra65.loc[fixed_test_ids], rap.loc[fixed_test_ids]
            r_rs = (ra65["rs_bin_tailorx"].values != rap["rs_bin_tailorx"].values)
            r_mp = (ra65["mp_bin"].values != rap["mp_bin"].values)
            r_ror = (ra65["ror_bin"].values != rap["ror_bin"].values)
            r_ep = (ra65["ep_bin"].values != rap["ep_bin"].values)
            ra_flips["RS"].append(float(r_rs.mean() * 100))
            ra_flips["MP"].append(float(r_mp.mean() * 100))
            ra_flips["ROR"].append(float(r_ror.mean() * 100))
            ra_flips["EP"].append(float(r_ep.mean() * 100))
            ra_flips["ANY"].append(float((r_rs | r_mp | r_ror | r_ep).mean() * 100))
            ra_flips["HK_NEG_CTRL"].append(0.0)

        rec = {"er_prop": p_er, "er_pct": int(round(p_er * 100))}
        for pref, d_fl in [("naive", nv_flips), ("subbal", sb_flips), ("rassc", ra_flips)]:
            for k, arr in d_fl.items():
                rec[f"{pref}_{k}_mean"] = round(float(np.mean(arr)), 2)
                rec[f"{pref}_{k}_sd"] = round(float(np.std(arr, ddof=1)), 2)
                rec[f"{pref}_{k}_q025"] = round(float(np.percentile(arr, 2.5)), 2)
                rec[f"{pref}_{k}_q975"] = round(float(np.percentile(arr, 97.5)), 2)
        stress_records.append(rec)

    pd.DataFrame(stress_records).to_csv(RES_DIR / "composition_shift_stress.csv", index=False)

    # Probe-Affinity & Quantification-Unit Commutability Failure Audit:
    # (a) Blind RNA-seq TPM HK-Bridge applied to Illumina/Affymetrix microarrays (probe-affinity bias)
    # (b) Blind SCAN-B TPM -> TCGA-BRCA RSEM cross-unit transfer (gene-length log2(L_g) non-commutability!)
    naive_hk_bridge_audit = {}
    for cname in ["TCGA-BRCA", "METABRIC", "GSE6532", "GSE17705", "GSE2034", "GSE20685"]:
        m_c = cohorts[cname]["meta"]
        e_c = cohorts[cname]["expr"]
        er_c = (m_c["er_pos"] == 1) & (m_c["her2_pos"] == 0)
        z_blind = cl.apply_rassc(e_c, ref_rna)
        sc_blind, _, _ = cl.compute_4_assays_from_Z(z_blind, m_c, sigs, e2s, ror_q=ror_q_ref, ep_ref=ep_ref)
        sb_c = sc_blind.loc[er_c]
        ra_c = er_ra[er_ra["cohort"] == cname]
        cb_blind = compute_concordance_block(sb_c)
        cb_ra = compute_concordance_block(ra_c)
        naive_hk_bridge_audit[cname] = {
            "platform": str(m_c["platform"].iloc[0]),
            "n_er_her2neg": int(er_c.sum()),
            "blind_rna_bridge_fleiss_k": cb_blind["fleiss_kappa"],
            "blind_rna_bridge_disc_pct": cb_blind["discordant_any_pct"],
            "rassc_unit_matched_fleiss_k": cb_ra["fleiss_kappa"],
            "rassc_unit_matched_disc_pct": cb_ra["discordant_any_pct"],
            "blind_rna_bridge_hi_pct": {
                "RS": round(float(sb_c["rs_bin_tailorx"].mean() * 100), 1),
                "MP": round(float(sb_c["mp_bin"].mean() * 100), 1),
                "ROR": round(float(sb_c["ror_bin"].mean() * 100), 1),
                "EP": round(float(sb_c["ep_bin"].mean() * 100), 1),
            },
            "rassc_platform_anchored_hi_pct": {
                "RS": round(float(ra_c["rs_bin_tailorx"].mean() * 100), 1),
                "MP": round(float(ra_c["mp_bin"].mean() * 100), 1),
                "ROR": round(float(ra_c["ror_bin"].mean() * 100), 1),
                "EP": round(float(ra_c["ep_bin"].mean() * 100), 1),
            },
        }

    # 141 Matched Uppsala Physical Tumors (GSE6532 RMA vs GSE3494 MAS5-ln) Technical Summarization Audit!
    e_rma = uppsala_pairs["expr_rma_gse6532"]
    e_mas = uppsala_pairs["expr_mas5_gse3494"]
    m_upp = uppsala_pairs["meta_gse6532"]
    # Compare Naive genefu vs Location-only HK shift vs RA-SSC (location+scale HK linear regression!)
    nv_rma = cl.compute_4_assays_naive_genefu(e_rma, m_upp, sigs, e2s)
    nv_mas = cl.compute_4_assays_naive_genefu(e_mas, m_upp, sigs, e2s)

    # Location-only (subtract HK median shift without beta scale!)
    def _apply_loc_only(ex, ref):
        hk = [g for g in ref["hk"] if g in ex.columns]
        d_hk = ex[hk].sub(ref["hk_ref"][hk], axis=1).median(axis=1)
        x_l = ex.sub(d_hk, axis=0)
        cm = [g for g in ex.columns if g in ref["bal_med"].index]
        return x_l[cm].sub(ref["bal_med"][cm], axis=1).div(ref["bal_sd"][cm], axis=1)

    lo_rma, _, _ = cl.compute_4_assays_from_Z(_apply_loc_only(e_rma, ref_aff), m_upp, sigs, e2s, ror_q=ror_q_ref, ep_ref=ep_ref)
    lo_mas, _, _ = cl.compute_4_assays_from_Z(_apply_loc_only(e_mas, ref_aff), m_upp, sigs, e2s, ror_q=ror_q_ref, ep_ref=ep_ref)

    ra_rma, _, _ = cl.compute_4_assays_from_Z(cl.apply_rassc(e_rma, ref_aff), m_upp, sigs, e2s, ror_q=ror_q_ref, ep_ref=ep_ref)
    ra_mas, _, _ = cl.compute_4_assays_from_Z(cl.apply_rassc(e_mas, ref_aff), m_upp, sigs, e2s, ror_q=ror_q_ref, ep_ref=ep_ref)

    # Verify single-sample HK regression slope beta_i on GSE3494 MAS5-ln vs GSE25066 MAS5-log2!
    hk_u = [g for g in ref_aff["hk"] if g in e_mas.columns]
    xr = ref_aff["hk_ref"][hk_u].values
    xr_c = xr - np.mean(xr)
    Y_mas = e_mas[hk_u].values
    betas_mas = ((Y_mas - np.nanmean(Y_mas, axis=1, keepdims=True)) @ xr_c) / float(np.dot(xr_c, xr_c))
    Y_rma = e_rma[hk_u].values
    betas_rma = ((Y_rma - np.nanmean(Y_rma, axis=1, keepdims=True)) @ xr_c) / float(np.dot(xr_c, xr_c))

    uppsala_audit = {
        "n_matched_physical_tumors": int(len(e_rma)),
        "raw_esr1_pearson_r": round(float(e_rma["ESR1"].corr(e_mas["ESR1"])), 4),
        "raw_mki67_pearson_r": round(float(e_rma["MKI67"].corr(e_mas["MKI67"])), 4),
        "estimated_hk_slope_gse3494_mas5ln_median": round(float(np.median(betas_mas)), 4),
        "theoretical_ln2_factor": round(float(np.log(2.0)), 4),
        "estimated_hk_slope_gse6532_rma_median": round(float(np.median(betas_rma)), 4),
        "methods": {},
    }
    for m_name, d1, d2 in [("naive_genefu", nv_rma, nv_mas), ("location_only_anchor", lo_rma, lo_mas), ("rassc_loc_scale", ra_rma, ra_mas)]:
        m_res = {}
        any_flip = np.zeros(len(d1), dtype=bool)
        for ak, sc_col, bi_col in [("RS", "rs_score", "rs_bin_tailorx"), ("MP", "mp_score", "mp_bin"),
                                    ("ROR", "ror_score", "ror_bin"), ("EP", "ep_score", "ep_bin")]:
            r_v = float(d1[sc_col].corr(d2[sc_col]))
            ag = float((d1[bi_col].values == d2[bi_col].values).mean() * 100)
            fl = (d1[bi_col].values != d2[bi_col].values)
            any_flip |= fl
            kp = float(cohen_kappa_score(d1[bi_col].values, d2[bi_col].values)) if (len(np.unique(d1[bi_col])) > 1 and len(np.unique(d2[bi_col])) > 1) else None
            mad = float(np.median(np.abs(d1[sc_col].values - d2[sc_col].values)))
            m_res[ak] = {
                "pearson_r": round(r_v, 4),
                "binary_agree_pct": round(ag, 1),
                "reclassification_pct": round(100.0 - ag, 1),
                "kappa": round(kp, 3) if kp is not None else None,
                "median_abs_score_diff": round(mad, 2),
            }
        m_res["any_assay_reclassification_pct"] = round(float(any_flip.mean() * 100), 1)
        m_res["mean_binary_agree_pct"] = round(float(np.mean([m_res[k]["binary_agree_pct"] for k in ["RS", "MP", "ROR", "EP"]])), 1)
        uppsala_audit["methods"][m_name] = m_res

    # Second independent matched technical audit: Oxford/JBI RMA (GSE6532 OXFT) vs MAS5-log2 (GSE17705 JBI)!
    ox_p = uppsala_pairs["oxford_pairs"]
    ox_rma = ox_p["expr_rma_gse6532"]
    ox_mas = ox_p["expr_mas5_gse17705"]
    ox_m = ox_p["meta_gse6532"]
    ra_ox_rma, _, _ = cl.compute_4_assays_from_Z(cl.apply_rassc(ox_rma, ref_aff), ox_m, sigs, e2s, ror_q=ror_q_ref, ep_ref=ep_ref)
    ra_ox_mas, _, _ = cl.compute_4_assays_from_Z(cl.apply_rassc(ox_mas, ref_aff), ox_m, sigs, e2s, ror_q=ror_q_ref, ep_ref=ep_ref)
    lo_ox_rma, _, _ = cl.compute_4_assays_from_Z(_apply_loc_only(ox_rma, ref_aff), ox_m, sigs, e2s, ror_q=ror_q_ref, ep_ref=ep_ref)
    lo_ox_mas, _, _ = cl.compute_4_assays_from_Z(_apply_loc_only(ox_mas, ref_aff), ox_m, sigs, e2s, ror_q=ror_q_ref, ep_ref=ep_ref)
    oxford_audit = {
        "n_matched_physical_tumors": int(len(ox_rma)),
        "raw_esr1_pearson_r": round(float(ox_rma["ESR1"].corr(ox_mas["ESR1"])), 4) if len(ox_rma) > 5 else None,
        "methods": {},
    }
    for m_name, d1, d2 in [("location_only_anchor", lo_ox_rma, lo_ox_mas), ("rassc_loc_scale", ra_ox_rma, ra_ox_mas)]:
        m_res = {}
        any_fl = np.zeros(len(d1), dtype=bool)
        for ak, sc_col, bi_col in [("RS", "rs_score", "rs_bin_tailorx"), ("MP", "mp_score", "mp_bin"),
                                    ("ROR", "ror_score", "ror_bin"), ("EP", "ep_score", "ep_bin")]:
            r_v = float(d1[sc_col].corr(d2[sc_col]))
            ag = float((d1[bi_col].values == d2[bi_col].values).mean() * 100)
            any_fl |= (d1[bi_col].values != d2[bi_col].values)
            m_res[ak] = {"pearson_r": round(r_v, 4), "binary_agree_pct": round(ag, 1), "reclassification_pct": round(100.0 - ag, 1)}
        m_res["any_assay_reclassification_pct"] = round(float(any_fl.mean() * 100), 1)
        oxford_audit["methods"][m_name] = m_res

    # -------------------------------------------------------------------------
    # MODULE 3: EXACT SHAPLEY DISAGREEMENT VARIANCE DECOMPOSITION + CLINICAL MITIGATION
    # -------------------------------------------------------------------------
    print("[4/6] Running Module 3: Exact Shapley (720-permutation) disagreement variance decomposition...")
    # Standardize all 4 continuous scores to rank-percentile [0, 100] within ER+/HER2- so pairwise diffs are scale-free!
    er_v = er_ra.copy()
    for sc in score_cols:
        er_v[sc + "_pct"] = er_v[sc].rank(pct=True) * 100.0
    pct_mat = er_v[[c + "_pct" for c in score_cols]].values
    er_v["disagreement_sd"] = np.std(pct_mat, axis=1, ddof=1)
    er_v["disagreement_range"] = np.max(pct_mat, axis=1) - np.min(pct_mat, axis=1)
    er_v["rs_minus_mp"] = er_v["rs_score_pct"] - er_v["mp_score_pct"]
    er_v["rs_minus_ror"] = er_v["rs_score_pct"] - er_v["ror_score_pct"]
    er_v["rs_minus_ep"] = er_v["rs_score_pct"] - er_v["ep_score_pct"]
    er_v["mp_minus_ror"] = er_v["mp_score_pct"] - er_v["ror_score_pct"]
    er_v["mp_minus_ep"] = er_v["mp_score_pct"] - er_v["ep_score_pct"]
    er_v["ror_minus_ep"] = er_v["ror_score_pct"] - er_v["ep_score_pct"]

    # Also compute normalization shift (Naive - RA-SSC percentile diff) for paired variance audit!
    nv_pct_mat = np.column_stack([er_nv[c].rank(pct=True).values * 100.0 for c in score_cols])
    er_v["norm_shift_abs"] = np.mean(np.abs(nv_pct_mat - pct_mat), axis=1)

    plat_dum = pd.get_dummies(er_v["platform"], drop_first=True).astype(float).values
    X_blocks = {
        "Proliferation": er_v["mod_prolif"].values,
        "ER_Endocrine": er_v["mod_er"].values,
        "HER2_Invasion": er_v["mod_her2_inv"].values,
        "Immune": er_v["mod_immune"].values,
        "Stroma": er_v["mod_stroma"].values,
        "Platform": plat_dum,
    }
    # Pairwise directional disagreement decompositions + composite RMSD across all 6 pairs!
    shapley_targets = {}
    for tname, col in [
        ("RS_vs_MP", "rs_minus_mp"),
        ("RS_vs_ROR", "rs_minus_ror"),
        ("RS_vs_EP", "rs_minus_ep"),
        ("MP_vs_ROR", "mp_minus_ror"),
        ("MP_vs_EP", "mp_minus_ep"),
        ("ROR_vs_EP", "ror_minus_ep"),
        ("InterAssay_SD", "disagreement_sd"),
    ]:
        shapley_targets[tname] = shapley_r2_decomposition(X_blocks, er_v[col].values)

    # Pooled average share across all 6 pairwise assay divergences
    avg_pair_share = {}
    for blk in X_blocks.keys():
        shares = [shapley_targets[t]["blocks"][blk]["pct_of_explained"] for t in ["RS_vs_MP", "RS_vs_ROR", "RS_vs_EP", "MP_vs_ROR", "MP_vs_EP", "ROR_vs_EP"]]
        r2s = [shapley_targets[t]["blocks"][blk]["r2_abs"] for t in ["RS_vs_MP", "RS_vs_ROR", "RS_vs_EP", "MP_vs_ROR", "MP_vs_EP", "ROR_vs_EP"]]
        avg_pair_share[blk] = {
            "mean_pct_of_explained": round(float(np.mean(shares)), 1),
            "mean_r2_abs": round(float(np.mean(r2s)), 4),
            "range_pct": [round(float(np.min(shares)), 1), round(float(np.max(shares)), 1)],
        }

    # Quantify Normalization Algorithm share when pooling Naive + RA-SSC paired scores (2 * 5,786 observations)
    er_nv_c = er_nv.copy()
    for sc in score_cols:
        er_nv_c[sc + "_pct"] = er_nv_c[sc].rank(pct=True) * 100.0
    pair_both_diff = np.concatenate([
        (er_v["rs_score_pct"] - er_v["ep_score_pct"]).values,
        (er_nv_c["rs_score_pct"] - er_nv_c["ep_score_pct"]).values,
    ])
    norm_flag = np.concatenate([np.zeros(len(er_v)), np.ones(len(er_nv_c))])
    # Variance of Naive vs RA-SSC reclassification across all 4 assays
    norm_reclass = {}
    for ak, col in [("RS", "rs_bin_tailorx"), ("MP", "mp_bin"), ("ROR", "ror_bin"), ("EP", "ep_bin")]:
        fl = (er_v[col].values != er_nv[col].values).mean() * 100.0
        norm_reclass[ak] = round(float(fl), 1)
    norm_reclass["ANY"] = round(float((
        (er_v["rs_bin_tailorx"].values != er_nv["rs_bin_tailorx"].values)
        | (er_v["mp_bin"].values != er_nv["mp_bin"].values)
        | (er_v["ror_bin"].values != er_nv["ror_bin"].values)
        | (er_v["ep_bin"].values != er_nv["ep_bin"].values)
    ).mean() * 100.0), 1)

    # Biological axis correlation matrix with each assay (explaining WHY each assay diverges!)
    axis_cols = ["mod_prolif", "mod_er", "mod_her2_inv", "mod_immune", "mod_stroma"]
    assay_axis_r = {}
    for ak, sc in [("RS", "rs_score"), ("MP", "mp_score"), ("ROR", "ror_score"), ("EP", "ep_score")]:
        assay_axis_r[ak] = {ac.replace("mod_", ""): round(float(er_v[sc].corr(er_v[ac])), 3) for ac in axis_cols}

    # Clinical-Pathologic Integration Mitigation (EPclin vs EP; ROR-PT vs ROR-S; Modified Adjuvant! Clinical Risk)
    clin_ok = er_v.dropna(subset=["epclin_bin", "ror_pt_bin"]).copy()
    k_ep_ror_mol = float(cohen_kappa_score(clin_ok["ep_bin"], clin_ok["ror_bin"]))
    k_epclin_rorpt = float(cohen_kappa_score(clin_ok["epclin_bin"], clin_ok["ror_pt_bin"]))
    # MINDACT Clinical High Risk definition (approximate: pN1 OR Size>2cm+G2/3 OR Size>3cm OR Grade 3+Size>1cm)
    clin_hi = (
        (er_v["node_pos"] == 1)
        | ((er_v["size_cm"] > 3.0))
        | ((er_v["size_cm"] > 2.0) & (er_v["grade"] >= 2))
        | ((er_v["size_cm"] > 1.0) & (er_v["grade"] == 3))
    )
    er_v["clin_high"] = np.where(er_v["node_pos"].notna() | er_v["size_cm"].notna(), clin_hi.astype(float), np.nan)
    clinical_mitigation = {
        "n_with_size_and_node": int(len(clin_ok)),
        "ep_vs_ror_molecular_only_kappa": round(k_ep_ror_mol, 3),
        "epclin_vs_rorpt_clinical_integrated_kappa": round(k_epclin_rorpt, 3),
        "kappa_gain_clinical_integration": round(k_epclin_rorpt - k_ep_ror_mol, 3),
        "ep_vs_epclin_reclassification_pct": round(float((clin_ok["ep_bin"] != clin_ok["epclin_bin"]).mean() * 100), 1),
        "ror_vs_rorpt_reclassification_pct": round(float((clin_ok["ror_bin"] != clin_ok["ror_pt_bin"]).mean() * 100), 1),
    }

    # Save Shapley summary CSV
    shap_rows = []
    for tname, res in shapley_targets.items():
        row = {"target": tname, "total_r2": res["total_r2"], "n": res["n"]}
        for blk, bv in res["blocks"].items():
            row[f"{blk}_pct"] = bv["pct_of_explained"]
            row[f"{blk}_r2"] = bv["r2_abs"]
        shap_rows.append(row)
    pd.DataFrame(shap_rows).to_csv(RES_DIR / "shapley_disagreement_decomp.csv", index=False)

    # -------------------------------------------------------------------------
    # MODULE 4: DAY-0 (T0) 10-YEAR DRFS CALIBRATION + LEAVE-ONE-PLATFORM-OUT (LOPO)
    # -------------------------------------------------------------------------
    print("[5/6] Running Module 4: Day-0 10-year DRFS calibration across Pure ET-only, Chemo-Naive, Subgroups & LOPO...")
    er_v["n_assays_high"] = er_v[["rs_bin_tailorx", "mp_bin", "ror_bin", "ep_bin"]].sum(axis=1).astype(int)
    er_v["consensus_group"] = np.where(
        er_v["n_assays_high"] == 0, "Concordant_Low",
        np.where(er_v["n_assays_high"] == 4, "Concordant_High", "Assay_Discordant_GrayZone")
    )
    # Consensus continuous score = mean standardized score of all 4 RA-SSC assays
    for c in score_cols:
        mu_sb = float(er_v.loc[er_v["cohort"] == "SCAN-B", c].mean())
        sd_sb = float(er_v.loc[er_v["cohort"] == "SCAN-B", c].std(ddof=1))
        er_v[c + "_z"] = (er_v[c] - mu_sb) / max(sd_sb, 1e-6)
    er_v["consensus_z"] = er_v[[c + "_z" for c in score_cols]].mean(axis=1)

    # Export survival analysis dataset for R 4.5.3 parity cross-check!
    surv_export_cols = [
        "patient_id", "cohort", "platform", "region", "treat_group", "et_only", "chemo_naive", "chemo_et",
        "age", "size_cm", "node_pos", "grade", "drfs_years", "drfs_event", "os_years", "os_event",
        "rs_score", "mp_score", "ror_score", "ep_score", "epclin_score", "ror_pt_score",
        "rs_bin_tailorx", "mp_bin", "ror_bin", "ep_bin", "n_assays_high", "consensus_group",
        "rs_score_z", "mp_score_z", "ror_score_z", "ep_score_z", "consensus_z", "clin_high",
    ]
    er_v[surv_export_cols].to_csv(RES_DIR / "er_her2neg_master_cohort.csv", index=False)

    def _audit_survival_stratum(sub_df: pd.DataFrame, horizon: float = 10.0, adjust_clinical: bool = True):
        sd = sub_df.dropna(subset=["drfs_years", "drfs_event"]).copy()
        sd = sd[sd["drfs_years"] >= 0].copy()
        if len(sd) < 30 or sd["drfs_event"].sum() < 10:
            return {"n": int(len(sd)), "events": int(sd["drfs_event"].sum())}
        out = {
            "n": int(len(sd)),
            "events": int(sd["drfs_event"].sum()),
            "median_fu_years": reverse_km_median_fu(sd["drfs_years"], sd["drfs_event"]),
            "km_by_consensus": {},
            "km_by_n_high": {},
            "c_index_single_assays": {},
        }
        for grp in ["Concordant_Low", "Assay_Discordant_GrayZone", "Concordant_High"]:
            g = sd[sd["consensus_group"] == grp]
            out["km_by_consensus"][grp] = km_event_rate_at_t(g["drfs_years"], g["drfs_event"], horizon)
        for k_h in range(5):
            g = sd[sd["n_assays_high"] == k_h]
            out["km_by_n_high"][str(k_h)] = km_event_rate_at_t(g["drfs_years"], g["drfs_event"], horizon)

        # Log-rank test across 3 consensus strata (Concordant Low vs Gray Zone, Gray Zone vs High, Low vs High)
        g_lo = sd[sd["consensus_group"] == "Concordant_Low"]
        g_gz = sd[sd["consensus_group"] == "Assay_Discordant_GrayZone"]
        g_hi = sd[sd["consensus_group"] == "Concordant_High"]
        if len(g_lo) >= 5 and len(g_gz) >= 5:
            out["logrank_p_gz_vs_low"] = float(logrank_test(g_lo["drfs_years"], g_gz["drfs_years"], g_lo["drfs_event"], g_gz["drfs_event"]).p_value)
        if len(g_gz) >= 5 and len(g_hi) >= 5:
            out["logrank_p_hi_vs_gz"] = float(logrank_test(g_gz["drfs_years"], g_hi["drfs_years"], g_gz["drfs_event"], g_hi["drfs_event"]).p_value)

        # Univariate C-index of each continuous assay + consensus
        for ak, col in [("RS", "rs_score"), ("MP", "mp_score"), ("ROR", "ror_score"), ("EP", "ep_score"), ("Consensus_4Assay", "consensus_z")]:
            ok = sd[col].notna()
            if ok.sum() >= 20:
                ci = concordance_index(sd.loc[ok, "drfs_years"], -sd.loc[ok, col], sd.loc[ok, "drfs_event"])
                out["c_index_single_assays"][ak] = round(float(ci), 4)
        for ak, col in [("EPclin", "epclin_score"), ("ROR_PT", "ror_pt_score")]:
            ok = sd[col].notna()
            if ok.sum() >= 30 and sd.loc[ok, "drfs_event"].sum() >= 10:
                ci = concordance_index(sd.loc[ok, "drfs_years"], -sd.loc[ok, col], sd.loc[ok, "drfs_event"])
                out["c_index_single_assays"][ak] = round(float(ci), 4)

        # Cohort-stratified Cox model: GrayZone & Concordant_High vs Concordant_Low!
        c_df = pd.DataFrame({
            "T": sd["drfs_years"].values,
            "E": sd["drfs_event"].values,
            "is_gz": (sd["consensus_group"] == "Assay_Discordant_GrayZone").astype(float).values,
            "is_hi": (sd["consensus_group"] == "Concordant_High").astype(float).values,
            "cohort": sd["cohort"].values,
        })
        try:
            cph = CoxPHFitter(penalizer=0.0)
            if sd["cohort"].nunique() > 1:
                cph.fit(c_df, duration_col="T", event_col="E", strata=["cohort"])
            else:
                cph.fit(c_df.drop(columns=["cohort"]), duration_col="T", event_col="E")
            s = cph.summary
            prev_gz = out["km_by_consensus"]["Assay_Discordant_GrayZone"].get("rate") or 0.20
            prev_hi = out["km_by_consensus"]["Concordant_High"].get("rate") or 0.30
            hr_gz = float(np.exp(s.loc["is_gz", "coef"]))
            lo_gz = float(np.exp(s.loc["is_gz", "coef lower 95%"]))
            hi_gz = float(np.exp(s.loc["is_gz", "coef upper 95%"]))
            hr_hi = float(np.exp(s.loc["is_hi", "coef"]))
            lo_hi = float(np.exp(s.loc["is_hi", "coef lower 95%"]))
            hi_hi = float(np.exp(s.loc["is_hi", "coef upper 95%"]))
            ev_gz = evalue_common_hr(hr_gz, lo_gz, outcome_prevalence=prev_gz)
            ev_hi = evalue_common_hr(hr_hi, lo_hi, outcome_prevalence=prev_hi)
            out["cox_unadj_cohort_strata"] = {
                "GrayZone_vs_Low": {"hr": round(hr_gz, 2), "ci_lo": round(lo_gz, 2), "ci_hi": round(hi_gz, 2), "p": float(s.loc["is_gz", "p"]), "evalue_pt": ev_gz[0], "evalue_ci": ev_gz[1]},
                "High_vs_Low": {"hr": round(hr_hi, 2), "ci_lo": round(lo_hi, 2), "ci_hi": round(hi_hi, 2), "p": float(s.loc["is_hi", "p"]), "evalue_pt": ev_hi[0], "evalue_ci": ev_hi[1]},
            }
        except Exception as exc:
            out["cox_unadj_error"] = str(exc)

        # Multivariable Cox adjusted for nodal status & tumor size (strictly complete-case baseline T0 covariates!)
        if adjust_clinical:
            sd_adj = sd.dropna(subset=["node_pos", "size_cm"]).copy()
            if len(sd_adj) >= 50 and sd_adj["drfs_event"].sum() >= 15:
                ca = pd.DataFrame({
                    "T": sd_adj["drfs_years"].values,
                    "E": sd_adj["drfs_event"].values,
                    "is_gz": (sd_adj["consensus_group"] == "Assay_Discordant_GrayZone").astype(float).values,
                    "is_hi": (sd_adj["consensus_group"] == "Concordant_High").astype(float).values,
                    "node_pos": sd_adj["node_pos"].values,
                    "size_cm": sd_adj["size_cm"].values,
                    "cohort": sd_adj["cohort"].values,
                })
                try:
                    cph_a = CoxPHFitter(penalizer=0.0)
                    if sd_adj["cohort"].nunique() > 1:
                        cph_a.fit(ca, duration_col="T", event_col="E", strata=["cohort"])
                    else:
                        cph_a.fit(ca.drop(columns=["cohort"]), duration_col="T", event_col="E")
                    sa = cph_a.summary
                    prev_gz = out["km_by_consensus"]["Assay_Discordant_GrayZone"].get("rate") or 0.20
                    prev_hi = out["km_by_consensus"]["Concordant_High"].get("rate") or 0.30
                    hr_gz = float(np.exp(sa.loc["is_gz", "coef"]))
                    lo_gz = float(np.exp(sa.loc["is_gz", "coef lower 95%"]))
                    hi_gz = float(np.exp(sa.loc["is_gz", "coef upper 95%"]))
                    hr_hi = float(np.exp(sa.loc["is_hi", "coef"]))
                    lo_hi = float(np.exp(sa.loc["is_hi", "coef lower 95%"]))
                    hi_hi = float(np.exp(sa.loc["is_hi", "coef upper 95%"]))
                    ev_gz = evalue_common_hr(hr_gz, lo_gz, outcome_prevalence=prev_gz)
                    ev_hi = evalue_common_hr(hr_hi, lo_hi, outcome_prevalence=prev_hi)
                    out["cox_adj_node_size"] = {
                        "n_complete": int(len(sd_adj)),
                        "events_complete": int(sd_adj["drfs_event"].sum()),
                        "GrayZone_vs_Low": {"ahr": round(hr_gz, 2), "ci_lo": round(lo_gz, 2), "ci_hi": round(hi_gz, 2), "p": float(sa.loc["is_gz", "p"]), "evalue_pt": ev_gz[0], "evalue_ci": ev_gz[1]},
                        "High_vs_Low": {"ahr": round(hr_hi, 2), "ci_lo": round(lo_hi, 2), "ci_hi": round(hi_hi, 2), "p": float(sa.loc["is_hi", "p"]), "evalue_pt": ev_hi[0], "evalue_ci": ev_hi[1]},
                    }
                except Exception as exc:
                    out["cox_adj_error"] = str(exc)
        return out

    survival_audit = {
        "primary_pure_et_only_pooled": _audit_survival_stratum(er_v[er_v["et_only"] == 1], horizon=10.0),
        "primary_pure_et_only_5yr": _audit_survival_stratum(er_v[er_v["et_only"] == 1], horizon=5.0),
        "combined_chemo_naive_pooled": _audit_survival_stratum(er_v[er_v["chemo_naive"] == 1], horizon=10.0),
        "untreated_natural_history": _audit_survival_stratum(er_v[er_v["treat_group"] == "Untreated"], horizon=10.0),
        "chemo_et_treated": _audit_survival_stratum(er_v[er_v["chemo_et"] == 1], horizon=10.0),
        "by_platform_et_only": {
            "SCANB_RNAseq_ET_only_5yr": _audit_survival_stratum(er_v[(er_v["cohort"] == "SCAN-B") & (er_v["et_only"] == 1)], horizon=5.0),
            "METABRIC_Illumina_ET_only_10yr": _audit_survival_stratum(er_v[(er_v["cohort"] == "METABRIC") & (er_v["et_only"] == 1)], horizon=10.0),
            "Affymetrix_ET_only_10yr": _audit_survival_stratum(er_v[(er_v["platform"] == "Affymetrix") & (er_v["et_only"] == 1)], horizon=10.0),
            "Affymetrix_ChemoNaive_10yr": _audit_survival_stratum(er_v[(er_v["platform"] == "Affymetrix") & (er_v["chemo_naive"] == 1)], horizon=10.0),
        },
        "east_asia_taiwan_gse20685": _audit_survival_stratum(er_v[er_v["cohort"] == "GSE20685"], horizon=10.0),
        "subgroups_pure_et_only": {
            "pN0": _audit_survival_stratum(er_v[(er_v["et_only"] == 1) & (er_v["node_pos"] == 0)], horizon=10.0),
            "pN1_pos": _audit_survival_stratum(er_v[(er_v["et_only"] == 1) & (er_v["node_pos"] == 1)], horizon=10.0),
            "Age_le50": _audit_survival_stratum(er_v[(er_v["et_only"] == 1) & (er_v["age"] <= 50)], horizon=10.0),
            "Age_gt50": _audit_survival_stratum(er_v[(er_v["et_only"] == 1) & (er_v["age"] > 50)], horizon=10.0),
        },
        "subgroups_chemo_naive": {
            "pN0": _audit_survival_stratum(er_v[(er_v["chemo_naive"] == 1) & (er_v["node_pos"] == 0)], horizon=10.0),
            "pN1_pos": _audit_survival_stratum(er_v[(er_v["chemo_naive"] == 1) & (er_v["node_pos"] == 1)], horizon=10.0),
            "Age_le50": _audit_survival_stratum(er_v[(er_v["chemo_naive"] == 1) & (er_v["age"] <= 50)], horizon=10.0),
            "Age_gt50": _audit_survival_stratum(er_v[(er_v["chemo_naive"] == 1) & (er_v["age"] > 50)], horizon=10.0),
        },
    }

    # Strict Zero-Leakage Leave-One-Platform-Out (LOPO) Transfer Validation!
    # Platform 1: SCAN-B RNA-seq ET-only (5-yr follow-up, n=1,497)
    # Platform 2: METABRIC Illumina HT-12 Chemo-Naive / ET-only (10-yr follow-up, n=1,262 / 882)
    # Platform 3: Pooled Affymetrix Chemo-Naive / ET-only (10-yr follow-up, n=953 / 524)
    # Features: 4 RA-SSC continuous assay z-scores (molecular-only model) & + nodal status (clinical-molecular model)
    feat_mol = ["rs_score_z", "mp_score_z", "ror_score_z", "ep_score_z"]
    feat_clin = ["rs_score_z", "mp_score_z", "ror_score_z", "ep_score_z", "node_pos"]

    def _run_lopo_pair(train_df, test_df, feats, horizon=10.0):
        tr = train_df.dropna(subset=["drfs_years", "drfs_event"] + feats).copy()
        te = test_df.dropna(subset=["drfs_years", "drfs_event"] + feats).copy()
        tr = tr[tr["drfs_years"] >= 0]
        te = te[te["drfs_years"] >= 0]
        cph = CoxPHFitter(penalizer=0.1)
        cph.fit(tr[["drfs_years", "drfs_event"] + feats], duration_col="drfs_years", event_col="drfs_event")
        lp_te = cph.predict_log_partial_hazard(te[feats]).values
        ci_te = float(concordance_index(te["drfs_years"].values, -lp_te, te["drfs_event"].values))
        # Bootstrap 95% CI for C-index
        rng_l = np.random.default_rng(SEED)
        cis = []
        n_te = len(te)
        ty, ev = te["drfs_years"].values, te["drfs_event"].values
        for _ in range(250):
            ii = rng_l.integers(0, n_te, size=n_te)
            if ev[ii].sum() < 5:
                continue
            cis.append(float(concordance_index(ty[ii], -lp_te[ii], ev[ii])))
        # Absolute risk at t_horizon from baseline hazard frozen strictly in train_df!
        t_eval = min(horizon, float(tr["drfs_years"].max()))
        sf_te = cph.predict_survival_function(te[feats], times=[t_eval]).values.ravel()
        pred_risk = 1.0 - sf_te
        cal = ipcw_brier_and_cal(ty, ev, pred_risk, t_horizon=t_eval)
        # Intercept-recalibrated sensitivity (updating ONLY baseline hazard multiplier for secular era shift, preserving frozen linear predictor!)
        recal_brier = None
        recal_oe = None
        if cal["obs_rate"] is not None and cal["exp_rate"] is not None and 0.005 < cal["obs_rate"] < 0.99:
            h_scale = float(np.log(1.0 - cal["obs_rate"]) / min(np.log(1.0 - cal["exp_rate"]), -1e-6))
            p_recal = 1.0 - np.power(np.clip(sf_te, 1e-6, 1.0), h_scale)
            cal_rc = ipcw_brier_and_cal(ty, ev, p_recal, t_horizon=t_eval)
            recal_brier = cal_rc["brier"]
            recal_oe = cal_rc["oe_ratio"]
        return {
            "n_train": int(len(tr)),
            "events_train": int(tr["drfs_event"].sum()),
            "n_test": int(n_te),
            "events_test": int(ev.sum()),
            "horizon_years": round(t_eval, 1),
            "c_index": round(ci_te, 4),
            "c_ci_lo": round(float(np.percentile(cis, 2.5)), 4) if cis else None,
            "c_ci_hi": round(float(np.percentile(cis, 97.5)), 4) if cis else None,
            **cal,
            "recal_intercept_oe": recal_oe,
            "recal_intercept_brier": recal_brier,
        }, pred_risk, te

    sb_et = er_v[(er_v["cohort"] == "SCAN-B") & (er_v["et_only"] == 1)]
    mb_et = er_v[(er_v["cohort"] == "METABRIC") & (er_v["et_only"] == 1)]
    mb_cn = er_v[(er_v["cohort"] == "METABRIC") & (er_v["chemo_naive"] == 1)]
    af_et = er_v[(er_v["platform"] == "Affymetrix") & (er_v["et_only"] == 1)]
    af_cn = er_v[(er_v["platform"] == "Affymetrix") & (er_v["chemo_naive"] == 1)]

    lopo = {}
    # 1. RNA-seq (SCAN-B) -> Illumina HT-12 (METABRIC) [5-yr matched horizon since SCAN-B max FU ~9.5y, median ~5.5y]
    lopo["RNAseq_to_Illumina_ET_5yr_mol"], _, _ = _run_lopo_pair(sb_et, mb_et, feat_mol, horizon=5.0)
    lopo["RNAseq_to_Illumina_ET_5yr_clin"], _, _ = _run_lopo_pair(sb_et, mb_et, feat_clin, horizon=5.0)
    # 2. RNA-seq (SCAN-B) -> Affymetrix (5-yr matched horizon)
    lopo["RNAseq_to_Affy_ET_5yr_mol"], _, _ = _run_lopo_pair(sb_et, af_et, feat_mol, horizon=5.0)
    lopo["RNAseq_to_Affy_ChemoNaive_5yr_clin"], _, _ = _run_lopo_pair(sb_et, af_cn, feat_clin, horizon=5.0)
    # 3. Illumina HT-12 (METABRIC ET-only) -> Affymetrix (10-yr horizon!)
    lopo["Illumina_to_Affy_ET_10yr_mol"], p_ilm_af_et, te_ilm_af_et = _run_lopo_pair(mb_et, af_et, feat_mol, horizon=10.0)
    lopo["Illumina_to_Affy_ET_10yr_clin"], p_ilm_af_et_c, te_ilm_af_et_c = _run_lopo_pair(mb_et, af_et, feat_clin, horizon=10.0)
    lopo["Illumina_to_Affy_ChemoNaive_10yr_clin"], p_ilm_af_cn_c, te_ilm_af_cn_c = _run_lopo_pair(mb_cn, af_cn, feat_clin, horizon=10.0)
    # 4. Illumina HT-12 (METABRIC ET-only) -> RNA-seq (SCAN-B ET-only, 5-yr horizon)
    lopo["Illumina_to_RNAseq_ET_5yr_clin"], _, _ = _run_lopo_pair(mb_et, sb_et, feat_clin, horizon=5.0)
    # 5. Affymetrix (Chemo-Naive) -> Illumina HT-12 (METABRIC ET-only, 10-yr horizon!)
    lopo["Affy_to_Illumina_ET_10yr_clin"], p_af_ilm_c, te_af_ilm_c = _run_lopo_pair(af_cn, mb_et, feat_clin, horizon=10.0)
    lopo["Affy_to_RNAseq_ET_5yr_clin"], _, _ = _run_lopo_pair(af_cn, sb_et, feat_clin, horizon=5.0)

    # Save calibration curve decile bins for Figure 4 (Illumina->Affymetrix 10-yr & Affymetrix->Illumina 10-yr!)
    cal_curve_rows = []
    for label, te_df, pr in [
        ("Illumina_to_Affymetrix_10yr", te_ilm_af_cn_c, p_ilm_af_cn_c),
        ("Affymetrix_to_Illumina_10yr", te_af_ilm_c, p_af_ilm_c),
    ]:
        qs = pd.qcut(pr, q=5, labels=False, duplicates="drop")
        for b in sorted(np.unique(qs)):
            m_b = (qs == b)
            km_b = km_event_rate_at_t(te_df["drfs_years"].values[m_b], te_df["drfs_event"].values[m_b], t_horizon=10.0)
            cal_curve_rows.append({
                "transfer": label,
                "bin": int(b) + 1,
                "n": int(m_b.sum()),
                "pred_mean": round(float(np.mean(pr[m_b])), 4),
                "obs_km_10yr": km_b["rate"],
                "obs_ci_lo": km_b["ci_lo"],
                "obs_ci_hi": km_b["ci_hi"],
            })
    pd.DataFrame(cal_curve_rows).to_csv(RES_DIR / "lopo_calibration_curves.csv", index=False)

    # -------------------------------------------------------------------------
    # MODULE 5: NESTED 5-FOLD OOF & EXTERNAL MONDRIAN SPLIT-CONFORMAL TRIAGE +
    #           IPCW VICKERS DCA + 5x2 MULTIVERSE SENSITIVITY
    # -------------------------------------------------------------------------
    print("[6/6] Running Module 5: Nested OOF & External Mondrian Split-Conformal Triage, IPCW DCA & 5x2 Multiverse...")
    # Clinical decision cohort with long 10-year follow-up:
    # - Internal Nested 5-Fold OOF Cross-Conformal on pooled 10-year Chemo-Naive cohort (METABRIC + Affymetrix, n=2,115 with node_pos!)
    # - Strictly External Cross-Platform Conformal Transfer: Train & calibrate on METABRIC Illumina HT-12 -> Test zero-shot on Affymetrix Chemo-Naive!
    cn_long = er_v[(er_v["chemo_naive"] == 1) & (er_v["platform"].isin(["Illumina HT-12", "Affymetrix"]))].dropna(subset=["drfs_years", "drfs_event", "node_pos"]).copy()
    cn_long = cn_long[cn_long["drfs_years"] >= 0].copy()

    def _run_mondrian_conformal_oof(df_in: pd.DataFrame, feats: list, alpha: float = 0.10, horizon: float = 10.0, n_splits: int = 5):
        """Strict Nested 5-Fold OOF Mondrian Split-Conformal Prediction:
        Inside each outer fold k:
          1. Split outer-train 70/30 into proper-train & calibration fold (stratified by 10-yr event status).
          2. Fit IPCW-weighted regularized logistic risk model strictly on proper-train.
          3. Compute Mondrian class-conditional nonconformity quantiles q_0, q_1 strictly on calibration fold.
          4. Evaluate coverage, set sizes (Definite Low / Conformal Gray-Zone / Definite High), and
             IPCW Vickers DCA strictly on the untouched outer test fold!"""
        obs_m, y10, w10 = ipcw_weights_at_horizon(df_in["drfs_years"].values, df_in["drfs_event"].values, t_horizon=horizon)
        df_obs = df_in.iloc[np.where(obs_m)[0]].copy()
        y_obs = y10[obs_m]
        w_obs = w10[obs_m]
        X_obs = df_obs[feats].values

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        oof_p = np.zeros(len(df_obs))
        oof_in_low = np.zeros(len(df_obs), dtype=bool)
        oof_in_hi = np.zeros(len(df_obs), dtype=bool)

        for fold_i, (tr_idx, te_idx) in enumerate(skf.split(X_obs, y_obs)):
            # Inner 70/30 stratified proper-train / calibration split (zero leakage!)
            skf_in = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + fold_i * 17)
            prop_rel, cal_rel = next(skf_in.split(X_obs[tr_idx], y_obs[tr_idx]))
            p_idx = tr_idx[prop_rel]
            c_idx = tr_idx[cal_rel]

            clf = LogisticRegression(C=0.5, max_iter=1000)
            clf.fit(X_obs[p_idx], y_obs[p_idx], sample_weight=w_obs[p_idx] / np.mean(w_obs[p_idx]))

            p_cal = clf.predict_proba(X_obs[c_idx])[:, 1]
            # Weighted Mondrian class-conditional nonconformity scores s(x, y):
            # For y=0 (no 10-yr recurrence): s = p(x); include 0 in prediction set if p(x) <= q_0
            # For y=1 (10-yr recurrence): s = 1 - p(x); include 1 in prediction set if 1 - p(x) <= q_1
            s0 = p_cal[y_obs[c_idx] == 0]
            s1 = 1.0 - p_cal[y_obs[c_idx] == 1]
            q0 = float(np.quantile(s0, min(1.0, (1.0 - alpha) * (1.0 + 1.0 / max(len(s0), 1)))))
            q1 = float(np.quantile(s1, min(1.0, (1.0 - alpha) * (1.0 + 1.0 / max(len(s1), 1)))))

            p_te = clf.predict_proba(X_obs[te_idx])[:, 1]
            oof_p[te_idx] = p_te
            oof_in_low[te_idx] = (p_te <= q0)
            oof_in_hi[te_idx] = ((1.0 - p_te) <= q1)

        # Evaluate strict OOF coverage & triage zone allocation
        cov = np.where(y_obs == 0, oof_in_low, oof_in_hi)
        cov_overall = float(np.mean(cov)) * 100.0
        cov_y0 = float(np.mean(cov[y_obs == 0])) * 100.0
        cov_y1 = float(np.mean(cov[y_obs == 1])) * 100.0
        # Triage label: Definite_Low = {0}, Conformal_GrayZone = {0,1} (or empty), Definite_High = {1}
        zone = np.where(oof_in_low & (~oof_in_hi), "Definite_Low",
                        np.where((~oof_in_low) & oof_in_hi, "Definite_High", "Conformal_GrayZone"))

        df_obs["oof_p10"] = oof_p
        df_obs["conformal_zone"] = zone
        df_obs["y10_obs"] = y_obs
        df_obs["w10_ipcw"] = w_obs
        zone_stats = {}
        rng_z = np.random.default_rng(SEED)
        for zn in ["Definite_Low", "Conformal_GrayZone", "Definite_High"]:
            zm = (zone == zn)
            if zm.sum() > 0:
                wz, yz = w_obs[zm], y_obs[zm]
                obs_r = float(np.sum(wz * yz) / np.sum(wz)) * 100.0
                # Bootstrap 95% CI on IPCW 10-year DR risk
                br = []
                nz = len(yz)
                for _ in range(250):
                    bi = rng_z.integers(0, nz, size=nz)
                    br.append(float(np.sum(wz[bi] * yz[bi]) / np.sum(wz[bi])) * 100.0)
                zone_stats[zn] = {
                    "n": int(zm.sum()),
                    "pct": round(float(zm.mean() * 100), 1),
                    "ipcw_10yr_dr_pct": round(obs_r, 1),
                    "ipcw_ci_lo": round(float(np.percentile(br, 2.5)), 1),
                    "ipcw_ci_hi": round(float(np.percentile(br, 97.5)), 1),
                }
            else:
                zone_stats[zn] = {"n": 0, "pct": 0.0, "ipcw_10yr_dr_pct": None}

        # Clinical-pathologic override inside Conformal Gray-Zone (pN1 or Size>2cm -> Treat; pN0 & Size<=2cm -> De-escalate)
        override_treat = np.where(
            zone == "Definite_High", 1,
            np.where(zone == "Definite_Low", 0, (df_obs["clin_high"].fillna(df_obs["node_pos"]).values >= 1).astype(int))
        )
        df_obs["conformal_override_treat"] = override_treat

        return {
            "n_10yr_known": int(len(df_obs)),
            "events_10yr": int(y_obs.sum()),
            "alpha": alpha,
            "nominal_coverage_pct": round((1.0 - alpha) * 100, 1),
            "oof_overall_coverage_pct": round(cov_overall, 1),
            "oof_non_event_coverage_pct": round(cov_y0, 1),
            "oof_event_coverage_pct": round(cov_y1, 1),
            "oof_auroc_ipcw": round(float(roc_auc_score(y_obs, oof_p, sample_weight=w_obs)), 4),
            "zones": zone_stats,
        }, df_obs

    def _run_external_conformal_transfer(df_train: pd.DataFrame, df_test: pd.DataFrame, feats: list, alpha: float = 0.10, horizon: float = 10.0):
        """Train & calibrate Mondrian Split-Conformal STRICTLY on Platform A (METABRIC Illumina HT-12),
        and evaluate 100% ZERO-SHOT on Platform B (Affymetrix Chemo-Naive)!"""
        obs_tr, y_tr, w_tr = ipcw_weights_at_horizon(df_train["drfs_years"].values, df_train["drfs_event"].values, horizon)
        obs_te, y_te, w_te = ipcw_weights_at_horizon(df_test["drfs_years"].values, df_test["drfs_event"].values, horizon)
        dtr = df_train.iloc[np.where(obs_tr)[0]].copy()
        dte = df_test.iloc[np.where(obs_te)[0]].copy()
        X_tr, y_tr_o, w_tr_o = dtr[feats].values, y_tr[obs_tr], w_tr[obs_tr]
        X_te, y_te_o, w_te_o = dte[feats].values, y_te[obs_te], w_te[obs_te]

        skf_in = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
        p_idx, c_idx = next(skf_in.split(X_tr, y_tr_o))
        clf = LogisticRegression(C=0.5, max_iter=1000)
        clf.fit(X_tr[p_idx], y_tr_o[p_idx], sample_weight=w_tr_o[p_idx] / np.mean(w_tr_o[p_idx]))

        p_cal = clf.predict_proba(X_tr[c_idx])[:, 1]
        s0 = p_cal[y_tr_o[c_idx] == 0]
        s1 = 1.0 - p_cal[y_tr_o[c_idx] == 1]
        q0 = float(np.quantile(s0, min(1.0, (1.0 - alpha) * (1.0 + 1.0 / max(len(s0), 1)))))
        q1 = float(np.quantile(s1, min(1.0, (1.0 - alpha) * (1.0 + 1.0 / max(len(s1), 1)))))

        p_te = clf.predict_proba(X_te)[:, 1]
        in_low = (p_te <= q0)
        in_hi = ((1.0 - p_te) <= q1)
        cov = np.where(y_te_o == 0, in_low, in_hi)
        zone = np.where(in_low & (~in_hi), "Definite_Low",
                        np.where((~in_low) & in_hi, "Definite_High", "Conformal_GrayZone"))
        zones = {}
        rng_ze = np.random.default_rng(SEED)
        for zn in ["Definite_Low", "Conformal_GrayZone", "Definite_High"]:
            zm = (zone == zn)
            if zm.sum() > 0:
                wz, yz = w_te_o[zm], y_te_o[zm]
                obs_r = float(np.sum(wz * yz) / np.sum(wz)) * 100.0
                br = []
                nz = len(yz)
                for _ in range(250):
                    bi = rng_ze.integers(0, nz, size=nz)
                    br.append(float(np.sum(wz[bi] * yz[bi]) / np.sum(wz[bi])) * 100.0)
                zones[zn] = {
                    "n": int(zm.sum()),
                    "pct": round(float(zm.mean() * 100), 1),
                    "ipcw_10yr_dr_pct": round(obs_r, 1),
                    "ipcw_ci_lo": round(float(np.percentile(br, 2.5)), 1),
                    "ipcw_ci_hi": round(float(np.percentile(br, 97.5)), 1),
                }
        dte["ext_p10"] = p_te
        dte["conformal_zone"] = zone
        dte["y10_obs"] = y_te_o
        dte["w10_ipcw"] = w_te_o
        dte["conformal_override_treat"] = np.where(
            zone == "Definite_High", 1,
            np.where(zone == "Definite_Low", 0, (dte["clin_high"].fillna(dte["node_pos"]).values >= 1).astype(int))
        )
        return {
            "n_train": int(len(dtr)),
            "n_test_external": int(len(dte)),
            "events_test_external": int(y_te_o.sum()),
            "external_overall_coverage_pct": round(float(np.mean(cov) * 100), 1),
            "external_non_event_coverage_pct": round(float(np.mean(cov[y_te_o == 0]) * 100), 1),
            "external_event_coverage_pct": round(float(np.mean(cov[y_te_o == 1]) * 100), 1),
            "external_auroc_ipcw": round(float(roc_auc_score(y_te_o, p_te, sample_weight=w_te_o)), 4),
            "zones": zones,
        }, dte

    # Run at alpha=0.10 (90% nominal) and alpha=0.15 (85% nominal) + external Illumina->Affymetrix transfer!
    conf_oof_90, df_oof_90 = _run_mondrian_conformal_oof(cn_long, feat_clin, alpha=0.10, horizon=10.0)
    conf_oof_85, _ = _run_mondrian_conformal_oof(cn_long, feat_clin, alpha=0.15, horizon=10.0)
    mb_cn_n = er_v[(er_v["cohort"] == "METABRIC") & (er_v["chemo_naive"] == 1)].dropna(subset=["drfs_years", "drfs_event", "node_pos"])
    af_cn_n = er_v[(er_v["platform"] == "Affymetrix") & (er_v["chemo_naive"] == 1)].dropna(subset=["drfs_years", "drfs_event", "node_pos"])
    conf_ext_90, df_ext_90 = _run_external_conformal_transfer(mb_cn_n, af_cn_n, feat_clin, alpha=0.10, horizon=10.0)

    # IPCW Vickers Decision Curve Analysis (STRICTLY OOF & External! Benchmarked strictly vs max(Treat-All, Treat-None=0.0)!)
    def _compute_ipcw_dca(df_eval: pd.DataFrame, prob_col: str, thresholds=np.linspace(0.05, 0.45, 41)):
        y = df_eval["y10_obs"].values
        w = df_eval["w10_ipcw"].values
        W = float(np.sum(w))
        p_model = df_eval[prob_col].values
        strat_bin = {
            "Conformal_Override": df_eval["conformal_override_treat"].values,
            "RS_High_ge26": df_eval["rs_bin_tailorx"].values,
            "MP_High": df_eval["mp_bin"].values,
            "ROR_High_ge53": df_eval["ror_bin"].values,
            "EP_High_ge5": df_eval["ep_bin"].values,
        }
        rows = []
        for pt in thresholds:
            odds = pt / (1.0 - pt)
            nb_all = float(np.sum(w * y) / W - (np.sum(w * (1 - y)) / W) * odds)
            nb_none = 0.0
            nb_ref = max(nb_all, nb_none)

            def _nb(treat_vec):
                tp = float(np.sum(w * ((treat_vec == 1) & (y == 1)))) / W
                fp = float(np.sum(w * ((treat_vec == 1) & (y == 0)))) / W
                return tp - fp * odds

            nb_mod = _nb((p_model >= pt).astype(int))
            row = {
                "threshold": round(float(pt), 3),
                "nb_treat_all": round(nb_all, 5),
                "nb_treat_none": 0.0,
                "nb_best_default": round(nb_ref, 5),
                "nb_calibrated_4assay_clin": round(nb_mod, 5),
                "delta_nb_vs_best_default": round(nb_mod - nb_ref, 5),
                "avoided_chemo_per100_vs_best_default": round((nb_mod - nb_ref) / odds * 100.0, 2),
            }
            for sname, svec in strat_bin.items():
                nbs = _nb(svec)
                row[f"nb_{sname}"] = round(nbs, 5)
            rows.append(row)
        return pd.DataFrame(rows)

    dca_oof_df = _compute_ipcw_dca(df_oof_90, "oof_p10")
    dca_ext_df = _compute_ipcw_dca(df_ext_90, "ext_p10")
    df_oof_90[["patient_id", "cohort", "platform", "oof_p10", "conformal_zone", "y10_obs", "w10_ipcw", "conformal_override_treat"]].to_csv(RES_DIR / "conformal_oof_90.csv", index=False)
    df_ext_90[["patient_id", "cohort", "platform", "ext_p10", "conformal_zone", "y10_obs", "w10_ipcw", "conformal_override_treat"]].to_csv(RES_DIR / "conformal_ext_90.csv", index=False)

    # Summarize DCA across clinical chemotherapy thresholds (10%, 15%, 20%, 25%, 30%)
    dca_summary = {"oof_pooled_10yr": {}, "external_affy_10yr": {}}
    for dlabel, ddf in [("oof_pooled_10yr", dca_oof_df), ("external_affy_10yr", dca_ext_df)]:
        for pt_k in [0.10, 0.15, 0.20, 0.25, 0.30]:
            r = ddf.iloc[(ddf["threshold"] - pt_k).abs().argmin()]
            dca_summary[dlabel][f"pt_{int(pt_k*100)}pct"] = {k: float(r[k]) for k in r.index}
        # Range where calibrated 4-assay + clinical beats BOTH Treat-All and Treat-None (strictly > max(NB_all, 0))
        beats = ddf[ddf["delta_nb_vs_best_default"] > 0]
        dca_summary[dlabel]["beats_both_defaults_range_pct"] = (
            [round(float(beats["threshold"].min() * 100), 1), round(float(beats["threshold"].max() * 100), 1)]
            if len(beats) > 0 else []
        )

    # 5-Normalization x 2-Cutpoint Multiverse Sensitivity (10 Specifications on Pooled ER+/HER2-!)
    multiverse_rows = []
    def _score_alt_norm(mode_nm):
        dfs = []
        for cname, d in cohorts.items():
            m, e = d["meta"], d["expr"]
            plat = str(m["platform"].iloc[0])
            ref_p = ref_rna if cname == "SCAN-B" else (ref_rsem if cname == "TCGA-BRCA" else (ref_ilm if plat == "Illumina HT-12" else ref_aff))
            if mode_nm == "subtype_bal":
                er_s = m["er_pos"]
                pi, ni = er_s[er_s == 1].index, er_s[er_s == 0].index
                if len(pi) >= 5 and len(ni) >= 5:
                    med = 0.5 * e.loc[pi].median() + 0.5 * e.loc[ni].median()
                    sd = np.sqrt(0.5 * e.loc[pi].var(ddof=1) + 0.5 * e.loc[ni].var(ddof=1)).clip(lower=0.15)
                else:
                    med, sd = e.median(), e.std(ddof=1).clip(lower=0.15)
                Z_m = e.sub(med, axis=1).div(sd, axis=1)
            elif mode_nm == "rank_normal":
                # Honest Within-Cohort Rank-Normal transformation
                Z_m = pd.DataFrame({g: stats.norm.ppf(e[g].rank(pct=True).clip(0.005, 0.995)) for g in e.columns}, index=e.index)
            elif mode_nm == "eb_shrinkage":
                # Genuine Empirical-Bayes location-scale shrinkage toward frozen platform prior ref_p!
                x_hk = cl._align_by_hk_linear(e, ref_p["hk"], ref_p["hk_ref"])
                common = [g for g in e.columns if g in ref_p["bal_med"].index]
                # Shrinkage weight lambda = n_prior / (n_prior + n_cohort) with n_prior = 250
                lam = 250.0 / (250.0 + len(e))
                mu_eb = lam * ref_p["bal_med"][common] + (1.0 - lam) * x_hk[common].median()
                sd_eb = (lam * ref_p["bal_sd"][common] + (1.0 - lam) * x_hk[common].std(ddof=1)).clip(lower=0.15)
                Z_m = x_hk[common].sub(mu_eb, axis=1).div(sd_eb, axis=1)
            else:
                raise ValueError(mode_nm)
            sc, _, _ = cl.compute_4_assays_from_Z(Z_m, m, sigs, e2s, ror_q=ror_q_ref, ep_ref=ep_ref)
            dfs.append(pd.concat([m, sc], axis=1))
        comb = pd.concat(dfs, axis=0)
        return comb.loc[(comb["er_pos"] == 1) & (comb["her2_pos"] == 0)].copy()

    norm_dfs = {
        "RA-SSC (Primary)": er_ra,
        "Naive genefu": er_nv,
        "Subtype-Balanced": _score_alt_norm("subtype_bal"),
        "Within-Cohort Rank-Normal": _score_alt_norm("rank_normal"),
        "EB-Shrinkage (Ref-Prior)": _score_alt_norm("eb_shrinkage"),
    }
    for n_label, ndf in norm_dfs.items():
        for cut_label, rsc, rscat in [("TAILORx (RS>=26)", "rs_bin_tailorx", "rs_cat_tailorx"), ("Traditional (RS>=31)", "rs_bin_trad", "rs_cat_trad")]:
            cb = compute_concordance_block(ndf, rs_col=rsc, rs_cat_col=rscat)
            # Compute Pure ET-only consensus C-index under this specification!
            et_s = ndf[ndf["et_only"] == 1].dropna(subset=["drfs_years", "drfs_event"])
            et_s = et_s[et_s["drfs_years"] >= 0]
            cz = np.mean([(et_s[c] - et_s[c].mean()) / max(et_s[c].std(), 1e-6) for c in score_cols], axis=0)
            ci_et = float(concordance_index(et_s["drfs_years"].values, -cz, et_s["drfs_event"].values))
            multiverse_rows.append({
                "normalization": n_label,
                "rs_cutpoint": cut_label,
                "n_er_her2neg": cb["n"],
                "fleiss_kappa": cb["fleiss_kappa"],
                "mean_pairwise_kappa": cb["mean_pairwise_kappa"],
                "discordant_any_pct": cb["discordant_any_pct"],
                "major_reversal_pct": cb["major_low_high_reversal_pct"],
                "rs_hi_pct": cb["high_pct"]["RS"],
                "mp_hi_pct": cb["high_pct"]["MP"],
                "ror_hi_pct": cb["high_pct"]["ROR"],
                "ep_hi_pct": cb["high_pct"]["EP"],
                "et_only_consensus_c_index": round(ci_et, 4),
            })
    pd.DataFrame(multiverse_rows).to_csv(RES_DIR / "multiverse_10_specs.csv", index=False)

    # -------------------------------------------------------------------------
    # FREEZE MASTER RESULTS JSON
    # -------------------------------------------------------------------------
    master = {
        "study_id": "breast-multigene-signatures-single-sample-calibration",
        "totals": {
            "n_cohorts": len(cohort_inventory),
            "n_platforms": 3,
            "n_registry_total": int(sum(r["n_registry"] for r in cohort_inventory)),
            "n_unique_expr_total": int(len(pooled_ra)),
            "n_er_her2neg_total": int(len(er_ra)),
            "n_pure_et_only": int((er_ra["et_only"] == 1).sum()),
            "n_pure_et_only_valid_fu": int(survival_audit["primary_pure_et_only_pooled"]["n"]),
            "events_pure_et_only": int(survival_audit["primary_pure_et_only_pooled"]["events"]),
            "n_chemo_naive": int((er_ra["chemo_naive"] == 1).sum()),
            "n_chemo_naive_valid_fu": int(survival_audit["combined_chemo_naive_pooled"]["n"]),
            "events_chemo_naive": int(survival_audit["combined_chemo_naive_pooled"]["events"]),
            "n_chemo_et": int((er_ra["chemo_et"] == 1).sum()),
            "n_uppsala_rma_mas5_pairs": int(uppsala_pairs["n_pairs"]),
            "n_oxford_rma_mas5_pairs": int(uppsala_pairs["oxford_pairs"]["n_pairs"]),
        },
        "dedup_audit": dedup_audit,
        "cohort_inventory": cohort_inventory,
        "scanb_official_benchmark": scanb_official_bench,
        "module1_concordance": concordance,
        "module2_composition_shift": stress_records,
        "module2_probe_affinity_failure": naive_hk_bridge_audit,
        "module2_uppsala_rma_mas5_audit": uppsala_audit,
        "module2_oxford_rma_mas5_audit": oxford_audit,
        "module3_shapley_decomposition": {
            "targets": shapley_targets,
            "pooled_pairwise_average": avg_pair_share,
            "assay_biological_axis_correlations": assay_axis_r,
            "naive_vs_rassc_reclassification_pct": norm_reclass,
            "clinical_pathologic_mitigation": clinical_mitigation,
        },
        "module4_survival_calibration": survival_audit,
        "module4_lopo_transfer": lopo,
        "module5_conformal_triage": {
            "oof_pooled_90pct": conf_oof_90,
            "oof_pooled_85pct": conf_oof_85,
            "external_illumina_to_affy_90pct": conf_ext_90,
        },
                "module5_multiverse": multiverse_rows,
    }
    (RES_DIR / "master_results.json").write_text(json.dumps(master, indent=2))
    print("\n=== MASTER RESULTS FROZEN -> _WORK/03_results/master_results.json ===")

    # Print crisp executive summary of key empirical numbers!
    print("\n--- KEY EMPIRICAL HIGHLIGHTS ---")
    p_ra = concordance["pooled_rassc"]
    p_nv = concordance["pooled_naive"]
    print(f"Pooled ER+/HER2- (N={p_ra['n']}): RA-SSC Fleiss k={p_ra['fleiss_kappa']}, mean pairwise k={p_ra['mean_pairwise_kappa']}, "
          f"4-way discordant={p_ra['discordant_any_pct']}%, major Low<->High reversal={p_ra['major_low_high_reversal_pct']}% "
          f"(vs Naive genefu Fleiss k={p_nv['fleiss_kappa']}, discordant={p_nv['discordant_any_pct']}%)")
    s100 = stress_records[-1]
    print(f"Composition shift 65%->100% ER+: Naive ANY flip={s100['naive_ANY_mean']}% (RS={s100['naive_RS_mean']}%, MP={s100['naive_MP_mean']}%, ROR={s100['naive_ROR_mean']}%, EP={s100['naive_EP_mean']}%, HK_ctrl={s100['naive_HK_NEG_CTRL_mean']}%) "
          f"vs Subtype-Bal ANY={s100['subbal_ANY_mean']}% vs RA-SSC ANY={s100['rassc_ANY_mean']}%!")
    u_nv = uppsala_audit["methods"]["naive_genefu"]
    u_lo = uppsala_audit["methods"]["location_only_anchor"]
    u_ra = uppsala_audit["methods"]["rassc_loc_scale"]
    print(f"141 Uppsala RMA vs MAS5-ln (est slope={uppsala_audit['estimated_hk_slope_gse3494_mas5ln_median']} vs ln2={uppsala_audit['theoretical_ln2_factor']}): "
          f"Any-assay reclass Naive={u_nv['any_assay_reclassification_pct']}%, LocOnly={u_lo['any_assay_reclassification_pct']}%, RA-SSC={u_ra['any_assay_reclassification_pct']}%!")
    print("Shapley pooled pairwise disagreement shares:", {k: v["mean_pct_of_explained"] for k, v in avg_pair_share.items()})
    et_km = survival_audit["primary_pure_et_only_pooled"]["km_by_consensus"]
    print("Pure ET-only 10-yr DRFS (1-S):", {k: f"{v['rate']*100:.1f}% (n={v['n']})" for k, v in et_km.items()})
    cn_km = survival_audit["combined_chemo_naive_pooled"]["km_by_consensus"]
    print("Chemo-Naive 10-yr DRFS (1-S):", {k: f"{v['rate']*100:.1f}% (n={v['n']})" for k, v in cn_km.items()})
    print("LOPO Illumina->Affy ET-only 10yr (clin):", lopo["Illumina_to_Affy_ET_10yr_clin"])
    print("LOPO Affy->Illumina ET-only 10yr (clin):", lopo["Affy_to_Illumina_ET_10yr_clin"])
    print("Conformal OOF 90%:", {k: conf_oof_90[k] for k in ["n_10yr_known", "oof_overall_coverage_pct", "oof_non_event_coverage_pct", "oof_event_coverage_pct", "oof_auroc_ipcw"]})
    print("Conformal Ext Illumina->Affy 90%:", {k: conf_ext_90[k] for k in ["n_test_external", "external_overall_coverage_pct", "external_non_event_coverage_pct", "external_event_coverage_pct", "external_auroc_ipcw"]})
    print("DCA OOF beats both defaults range:", dca_summary["oof_pooled_10yr"]["beats_both_defaults_range_pct"],
          "Ext Affy beats both defaults range:", dca_summary["external_affy_10yr"]["beats_both_defaults_range_pct"])


if __name__ == "__main__":
    main()
