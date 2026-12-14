"""Home Credit Default Risk: actuarial, longitudinal, peer-graph, and transductive EXT_SOURCE features."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

EPS = 1e-6


def add_application_actuarial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific underwriting, amortization, and demographic ratio features."""
    out = df.copy()
    if "DAYS_EMPLOYED" in out.columns:
        out["DAYS_EMPLOYED_ANOM"] = (out["DAYS_EMPLOYED"] == 365243).astype(np.int8)
        out["DAYS_EMPLOYED"] = out["DAYS_EMPLOYED"].replace(365243, np.nan)

    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(out.columns):
        out["CREDIT_INCOME_RATIO"] = out["AMT_CREDIT"] / (out["AMT_INCOME_TOTAL"] + EPS)
        out["INCOME_PER_PERSON"] = out["AMT_INCOME_TOTAL"] / np.maximum(out.get("CNT_FAM_MEMBERS", 1.0), 1.0)
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(out.columns):
        out["ANNUITY_INCOME_RATIO"] = out["AMT_ANNUITY"] / (out["AMT_INCOME_TOTAL"] + EPS)
    if {"AMT_ANNUITY", "AMT_CREDIT"}.issubset(out.columns):
        out["PAYMENT_RATE"] = out["AMT_ANNUITY"] / (out["AMT_CREDIT"] + EPS)
        out["IMPLIED_TERM_YEARS"] = out["AMT_CREDIT"] / (out["AMT_ANNUITY"] + EPS)
    if {"AMT_CREDIT", "AMT_GOODS_PRICE"}.issubset(out.columns):
        out["GOODS_OVERFINANCE_RATIO"] = (out["AMT_CREDIT"] - out["AMT_GOODS_PRICE"]) / (out["AMT_GOODS_PRICE"] + EPS)
        out["LTV_PROXY"] = out["AMT_CREDIT"] / (out["AMT_GOODS_PRICE"] + EPS)
    if {"DAYS_EMPLOYED", "DAYS_BIRTH"}.issubset(out.columns):
        out["AGE_YEARS"] = -out["DAYS_BIRTH"] / 365.25
        out["EMPLOYED_YEARS"] = -out["DAYS_EMPLOYED"] / 365.25
        out["EMPLOYED_TO_AGE_RATIO"] = out["DAYS_EMPLOYED"] / (out["DAYS_BIRTH"] - EPS)

    ext_cols = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in out.columns]
    if ext_cols:
        out["EXT_MISSING_COUNT"] = out[ext_cols].isna().sum(axis=1).astype(np.int8)
        out["EXT_MEAN"] = out[ext_cols].mean(axis=1)
        out["EXT_STD"] = out[ext_cols].std(axis=1)
        out["EXT_MIN"] = out[ext_cols].min(axis=1)
        out["EXT_MAX"] = out[ext_cols].max(axis=1)
        out["EXT_PROD"] = out[ext_cols].prod(axis=1, min_count=len(ext_cols))
        if len(ext_cols) >= 2:
            out["EXT_SPREAD"] = out["EXT_MAX"] - out["EXT_MIN"]

    return out


def aggregate_bureau_table(bureau: pd.DataFrame) -> pd.DataFrame:
    """Aggregate external credit bureau history per SK_ID_CURR."""
    b = bureau.copy()
    b["DEBT_CREDIT_RATIO"] = b["AMT_CREDIT_SUM_DEBT"] / (b["AMT_CREDIT_SUM"] + EPS)
    b["IS_ACTIVE"] = (b["CREDIT_ACTIVE"] == "Active").astype(np.int8)
    b["HAS_OVERDUE"] = (b["CREDIT_DAY_OVERDUE"] > 0).astype(np.int8)
    agg = b.groupby("SK_ID_CURR").agg(
        BUREAU_COUNT=("SK_ID_BUREAU", "count"),
        BUREAU_ACTIVE_SUM=("IS_ACTIVE", "sum"),
        BUREAU_ACTIVE_RATE=("IS_ACTIVE", "mean"),
        BUREAU_OVERDUE_RATE=("HAS_OVERDUE", "mean"),
        BUREAU_DAYS_CREDIT_MEAN=("DAYS_CREDIT", "mean"),
        BUREAU_DAYS_CREDIT_MAX=("DAYS_CREDIT", "max"),
        BUREAU_DEBT_RATIO_MEAN=("DEBT_CREDIT_RATIO", "mean"),
        BUREAU_CREDIT_SUM_TOTAL=("AMT_CREDIT_SUM", "sum"),
    )
    return agg.reset_index()


def aggregate_installments_table(inst: pd.DataFrame) -> pd.DataFrame:
    """Aggregate installment payment timeliness and underpayment velocity per SK_ID_CURR."""
    d = inst.copy()
    d["DAYS_LATE"] = np.maximum(0.0, d["DAYS_ENTRY_PAYMENT"] - d["DAYS_INSTALMENT"])
    d["AMT_DIFF"] = d["AMT_INSTALMENT"] - d["AMT_PAYMENT"]
    d["UNDERPAID_FLAG"] = (d["AMT_DIFF"] > 1.0).astype(np.int8)
    agg = d.groupby("SK_ID_CURR").agg(
        INST_COUNT=("SK_ID_PREV", "count"),
        INST_DAYS_LATE_MEAN=("DAYS_LATE", "mean"),
        INST_DAYS_LATE_MAX=("DAYS_LATE", "max"),
        INST_UNDERPAID_RATE=("UNDERPAID_FLAG", "mean"),
        INST_AMT_DIFF_SUM=("AMT_DIFF", "sum"),
    )
    return agg.reset_index()


def add_peer_group_graph_features(
    train_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    group_cols: Tuple[str, ...] = ("NAME_EDUCATION_TYPE", "ORGANIZATION_TYPE"),
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Target-free longitudinal/cohort normalization comparing applicants against peer clusters."""
    present = [c for c in group_cols if c in train_df.columns]
    if not present:
        return train_df, test_df

    combined = pd.concat([train_df, test_df], ignore_index=True) if test_df is not None else train_df.copy()
    for num_col in ("AMT_CREDIT", "AMT_INCOME_TOTAL", "PAYMENT_RATE"):
        if num_col not in combined.columns:
            continue
        grp_mean = combined.groupby(present, observed=False)[num_col].transform("mean")
        combined[f"{num_col}_REL_TO_PEER"] = combined[num_col] / (grp_mean + EPS)

    n_tr = len(train_df)
    if test_df is None:
        return combined, None
    return combined.iloc[:n_tr].copy(), combined.iloc[n_tr:].reset_index(drop=True).copy()


def transductive_ext_source_imputation(
    train_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    n_splits: int = 5,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Leakage-free transductive imputation of missing EXT_SOURCE_1/2/3 using non-target features."""
    combined = pd.concat([train_df, test_df], ignore_index=True) if test_df is not None else train_df.copy()
    ext_targets = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in combined.columns]
    num_cols = [
        c for c in combined.select_dtypes(include=[np.number]).columns
        if c not in ("SK_ID_CURR", "TARGET")
    ]

    for target_col in ext_targets:
        miss_mask = combined[target_col].isna()
        if not miss_mask.any():
            continue
        predictors = [c for c in num_cols if c != target_col and not c.startswith("EXT_")]
        other_ext = [c for c in ext_targets if c != target_col]
        feats = predictors + other_ext
        if not feats:
            continue

        obs_idx = combined.index[~miss_mask].to_numpy()
        miss_idx = combined.index[miss_mask].to_numpy()
        if len(obs_idx) < 50:
            continue

        x_obs = combined.loc[obs_idx, feats]
        y_obs = combined.loc[obs_idx, target_col].to_numpy(dtype=float)
        x_miss = combined.loc[miss_idx, feats]

        preds_miss = np.zeros(len(miss_idx), dtype=float)
        kf = KFold(n_splits=min(n_splits, len(obs_idx) // 10), shuffle=True, random_state=seed)
        for tr_i, _ in kf.split(x_obs):
            reg = HistGradientBoostingRegressor(max_depth=4, max_iter=80, learning_rate=0.06, random_state=seed)
            reg.fit(x_obs.iloc[tr_i], y_obs[tr_i])
            preds_miss += reg.predict(x_miss) / kf.get_n_splits()

        combined[f"{target_col}_IMPUTED"] = combined[target_col].copy()
        combined.loc[miss_idx, f"{target_col}_IMPUTED"] = np.clip(preds_miss, 0.0, 1.0)

    n_tr = len(train_df)
    if test_df is None:
        return combined, None
    return combined.iloc[:n_tr].copy(), combined.iloc[n_tr:].reset_index(drop=True).copy()


def compute_psi_drift_report(
    train_df: pd.DataFrame, test_df: pd.DataFrame, numeric_cols: List[str], n_bins: int = 10
) -> pd.DataFrame:
    """Compute Population Stability Index (PSI) between train and test feature distributions."""
    records: List[Dict[str, float | str]] = []
    for col in numeric_cols:
        tr = train_df[col].dropna().to_numpy(dtype=float)
        te = test_df[col].dropna().to_numpy(dtype=float)
        if len(tr) < 20 or len(te) < 20:
            continue
        quantiles = np.unique(np.quantile(tr, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(quantiles) < 3:
            continue
        tr_cnt, _ = np.histogram(tr, bins=quantiles)
        te_cnt, _ = np.histogram(te, bins=quantiles)
        tr_p = np.clip(tr_cnt / max(tr_cnt.sum(), 1), 1e-6, None)
        te_p = np.clip(te_cnt / max(te_cnt.sum(), 1), 1e-6, None)
        psi = float(np.sum((te_p - tr_p) * np.log(te_p / tr_p)))
        records.append({"feature": col, "psi": psi, "drift_flag": "HIGH" if psi > 0.25 else ("MODERATE" if psi > 0.10 else "LOW")})
    return pd.DataFrame(records).sort_values("psi", ascending=False)
