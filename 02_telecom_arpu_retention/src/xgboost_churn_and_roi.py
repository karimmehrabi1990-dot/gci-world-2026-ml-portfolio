"""Telecom ARPU Predictive Retention Strategy: XGBoost Churn Model, Decile Lift & $50 Handset Subsidy ROI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def make_synthetic_telecom_dataset(n_samples: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Synthetic telecom subscriber table reflecting equipment age, ARPU, usage, and service friction."""
    rng = np.random.default_rng(seed)
    eqpdays = rng.gamma(shape=2.4, scale=180.0, size=n_samples)
    months = rng.integers(3, 60, size=n_samples)
    rev_mean = rng.lognormal(mean=4.05, sigma=0.48, size=n_samples)
    mou_mean = rng.gamma(shape=2.0, scale=220.0, size=n_samples)
    overage_mean = np.maximum(0.0, rng.normal(0.12, 0.14, size=n_samples) * rev_mean)
    custcare_mean = rng.poisson(lam=1.8, size=n_samples).astype(float)
    drop_vce_mean = rng.gamma(shape=1.6, scale=3.5, size=n_samples)
    change_mou = rng.normal(-15.0, 90.0, size=n_samples)

    logit = (
        -1.95
        + 0.0022 * eqpdays
        - 0.015 * months
        + 0.12 * custcare_mean
        + 0.055 * drop_vce_mean
        - 0.0025 * change_mou
        + 0.9 * (overage_mean / (rev_mean + 1e-3))
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n_samples) < prob).astype(int)

    return pd.DataFrame({
        "eqpdays": eqpdays,
        "months": months,
        "rev_Mean": rev_mean,
        "mou_Mean": mou_mean,
        "overage_Mean": overage_mean,
        "custcare_Mean": custcare_mean,
        "drop_vce_Mean": drop_vce_mean,
        "change_mou": change_mou,
        "churn": churn,
    })


def engineer_telecom_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    eps = 1e-6
    out["eqp_to_tenure_ratio"] = out["eqpdays"] / (out["months"] * 30.0 + 1.0)
    out["overage_share"] = out["overage_Mean"] / (out["rev_Mean"] + eps)
    out["rev_per_minute"] = out["rev_Mean"] / (out["mou_Mean"] + 1.0)
    out["service_friction_index"] = out["custcare_Mean"] + 0.5 * out["drop_vce_Mean"]
    out["usage_drop_flag"] = (out["change_mou"] < -50.0).astype(np.int8)
    out["aging_handset_flag"] = (out["eqpdays"] > 365.0).astype(np.int8)
    return out


def train_churn_cv(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> Tuple[np.ndarray, float]:
    fe = engineer_telecom_features(df)
    y = fe["churn"].to_numpy(dtype=int)
    feat_cols = [c for c in fe.columns if c != "churn"]
    x = fe[feat_cols].astype(float)

    oof = np.zeros(len(x), dtype=float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (tr_i, va_i) in enumerate(skf.split(x, y)):
        try:
            import xgboost as xgb
            clf = xgb.XGBClassifier(
                tree_method="hist", max_depth=4, learning_rate=0.04, n_estimators=220,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                eval_metric="auc", random_state=seed + fold,
            )
        except ImportError:
            clf = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.04, max_iter=150, l2_regularization=5.0, random_state=seed + fold)
        clf.fit(x.iloc[tr_i], y[tr_i])
        oof[va_i] = clf.predict_proba(x.iloc[va_i])[:, 1]

    return oof, float(roc_auc_score(y, oof))


def simulate_handset_subsidy_roi(
    df: pd.DataFrame,
    churn_prob: np.ndarray,
    subsidy_usd: float = 50.0,
    retention_uplift: float = 0.30,
    horizon_months: float = 12.0,
    gross_margin: float = 0.70,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Evaluate expected annual net profit from a targeted $50 handset subsidy campaign."""
    scored = pd.DataFrame({
        "churn_prob": churn_prob,
        "monthly_arpu": df["rev_Mean"].to_numpy(dtype=float),
        "actual_churn": df["churn"].to_numpy(dtype=int),
    })
    scored["annual_margin_at_risk"] = scored["churn_prob"] * scored["monthly_arpu"] * horizon_months * gross_margin
    scored["expected_net_profit"] = scored["annual_margin_at_risk"] * retention_uplift - subsidy_usd
    scored["target_campaign"] = scored["expected_net_profit"] > 0.0
    scored["risk_decile"] = pd.qcut(scored["churn_prob"].rank(method="first"), 10, labels=list(range(1, 11)))

    decile_table = (
        scored.groupby("risk_decile", observed=False)
        .agg(
            subscribers=("churn_prob", "size"),
            avg_pred_churn=("churn_prob", "mean"),
            actual_churn_rate=("actual_churn", "mean"),
            avg_monthly_arpu=("monthly_arpu", "mean"),
            targeted_count=("target_campaign", "sum"),
            projected_net_profit_usd=("expected_net_profit", lambda s: float(s[s > 0].sum())),
        )
        .sort_index(ascending=False)
    )

    targeted = scored[scored["target_campaign"]]
    total_cost = float(len(targeted) * subsidy_usd)
    total_net_profit = float(targeted["expected_net_profit"].sum())
    summary = {
        "n_subscribers": int(len(scored)),
        "targeted_subscribers": int(len(targeted)),
        "subsidy_usd": subsidy_usd,
        "retention_uplift": retention_uplift,
        "total_campaign_cost_usd": total_cost,
        "projected_annual_net_profit_usd": total_net_profit,
        "campaign_roi_pct": (100.0 * total_net_profit / total_cost) if total_cost > 0 else 0.0,
    }
    return decile_table, summary


def run_pipeline(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    oof, auc = train_churn_cv(df)
    decile_tbl, roi_summary = simulate_handset_subsidy_roi(df, oof, subsidy_usd=50.0)
    roi_summary["cv_roc_auc"] = auc

    decile_tbl.to_csv(out_dir / "churn_decile_roi.csv")
    (out_dir / "roi_summary.json").write_text(json.dumps(roi_summary, indent=2), encoding="utf-8")

    # Executive 2-panel chart: Churn Rate by Decile + Projected Net Profit ($50 Subsidy)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    decs = [str(d) for d in decile_tbl.index]
    ax1.bar(decs, decile_tbl["actual_churn_rate"] * 100.0, color="#1d3557", alpha=0.85)
    ax1.set_title(f"Actual Churn Rate by Risk Decile (AUC={auc:.4f})")
    ax1.set_xlabel("Risk Decile (10 = Highest Risk)")
    ax1.set_ylabel("Churn Rate (%)")
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(decs, decile_tbl["projected_net_profit_usd"] / 1000.0, color="#2a9d8f", alpha=0.85)
    ax2.set_title("Projected Annual Net Profit ($50 Handset Subsidy)")
    ax2.set_xlabel("Risk Decile (10 = Highest Risk)")
    ax2.set_ylabel("Net Profit ($ Thousands)")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "telecom_retention_executive_chart.png", dpi=160)
    plt.close(fig)
    print("Telecom ARPU Retention Summary:", json.dumps(roi_summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Telecom ARPU Churn & $50 Handset Subsidy ROI Pipeline")
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--demo-synthetic", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("results/telecom"))
    args = parser.parse_args()

    data_df = make_synthetic_telecom_dataset() if (args.demo_synthetic or args.csv is None) else pd.read_csv(args.csv)
    run_pipeline(data_df, args.out_dir)
