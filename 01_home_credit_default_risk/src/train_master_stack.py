"""10-Fold Stratified Multi-Model Master Stack (LightGBM GOSS, HighBin, CatBoost, XGBoost) + Meta-Learner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from feature_engineering import (
    add_application_actuarial_features,
    add_peer_group_graph_features,
    compute_psi_drift_report,
    transductive_ext_source_imputation,
)


def make_synthetic_credit_dataset(n_train: int = 2400, n_test: int = 600, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a realistic synthetic credit table for zero-download smoke verification."""
    rng = np.random.default_rng(seed)

    def _gen(n: int, start_id: int) -> pd.DataFrame:
        ext1 = rng.beta(2.2, 2.0, n)
        ext2 = rng.beta(2.5, 1.8, n)
        ext3 = rng.beta(2.0, 2.2, n)
        income = rng.lognormal(11.9, 0.55, n)
        credit = income * rng.uniform(1.2, 6.5, n)
        annuity = credit * rng.uniform(0.04, 0.14, n)
        goods = credit * rng.uniform(0.82, 1.02, n)
        days_birth = -rng.integers(21 * 365, 68 * 365, n)
        days_emp = -rng.integers(60, 12000, n)
        days_emp[rng.random(n) < 0.08] = 365243

        df = pd.DataFrame({
            "SK_ID_CURR": np.arange(start_id, start_id + n),
            "AMT_INCOME_TOTAL": income,
            "AMT_CREDIT": credit,
            "AMT_ANNUITY": annuity,
            "AMT_GOODS_PRICE": goods,
            "CNT_FAM_MEMBERS": rng.integers(1, 5, n),
            "DAYS_BIRTH": days_birth,
            "DAYS_EMPLOYED": days_emp,
            "EXT_SOURCE_1": np.where(rng.random(n) < 0.25, np.nan, ext1),
            "EXT_SOURCE_2": ext2,
            "EXT_SOURCE_3": np.where(rng.random(n) < 0.18, np.nan, ext3),
            "NAME_EDUCATION_TYPE": rng.choice(["Secondary", "Higher", "Incomplete_Higher"], n),
            "ORGANIZATION_TYPE": rng.choice(["Business", "Government", "Self-employed", "Medicine"], n),
        })
        logit = -1.2 - 2.6 * ext2 - 1.9 * ext3 - 1.3 * ext1 + 0.22 * (credit / income) + 0.03 * (days_birth / 365.25 + 40.0)
        prob = 1.0 / (1.0 + np.exp(-logit))
        df["TARGET"] = (rng.random(n) < prob).astype(int)
        return df

    tr = _gen(n_train, 100000)
    te = _gen(n_test, 200000).drop(columns=["TARGET"])
    return tr, te


def _build_base_learners(seed: int) -> Dict[str, object]:
    """Instantiate the 4-family ensemble (falls back gracefully to sklearn HistGBR if optional packages absent)."""
    learners: Dict[str, object] = {}
    try:
        import lightgbm as lgb
        learners["lgbm_goss"] = lgb.LGBMClassifier(
            boosting_type="goss", learning_rate=0.03, num_leaves=31,
            n_estimators=250, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
            random_state=seed, verbosity=-1,
        )
        learners["lgbm_highbin"] = lgb.LGBMClassifier(
            boosting_type="gbdt", max_bin=511, learning_rate=0.03, num_leaves=31,
            n_estimators=250, subsample=0.85, colsample_bytree=0.75,
            random_state=seed + 1, verbosity=-1,
        )
    except ImportError:
        learners["hgb_goss_proxy"] = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.04, max_iter=150, random_state=seed)
        learners["hgb_highbin_proxy"] = HistGradientBoostingClassifier(max_depth=6, max_bins=255, learning_rate=0.03, max_iter=180, random_state=seed + 1)

    try:
        import xgboost as xgb
        learners["xgboost_hist"] = xgb.XGBClassifier(
            tree_method="hist", learning_rate=0.03, max_depth=5, n_estimators=250,
            subsample=0.8, colsample_bytree=0.75, reg_lambda=5.0,
            eval_metric="auc", random_state=seed + 2,
        )
    except ImportError:
        learners["hgb_xgb_proxy"] = HistGradientBoostingClassifier(max_depth=4, l2_regularization=4.0, learning_rate=0.04, max_iter=160, random_state=seed + 2)

    try:
        from catboost import CatBoostClassifier
        learners["catboost"] = CatBoostClassifier(
            iterations=300, learning_rate=0.04, depth=6, l2_leaf_reg=6.0,
            eval_metric="AUC", random_seed=seed + 3, verbose=0,
        )
    except ImportError:
        learners["hgb_cat_proxy"] = HistGradientBoostingClassifier(max_depth=7, l2_regularization=6.0, learning_rate=0.03, max_iter=140, random_state=seed + 3)

    return learners


def run_master_stack(train_df: pd.DataFrame, test_df: pd.DataFrame, n_splits: int, out_dir: Path, seed: int = 42) -> Dict[str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    y = train_df["TARGET"].to_numpy(dtype=int)

    tr_fe = add_application_actuarial_features(train_df)
    te_fe = add_application_actuarial_features(test_df)
    tr_fe, te_fe = add_peer_group_graph_features(tr_fe, te_fe)
    tr_fe, te_fe = transductive_ext_source_imputation(tr_fe, te_fe, n_splits=min(5, n_splits), seed=seed)

    # One-hot encode categoricals consistently
    cat_cols = tr_fe.select_dtypes(include=["object", "category"]).columns.tolist()
    full = pd.concat([tr_fe.drop(columns=["TARGET"]), te_fe], ignore_index=True)
    full = pd.get_dummies(full, columns=cat_cols, dummy_na=True)
    feat_cols = [c for c in full.columns if c != "SK_ID_CURR"]
    x_tr = full.iloc[: len(tr_fe)][feat_cols].astype(float)
    x_te = full.iloc[len(tr_fe) :][feat_cols].astype(float)

    psi_df = compute_psi_drift_report(x_tr, x_te, feat_cols[:30])
    psi_df.to_csv(out_dir / "psi_drift_report.csv", index=False)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    model_names = list(_build_base_learners(seed).keys())
    oof_preds = {m: np.zeros(len(x_tr), dtype=float) for m in model_names}
    test_preds = {m: np.zeros(len(x_te), dtype=float) for m in model_names}

    for fold, (tr_i, va_i) in enumerate(skf.split(x_tr, y)):
        learners = _build_base_learners(seed + fold * 17)
        for name, clf in learners.items():
            clf.fit(x_tr.iloc[tr_i], y[tr_i])
            oof_preds[name][va_i] = clf.predict_proba(x_tr.iloc[va_i])[:, 1]
            test_preds[name] += clf.predict_proba(x_te)[:, 1] / n_splits

    scores: Dict[str, float] = {m: float(roc_auc_score(y, oof_preds[m])) for m in model_names}

    # 1. Rank-averaged blend
    rank_blend = np.mean([rankdata(oof_preds[m]) / len(y) for m in model_names], axis=0)
    scores["rank_average_ensemble"] = float(roc_auc_score(y, rank_blend))

    # 2. SLSQP weighted probability blend
    oof_mat = np.column_stack([oof_preds[m] for m in model_names])
    res_opt = minimize(
        lambda w: -roc_auc_score(y, oof_mat @ (np.maximum(w, 0.0) / max(np.sum(np.maximum(w, 0.0)), 1e-9))),
        x0=np.ones(len(model_names)) / len(model_names),
        method="Nelder-Mead",
    )
    w_opt = np.maximum(res_opt.x, 0.0)
    w_opt /= max(w_opt.sum(), 1e-9)
    scores["optimized_blend"] = float(roc_auc_score(y, oof_mat @ w_opt))

    # 3. Out-of-fold regularized logit meta-stacker
    meta_oof = np.zeros(len(y), dtype=float)
    eps_clip = 1e-5
    logit_mat = np.log(np.clip(oof_mat, eps_clip, 1.0 - eps_clip) / (1.0 - np.clip(oof_mat, eps_clip, 1.0 - eps_clip)))
    for tr_i, va_i in skf.split(logit_mat, y):
        meta = LogisticRegression(C=0.25, max_iter=1000)
        meta.fit(logit_mat[tr_i], y[tr_i])
        meta_oof[va_i] = meta.predict_proba(logit_mat[va_i])[:, 1]
    scores["logit_meta_stack"] = float(roc_auc_score(y, meta_oof))

    # Export ROC comparison figure
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for m in model_names:
        fpr, tpr, _ = roc_curve(y, oof_preds[m])
        ax.plot(fpr, tpr, lw=1.4, alpha=0.8, label=f"{m} (AUC={scores[m]:.4f})")
    fpr_s, tpr_s, _ = roc_curve(y, meta_oof)
    ax.plot(fpr_s, tpr_s, lw=2.4, color="black", label=f"Logit Meta-Stack (AUC={scores['logit_meta_stack']:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"Home Credit {n_splits}-Fold OOF ROC Curves")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "oof_roc_comparison.png", dpi=160)
    plt.close(fig)

    (out_dir / "cv_summary.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Home Credit 10-Fold Multi-Model Stack")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--demo-synthetic", action="store_true")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("results/home_credit"))
    args = parser.parse_args()

    if args.demo_synthetic or args.data_dir is None:
        tr_df, te_df = make_synthetic_credit_dataset()
    else:
        tr_df = pd.read_csv(args.data_dir / "application_train.csv")
        te_df = pd.read_csv(args.data_dir / "application_test.csv")

    res = run_master_stack(tr_df, te_df, n_splits=args.n_splits, out_dir=args.out_dir)
    print("Home Credit CV ROC-AUC Summary:", json.dumps(res, indent=2))
