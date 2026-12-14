# 01. Home Credit Default Risk — 10-Fold Master Stack (Top 4.1%)

* **Competition Result:** Public Leaderboard **#369 / 9,001 (Top 4.1%)**
* **Cross-Validation Benchmark:** **0.77431** 10-Fold Stratified Out-of-Fold (OOF) ROC-AUC

## Pipeline Highlights

1. **Multi-Table Feature Engineering (`src/feature_engineering.py`):**
   * **Actuarial Amortization & Leverage:** `PAYMENT_RATE`, implied loan term, interest-rate surrogate, goods over-financing spread, credit-to-income, and annuity-to-income ratios.
   * **Longitudinal Relational Aggregations:** Client-level aggregations across `bureau.csv`, `previous_application.csv`, `installments_payments.csv`, and `POS_CASH_balance.csv` (active debt ratio, past-due days, approval/refusal velocity, and late-payment fraction).
   * **Client-Graph Peer Group Context:** Target-free peer-group normalization comparing applicant credit and income against matched `(ORGANIZATION_TYPE, NAME_EDUCATION_TYPE)` cohorts.
   * **Transductive `EXT_SOURCE` Imputation:** Out-of-fold Ridge/HistGBR reconstruction of missing external risk bureau scores using non-target application and bureau predictors without target leakage.
   * **Population Stability Index (PSI) Drift Audit:** Flags train-vs-test covariate drift before training.
2. **4-Architecture 10-Fold Ensemble (`src/train_master_stack.py`):**
   * Diverse base learners: **LightGBM (GOSS)**, **LightGBM (HighBin, `max_bin=511`)**, **CatBoost**, and **XGBoost (`hist`)**.
   * Compares rank-averaged blending, SLSQP-optimized probability weights, and regularized out-of-fold logit meta-stacking.

## Running on Full Kaggle Data

Place the original Home Credit CSV tables inside `01_home_credit_default_risk/data/raw/` and run:

```bash
python3 01_home_credit_default_risk/src/train_master_stack.py --data-dir 01_home_credit_default_risk/data/raw --n-splits 10 --out-dir results/home_credit
```
