# University of Tokyo GCI World 2026 — Applied Machine Learning Portfolio

A complete, reproducible portfolio covering both major deliverables from the **University of Tokyo Matsuo–Iwasawa Lab Global Consumer Intelligence (GCI World 2026 September)** program:

| Project | Task & Business Scope | Headline Result | Core Engineering Stack |
|---|---|---|---|
| **[01. Home Credit Default Risk](./01_home_credit_default_risk/)** | Large-scale imbalanced credit underwriting across 7 relational tables | **Rank #369 / 9,001 (Top 4.1%)** Public LB · **0.77431** 10-Fold Stratified OOF ROC-AUC | 360+ features (actuarial amortization, longitudinal client graph links, transductive `EXT_SOURCE` imputation, PSI drift checks) + 10-fold LightGBM-GOSS, LightGBM-HighBin, CatBoost & XGBoost master stack |
| **[02. Telecom ARPU Retention Strategy](./02_telecom_arpu_retention/)** | End-to-end churn prediction & quantified campaign ROI proposal | **0.6950 ROC-AUC** XGBoost churn model + `$50` handset subsidy profit model | Equipment age, ARPU, usage & service-friction features, 10-decile lift analysis, expected net profit optimization & executive charts |

## Quick Verification (Zero External Data Needed)

Both pipelines include a built-in `--demo-synthetic` mode so reviewers can run the entire feature engineering, cross-validation, stacking, ROI optimization, and plotting workflows immediately without downloading raw competition CSVs:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Run Home Credit feature engineering + multi-model CV stacker demo
python3 01_home_credit_default_risk/src/train_master_stack.py --demo-synthetic --out-dir results/home_credit

# 2. Run Telecom ARPU churn modeling + $50 handset subsidy ROI simulator
python3 02_telecom_arpu_retention/src/xgboost_churn_and_roi.py --demo-synthetic --out-dir results/telecom
```

## Author

**Sina (Karim) Mehrabi** — PhD Candidate (ETSIAE-UPM) · Machine Learning & Computational Engineering  
ORCID: [0009-0000-2704-0465](https://orcid.org/0009-0000-2704-0465) · GitHub: [@karimmehrabi1990-dot](https://github.com/karimmehrabi1990-dot)
