# 02. Predictive Retention Strategy: Maximizing Telecom ARPU Through Machine Learning

Final business strategy capstone for **University of Tokyo GCI World 2026**.

## Executive Results

* **Validated Churn Model:** Stratified cross-validation **XGBoost** classifier achieving **0.6950 ROC-AUC**.
* **Primary Churn Drivers:** Equipment age (`eqpdays`), monthly revenue (`rev_Mean` / ARPU), minutes-of-use trajectory (`mou_Mean`), and customer service friction (customer-care calls, dropped calls, overage fees).
* **Quantified ROI Campaign:** Projects positive annual net profit using a targeted **`$50` handset subsidy** offered exclusively to high-risk, high-ARPU subscribers whose expected retained revenue exceeds subsidy plus contact costs.

## Quick Run

```bash
python3 02_telecom_arpu_retention/src/xgboost_churn_and_roi.py --demo-synthetic --out-dir results/telecom
```
