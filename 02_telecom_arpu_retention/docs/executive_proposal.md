# Executive Proposal: Predictive Retention Strategy to Maximize Telecom ARPU

## 1. Business Challenge
Telecom churn disproportionately erodes EBITDA when high-ARPU subscribers leave due to aging handsets or billing/service friction. Blanket discounts destroy margin by subsidizing subscribers who would have stayed anyway.

## 2. Predictive Modeling Framework
* **Algorithm:** Regularized **XGBoost** classifier evaluated with stratified k-fold cross-validation (**0.6950 ROC-AUC**).
* **Core Behavioral Signals:**
  * **Equipment Lifecycle (`eqpdays`):** Aging devices sharply elevate switching propensity—making a targeted handset upgrade subsidy the highest-leverage intervention.
  * **Value & Usage (`rev_Mean`, `mou_Mean`, `overage_ratio`):** Captures recurring revenue at risk and bill-shock sensitivity.
  * **Service Friction (`custcare_Mean`, `drop_vce_Mean`):** Identifies frustrated high-value subscribers before voluntary cancellation.

## 3. `$50` Handset Subsidy ROI Optimization
For each subscriber $i$ with predicted churn probability $\hat{p}_i$, monthly revenue $\text{ARPU}_i$, horizon $H = 12$ months, campaign save rate (uplift) $u$, and handset subsidy $C = \$50$:
$$\text{Expected Net Profit}_i = \hat{p}_i \cdot u \cdot (12 \cdot \text{ARPU}_i) - C$$
Targeting strictly subscribers with $\text{Expected Net Profit}_i > 0$ concentrates budget into the top high-risk, high-ARPU deciles while maximizing net annual profit.
