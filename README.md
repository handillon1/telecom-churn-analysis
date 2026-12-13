# Telecom Customer Churn Analysis

End-to-end machine learning project predicting customer churn for a telecommunications company. Uses the IBM Telco Customer Churn dataset to identify high-risk customers and the behavioral and contractual factors that drive attrition. Combines exploratory data analysis, feature engineering, a comparison of three model types (Logistic Regression, Random Forest, XGBoost) interpreted with SHAP, and a Tableau dashboard that ranks every customer by churn risk.

## TL;DR

- Predicted churn for **7,032** telecom customers; a threshold-tuned Logistic Regression catches **76% of customers who churn**, so the retention team can reach them first.
- New customers on month-to-month contracts (an engineered `HighRisk` flag) are **27% of customers but 53% of churners**, churning at **51.9% vs 17.1%** for everyone else.
- Contract length is the clearest lever: **42.7%** churn on month-to-month vs **2.8%** on two-year contracts.
- Customers the model puts in the **High** risk tier actually churned at **71.5%**, vs **10.2%** in the Low tier.

![Churn rate by customer segment](figures/churn_by_segment.png)

## Business Problem

Customer churn is one of the most expensive problems in subscription businesses, and keeping an existing customer is usually far cheaper than winning a new one. The goal of this project is twofold:

1. **Predict** which customers are most likely to churn so the retention team can intervene proactively.
2. **Explain** *why* customers churn so the business can address root causes through pricing, contract design, and customer experience changes.

## Dataset

- **Source:** IBM Telco Customer Churn (publicly available on Kaggle): 7,043 customers, 21 columns
- **Rows used:** 7,032 customers (11 brand-new customers with a blank `TotalCharges` dropped)
- **Target:** `Churn` (binary, 26.6% positive class)
- **Features:** 24 model features covering demographics, account information (tenure, contract type, payment method, charges), service subscriptions (phone, internet, streaming, security add-ons), and the engineered `HighRisk` flag

## Project Structure

```
telecom-churn-analysis/
├── data/
│   ├── telco_customer_churn.csv       # raw dataset
│   ├── clean_telco_df.csv             # cleaned + encoded dataset (incl. HighRisk)
│   └── churn_dashboard_data.csv       # every customer's churn probability + risk tier, for Tableau
├── dashboard/
│   └── telco_churn_dashboard.twbx     # packaged Tableau workbook (data included)
├── figures/                           # charts used in this README
├── notebooks/
│   ├── 01_data_cleaning.ipynb         # type fixes, encoding, missing values, HighRisk feature
│   ├── 02_eda.ipynb                   # churn by segment, risk-factor combinations, correlations
│   └── 03_modeling.ipynb              # model training, tuning, thresholds, SHAP, dashboard scoring
├── requirements.txt
├── LICENSE
└── README.md
```

## Methodology

### 1. Data Cleaning (`01_data_cleaning.ipynb`)
- Kept `customerID` as an identifier for the dashboard (excluded from model features).
- Converted `TotalCharges` to numeric and dropped the 11 rows where it was blank.
- Collapsed "No internet service" / "No phone service" into "No" for the add-on service columns.
- One-hot encoded `Contract`, `InternetService`, and `PaymentMethod`, dropping one level as the baseline (month-to-month, DSL, and bank transfer).
- Mapped the remaining Yes/No columns to 1/0.
- Engineered a `HighRisk` flag: tenure under 12 months **and** a month-to-month contract.

### 2. Exploratory Data Analysis (`02_eda.ipynb`)
Churn rate by segment:

| Segment | Churn Rate |
|---|---|
| Month-to-month contract | 42.7% |
| One-year contract | 11.3% |
| Two-year contract | 2.8% |
| Fiber optic internet | 41.9% |
| DSL / no internet | 14.5% |
| Pays via electronic check | 45.3% |
| Other payment methods | 17.1% |
| Senior citizens | 41.7% |
| Non-senior | 23.7% |

- **Churn happens early:** churners had a median tenure of 10 months vs 38 for customers who stayed, and 53.5% of churners left in their first year.
- **Risk factors stack:** customers with both fiber and electronic-check payment churn at 53.2%, vs 11.1% for customers with neither.
- **`HighRisk` segment:** 51.9% churn vs 17.1% for everyone else; it holds 53% of all churners in 27% of customers.

### 3. Modeling (`03_modeling.ipynb`)
- 80/20 stratified train/test split (`random_state=42`), 24 features.
- Logistic Regression wrapped in a pipeline with `StandardScaler`, so scaling is always applied consistently.
- Compared Logistic Regression, Random Forest, and XGBoost (default and tuned), then swept decision thresholds from 0.20 to 0.50.
- Used SHAP on the tuned XGBoost model to explain which features drive predictions.
- Scored every customer for the dashboard with 5-fold cross-validated Logistic Regression, so each score comes from a model that never saw that customer in training. Customers are grouped into Low (< 0.3), Medium (0.3–0.6), and High (≥ 0.6) risk tiers.

## Results

| Model | Accuracy | ROC-AUC | Recall (churn) | Precision (churn) |
|---|---|---|---|---|
| Logistic Regression | 0.788 | 0.833 | 0.527 | 0.619 |
| **Logistic Regression (threshold = 0.3)** | 0.743 | 0.833 | **0.762** | 0.512 |
| Random Forest (default) | 0.787 | 0.818 | 0.516 | 0.621 |
| Random Forest (tuned) | **0.795** | **0.838** | 0.489 | **0.651** |
| XGBoost (default) | 0.764 | 0.816 | 0.495 | 0.564 |
| XGBoost (tuned) | 0.788 | 0.835 | 0.529 | 0.619 |
| XGBoost (tuned, threshold = 0.3) | 0.745 | 0.835 | 0.773 | 0.513 |

- **Tuned Random Forest** ranks customers best (0.838 ROC-AUC), but all models land within 0.816–0.838.
- For retention, where missing a churner costs more than an extra offer, the **threshold-tuned Logistic Regression** is the recommended model: it catches **76% of churners** with 51% precision, and its coefficients are easy to explain. Tuned XGBoost at the same threshold performs about the same (77% / 51%), so the more complex model adds nothing.
- `HighRisk` doesn't improve accuracy (Logistic Regression ROC-AUC is 0.836 without it, 0.833 with it), because the models already combine tenure and contract type on their own. Its value is as a simple rule a retention team can apply without a model.

![ROC curve comparison](figures/roc_comparison.png)

### Top Drivers of Churn (SHAP, tuned XGBoost)
1. **Two-year contract** (strongly lowers risk)
2. **Tenure** (longer-tenured customers are less likely to churn)
3. **Fiber optic internet** (raises risk)
4. **One-year contract** (lowers risk)
5. **`HighRisk` flag** (raises risk)
6. **Monthly charges** (higher bills raise risk)
7. **Electronic check** payment (raises risk)

![SHAP summary plot](figures/shap_summary.png)

## Business Recommendations
- **Prioritize outreach by risk tier.** The 1,020 High-tier customers actually churned at 71.5%; High and Medium tiers together hold 76% of churners in 37% of the customer base.
- **Lock in new customers early.** The `HighRisk` segment churns at 52%. Offer first-year contract incentives or onboarding programs in months 1–12.
- **Investigate fiber.** Fiber customers churn at nearly 3x the rate of other internet users, likely a quality, pricing, or expectation issue rather than a service-mix issue.
- **Migrate electronic-check payers** to autopay. The 45% churn rate among electronic-check customers points to either billing friction or a self-selection effect worth investigating.
- **Senior citizens** churn at 1.8x the rate of younger customers; investigate accessibility and the customer-service experience.

## How to Reproduce

```bash
# clone the repo
git clone https://github.com/handillon1/telecom-churn-analysis.git
cd telecom-churn-analysis

# create a virtual environment (optional but recommended)
python -m venv venv
venv\Scripts\activate           # Windows
# source venv/bin/activate      # macOS / Linux

# install dependencies
pip install -r requirements.txt

# launch Jupyter and run the notebooks in order: 01 → 02 → 03
jupyter notebook
```

## Tech Stack
- **Python 3.10+**
- **pandas / numpy**: data wrangling
- **matplotlib / seaborn**: visualization
- **scikit-learn**: Logistic Regression, Random Forest, pipelines, cross-validation, metrics
- **xgboost**: gradient boosting
- **shap**: model interpretability
- **Tableau Public**: dashboard

## Dashboard Preview

![Tableau churn dashboard](figures/dashboard.png)

Interactive version: **[Tableau Public →](https://public.tableau.com/app/profile/dillon.han3625/viz/ChurnDashboard_17776804274370/TelecoChurnDashboard)**

The packaged workbook is in [`dashboard/telco_churn_dashboard.twbx`](dashboard/telco_churn_dashboard.twbx) and opens in Tableau Public or Tableau Desktop. Every dropdown filters the whole dashboard; set the tenure and monthly-charge sliders to 0 to include all customers.

## Author
**Dillon Han**
[GitHub](https://github.com/handillon1) · [LinkedIn](https://www.linkedin.com/in/dillon-han-a640a0337/)

## License
This project is released under the MIT License. See [LICENSE](LICENSE) for details.
