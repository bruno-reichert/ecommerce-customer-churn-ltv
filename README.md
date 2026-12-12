# 📦 E-Commerce Customer Churn, RFM Segmentation & LTV Analytics
### End-to-End Retention Analytics, Out-of-Time Rolling Snapshot Modeling & Commercial Simulation on Brazilian Marketplace Data (Olist)

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CI Quality Gate](https://github.com/bruno-reichert/ecommerce-customer-churn-ltv/actions/workflows/ci.yml/badge.svg)](https://github.com/bruno-reichert/ecommerce-customer-churn-ltv/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/Code_License-MIT-yellow.svg)](LICENSE)
[![Data License: CC BY-NC-SA 4.0](https://img.shields.io/badge/Data_License-CC_BY--NC--SA_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

---

## Executive Summary

This project presents an end-to-end commercial retention analysis and predictive modeling framework built on **96,477 delivered orders** from the Brazilian e-commerce marketplace **Olist**.

Because Olist is predominantly a durable-goods marketplace where ~98.8% of customers make only a single purchase within a 6-month window, customer retention is framed as a **leakage-free Out-of-Time Rolling Snapshot** problem: predicting the rare repeat-purchase event (`repurchased_in_window = 1`) over a forward 180-day horizon using historical order, logistics, and review data strictly observed prior to each cutoff date ($T_0$).

**Key Modeling Outcome:** Across all evaluated classifiers, historical transaction and logistics features alone yield modest ranking signal above chance (ROC-AUC 0.5558–0.5852; PR-AUC 0.0165–0.0246 against a 0.0118 prevalence baseline; up to 1.84x lift in the top decile), demonstrating that repeat purchasing in durable marketplace retail is sparse and cannot be strongly predicted from prior order metadata alone.

The study delivers four core analytical pillars:
1. **Operational & Logistics Diagnostics (EDA):** Establishes the *"Logistics Cliff"*—where customer satisfaction drops sharply from >4.1★ to below 2.5★ once deliveries slip past promised SLAs, alongside stark regional transit and freight disparities.
2. **Descriptive RFM Customer Segmentation:** Clusters the 55,525 pre-T0 eligible cohort into 4 behavioral personas, identifying that **At-Risk High Spenders represent 33.0% of customers while accounting for 61.1% (R$ 5.50M) of the R$ 9.01M pre-T0 cohort revenue**.
3. **Out-of-Time Repeat Purchase Modeling:** Benchmarks Logistic Regression, Random Forest, and Tuned XGBoost across rolling snapshots with **non-overlapping outcome windows** (training on T0 = 2017-09-01, testing on T0 = 2018-03-01), enforcing strict post-T0 delivery/review censoring and in-pipeline imputation.
4. **Commercial Targeting & Break-Even Scenario Analysis:** Compares Top-10% and Top-20% model targeting against random selection at identical outreach $N$ (capturing 18.4% vs. 10.0% of natural repurchasers in the top decile), showing that a paid voucher campaign would require roughly **5–10x the natural repurchase rate** in incremental conversions to break even.

---

## 🔍 Key Operational & Commercial Findings (EDA)

The strongest commercial insights of this marketplace emerge directly from operational logistics and unit economics, independent of predictive modeling.

<p align="center">
  <img src="ecommerce-customer-churn-ltv/reports/figures/03_delay_vs_review_score.png" width="48%" />
  <img src="ecommerce-customer-churn-ltv/reports/figures/04_regional_logistics_disparities.png" width="48%" />
</p>

### 1. The "Logistics Cliff" (Delivery SLA vs. Satisfaction)
- **Early / On-Time Deliveries:** Orders delivered on or before the promised date maintain strong customer satisfaction (**4.15★ to 4.25★** average review score), with 1-star reviews below 7%.
- **The Breaking Point:** Once an order slips **1 to 3 days past SLA**, average review scores drop sharply and 1-star ratings surge; beyond 7 days late, 1-star ratings dominate customer feedback.

### 2. Regional Logistics Disparities
- **The Southeast Anchor:** Customers in São Paulo (SP) and the Southeast macro-region benefit from local fulfillment proximity, experiencing the fastest average delivery lead times and lowest freight costs.
- **The Northern Logistics Tax:** Customers in the North and Northeast macro-regions endure significantly longer delivery lead times and higher average shipping surcharges per order.

---

## 🧩 Descriptive Customer Segmentation (RFM + K-Means)

To organize customer tiers for CRM and lifecycle analysis, the 55,525 pre-T0 test snapshot customers were segmented using log-transformed **Recency, Frequency, and Monetary (RFM)** metrics.

> *Methodological Note:* These personas are strictly **descriptive and exploratory**. Because personas incorporate customer recency, they are excluded from predictive model feature matrices to prevent circular reasoning.

<p align="center">
  <img src="ecommerce-customer-churn-ltv/reports/figures/09_rfm_customer_personas.png" width="85%" />
</p>

### Descriptive Persona Breakdown (Snapshot 2 Cohort: 55,525 Customers | R$ 9.01M Pre-T0 Cohort Revenue)

| Persona Tier | Customer Count | Customer Share (%) | Avg Recency (Days) | Avg Frequency | Avg Monetary Spend | Cohort Revenue (R$) | Cohort Revenue Share (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lost / Hibernating Shoppers** | 24,853 | 44.8% | 195.4d | 1.00 | R$ 68.64 | R$ 1,705,814.10 | 18.9% |
| **At-Risk High Spenders** | 18,333 | 33.0% | 184.1d | 1.00 | R$ 300.27 | R$ 5,504,857.23 | **61.1%** |
| **Active / Recent Buyers** | 10,716 | 19.3% | 25.3d | 1.00 | R$ 122.60 | R$ 1,313,763.12 | 14.6% |
| **Champions / Loyal VIPs** | 1,623 | 2.9% | 138.9d | 2.11 | R$ 302.04 | R$ 490,210.92 | 5.4% |
| **Cohort Total** | **55,525** | **100.0%** | **157.2d** | **1.03** | **R$ 162.35** | **R$ 9,014,645.37** | **100.0%** |

---

## 🤖 Out-of-Time Predictive Modeling Architecture

### 1. Rolling Temporal Snapshots & Strict T0 Censoring
To evaluate temporal generalization without right-censoring bias or arrival-date recency shifts, the pipeline constructs two rolling snapshots with **non-overlapping outcome windows**:
- **Snapshot 1 (Train / Validation | T0 = 2017-09-01):**
  - *Feature Window:* Orders from 2016-10-03 to 2017-08-31.
  - *Outcome Window:* Repurchases between 2017-09-01 and 2018-02-28 (180 days).
  - *Size:* **21,664 customers** partitioned via stratified 80/20 split into **17,331 Train** (1.63% repurchase) and **4,333 Validation** (1.64% repurchase).
- **Snapshot 2 (Out-of-Time Test | T0 = 2018-03-01):**
  - *Feature Window:* Orders from 2016-10-03 to 2018-03-01.
  - *Outcome Window:* Repurchases between 2018-03-01 and 2018-08-28 (180 days).
  - *Size:* **55,525 customers**, with **653 repeat buyers (1.18% positive class)** and **54,872 non-repurchasers (`is_churned = 1`, 98.82%)**.
- **Point-in-Time Feature Hygiene:** Any order delivery timestamp or customer review created *after* the snapshot's respective T0 is censored to `NaN` (in transit / unreviewed at cutoff). Median imputation, scaling, and top-15 category grouping are encapsulated inside a Scikit-Learn `ColumnTransformer` fitted exclusively on the training partition.

### 2. Evaluation on the Rare Positive Class (`repurchased_in_window = 1`)
Because 98.82% of Snapshot 2 customers do not repurchase within 180 days, classification accuracy at a standard 0.50 cutoff is uninformative (a constant zero predictor achieves 98.82% accuracy). All models are evaluated on ranking, precision-recall against prevalence, probabilistic calibration, and top-decile lift for the rare `1.18%` repeat-buyer class.

---

## 📊 Model Evaluation & Diagnostic Scoreboard

<p align="center">
  <img src="ecommerce-customer-churn-ltv/reports/figures/09_baseline_calibration_curve.png" width="48%" />
  <img src="ecommerce-customer-churn-ltv/reports/figures/10_model_evaluation_dashboard.png" width="48%" />
</p>

### Out-of-Time Test Scoreboard (Snapshot 2: N = 55,525 | Prevalence Baseline = 0.0118)

| Model Pipeline | ROC-AUC | PR-AUC | Prevalence Baseline | Brier Score | Top 10% Gains | Top 10% Lift | Top 20% Gains | Top 20% Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Dummy (Prior Mean)** | 0.5000 | 0.0118 | 0.0118 | 0.0116 | 9.6% | 0.96x | 19.6% | 0.98x |
| **2. Logistic Regression** | **0.5852** | **0.0246** | 0.0118 | 0.1921 | 18.2% | 1.82x | **29.7%** | **1.49x** |
| **3. Random Forest (100 Trees)** | 0.5660 | 0.0181 | 0.0118 | 0.2037 | 16.2% | 1.62x | 29.1% | 1.45x |
| **4. Tuned XGBoost** | 0.5558 | 0.0165 | 0.0118 | 0.1940 | **18.4%** | **1.84x** | 27.1% | 1.36x |

### Key Analytical Observations
- **Modest Signal Above Chance:** Logistic Regression achieves the highest overall ranking score (ROC-AUC `0.5852`, PR-AUC `0.0246`—more than double the `0.0118` prevalence baseline), while Tuned XGBoost captures **18.4% of all repeat buyers in its top 10% slice (1.84x Lift)**.
- **Model Selection for Downstream Explainability:** Although Logistic Regression leads on overall ROC-AUC and PR-AUC, **Tuned XGBoost** is used for Tree-SHAP attribution and the targeting scenario analysis due to its native Tree-SHAP compatibility, near-identical ranking performance, and highest top-decile capture lift (1.84x).
- **Calibration Trade-off:** Training with `class_weight="balanced"` and `scale_pos_weight` stretches predicted probabilities upward to improve rare-class separation, raising Brier scores (`0.1921–0.2037`) relative to the uninformative prior (`0.0116`).
- **Practical Interpretation:** None of the tested architectures predicts repeat purchase strongly from transaction metadata alone. Capturing high-precision repeat intent in durable marketplace goods would require richer behavioral signals (session clickstreams, email engagement, or replenishable product hierarchies).

---

## 🧠 Tree-SHAP Model Attribution (Near-Chance Caveat)

Tree-SHAP values were computed on 2,500 customers from Snapshot 2 to inspect how the Tuned XGBoost model weighs its input features.

> **Interpretability Caveat:** Because the Tuned XGBoost model exhibits modest predictive discrimination (ROC-AUC `0.5558`), these SHAP attributions **describe the internal weighting mechanics of this specific weak model** rather than establishing causal drivers of customer behavior.

<p align="center">
  <img src="ecommerce-customer-churn-ltv/reports/figures/11_shap_summary_beeswarm.png" width="48%" />
  <img src="ecommerce-customer-churn-ltv/reports/figures/12_shap_feature_importance_bar.png" width="48%" />
</p>

### Top 5 Features Weighted by Tuned XGBoost:
1. **Recency Days** (Mean |SHAP|: `0.1308`)
2. **Avg Installments** (Mean |SHAP|: `0.1186`)
3. **Avg Freight Ratio** (Mean |SHAP|: `0.0940`)
4. **Max Delivery Delay** (Mean |SHAP|: `0.0929`)
5. **Total Spend** (Mean |SHAP|: `0.0597`)

---

## 💰 Commercial Targeting & Break-Even Scenario Analysis

To evaluate whether predictive ranking translates into viable marketing economics, this scenario analysis tests **Top-k% model targeting** on held-out Snapshot 2 (N = 55,525) against a **Random-Targeting Baseline at the exact same N**, alongside a conversion break-even assessment.

### Simulation Assumptions & Methodology
- **Observational Baseline vs. Uplift:** The targeting comparison reports **natural repurchasers captured** under each slice without assuming an artificial voucher win-back multiplier.
- **Spend as Revenue Proxy:** The break-even analysis uses **historical average spend per repurchaser (`R$ 162.87`)** as a proxy for future gross order value, **not net contribution margin or profit**.
- **Break-Even Formula:** The minimum incremental conversion rate required for a paid outreach campaign to achieve zero net revenue loss is computed as $\text{Voucher Cost} \div \text{Avg Repurchaser Spend}$.

<p align="center">
  <img src="ecommerce-customer-churn-ltv/reports/figures/15_financial_simulation_roi.png" width="85%" />
</p>

### 1. Targeting Comparison: Model Ranking vs. Random Baseline (R$ 15.00 Voucher)

Across all 55,525 customers in Snapshot 2, there are **653 natural repurchasers (1.18% overall prevalence)**.

| Strategy | Customers Targeted (N) | Campaign Cost (R$) | ML Repurchasers Captured | ML Capture Share (%) | Random Expected Captured | Random Share (%) | Extra vs. Random (Users) | Natural Rate in Slice (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top 10% ML-Targeted** | 5,552 | R$ 83,280.00 | **120** | **18.4%** | 65.3 | 10.0% | **+54.7** | **2.16%** |
| **Top 20% ML-Targeted** | 11,105 | R$ 166,575.00 | **177** | **27.1%** | 130.6 | 20.0% | **+46.4** | **1.59%** |
| **Blanket Outreach (100%)** | 55,525 | R$ 832,875.00 | 653 | 100.0% | 653.0 | 100.0% | 0.0 | 1.18% |

### 2. Break-Even Incremental Conversion Analysis (vs. 1.18% Natural Prevalence)

| Voucher Unit Cost (R$) | Avg Repurchaser Spend (R$) | Break-Even Conversion (%) | Natural Prevalence (%) | Multiple of Natural Rate |
| :---: | :---: | :---: | :---: | :---: |
| **R$ 10.00** | R$ 162.87 | **6.14%** | 1.18% | **5.2x** |
| **R$ 15.00** | R$ 162.87 | **9.21%** | 1.18% | **7.8x** |
| **R$ 20.00** | R$ 162.87 | **12.28%** | 1.18% | **10.4x** |

### 3. Top 10% Targeted Slice Composition by Descriptive Persona (Snapshot 2)

| Persona Tier | Targeted in Top 10% (N) | Share of Top 10% (%) | Natural Repurchasers | Natural Repurchase Rate (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Champions / Loyal VIPs** | 469 | 8.4% | 24 | **5.12%** |
| **Lost / Hibernating Shoppers** | 679 | 12.2% | 14 | 2.06% |
| **Active / Recent Buyers** | 2,934 | 52.8% | 56 | 1.91% |
| **At-Risk High Spenders** | 1,470 | 26.5% | 26 | 1.77% |

**Commercial Takeaway:** A paid voucher would need roughly **5–10x the natural repurchase rate** in incremental conversions to break even. While model ranking raises the natural repurchase rate among targeted users (2.16% in the top 10% vs. 1.18% overall), it does not measure a voucher's causal incremental effect, which requires a randomized A/B test or uplift modeling. Given these economics, lower-cost channels (such as automated email or push notifications) are worth testing experimentally before deploying paid discounts.

---

## ⚠️ Known Limitations

1. **Rare Positive Class & Metric Noise:** The target is defined as repurchasing within 180 days (`repurchased_in_window = 1`). Because only **1.18%** of Snapshot 2 customers repeat buy, ranking and precision-recall metrics across thresholds carry substantial statistical variance.
2. **Snapshot User Overlap & Validation Design:** The 21,664 customers observed in Snapshot 1 (`2017-09-01`) also appear inside the broader Snapshot 2 cohort (`2018-03-01`), and the 80/20 Train/Validation split is stratified randomly within Snapshot 1 rather than separated chronologically.
3. **Revenue Proxy vs. Net Margin:** Break-even and spend figures rely on **historical gross payment spend** as a proxy for future order value rather than gross margin or net profit after fulfillment and COGS.
4. **Associational Ranking vs. Causal Uplift:** The commercial scenario analysis does not estimate the true causal lift of offering a discount voucher; determining whether a voucher alters customer behavior requires a controlled A/B experiment or causal uplift modeling.
5. **Archived Legacy Dashboard:** The Power BI dashboard artifacts stored in `archive/` reflect an earlier project iteration and methodology prior to the rolling snapshot redesign.

---

## 🚀 Quickstart & Pipeline Execution

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/bruno-reichert/ecommerce-customer-churn-ltv.git
cd ecommerce-customer-churn-ltv/ecommerce-customer-churn-ltv

# Create virtual environment and install dependencies (Python 3.13+)
uv sync
```

### 2. Download Raw Olist Data
Download the 7 relational CSV files used by the pipeline and place them into `data/raw/`. See [data/README.md](ecommerce-customer-churn-ltv/data/README.md) for direct browser download links. Alternatively, if you have the Kaggle CLI installed:
```bash
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw/ --unzip
```

### 3. Run the Full End-to-End Analytics Pipeline
Execute all 7 stages sequentially inside the `uv` environment:
```bash
uv run python run_pipeline.py
```

### 4. Run Automated Test Suite & Linter
```bash
# Run isolated unit and anti-leakage test suite
uv run pytest tests/ -v

# Run Ruff linter check
uv run ruff check .
```

---

## 🏛️ Project Directory Structure

```text
ecommerce-customer-churn-ltv/          <- Repository Root
├── .github/
│   └── workflows/
│       └── ci.yml                     <- Automated CI Quality Gate (Ruff + Pytest)
├── archive/                           <- Archived earlier-methodology Power BI & roadmap files
├── ecommerce-customer-churn-ltv/      <- Core Project Workspace
│   ├── data/
│   │   ├── raw/                       <- Raw Olist relational CSVs
│   │   ├── processed/                 <- Snapshot Parquet datasets (train/test)
│   │   └── README.md                  <- Kaggle acquisition guide & 7-CSV schema notes
│   ├── models/
│   │   └── best_xgboost_churn_pipeline.joblib <- Saved Tuned XGBoost pipeline artifact
│   ├── reports/
│   │   ├── figures/                   <- High-res analytical dashboards (01 to 15)
│   │   └── metrics.json               <- Single source of truth for all reported metrics
│   ├── src/
│   │   ├── audit_data.py              <- Schema & license validation script
│   │   ├── config.py                  <- Central config & metrics merge helper
│   │   ├── data_processing.py         <- Rolling snapshot builder & T0 censoring
│   │   ├── segmentation.py            <- Descriptive RFM clustering & persona profiling
│   │   ├── model_pipeline.py          <- Out-of-time splitting & sklearn pipeline
│   │   ├── baseline_models.py         <- Repurchase baselines, calibration & lift
│   │   ├── train_xgboost.py           <- PR-AUC hyperparameter tuning
│   │   ├── model_evaluation.py        <- Cumulative gains & diagnostic dashboard
│   │   ├── shap_explainability.py     <- Tree-SHAP feature weighting plots
│   │   └── financial_simulation.py    <- Break-even & targeting scenario analysis
│   ├── tests/
│   │   ├── test_data_processing.py    <- Synthetic unit tests for joins and T0 censoring
│   │   ├── test_metrics_keys.py       <- Integrity test for reports/metrics.json
│   │   ├── test_pipeline.py           <- Synthetic pipeline invariants & probability bounds
│   │   └── test_t0_leakage.py         <- Anti-leakage guardrail tests for T0 cutoff
│   ├── pyproject.toml                 <- Canonical project dependencies & dev group
│   ├── requirements.txt               <- Synchronized runtime dependency lockfile
│   └── run_pipeline.py                <- Master ignition runner (executes steps 1 to 7)
├── .gitignore
├── LICENSE                            <- Open-source MIT License
└── README.md
```

---

## 📊 Interactive Power BI Executive Dashboard

An interactive 3-page decision-support dashboard modeled on a robust **Star Schema** (`fact_orders` connected to `dim_customers` and `dim_date`), translating the Python out-of-time pipeline into an executive business intelligence interface.

<p align="center">
  <img src="ecommerce-customer-churn-ltv/reports/figures/pbi_page1_overview.png" width="95%" />
</p>

### Key Dashboard Capabilities:
* **Page 1 (Commercial Health & Revenue Concentration):** Tracks macro GMV growth, repeat purchase rates (1.18% 180-day baseline), and exposes that **At-Risk High Spenders represent 33.0% of customers but control 61.1% (R$ 5.50M) of historical revenue**.
* **Page 2 (Logistics Friction & The Logistics Cliff):** Visualizes the operational cliff where delays >3 days collapse customer satisfaction below 2.5★ and spike 1-star reviews past 50%, alongside regional freight and lead-time disparities.
* **Page 3 (Predictive Retention & Break-Even Simulator):** Compares Top-10% ML targeting against random chance (1.84x Lift, capturing 120 repeat buyers), demonstrating that paid vouchers require a 9.21% conversion rate (7.8x the natural baseline) to break even.
* **Micro-UX & Interactivity:** Features a dedicated **2×2 RFM hover tooltip** (`Tooltip_Persona`), state-level **drill-through navigation** (`Regional Deep-Dive`), and synchronized cross-page filtering.

<p align="center">
  <img src="ecommerce-customer-churn-ltv/reports/figures/pbi_page2_logistics.png" width="48%" />
  <img src="ecommerce-customer-churn-ltv/reports/figures/pbi_page3_roi.png" width="48%" />
</p>


---

## 📜 Dataset Attribution & Licensing
- **Dataset Attribution:** [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), published on Kaggle by Olist and André Sionek.
- **Data License:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International).
- **Code License:** [MIT License](LICENSE) (Open source for analytical and commercial adaptation).