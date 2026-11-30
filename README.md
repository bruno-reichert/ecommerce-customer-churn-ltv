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
3. **Out-of-Time Repeat Purchase Modeling:** Benchmarks Logistic Regression, Random Forest, and Tuned XGBoost across disjoint temporal snapshots (training on T0 = 2017-09-01, testing on T0 = 2018-03-01), enforcing strict post-T0 delivery/review censoring and in-pipeline imputation.
4. **Commercial Break-Even & Scenario Simulation:** Evaluates Top-10% and Top-20% model targeting against a random-targeting control at identical outreach N, illustrating why paid voucher outreach is structurally unprofitable under a 1.18% base repurchase rate despite positive model lift (+R$ 2,626.24 incremental spend preserved in Top 10%).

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
To evaluate temporal generalization without right-censoring bias or arrival-date recency shifts, the pipeline constructs two disjoint 180-day prediction horizons:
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

## 💰 Commercial Retention & Break-Even Scenario Simulation

To evaluate whether predictive ranking translates into viable marketing economics, this scenario analysis tests **Top-k% model targeting** on held-out Snapshot 2 (N = 55,525) against a **Random-Targeting Baseline at the exact same N**.

### Simulation Assumptions & Scope
- **Illustrative Win-Back Assumption:** The baseline scenario tests a **25% win-back rate**, which is substantially higher than Olist's natural 180-day repeat purchase prevalence (**1.18%–1.63%**).
- **Spend as Revenue Proxy:** Preserved value uses **historical customer spend (`total_spend`)** as a proxy for future gross order revenue, **not net contribution margin or profit**.
- **Crediting Rule:** Only targeted customers who actually retained/repurchased value within the target cohort contribute to preserved spend.

<p align="center">
  <img src="ecommerce-customer-churn-ltv/reports/figures/15_financial_simulation_roi.png" width="85%" />
</p>

### 1. Scenario Comparison: Model Targeting vs. Random Baseline (R$ 15.00 Voucher | 25% Win-Back)

Across all 55,525 customers in Snapshot 2, the 653 repeat buyers represent a cumulative spend pool of **R$ 106,353.25**.

| Strategy | Customers Targeted (N) | Targeted % | Campaign Cost (R$) | Gross Spend Preserved (R$) | Net Profit (R$) | Campaign ROI (%) | Incremental Value vs. Random (Same N) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Status Quo (Do Nothing)** | 0 | 0.0% | R$ 0.00 | R$ 0.00 | R$ 0.00 | 0.0% | R$ 0.00 |
| **2. Top 10% ML-Targeted** | 5,552 | 10% | R$ 83,280.00 | R$ 5,284.83 | -R$ 77,995.17 | -93.7% | **+R$ 2,626.24** |
| **3. Top 20% ML-Targeted** | 11,105 | 20% | R$ 166,575.00 | R$ 7,128.86 | -R$ 159,446.14 | -95.7% | **+R$ 1,811.20** |
| **4. Blanket Marketing (100%)** | 55,525 | 100% | R$ 832,875.00 | R$ 26,588.31 | -R$ 806,286.69 | -96.8% | R$ 0.00 |

### 2. Break-Even Analysis (Win-Back Rate Required for Zero Net Profit)

| Voucher Unit Cost (R$) | Blanket Break-Even Win-Back | Top 10% ML Break-Even Win-Back | Natural Prevalence Rate |
| :---: | :---: | :---: | :---: |
| **R$ 10.00** | 522.08% | 262.64% | 1.18% |
| **R$ 15.00** | 783.12% | 393.96% | 1.18% |
| **R$ 20.00** | 1044.16% | 525.28% | 1.18% |

### 3. Top 10% Targeted Slice Breakdown by Descriptive Persona (Snapshot 2)

| Persona Tier | Targeted in Top 10% | Share of Top 10% (%) | Gross Spend Preserved (R$) | Net Profit (R$) | ROI (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Champions / Loyal VIPs** | 469 | 8.4% | R$ 2,214.59 | -R$ 4,820.41 | -68.5% |
| **At-Risk High Spenders** | 1,470 | 26.5% | R$ 1,361.56 | -R$ 20,688.44 | -93.8% |
| **Active / Recent Buyers** | 2,934 | 52.8% | R$ 1,552.64 | -R$ 42,457.36 | -96.5% |
| **Lost / Hibernating Shoppers** | 679 | 12.2% | R$ 156.05 | -R$ 10,028.95 | -98.5% |

**Commercial Takeaway:** While ML ranking outperforms random selection by **+R$ 2,626.24** in the top decile, paid cash voucher campaigns (R$ 10–R$ 20 per contact) require mathematically infeasible break-even win-back rates (>260%) given the 1.18% base repurchase rate. Retention initiatives in this marketplace should rely on **zero-marginal-cost digital channels** (automated email/push triggers) rather than paid discount blasts.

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
├── ecommerce-customer-churn-ltv/      <- Core Project Workspace
│   ├── data/
│   │   ├── raw/                       <- Raw Olist relational CSVs
│   │   ├── processed/                 <- Snapshot Parquet datasets (train/test)
│   │   └── README.md                  <- Kaggle acquisition guide & CC BY-NC-SA 4.0 license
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
│   │   └── financial_simulation.py    <- Scenario & break-even ROI simulation
│   ├── tests/
│   │   ├── test_data_processing.py    <- Synthetic unit tests for joins and T0 censoring
│   │   ├── test_metrics_keys.py       <- Integrity test for reports/metrics.json
│   │   ├── test_pipeline.py           <- Synthetic pipeline invariants & probability bounds
│   │   └── test_t0_leakage.py         <- Anti-leakage guardrail tests for T0 cutoff
│   ├── pyproject.toml                 <- Canonical project dependencies & metadata
│   ├── requirements.txt               <- Synchronized dependency lockfile
│   └── run_pipeline.py                <- Master ignition runner (executes steps 1 to 7)
├── .gitignore
├── LICENSE                            <- Open-source MIT License
└── README.md
```

---

## 📜 Dataset Attribution & Licensing
- **Dataset Attribution:** [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), published on Kaggle by Olist and André Sionek.
- **Data License:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International).
- **Code License:** [MIT License](LICENSE) (Open source for analytical and commercial adaptation).