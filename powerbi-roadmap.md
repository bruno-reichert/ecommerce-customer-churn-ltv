# 🗺️ Power BI Implementation Roadmap: E-Commerce Customer Retention & Commercial Analytics

> **Project Objective:** Build an executive-grade, 3-page interactive Power BI report (plus 2 utility pages) backed by a clean Star Schema. The dashboard translates the Out-of-Time Rolling Snapshot pipeline ($T_0 = \text{2018-03-01}$), descriptive RFM personas, logistics friction diagnostics, and commercial break-even ML targeting into a clear decision-support interface.

---

## 🏛️ Architectural Foundations & Constraints

* **Data Model:** Pure Star Schema (`fact_orders` filtered by `dim_customers` and `dim_date`).
* **Semantic Layer:** 100% explicit DAX measures housed in an isolated `_Measures` table. Zero implicit column aggregations.
* **Evaluation Baseline (Out-of-Time Snapshot 2):**
  * Eligible pre-$T_0$ Customers ($N$): **55,525**
  * Natural 180-day Repurchasers: **653 (1.18% base rate)**
  * Dormant / Churned: **54,872 (98.82%)**
  * Pre-$T_0$ Cohort Gross Spend: **R$ 9.01M** (Avg repurchaser spend: **R$ 162.87**)
  * Top 10% ML-Targeted: **5,552 users**, capturing **120 repurchasers (18.4% capture, 1.84x lift vs. random)**
* **Design Philosophy:** Executive storytelling prioritizing commercial clarity over vanity metrics. Visualizes operational bottlenecks and honest machine learning economics.

---

## 📅 Phased Execution Roadmap

### 🧱 Phase 1: Data Modeling & Star Schema Ingestion (Power Query & Model View)

- [X] **1.1 Ingest Source CSV Tables (`data/powerbi/`):**
  - Import `dim_customers.csv` (55,525 rows).
  - Import `fact_orders.csv` (orders for eligible Snapshot 2 customers).
  - Import `dim_monthly_summary.csv` (2017-01 to 2018-08 macro metrics).
- [X] **1.2 Data Type Enforcement & Data Hygiene (Power Query):**
  - **Text:** `customer_unique_id`, `order_id`, `customer_state`, `favorite_category`, `persona`, `targeting_tier`, `clean_category`, `primary_payment_type`.
  - **Date / DateTime:** `order_date` (Date), `order_month` (Text / Date).
  - **Currency / Decimal:** `total_spend`, `total_payment_value`, `total_item_value`, `total_freight_value`, `repurchase_probability`, `churn_probability`, `freight_ratio`, `actual_delivery_days`, `delivery_delay_days`, `avg_review_score`.
  - **Whole Number (Flags & Counts):** `total_orders`, `repurchased_in_window`, `is_churned`, `is_top_10_pct`, `is_top_20_pct`, `is_pre_t0_order`, `is_late_delivery`, `repurchase_rank`, `total_items`, `max_installments`, `review_score`.
- [X] **1.3 Build Dedicated DAX Calendar Dimension (`dim_date`):**
  - Generate contiguous dates from `2017-01-01` through `2018-08-31`.
  - Add standard time intelligence columns: `Year`, `Month Number`, `Month Name`, `Year-Month`, `YearMonthSort` (`YYYYMM`), `Quarter`, `Day of Week`.
  - Sort `Month Name` by `Month Number`; sort `Year-Month` by `YearMonthSort`.
  - Mark table as official Date Table.
- [X] **1.4 Relationship Setup & Dimensional Integrity (Model View):**
  - `dim_customers[customer_unique_id]` $(1) \longrightarrow (*)$ `fact_orders[customer_unique_id]` (Single direction).
  - `dim_date[Date]` $(1) \longrightarrow (*)$ `fact_orders[order_date]` (Single direction).
  - Set `dim_monthly_summary` as an independent benchmark table (or link via `dim_date[Year-Month]`).
  - Hide foreign key columns in `fact_orders` from Report View to ensure measures aggregate through dimensions.

---

### 🧮 Phase 2: Explicit DAX Semantic Layer (`_Measures` Table)

- [ ] **2.1 Initialize Measures Container:**
  - Create a disconnected blank table named `_Measures`.
- [ ] **2.2 Core Commercial & Volume Measures:**
  - `[Total GMV]` = Sum of `fact_orders[total_payment_value]`.
  - `[Total Delivered Orders]` = `DISTINCTCOUNT(fact_orders[order_id])`.
  - `[Total Eligible Customers]` = `DISTINCTCOUNT(dim_customers[customer_unique_id])`.
  - `[Avg Order Value (AOV)]` = `DIVIDE([Total GMV], [Total Delivered Orders], 0)`.
  - `[Pre-T0 Cohort Spend]` = Sum of `dim_customers[total_spend]`.
- [ ] **2.3 Retention & Repurchase Diagnostics (Snapshot 2 Truth):**
  - `[Natural Repurchasers (180d)]` = `CALCULATE(COUNTROWS(dim_customers), dim_customers[repurchased_in_window] = 1)`.
  - `[Dormant Customers]` = `CALCULATE(COUNTROWS(dim_customers), dim_customers[repurchased_in_window] = 0)`.
  - `[Observed Repurchase Rate %]` = `DIVIDE([Natural Repurchasers (180d)], [Total Eligible Customers], 0)`.
  - `[Observed Dormancy Rate %]` = `1 - [Observed Repurchase Rate %]`.
  - `[Historical Repeat Buyer Count]` = `CALCULATE(COUNTROWS(dim_customers), dim_customers[total_orders] > 1)`.
  - `[Historical Repeat Buyer Rate %]` = `DIVIDE([Historical Repeat Buyer Count], [Total Eligible Customers], 0)`.
- [ ] **2.4 Operational Logistics & Quality Measures:**
  - `[Avg Delivery Lead Time]` = `AVERAGE(fact_orders[actual_delivery_days])`.
  - `[Avg Review Score]` = `AVERAGE(fact_orders[review_score])`.
  - `[Late Deliveries Count]` = `CALCULATE(COUNTROWS(fact_orders), fact_orders[is_late_delivery] = 1)`.
  - `[Late Delivery Rate %]` = `DIVIDE([Late Deliveries Count], [Total Delivered Orders], 0)`.
  - `[1-Star Reviews Count]` = `CALCULATE(COUNTROWS(fact_orders), fact_orders[review_score] = 1)`.
  - `[1-Star Review Rate %]` = `DIVIDE([1-Star Reviews Count], CALCULATE(COUNTROWS(fact_orders), NOT(ISBLANK(fact_orders[review_score]))), 0)`.
  - `[Avg Freight Ratio %]` = `AVERAGE(fact_orders[freight_ratio])`.
- [ ] **2.5 ML Targeting, Decile Lift & Scenario Measures:**
  - `[Top 10% Targeted Count]` = `CALCULATE(COUNTROWS(dim_customers), dim_customers[is_top_10_pct] = 1)`.
  - `[Top 10% ML Repurchasers Caught]` = `CALCULATE([Natural Repurchasers (180d)], dim_customers[is_top_10_pct] = 1)`.
  - `[Top 10% ML Capture Share %]` = `DIVIDE([Top 10% ML Repurchasers Caught], [Natural Repurchasers (180d)], 0)`.
  - `[Top 10% Random Expected Caught]` = `[Natural Repurchasers (180d)] * 0.10`.
  - `[Top 10% Lift Factor]` = `DIVIDE([Top 10% ML Repurchasers Caught], [Top 10% Random Expected Caught], 1)`.
  - `[Top 10% In-Slice Repurchase Rate %]` = `DIVIDE([Top 10% ML Repurchasers Caught], [Top 10% Targeted Count], 0)`.
  - `[Avg Repurchaser Spend]` = `DIVIDE(CALCULATE(SUM(dim_customers[total_spend]), dim_customers[repurchased_in_window] = 1), [Natural Repurchasers (180d)], 0)`.
  - *Dynamic Scenario Parameters (DAX / What-If):*
    - `[Voucher Cost Parameter]` = Dynamic input (Default: `R$ 15.00`, options: R$ 10, R$ 15, R$ 20).
    - `[Campaign Cost (Top 10%)]` = `[Top 10% Targeted Count] * [Voucher Cost Parameter]`.
    - `[Break-Even Conversion Rate %]` = `DIVIDE([Voucher Cost Parameter], [Avg Repurchaser Spend], 0)`.
    - `[Break-Even Multiple of Natural Rate]` = `DIVIDE([Break-Even Conversion Rate %], [Observed Repurchase Rate %], 0)`.

---

### 🎨 Phase 3: Page-by-Page Canvas Design & Visual Construction

#### 📊 Page 1: Executive Overview & Commercial Health
* **Narrative Focus:** Healthy order/revenue scaling contrasted with extreme "one-and-done" attrition and revenue concentration.
- [ ] **Top Metric Header (4 KPI Cards):**
  - Pre-$T_0$ Cohort GMV (`R$ 9.01M`) | Total Pre-$T_0$ Customers (`55,525`).
  - Historical Repeat Rate (`2.92%` / 1,623 repeat buyers) | 180-Day Out-of-Time Repurchase Rate (`1.18%` / 653 users).
- [ ] **Visual 1.1 (Macro Growth):** Clustered Column & Line Combo Chart:
  - X-Axis: `dim_monthly_summary[order_month]` (or `dim_date[Year-Month]`).
  - Column Y-Axis: `total_orders`.
  - Line Y-Axis: `total_gmv` (highlighting the November 2017 Black Friday volume inflection).
- [ ] **Visual 1.2 (Revenue Concentration Pareto):** 100% Stacked Bar or Donut Chart:
  - Category: `dim_customers[persona]`.
  - Values: Customer Share % vs. Pre-$T_0$ Spend Share %.
  - Explicit Callout: Highlight that **At-Risk High Spenders represent 33.0% of users but control 61.1% (R$ 5.50M) of revenue**.
- [ ] **Visual 1.3 (Persona Commercial Diagnostic Matrix):**
  - Rows: `dim_customers[persona]`.
  - Values: `[Total Eligible Customers]`, `Customer Share %`, `Avg Recency (Days)`, `Avg Lifetime Orders`, `Avg Monetary Spend (R$)`, `Total Spend (R$)`, `Revenue Share %`.

#### 🚚 Page 2: Logistics Friction & Customer Backlash
* **Narrative Focus:** Identifying the operational inflection point where logistics delays trigger severe customer backlash and 1-star reviews.
- [ ] **Top Metric Header (4 KPI Cards):**
  - Avg Delivery Lead Time (`12.5 days`) | Late Delivery Rate (`8.1%`).
  - Avg Customer Review (`4.16★`) | 1-Star Review Share (`12.7%`).
- [ ] **Visual 2.1 (The "Logistics Cliff"):** Clustered Column & Line Combo Chart:
  - X-Axis: Delivery SLA Buckets (calculated column in `fact_orders`: `>5d Early`, `0-5d Early`, `1-3d Late`, `4-7d Late`, `>7d Late`).
  - Column Y-Axis: `[Avg Review Score]` (Color-coded: Green on-time $\rightarrow$ Dark Red $>7\text{d}$ late).
  - Line Y-Axis: `[1-Star Review Rate %]` (Demonstrating the jump from $<7\%$ on-time to $>50\%$ when $>3\text{d}$ late).
- [ ] **Visual 2.2 (Regional Lead Times & Freight Burden):** Clustered Bar / Dual-Axis Chart:
  - Category: Brazilian Macro-Regions (`Southeast`, `South`, `Midwest`, `Northeast`, `North`).
  - Bar 1: `[Avg Delivery Lead Time]` (10.8d Southeast vs. 22.6d North).
  - Bar 2: `[Avg Freight Value]` (R$ 19.84 Southeast vs. R$ 41.07 North).
- [ ] **Visual 2.3 (State-Level Logistics Diagnostic Matrix):**
  - Rows: `customer_state` (with conditional formatting data bars).
  - Values: `Delivered Orders`, `Avg Delivery Days`, `Late Delivery Rate %`, `Avg Freight Ratio %`, `Avg Review Score`.

#### 🤖 Page 3: ML CRM Targeting & Break-Even Simulator
* **Narrative Focus:** Demonstrating why blanket discount campaigns destroy margin in durable retail, and proving the commercial value of Top 10% ML targeting.
- [ ] **Top Metric Header (4 KPI Cards):**
  - Baseline Repurchase Rate (`1.18%`) | Top 10% Targeted Group (`5,552 users`).
  - ML Repurchasers Caught (`120 / 653` = `18.4%` capture) | Top 10% Lift Factor (`1.84x` vs. random).
- [ ] **Visual 3.1 (ML Targeting vs. Random Selection):** Clustered Bar Chart:
  - X-Axis: Outreach Strategy (`Top 10% ML`, `Top 20% ML`, `Top 50% ML`, `100% Blanket`).
  - Series 1: `% of Total Repurchasers Captured (ML Ranking)` (18.4%, 27.1%, 55.0%, 100%).
  - Series 2: `% Captured by Random Selection (Same N)` (10.0%, 20.0%, 50.0%, 100%).
- [ ] **Visual 3.2 (The Commercial Hurdle - Break-Even Analysis):** Clustered Column Chart:
  - X-Axis: Voucher Cost (`R$ 10.00`, `R$ 15.00`, `R$ 20.00`).
  - Y-Axis: Required Incremental Conversion Rate (`6.14%`, `9.21%`, `12.28%`).
  - Reference Line: Natural Repurchase Rate (`1.18%`).
  - Data Labels: Annotate required lift multiples (`5.2x`, `7.8x`, `10.4x`).
- [ ] **Visual 3.3 (Top 10% Slice Composition by Persona):** Matrix / Stacked Bar:
  - Breakdown of who gets targeted in the top decile: Active/Recent Buyers (52.8%), At-Risk High Spenders (26.5%), Lost/Hibernating (12.2%), Champions (8.4%).
  - Displays natural repurchase rate within each persona slice (highlighting Champions at 5.12% vs. At-Risk High Spenders at 1.77%).
- [ ] **Visual 3.4 (High-Value Action Table):** Interactive Customer Grid:
  - Filtered to Top 10% priority: `customer_unique_id`, `persona`, `total_spend`, `repurchase_probability`, `churn_probability`, `targeting_tier`, `favorite_category`.

---

### 🎛️ Phase 4: Micro-UX, Tooltips, Drill-Throughs & Interactivity

- [ ] **4.1 Custom Tooltip Canvas (`Tooltip_Persona`):**
  - Create a dedicated hidden tooltip page (320x240 px).
  - Visual: Centroid snapshot card displaying Avg Recency, Lifetime Orders, AOV, and Repeat Rate when hovering over any Persona visual on Pages 1 & 3.
- [ ] **4.2 Drill-Through Canvas (`Regional Deep-Dive`):**
  - Create a dedicated hidden drill-through page configured for `customer_state`.
  - Visual: Deep-dive view of freight surcharges, average delivery lead times, and negative review rates for individual states within a selected macro-region.
- [ ] **4.3 Global Executive Slicer Panel (Synchronized):**
  - Date Range Slicer (tied to `dim_date`).
  - Customer Persona Slicer (multi-select buttons).
  - Macro-Region / State Dropdown.
  - ML Targeting Tier Slicer (`Top 10% Priority`, `Top 11-20% Secondary`, `Remaining 80%`).
- [ ] **4.4 Cross-Filtering & Interaction Hardening:**
  - Audit visual interactions (`Format -> Edit Interactions`).
  - Ensure KPI cards and benchmark lines maintain global cohort context when slice-level filtering is active.

---

### 💎 Phase 5: Formatting, Theme Standardization & Data Audit

- [ ] **5.1 Professional Corporate Palette Alignment:**
  - Base Primary (Navy/Slate): `#2c3e50`
  - Accent / Primary Action (Blue): `#2980b9`
  - Positive / On-Time (Emerald): `#27ae60`
  - Warning / Moderate Late (Amber): `#f39c12`
  - Critical / Logistics Cliff / Churn (Crimson): `#e74c3c`
  - Neutral Gridlines & Muted Text: `#7f8c8d`, `#ecf0f1`
  - Standard Typography: Segoe UI (Clean, executive layout).
- [ ] **5.2 Number & Currency Formatting Pass:**
  - Currency: Explicitly formatted as `R$ #,##0.00` (Brazilian Real).
  - Percentages: Strictly formatted to 1 or 2 decimals (`0.0%` / `0.00%`).
  - Large volumes: Displayed cleanly as thousands (`k`) or millions (`M`).
- [ ] **5.3 Integrity Reconciliation against `reports/metrics.json`:**
  - [ ] Cohort count: exactly **55,525**.
  - [ ] 180-day repurchasers: exactly **653 (1.18%)**.
  - [ ] Top 10% captured repurchasers: exactly **120 (18.4% capture share)**.
  - [ ] Top 10% lift factor: exactly **1.84x**.
  - [ ] Avg repurchaser spend: exactly **R$ 162.87**.
  - [ ] Persona spend share: At-Risk High Spenders = **61.1%**.

---

### 📦 Phase 6: Delivery & Portfolio Artifacts

- [ ] **6.1 Save Production File:** Save clean report as `olist_customer_retention_analytics.pbix`.
- [ ] **6.2 High-Resolution Visual Exports:**
  - Export full report to high-resolution Executive PDF.
  - Export PNG snapshots of Page 1, Page 2, and Page 3 for README showcase.
- [ ] **6.3 Documentation Update:**
  - Document DAX measure dictionary in project documentation.
  - Update repository README with refreshed dashboard visuals and architectural schema diagram.