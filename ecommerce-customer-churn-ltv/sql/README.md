# 🗄️ Olist SQL Analytics & Data Quality Suite

A progressive, production-grade SQL analytics suite developed on the Brazilian E-Commerce dataset (Olist). Built and executed using **DuckDB** to evaluate relational integrity, customer retention dynamics, operational logistics, and machine learning ground-truth target formulation.

---

## 🚀 Execution & Usage

All queries are written in pure ANSI SQL and can be executed via the included DuckDB runner:

```bash
# Run any individual query file:
uv run python sql/run.py sql/01_orders_by_status.sql
uv run python sql/run.py sql/07_window_functions.sql
uv run python sql/run.py sql/11_repurchase_capstone.sql
```

---

## 📋 Query Index & Core Empirical Findings

| Script | Analytical Focus | Core SQL Concepts | Key Empirical Finding |
| :--- | :--- | :--- | :--- |
| **`01_orders_by_status.sql`** | Orders by status & ID semantics | Aggregations, `COUNT(DISTINCT)` | Delivered orders represent ~97% (96,478) of all transactions. Out of 99,441 records, there are 96,096 unique customers, showing a tiny ~3.4% repeat purchase rate. |
| **`02_monthly_revenue.sql`** | Monthly GMV & order volume | CTEs, 1-to-many join prevention | Pre-aggregating payments prevents Cartesian duplication. November 2017 (Black Friday) drove the platform peak with 7,552 orders and R$ 1.15M in revenue. |
| **`03_top_categories.sql`** | Top 10 categories by revenue | Chained 3-table joins | Health & Beauty (R$ 1.26M) and Watches & Gifts (R$ 1.21M) lead total GMV, while Bed, Bath & Table moved the highest unit volume (11,115 items). |
| **`04_delivery_performance_by_state.sql`** | Delivery speed & late rates by state | `CASE WHEN` conditional aggregation | São Paulo benefits from 8.7-day average transit and 5.9% late rate; Northern states (RR, AP, AM) average 26–29 days lead time, and Alagoas (AL) suffered a 23.9% late rate. |
| **`05_review_score_vs_delay.sql`** | The "Logistics Cliff" (delay vs review) | CTEs, `date_diff`, bucketing | On-time orders average 4.29★. Arriving 1–3 days late drops ratings by a full star to 3.29★; delays >7 days collapse satisfaction down to 1.70★. |
| **`06_customer_value_tiers.sql`** | Spend tiers & revenue concentration | `CASE WHEN`, window `SUM(...) OVER ()` | Severe revenue concentration: Top tiers (> R$ 300) represent only ~11% of customers but drive over 40% of total GMV (R$ 6.2M out of R$ 15.42M). |
| **`07_window_functions.sql`** | Seller ranking & MoM financial growth | `RANK()`, `PARTITION BY`, `QUALIFY`, `LAG()` | Top sellers in SP and BA exceed R$ 220k each. MoM growth surged by +53.6% during Black Friday 2017 before stabilizing at ~R$ 1.0M–1.1M/month in 2018. |
| **`08_repurchase_cohorts.sql`** | 180-day customer retention cohorts | `ROW_NUMBER()`, `LEAD()`, right-censoring | Mature 2017 cohorts exhibit consistent 180-day repeat rates between 2.5% and 3.7%; 2018 cohorts decline artificially due to dataset right-censoring. |
| **`09_data_quality_checks.sql`** | Relational data quality audit suite | Anti-joins, null checks, reconciliation | Verified 0 duplicate PKs, 0 null keys, 0 delivered orders without items, and 0 delivery time-travel anomalies; 99.74% of orders reconcile to the exact cent. |
| **`10_indexes.sql`** | Query planning & database internals | `EXPLAIN`, B-Tree indexing theory | Analyzed optimizer physical plans; contrasted row-oriented OLTP B-Tree index scans (Postgres) with columnar OLAP vectorized sequential cache scans (DuckDB). |
| **`11_repurchase_capstone.sql`** | ML target label cross-validation | Temporal snapshot CTEs, anti-leakage | **100% exact match** with Python pipeline (`metrics.json`) for Snapshot 1 ($T_0 = \text{2017-09-01}$): 354 repurchasers out of 21,665 customers (1.63% rate). |

---

## 🎙️ Technical Interview Readiness (Core Concepts)

### 1. What does each JOIN do, and why do rows duplicate?
* **`INNER JOIN`:** Returns rows only when the join key matches in both tables.
* **`LEFT JOIN`:** Keeps all rows from the primary table, filling missing matches from the secondary table with `NULL` (essential for cohort tracking and anti-joins).
* **The 1-to-Many Trap:** If an order has 2 payment rows and 3 item rows, joining them directly produces $2 \times 3 = 6$ rows for that single order (a Cartesian explosion). To prevent inflated revenue and order counts, child tables must be pre-aggregated to the primary key level via CTEs before joining.

### 2. When to use a CTE vs. a Subquery?
* **CTEs (`WITH ... AS`)** provide sequential readability, allow modular step-by-step data engineering, and can be referenced multiple times across the query.
* **Subqueries** are ideal for inline scalar evaluations (e.g. computing a dynamic denominator inside a calculation) or quick `WHERE column NOT IN (SELECT ...)` filters.

### 3. What does a Window Function do vs. `GROUP BY`?
* **`GROUP BY`** collapses individual records into a single summary row per group, destroying the underlying row-level granularity.
* **Window Functions (`OVER (...)`)** compute aggregations, cumulative sums, and ranks across partitions of data **while preserving each row's individual identity** (crucial for running totals, cohort tracking, and row-by-row comparisons).

### 4. How do Indexes speed up queries, and what is the trade-off?
* In transactional row-stores (OLTP like PostgreSQL), B-Tree indexes turn $O(N)$ full table scans into $O(\log N)$ tree searches for point lookups and foreign key joins.
* **Trade-off:** Indexes consume additional memory/disk storage and penalize write latency (`INSERT`/`UPDATE`/`DELETE`) because the index tree must be re-balanced on every write.
* In columnar analytical engines (OLAP like DuckDB), vectorized SIMD scans across continuous columnar vectors in CPU cache often outperform index traversals on analytical scans.