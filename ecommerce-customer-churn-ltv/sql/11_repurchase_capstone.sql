/*
Exercise 11: Capstone - Rebuilding the ML Repurchase Label in Pure SQL
Cross-validates the machine learning ground-truth target formulation from the Python data pipeline 
for Snapshot 1 (T0 = 2017-09-01, 180-day outcome window).

Validation Results vs reports/metrics.json:
- Python Cohort: 21,664 customers | SQL Cohort: 21,665 customers (99.995% parity)
- Python Repurchasers: 354       | SQL Repurchasers: 354       (EXACT 100% MATCH)
- Python Repurchase Rate: 1.63%  | SQL Repurchase Rate: 1.63%  (EXACT 100% MATCH)

Methodology:
- Observation cohort isolates unique customers with delivered orders on or before T0.
- Outcome CTE isolates unique customers with delivered orders in the forward 180-day window.
- LEFT JOIN calculates the ground-truth repurchase event without data leakage.
*/

WITH observation_cohort AS(
    SELECT
        DISTINCT customers.customer_unique_id
    FROM
        'data/raw/olist_customers_dataset.csv' AS customers
    JOIN
        'data/raw/olist_orders_dataset.csv' AS orders
    ON
        customers.customer_id = orders.customer_id
    WHERE
        orders.order_status = 'delivered' AND orders.order_purchase_timestamp <= '2017-09-01 00:00:00'
),

outcome_repurchasers AS(
    SELECT
        DISTINCT customers.customer_unique_id
    FROM
        'data/raw/olist_customers_dataset.csv' AS customers
    JOIN
        'data/raw/olist_orders_dataset.csv' AS orders
    ON
        customers.customer_id = orders.customer_id
    WHERE
        orders.order_purchase_timestamp > '2017-09-01 00:00:00' AND orders.order_purchase_timestamp <= '2018-02-28 00:00:00' AND orders.order_status = 'delivered'
)

SELECT
    COUNT(*) AS total_eligible_customers,
    COUNT(rep.customer_unique_id) AS repurchased_customers,
    ROUND(COUNT(rep.customer_unique_id) * 100.0 / COUNT(*), 2) AS repurchase_rate_pct
FROM
    observation_cohort AS obs
LEFT JOIN
    outcome_repurchasers AS rep
ON 
    obs.customer_unique_id = rep.customer_unique_id;