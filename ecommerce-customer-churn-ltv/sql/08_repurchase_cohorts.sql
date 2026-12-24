/*
Exercise 8: Repurchase Cohorts (180-Day Retention)
Calculates customer acquisition cohorts and determines the share of customers who made 
a repeat purchase within 180 days, using ROW_NUMBER() and LEAD() window functions.

Key Findings:
- Mature cohorts (Jan 2017 - Oct 2017) exhibit consistent 180-day retention rates of ~2.5% - 3.7%.
- Black Friday cohort (Nov 2017: 7,060 customers) retained 2.80% (198 repurchasers).
- 2018 cohorts artificially decline (down to 0.55% in Aug 2018) due to right-censoring 
  (the observation window ends in August 2018 before 180 days elapse).
*/

WITH customer_orders AS(
    SELECT
        customers.customer_unique_id,
        orders.order_purchase_timestamp,
        LEAD(orders.order_purchase_timestamp, 1) OVER (
            PARTITION BY customers.customer_unique_id 
            ORDER BY orders.order_purchase_timestamp
        ) AS next_purchase_timestamp,
        ROW_NUMBER() OVER (
            PARTITION BY customers.customer_unique_id 
            ORDER BY orders.order_purchase_timestamp
        ) AS order_num,
        order_status,
    FROM
        'data/raw/olist_orders_dataset.csv' as orders
    JOIN
        'data/raw/olist_customers_dataset.csv' as customers
    ON
        orders.customer_id = customers.customer_id
    WHERE
        orders.order_status = 'delivered'
)

SELECT
    strftime(CAST(order_purchase_timestamp AS TIMESTAMP), '%Y-%m') AS cohort_month,
    COUNT(*) AS cohort_customers,
    COUNT(CASE WHEN date_diff('day', CAST(order_purchase_timestamp AS TIMESTAMP), CAST(next_purchase_timestamp AS TIMESTAMP)) <= 180 THEN 1 END) AS repurchasers,
    ROUND(
        COUNT(CASE WHEN date_diff('day', CAST(order_purchase_timestamp AS TIMESTAMP), CAST(next_purchase_timestamp AS TIMESTAMP)) <= 180 THEN 1 END) * 100.0 / COUNT(*), 
        2
    ) AS repurchase_rate_pct
FROM 
    customer_orders
WHERE 
    order_num = 1 
GROUP BY 
    cohort_month
ORDER BY 
    cohort_month;