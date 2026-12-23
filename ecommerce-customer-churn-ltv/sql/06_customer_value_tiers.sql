/*
Exercise 6: Customer Value Tiers
Segments delivered customers by lifetime spend using CASE WHEN, and calculates each tier's 
share of total marketplace revenue using a window function SUM(...) OVER ().

Key Findings:
- Total marketplace delivered revenue: R$ 15.42M across 93,357 unique customers.
- Revenue concentration is heavy: High spenders and Whales (> R$ 300) make up only ~11% of 
  customers but drive over 40% of total GMV (R$ 6.2M).
- Nearly half of all customers (46.3%) spent under R$ 100, generating just 16.9% of revenue.
*/

WITH total_spend_per_customer AS (
    SELECT
        SUM(payments.payment_value) AS total_spend,
        customers.customer_unique_id
    FROM
        'data/raw/olist_customers_dataset.csv' AS customers
    JOIN
        'data/raw/olist_orders_dataset.csv' AS orders
    ON
        customers.customer_id = orders.customer_id
    JOIN
        'data/raw/olist_order_payments_dataset.csv' AS payments
    ON
        orders.order_id = payments.order_id
    WHERE
        orders.order_status = 'delivered'
    GROUP BY
        customers.customer_unique_id
)

SELECT
    CASE
        WHEN total_spend < 100 THEN '1. Low (< R$ 100)'
        WHEN total_spend < 300 THEN '2. Medium (R$ 100 - R$ 300)'
        WHEN total_spend < 1000 THEN '3. High (R$ 300 - R$ 1000)'
        ELSE '4. Whales (> R$ 1000)'
    END AS spend_tier,
    COUNT (*) AS customer_count,
    ROUND(SUM(total_spend), 2) AS tier_revenue,
    ROUND(
        SUM(total_spend) * 100.0 / SUM(SUM(total_spend)) OVER (), 
        2
    ) AS rev_share_pct
FROM
    total_spend_per_customer
GROUP BY 
    spend_tier
ORDER BY 
    spend_tier;
