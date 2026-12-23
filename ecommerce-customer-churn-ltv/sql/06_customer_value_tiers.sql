/*
Exercise 6: Customer value tiers: total spend per customer, split into tiers with CASE WHEN , plus each
tier's share of revenue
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
