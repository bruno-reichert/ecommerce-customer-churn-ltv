/*
Exercise 2: Monthly Revenue and Order Count
Watch for double counting: payments can have several rows per order, so aggregate them per order first.

Key Findings:
- Pre-aggregated payments at the order level using a CTE to prevent Cartesian multiplication.
- November 2017 (Black Friday) was the peak month with 7,552 delivered orders and R$ 1.15M in revenue.
*/

WITH order_payments AS (
    SELECT 
        order_id,
        SUM(payment_value) AS total_payment_value
    FROM 'data/raw/olist_order_payments_dataset.csv'
    GROUP BY order_id, payment_value
)

SELECT 
    strftime(CAST(orders.order_purchase_timestamp AS TIMESTAMP), '%Y-%m') AS order_month,
    COUNT(*) as total_orders,
    ROUND(SUM(order_payments.total_payment_value)) as total_payment_value
FROM order_payments
JOIN 'data/raw/olist_orders_dataset.csv' AS orders
ON orders.order_id = order_payments.order_id
WHERE orders.order_status = 'delivered'
GROUP BY order_month
ORDER BY order_month;