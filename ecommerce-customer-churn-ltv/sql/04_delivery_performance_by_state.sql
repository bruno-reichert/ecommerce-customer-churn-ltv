/*
Exercise 4: Delivery Performance by State
Evaluates average delivery days and late delivery percentage using CASE WHEN conditional aggregation.

Key Findings:
- São Paulo (SP) dominates order volume (40k+ orders) with the fastest delivery (8.7 days) and ~5.9% late rate.
- Northern states (RR, AP, AM) experience severe transit delays, averaging 26–29 days lead time.
- Alagoas (AL) suffered the highest late delivery rate at 23.93% (nearly 1 in 4 orders arrived past SLA).
*/

SELECT
    COUNT(*) as total_orders,
    ROUND(
    AVG(date_diff('day', CAST(orders.order_purchase_timestamp AS TIMESTAMP), CAST(orders.order_delivered_customer_date AS TIMESTAMP))), 
    1
    ) AS avg_delivery_days,

    ROUND(
    AVG(
        CASE 
            WHEN orders.order_delivered_customer_date > orders.order_estimated_delivery_date THEN 1.0 
            ELSE 0.0 
        END
    ) * 100, 
    2
    ) AS late_delivery_pct,
    
    customers.customer_state
FROM
    'data/raw/olist_orders_dataset.csv' as orders
JOIN
    'data/raw/olist_customers_dataset.csv' as customers
ON
    orders.customer_id = customers.customer_id
WHERE orders.order_status = 'delivered' AND orders.order_delivered_customer_date IS NOT NULL
GROUP BY customers.customer_state
ORDER BY avg_delivery_days DESC;