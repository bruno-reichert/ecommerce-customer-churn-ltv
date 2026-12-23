/*
Exercise 5: Review score vs delivery delay. Bucket delays with CASE WHEN and compare average review scores.

Key Findings (The Logistics Cliff):
- On-time/early deliveries maintain high customer satisfaction (4.29 avg stars across ~90k orders).
- Arriving just 1-3 days late drops ratings by a full star (3.29 stars).
- Arriving > 7 days late causes complete customer backlash, collapsing review scores down to 1.70 stars.

The Tables & Join:
' data/raw/olist_orders_dataset.csv' (order_id, order_status, order_delivered_customer_date, order_estimated_delivery_date)
' data/raw/olist_order_reviews_dataset.csv' (order_id, review_score)
Filter: WHERE orders.order_status = 'delivered' AND orders.order_delivered_customer_date IS NOT NULL
*/

WITH order_delays AS (      
    SELECT
        orders.order_delivered_customer_date,
        orders.order_estimated_delivery_date,
        date_diff('day', CAST(orders.order_estimated_delivery_date AS TIMESTAMP), CAST(orders.order_delivered_customer_date AS TIMESTAMP)) as delay_days,
        reviews.review_score
    FROM
        'data/raw/olist_orders_dataset.csv' AS orders
    JOIN
        'data/raw/olist_order_reviews_dataset.csv' AS reviews
    ON 
        orders.order_id = reviews.order_id
    WHERE
        orders.order_status = 'delivered' AND orders.order_delivered_customer_date IS NOT NULL
)

SELECT
    CASE 
        WHEN delay_days <= 0 THEN '1. On Time / Early'
        WHEN delay_days <= 3 THEN '2. 1-3 Days Late'
        WHEN delay_days <= 7 THEN '3. 4-7 Days Late'
        ELSE '4. > 7 Days Late'
    END AS delivery_bucket,
    COUNT(*) as total_orders,
    ROUND(AVG(review_score), 2) AS avg_review_score
FROM order_delays
GROUP BY delivery_bucket
ORDER BY delivery_bucket;