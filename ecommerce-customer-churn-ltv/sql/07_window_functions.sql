/*
Exercise 7: Window Functions
1. Ranks sellers by revenue within each state using RANK() and QUALIFY.
2. Computes a running cumulative total of revenue and Month-over-Month (MoM) growth using SUM() OVER and LAG().

Key Findings:
- SP and BA boast the highest individual seller revenues (top sellers exceeding R$ 220k each).
- Cumulative platform revenue reached R$ 15.42M by August 2018.
- Black Friday (Nov 2017) drove the largest single-month revenue surge (+53.57% MoM growth to R$ 1.15M).
*/

WITH seller_revenue AS(
    SELECT
        sellers.seller_id AS seller_id,
        sellers.seller_state AS seller_state,
        ROUND(SUM(order_items.price), 2) AS total_revenue,
    FROM
        'data/raw/olist_sellers_dataset.csv' AS sellers
    JOIN
        'data/raw/olist_order_items_dataset.csv' AS order_items
    ON
        order_items.seller_id = sellers.seller_id
    GROUP BY
        sellers.seller_id, sellers.seller_state
)

SELECT 
    seller_state,
    seller_id,
    total_revenue,
    RANK() OVER(
        PARTITION BY seller_state
        ORDER BY total_revenue DESC
    ) AS state_rank
FROM 
    seller_revenue
QUALIFY
    state_rank <= 3
ORDER BY
    seller_state, state_rank;


WITH order_payments AS (
    SELECT 
        order_id,
        SUM(payment_value) AS total_payment_value
    FROM 
        'data/raw/olist_order_payments_dataset.csv'
    GROUP BY 
        order_id
),

monthly_sales AS (
    SELECT 
        strftime(CAST(orders.order_purchase_timestamp AS TIMESTAMP), '%Y-%m') AS order_month,
        ROUND(SUM(order_payments.total_payment_value), 2) AS monthly_revenue
    FROM 
        order_payments
    JOIN 
        'data/raw/olist_orders_dataset.csv' AS orders
    ON 
        orders.order_id = order_payments.order_id
    WHERE 
        orders.order_status = 'delivered'
    GROUP BY 
        order_month
)

SELECT 
    order_month,
    monthly_revenue,
    SUM(monthly_revenue) OVER (ORDER BY order_month) AS running_total_revenue,
    LAG(monthly_revenue, 1) OVER (ORDER BY order_month) AS previous_month_revenue,
    ROUND(
        (monthly_revenue - LAG(monthly_revenue, 1) OVER (ORDER BY order_month)) * 100.0 / 
        LAG(monthly_revenue, 1) OVER (ORDER BY order_month), 
        2
    ) AS mom_growth_pct
FROM  
    monthly_sales
ORDER BY 
    order_month;
