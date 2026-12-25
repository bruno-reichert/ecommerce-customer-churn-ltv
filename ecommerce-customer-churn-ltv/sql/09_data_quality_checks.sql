/*
Exercise 9: Data-Quality Checks
Comprehensive audit of relational integrity, nulls, temporal consistency, and financial balance:

Audit Summary:
1. Duplicate Primary Keys: 0 duplicates in order_id (100% unique PK).
2. Critical Column Nulls: 0 missing values across order_id, customer_id, order_status, and purchase timestamp.
3. Orphan Orders: 775 orders have no items, but ALL are canceled or unavailable (0 delivered orders missing items).
4. Temporal Integrity: 0 orders delivered before purchase timestamp.
5. Financial Reconciliation: 260 orders (0.26%) show payment vs. cost discrepancies, primarily driven by credit card installment financing interest and voucher adjustments (99.74% balance rate).
*/

-- 1: Duplicate Order IDs
SELECT
    orders.order_id,
    COUNT(*),
FROM
    'data/raw/olist_orders_dataset.csv' AS orders
GROUP BY
    orders.order_id
HAVING COUNT(*) > 1;

-- 2: Missing / NULL Values in Critical Columns

SELECT
    COUNT(CASE WHEN orders.order_id IS NULL THEN 1 END),
    COUNT(CASE WHEN orders.customer_id IS NULL THEN 1 END),
    COUNT(CASE WHEN orders.order_status IS NULL THEN 1 END),
    COUNT(CASE WHEN orders.order_purchase_timestamp IS NULL THEN 1 END)
FROM
    'data/raw/olist_orders_dataset.csv' AS orders;

-- 3. Orphan Orders (Orders with No Items)

SELECT
    COUNT(*) AS orders_without_items,
    orders.order_status
FROM
    'data/raw/olist_order_items_dataset.csv' as order_items
RIGHT JOIN
    'data/raw/olist_orders_dataset.csv' as orders
ON
    orders.order_id = order_items.order_id
WHERE
    order_items.order_id IS NULL
GROUP BY
    orders.order_status;

-- 4. Time Travel Paradoxes (Delivery Before Purchase) 

SELECT
    orders.order_id,
    CAST(orders.order_purchase_timestamp AS TIMESTAMP) as order_purchase_timestamp,
    CAST(orders.order_delivered_customer_date AS TIMESTAMP) as order_delivered_customer_date
FROM
    'data/raw/olist_orders_dataset.csv' AS orders
WHERE
    CAST(orders.order_delivered_customer_date AS TIMESTAMP) < CAST(orders.order_purchase_timestamp AS TIMESTAMP)
    AND CAST(orders.order_delivered_customer_date AS TIMESTAMP) IS NOT NULL
    AND CAST(orders.order_purchase_timestamp AS TIMESTAMP) IS NOT NULL;

-- 5. Financial Reconciliation

WITH order_payments AS (
    SELECT 
        order_id,
        SUM(payment_value) AS total_payment_value
    FROM 
        'data/raw/olist_order_payments_dataset.csv'
    GROUP BY order_id
),

order_items_cost AS(
    SELECT
        order_items.order_id,
        ROUND(SUM(order_items.price + order_items.freight_value), 2) AS total_items_cost
    FROM 
        'data/raw/olist_order_items_dataset.csv' as order_items
    GROUP BY
        order_items.order_id
)

SELECT
    order_payments.order_id,
    order_payments.total_payment_value,
    order_items_cost.total_items_cost,
    ABS(order_payments.total_payment_value - order_items_cost.total_items_cost) AS difference
FROM
    order_payments
JOIN
    order_items_cost
ON
    order_payments.order_id = order_items_cost.order_id
WHERE
    order_payments.total_payment_value != order_items_cost.total_items_cost
    AND ABS(order_payments.total_payment_value - order_items_cost.total_items_cost) > 0.05