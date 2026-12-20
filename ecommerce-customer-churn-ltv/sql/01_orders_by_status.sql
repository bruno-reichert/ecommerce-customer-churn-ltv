/*
Exercise 1: Warm-up
1. Count orders by status.
2. Count customers using customer_unique_id vs. customer_id, and explain the difference.

Key Takeaway:
- customer_id is a transaction-scoped ID generated per order.
- customer_unique_id is the actual customer identity across multiple purchases.
- Out of 99,441 records, there are 96,096 unique customers, showing a very low (~3.4%) repeat purchase rate.
*/

-- 1. Orders by status
SELECT 
    order_status,
    COUNT(*) AS total_orders
FROM 'data/raw/olist_orders_dataset.csv'
GROUP BY order_status
ORDER BY total_orders DESC;

-- 2. Customer ID vs. Unique Customer count
SELECT 
    COUNT(customer_id) AS total_customer_ids,
    COUNT(DISTINCT customer_unique_id) AS total_unique_customers,
    COUNT(customer_id) - COUNT(DISTINCT customer_unique_id) AS repeat_order_difference
FROM 'data/raw/olist_customers_dataset.csv';