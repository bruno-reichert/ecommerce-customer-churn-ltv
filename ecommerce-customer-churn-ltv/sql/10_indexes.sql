/*
Exercise 10: Indexes & Execution Plans
Demonstrates EXPLAIN query plans and evaluates table scanning vs indexing.

Key Learnings:
- EXPLAIN reveals the optimizer's physical plan (e.g. Seq Scan vs Hash Join).
- In traditional row-based OLTP databases (Postgres), B-Tree indexes convert O(N) table scans 
  into O(log N) index seeks for point lookups and foreign key joins.
- In columnar OLAP engines (DuckDB), vectorized sequential scans in CPU cache often outperform 
  index lookups on analytical tables.
- Trade-off: Indexes accelerate SELECT reads but add storage overhead and penalize write/insert latency.
*/

CREATE TABLE orders AS SELECT * FROM 'data/raw/olist_orders_dataset.csv';
CREATE TABLE customers AS SELECT * FROM 'data/raw/olist_customers_dataset.csv';

EXPLAIN
SELECT 
    orders.order_id,
    customers.customer_state
FROM
    customers
JOIN
    orders
ON
    orders.customer_id = customers.customer_id;

CREATE INDEX idx_orders_customer_id ON orders(customer_id);

EXPLAIN
SELECT
    *
FROM
    orders
WHERE
    customer_id = '9ef432eb6251297304e76186b10a928d'
