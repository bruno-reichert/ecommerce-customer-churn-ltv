/*
Exercise 3: Top 10 Product Categories by Revenue
Chains orders items, products, and English translations.

Key Findings:
- Health & Beauty (R$ 1.26M) and Watches & Gifts (R$ 1.21M) are the top revenue-generating categories.
- Bed, Bath & Table moved the highest physical unit volume (11,115 items), but ranked 3rd in revenue due to lower average item price.
*/

SELECT
    translated_names.product_category_name_english,
    ROUND(SUM(order_items.price), 2) AS total_revenue,
    COUNT(*) as total_items_sold
FROM
    'data/raw/olist_products_dataset.csv' AS products
JOIN
    'data/raw/olist_order_items_dataset.csv' AS order_items
ON
    order_items.product_id = products.product_id
JOIN
    'data/raw/product_category_name_translation.csv' AS translated_names
ON
    translated_names.product_category_name = products.product_category_name
GROUP BY
    translated_names.product_category_name_english
ORDER BY
    total_revenue DESC
LIMIT 10;
