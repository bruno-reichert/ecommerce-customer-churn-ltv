# Olist Brazilian E-Commerce Dataset

This repository uses the public Brazilian E-Commerce dataset published by Olist on Kaggle.

---

## Kaggle Download Instructions

### Option 1: Direct Browser Download (Recommended)
1. Visit the Kaggle dataset page: [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).
2. Click **Download (103 MB)**.
3. Unzip the archive and place the relational CSV files into the `data/raw/` directory.

### Option 2: Automated Download via Kaggle CLI (Optional)
If you have the Kaggle CLI installed and configured with `~/.kaggle/kaggle.json`:
```bash
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw/ --unzip
```

---

## Relational Files Used by the Pipeline (7 Core CSVs)

While the complete Kaggle archive contains 9 files (including `olist_sellers_dataset.csv` and `olist_geolocation_dataset.csv`), this customer-level retention pipeline strictly ingests the following **7 core relational CSVs**:

1. `olist_orders_dataset.csv`
2. `olist_customers_dataset.csv`
3. `olist_order_items_dataset.csv`
4. `olist_order_payments_dataset.csv`
5. `olist_order_reviews_dataset.csv`
6. `olist_products_dataset.csv`
7. `product_category_name_translation.csv`

*(Note: `olist_sellers_dataset.csv` and `olist_geolocation_dataset.csv` are unused in the current feature pipeline.)*

---

## Dataset Attribution & License Check
- **Original Publisher:** Olist and André Sionek
- **Platform:** Kaggle
- **Data License:** CC BY-NC-SA 4.0 (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International)
- **Code License:** MIT License