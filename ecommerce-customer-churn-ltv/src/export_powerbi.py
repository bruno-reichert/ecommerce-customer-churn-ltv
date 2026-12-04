"""
Power BI Star Schema Export Module.
Synchronizes Power BI dimensional tables (dim_customers, fact_orders, dim_monthly_summary)
with the Option 2 Out-of-Time Rolling Snapshot (T0 = 2018-03-01),
rare-class repurchase probabilities, and Top-k% targeting tiers.
"""

import sys
from pathlib import Path

# Guarantee project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd

from src.config import DATA_POWERBI, DATA_PROCESSED, MODELS_DIR, T0_TEST_TIMESTAMP
from src.model_pipeline import prepare_features_and_target

DATA_POWERBI.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODELS_DIR / "best_xgboost_churn_pipeline.joblib"


def export_powerbi_star_schema():
    print("=" * 70)
    print("📊 EXPORTING POWER BI STAR SCHEMA DATA TABLES (Option 2 Synced)")
    print("=" * 70)

    orders_path = DATA_PROCESSED / "orders_clean.parquet"
    cust_path = DATA_PROCESSED / "customer_features.parquet"

    if not orders_path.exists() or not cust_path.exists():
        print(f"❌ Parquet files not found in {DATA_PROCESSED}! Run run_pipeline.py first.")
        return

    if not MODEL_PATH.exists():
        print(f"❌ Model artifact not found at {MODEL_PATH}! Run run_pipeline.py first.")
        return

    print("Loading processed Parquet datasets...")
    df_orders = pd.read_parquet(orders_path)
    df_customers = pd.read_parquet(cust_path)

    # 1. Score Snapshot 2 Customers with Tuned XGBoost
    print(f"Loading Tuned XGBoost model from {MODEL_PATH}...")
    pipeline = joblib.load(MODEL_PATH)
    X, _, _, _ = prepare_features_and_target(df_customers)

    print(f"Scoring all {len(X):,} Snapshot 2 customers for repurchase probability...")
    df_customers["repurchase_probability"] = pipeline.predict_proba(X)[:, 1].round(6)
    df_customers["churn_probability"] = (1.0 - df_customers["repurchase_probability"]).round(6)

    # Sort descending by repurchase_probability to assign exact Top-k% targeting flags
    df_customers = df_customers.sort_values(
        by="repurchase_probability", ascending=False
    ).reset_index(drop=True)
    df_customers["repurchase_rank"] = df_customers.index + 1

    n_total = len(df_customers)
    top_10_cutoff = int(n_total * 0.10)  # 5,552
    top_20_cutoff = int(n_total * 0.20)  # 11,105

    df_customers["is_top_10_pct"] = (df_customers["repurchase_rank"] <= top_10_cutoff).astype(int)
    df_customers["is_top_20_pct"] = (df_customers["repurchase_rank"] <= top_20_cutoff).astype(int)

    def assign_tier(rank: int) -> str:
        if rank <= top_10_cutoff:
            return "1. Top 10% Priority"
        elif rank <= top_20_cutoff:
            return "2. Top 11-20% Secondary"
        return "3. Remaining 80%"

    df_customers["targeting_tier"] = df_customers["repurchase_rank"].apply(assign_tier)

    # ==========================================
    # 2. Build Dimension Table: dim_customers.csv
    # ==========================================
    print("\n--- 1. Building 'dim_customers.csv' ---")
    if "persona" not in df_customers.columns:
        df_customers["persona"] = "Unassigned"

    dim_customers = df_customers[[
        "customer_unique_id",
        "customer_state",
        "favorite_category",
        "persona",
        "repurchased_in_window",
        "is_churned",
        "repurchase_probability",
        "churn_probability",
        "repurchase_rank",
        "is_top_10_pct",
        "is_top_20_pct",
        "targeting_tier",
        "total_orders",
        "total_spend",
        "recency_days",
        "avg_review_score",
        "avg_delivery_days",
        "max_delivery_delay"
    ]].copy()

    dim_customers["outcome_status"] = dim_customers["repurchased_in_window"].map({
        1: "Repurchased (180d)",
        0: "Churned / No Repurchase"
    })

    cust_out = DATA_POWERBI / "dim_customers.csv"
    dim_customers.to_csv(cust_out, index=False)
    print(f"✅ Exported dim_customers: {len(dim_customers):,} rows -> {cust_out}")
    print(f"   • Top 10% Flagged: {dim_customers['is_top_10_pct'].sum():,} | Repurchasers caught: {dim_customers[dim_customers['is_top_10_pct'] == 1]['repurchased_in_window'].sum():,}")

    # ==========================================
    # 3. Build Fact Table: fact_orders.csv
    # ==========================================
    print("\n--- 2. Building 'fact_orders.csv' ---")
    t0 = pd.to_datetime(T0_TEST_TIMESTAMP)

    df_orders["order_month"] = df_orders["order_purchase_timestamp"].dt.strftime("%Y-%m")
    df_orders["order_date"] = df_orders["order_purchase_timestamp"].dt.strftime("%Y-%m-%d")
    df_orders["is_pre_t0_order"] = (df_orders["order_purchase_timestamp"] <= t0).astype(int)

    # Operational metrics for all delivered orders
    df_orders["actual_delivery_days"] = (
        (df_orders["order_delivered_customer_date"] - df_orders["order_purchase_timestamp"]).dt.total_seconds() / 86400.0
    ).clip(lower=0)
    df_orders["delivery_delay_days"] = (
        (df_orders["order_delivered_customer_date"] - df_orders["order_estimated_delivery_date"]).dt.total_seconds() / 86400.0
    )
    df_orders["is_late_delivery"] = (df_orders["delivery_delay_days"] > 0).astype(int)
    df_orders["freight_ratio"] = df_orders["total_freight_value"] / (df_orders["total_item_value"] + 0.001)

    # Keep only orders belonging to Snapshot 2 customers to guarantee 1:* referential integrity
    eligible_ids = set(dim_customers["customer_unique_id"])
    df_orders_eligible = df_orders[df_orders["customer_unique_id"].isin(eligible_ids)].copy()

    fact_orders = df_orders_eligible[[
        "order_id",
        "customer_unique_id",
        "order_date",
        "order_month",
        "is_pre_t0_order",
        "customer_state",
        "clean_category",
        "total_items",
        "total_item_value",
        "total_freight_value",
        "total_payment_value",
        "primary_payment_type",
        "max_installments",
        "actual_delivery_days",
        "delivery_delay_days",
        "is_late_delivery",
        "freight_ratio",
        "review_score"
    ]].copy()
    fact_orders["is_late_delivery_label"] = fact_orders["is_late_delivery"].map({1: "Late", 0: "On-Time / Early"})

    orders_out = DATA_POWERBI / "fact_orders.csv"
    fact_orders.to_csv(orders_out, index=False)
    print(f"✅ Exported fact_orders: {len(fact_orders):,} rows -> {orders_out}")

    # ==========================================
    # 4. Build Monthly Summary: dim_monthly_summary.csv
    # ==========================================
    print("\n--- 3. Building 'dim_monthly_summary.csv' ---")
    monthly_df = df_orders.groupby("order_month").agg(
        total_orders=("order_id", "count"),
        total_gmv=("total_payment_value", "sum"),
        avg_order_value=("total_payment_value", "mean"),
        avg_delivery_days=("actual_delivery_days", "mean"),
        late_delivery_rate=("is_late_delivery", "mean"),
        avg_review_score=("review_score", "mean")
    ).reset_index()

    monthly_df = monthly_df[
        (monthly_df["order_month"] >= "2017-01") & 
        (monthly_df["order_month"] <= "2018-08")
    ].reset_index(drop=True)

    monthly_df["late_delivery_rate"] = (monthly_df["late_delivery_rate"] * 100).round(2)
    monthly_df["total_gmv"] = monthly_df["total_gmv"].round(2)
    monthly_df["avg_order_value"] = monthly_df["avg_order_value"].round(2)
    monthly_df["avg_delivery_days"] = monthly_df["avg_delivery_days"].round(1)
    monthly_df["avg_review_score"] = monthly_df["avg_review_score"].round(2)

    monthly_out = DATA_POWERBI / "dim_monthly_summary.csv"
    monthly_df.to_csv(monthly_out, index=False)
    print(f"✅ Exported dim_monthly_summary: {len(monthly_df):,} months -> {monthly_out}")

    print("\n" + "=" * 70)
    print(f"🎉 ALL POWER BI STAR SCHEMA TABLES READY IN {DATA_POWERBI}")
    print("=" * 70)


if __name__ == "__main__":
    export_powerbi_star_schema()