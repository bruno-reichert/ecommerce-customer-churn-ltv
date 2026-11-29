"""
Master Pipeline Runner for the Olist Churn & LTV Analytics Project.
Executes the full Option 2 Out-of-Time machine learning lifecycle sequentially:
1. Data Processing & Rolling Snapshot Generation (T0_train, T0_test)
2. Unsupervised RFM Customer Segmentation (Descriptive Personas on Snapshot 2)
3. Baseline Model Benchmarks & Calibration (Target: repurchased_in_window = 1)
4. Tuned XGBoost Training & PR-AUC Optimization
5. Out-of-Time Model Evaluation & Cumulative Gains
6. Global Attribution with Tree-SHAP
7. Commercial Retention & Break-Even Scenario Simulation
"""

import sys
import time
from pathlib import Path

# Guarantee project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))


def print_header(title: str):
    print("\n" + "=" * 70)
    print(f"🚀 {title.upper()}")
    print("=" * 70)


def run_full_pipeline():
    start_total = time.time()
    print_header("Starting End-to-End Olist Out-of-Time Analytics Pipeline")

    # Step 1: Data Processing & Rolling Snapshots
    print_header("Step 1/7: Processing Relational Tables & Building Snapshots")
    from src.config import T0_TEST_TIMESTAMP, T0_TRAIN_TIMESTAMP
    from src.data_processing import (
        build_snapshot_cohort,
        build_unified_orders_dataframe,
        export_snapshots,
        load_raw_tables,
    )
    tables = load_raw_tables()
    df_orders = build_unified_orders_dataframe(tables)
    df_train_snap = build_snapshot_cohort(df_orders, T0_TRAIN_TIMESTAMP)
    df_test_snap = build_snapshot_cohort(df_orders, T0_TEST_TIMESTAMP)
    export_snapshots(df_train_snap, df_test_snap, df_orders)

    # Step 2: Unsupervised RFM Segmentation (Descriptive Personas on Snapshot 2)
    print_header("Step 2/7: Customer RFM Clustering & Descriptive Personas")
    from src.segmentation import (
        assign_and_profile_personas,
        audit_rfm_distributions,
        extract_rfm_table,
        preprocess_rfm_for_clustering,
    )
    rfm = extract_rfm_table(df_test_snap)
    audit_rfm_distributions(rfm)
    _df_transformed, scaled_matrix, _scaler = preprocess_rfm_for_clustering(rfm)
    df_customers_with_persona = assign_and_profile_personas(rfm, scaled_matrix, df_test_snap, k=4)

    # Prepare Out-of-Time Partitions
    from src.model_pipeline import load_out_of_time_splits, prepare_features_and_target
    X_train, X_val, X_test, y_train, y_val, y_test, num_cols, cat_cols = load_out_of_time_splits()

    # Step 3: Baseline Models & Calibration
    print_header("Step 3/7: Running Repurchase Baseline Benchmarks")
    from src.baseline_models import run_baseline_benchmarks
    run_baseline_benchmarks(X_train, X_test, y_train, y_test, num_cols, cat_cols)

    # Step 4: XGBoost Modeling & Tuning
    print_header("Step 4/7: Training & Tuning XGBoost Pipeline")
    from src.train_xgboost import train_and_tune_xgboost
    pipeline = train_and_tune_xgboost(
        X_train, y_train, X_val, y_val, X_test, y_test, num_cols, cat_cols
    )

    # Step 5: Model Evaluation & Cumulative Lift
    print_header("Step 5/7: Out-of-Time Evaluation & Calibration")
    from src.model_evaluation import evaluate_on_unseen_test
    evaluate_on_unseen_test(pipeline, X_test, y_test)

    # Step 6: SHAP Attribution
    print_header("Step 6/7: Computing Tree-SHAP Feature Attribution")
    from src.shap_explainability import run_global_shap_analysis
    run_global_shap_analysis(sample_size=2500)

    # Step 7: Commercial Retention Scenario Simulation
    print_header("Step 7/7: Executing Commercial Retention & Break-Even Simulation")
    from src.financial_simulation import run_honest_scenario_simulation
    X_eval, y_eval, _, _ = prepare_features_and_target(df_customers_with_persona)
    run_honest_scenario_simulation(pipeline, X_eval, y_eval, df_customers_with_persona)

    elapsed_total = time.time() - start_total
    print_header(f"All 7 Pipeline Steps Completed Successfully in {elapsed_total:.1f}s!")


if __name__ == "__main__":
    run_full_pipeline()