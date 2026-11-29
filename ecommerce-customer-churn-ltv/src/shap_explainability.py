"""
Tree-SHAP Model Interpretability Module.
Note: Because the out-of-time model yields modest ranking signal (ROC-AUC ~0.56),
these SHAP attributions explain how the model weighs features mathematically,
rather than claiming causal behavioral findings.
"""

import sys
from pathlib import Path

# Guarantee project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib

# Headless rendering backend
import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import FIGURES_DIR, MODELS_DIR, RANDOM_SEED, update_metrics_json
from src.model_pipeline import load_out_of_time_splits

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODELS_DIR / "best_xgboost_churn_pipeline.joblib"


def clean_feature_names(raw_names: np.ndarray) -> list[str]:
    """Cleans Scikit-Learn ColumnTransformer prefixes for executive plotting."""
    clean_names = []
    for name in raw_names:
        clean = name
        for prefix in ["num__", "cat_group__", "cat_state__", "scaler__", "imputer__", "onehot__", "grouper__"]:
            clean = clean.replace(prefix, "")
        clean = clean.replace("customer_state_", "State: ")
        clean = clean.replace("favorite_category_", "Category: ")
        clean = clean.replace("_", " ").title()
        clean_names.append(clean)
    return clean_names


def run_global_shap_analysis(sample_size: int = 2500):
    """
    Computes Tree-SHAP values on a sample of out-of-time Snapshot 2
    and saves summary plots and metrics.json records.
    """
    print("=" * 65)
    print("🧠 TREE-SHAP MODEL ATTRIBUTION (Out-of-Time Snapshot 2)")
    print("=" * 65)

    if not MODEL_PATH.exists():
        print(f"❌ Model artifact not found at {MODEL_PATH}! Run src/train_xgboost.py first.")
        return

    # 1. Load Out-of-Time Test Snapshot
    _X_train, _X_val, X_test, _y_train, _y_val, _y_test, _num, _cat = load_out_of_time_splits()

    # 2. Load Pipeline Artifact
    print(f"\nLoading model pipeline from {MODEL_PATH}...")
    pipeline = joblib.load(MODEL_PATH)
    preprocessor = pipeline.named_steps["preprocessor"]
    xgb_model = pipeline.named_steps["classifier"]

    # 3. Transform X_test & extract clean names
    X_test_transformed = preprocessor.transform(X_test)
    raw_feature_names = preprocessor.get_feature_names_out()
    feature_names = clean_feature_names(raw_feature_names)

    # 4. Sample for fast SHAP computation
    rng = np.random.default_rng(RANDOM_SEED)
    sample_size = min(sample_size, len(X_test_transformed))
    sample_indices = rng.choice(len(X_test_transformed), size=sample_size, replace=False)

    X_sample = X_test_transformed[sample_indices]
    X_sample_df = pd.DataFrame(X_sample, columns=feature_names)

    # 5. Compute SHAP values
    print(f"Calculating Tree-SHAP values for {sample_size:,} test customers...")
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer(X_sample_df)

    # Plot 1: Summary Beeswarm
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values.values, X_sample_df, max_display=12, show=False)
    plt.title("Tree-SHAP Model Attribution (Impact on Repurchase Log-Odds)", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("SHAP Value (Model Feature Attribution)", fontsize=10, fontweight="bold")
    plt.tight_layout()
    beeswarm_path = FIGURES_DIR / "11_shap_summary_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"💾 Saved Beeswarm Plot: {beeswarm_path}")

    # Plot 2: Feature Importance Bar
    plt.figure(figsize=(12, 7))
    shap.summary_plot(shap_values.values, X_sample_df, plot_type="bar", max_display=12, color="#2980b9", show=False)
    plt.title("Model Feature Weighting (Mean |SHAP Value|)", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Mean |SHAP Value| (Average Impact on Model Output)", fontsize=10, fontweight="bold")
    plt.tight_layout()
    bar_path = FIGURES_DIR / "12_shap_feature_importance_bar.png"
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"💾 Saved Bar Plot: {bar_path}")

    # Extract Top 5 Drivers
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    top_driver_indices = np.argsort(mean_abs_shap)[::-1][:5]

    print("\n" + "=" * 65)
    print("📋 TOP 5 FEATURES WEIGHTED BY TUNED XGBOOST MODEL:")
    print("=" * 65)
    for rank, idx in enumerate(top_driver_indices, start=1):
        print(f"   {rank}. {feature_names[idx]:<30} (Mean |SHAP|: {mean_abs_shap[idx]:.4f})")
    print("=" * 65)

    # Record to reports/metrics.json via merge
    top_shap_records = [
        {"rank": rank, "feature": feature_names[idx], "mean_abs_shap": round(float(mean_abs_shap[idx]), 4)}
        for rank, idx in enumerate(top_driver_indices, start=1)
    ]
    update_metrics_json("shap_top_drivers", top_shap_records)
    print("💾 Saved SHAP top drivers to reports/metrics.json")


def main():
    run_global_shap_analysis(sample_size=2500)


if __name__ == "__main__":
    main()