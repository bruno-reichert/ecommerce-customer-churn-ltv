"""
Model Evaluation & Diagnostic Dashboard Module.
Evaluates Tuned XGBoost on out-of-time Snapshot 2 predicting rare repeat buyers (1.18%).
Generates a 4-panel dashboard: ROC Curve, PR Curve (vs Prevalence),
Calibration Curve, and Cumulative Lift / Gains Curve.
"""

import sys
from pathlib import Path
from typing import Any

# Guarantee project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from src.baseline_models import compute_cumulative_gains_and_lift
from src.config import FIGURES_DIR, MODELS_DIR, update_metrics_json
from src.model_pipeline import load_out_of_time_splits

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODELS_DIR / "best_xgboost_churn_pipeline.joblib"


def evaluate_on_unseen_test(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> dict[str, Any]:
    """
    Evaluates Tuned XGBoost on Snapshot 2 Test Set (repurchased_in_window = 1).
    """
    print("\n" + "=" * 70)
    print("🎯 TUNED XGBOOST EVALUATION ON OUT-OF-TIME SNAPSHOT 2")
    print("=" * 70)

    y_test_prob = pipeline.predict_proba(X_test)[:, 1]
    prevalence = float(y_test.mean())

    test_auc = roc_auc_score(y_test, y_test_prob)
    test_pr_auc = average_precision_score(y_test, y_test_prob)
    test_brier = brier_score_loss(y_test, y_test_prob)

    gains_10, lift_10 = compute_cumulative_gains_and_lift(y_test, y_test_prob, top_pct=0.10)
    gains_20, lift_20 = compute_cumulative_gains_and_lift(y_test, y_test_prob, top_pct=0.20)

    print(f"   • Test ROC-AUC:      {test_auc:.4f}")
    print(f"   • Test PR-AUC:       {test_pr_auc:.4f} (Prevalence Baseline: {prevalence:.4f})")
    print(f"   • Test Brier Score:  {test_brier:.4f}")
    print(f"   • Top 10% Lift:      {lift_10:.2f}x (Captures {gains_10:.1f}% of repeat buyers)")
    print(f"   • Top 20% Lift:      {lift_20:.2f}x (Captures {gains_20:.1f}% of repeat buyers)")

    # ==========================================
    # 4-Panel Diagnostic Plot
    # ==========================================
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 11))

    # Panel 1: ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
    ax1.plot(fpr, tpr, color="#2980b9", linewidth=2.5, label=f"Tuned XGBoost (AUC={test_auc:.4f})")
    ax1.plot([0, 1], [0, 1], color="#7f8c8d", linestyle="--", label="Random Baseline (0.50)")
    ax1.set_title("Test ROC Curve (Repurchase Prediction)", pad=12, fontweight="bold")
    ax1.set_xlabel("False Positive Rate", fontweight="bold")
    ax1.set_ylabel("True Positive Rate", fontweight="bold")
    ax1.legend(loc="lower right")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Panel 2: Precision-Recall Curve vs Prevalence
    prec, rec, _ = precision_recall_curve(y_test, y_test_prob)
    ax2.plot(rec, prec, color="#27ae60", linewidth=2.5, label=f"XGBoost (PR-AUC={test_pr_auc:.4f})")
    ax2.axhline(prevalence, color="#e74c3c", linestyle=":", linewidth=2, label=f"Prevalence Baseline ({prevalence:.4f})")
    ax2.set_title("Precision-Recall Curve vs. Prevalence", pad=12, fontweight="bold")
    ax2.set_xlabel("Recall", fontweight="bold")
    ax2.set_ylabel("Precision", fontweight="bold")
    ax2.set_ylim(0, 0.15)
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle="--", alpha=0.5)

    # Panel 3: Calibration Curve
    prob_true, prob_pred = calibration_curve(y_test, y_test_prob, n_bins=10, strategy="quantile")
    ax3.plot([0, 1], [0, 1], "k:", label="Perfect Calibration")
    ax3.plot(prob_pred, prob_true, marker="s", color="#8e44ad", linewidth=2, label=f"Tuned XGBoost (Brier={test_brier:.4f})")
    ax3.set_title("Probability Calibration (Reliability Diagram)", pad=12, fontweight="bold")
    ax3.set_xlabel("Mean Predicted Repurchase Probability", fontweight="bold")
    ax3.set_ylabel("Observed Fraction of Repeat Buyers", fontweight="bold")
    ax3.legend(loc="upper left")
    ax3.grid(True, linestyle="--", alpha=0.5)

    # Panel 4: Cumulative Gains Curve across Deciles
    deciles = np.linspace(0.05, 1.0, 20)
    gains_curve = [compute_cumulative_gains_and_lift(y_test, y_test_prob, top_pct=d)[0] for d in deciles]
    ax4.plot(deciles * 100, gains_curve, color="#d35400", linewidth=2.5, marker="o", markersize=4, label="Tuned XGBoost")
    ax4.plot([0, 100], [0, 100], color="#7f8c8d", linestyle="--", label="Random Targeting")
    ax4.axvline(10, color="#2980b9", linestyle=":", label=f"Top 10% Captures {gains_10:.1f}% ({lift_10:.2f}x Lift)")
    ax4.set_title("Cumulative Gains Curve (% of Repeat Buyers Captured)", pad=12, fontweight="bold")
    ax4.set_xlabel("Share of Cohort Targeted (%)", fontweight="bold")
    ax4.set_ylabel("Cumulative % of Repeat Buyers Captured", fontweight="bold")
    ax4.legend(loc="lower right")
    ax4.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle(f"Tuned XGBoost Evaluation: Out-of-Time Snapshot 2 (N = {len(y_test):,})", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()

    save_path = FIGURES_DIR / "10_model_evaluation_dashboard.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"💾 Saved 4-panel evaluation dashboard: {save_path}")

    eval_summary = {
        "test_roc_auc": round(test_auc, 4),
        "test_pr_auc": round(test_pr_auc, 4),
        "prevalence_baseline": round(prevalence, 4),
        "test_brier_score": round(test_brier, 4),
        "top_10_gains_pct": round(gains_10, 1),
        "top_10_lift": round(lift_10, 2),
        "top_20_gains_pct": round(gains_20, 1),
        "top_20_lift": round(lift_20, 2)
    }
    update_metrics_json("model_evaluation_summary", eval_summary)
    return eval_summary


def main():
    if not MODEL_PATH.exists():
        print(f"❌ Model artifact not found at {MODEL_PATH}! Run src/train_xgboost.py first.")
        return

    _X_train, _X_val, X_test, _y_train, _y_val, y_test, _num, _cat = load_out_of_time_splits()
    pipeline = joblib.load(MODEL_PATH)
    evaluate_on_unseen_test(pipeline, X_test, y_test)


if __name__ == "__main__":
    main()