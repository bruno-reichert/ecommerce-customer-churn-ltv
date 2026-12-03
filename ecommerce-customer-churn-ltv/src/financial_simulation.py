"""
Commercial Retention & Break-Even Scenario Analysis Module.
Evaluates Top-k% model targeting strictly on held-out Snapshot 2 (T0 = 2018-03-01).
Implements:
1. Natural Repurchasers Captured (ML vs. Random Targeting at identical N).
2. Break-Even Incremental Conversion Rate across voucher unit costs (vs. 1.18% prevalence).
3. Descriptive Persona Composition & Natural Repurchase Rates inside the Top 10% slice.
4. Non-destructive export to reports/metrics.json and 2-panel Figure 15.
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
from src.config import (
    COUPON_COST,
    DATA_PROCESSED,
    FIGURES_DIR,
    METRICS_JSON_PATH,
    MODELS_DIR,
    SENSITIVITY_COUPON_COSTS,
    update_metrics_json,
)
from src.model_pipeline import prepare_features_and_target

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODELS_DIR / "best_xgboost_churn_pipeline.joblib"


def run_honest_scenario_simulation(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    df_test_full: pd.DataFrame
) -> dict[str, Any]:
    """
    Executes commercial targeting & break-even scenario analysis on Snapshot 2.
    """
    print("=" * 75)
    print("💰 COMMERCIAL TARGETING & BREAK-EVEN SCENARIO ANALYSIS (Snapshot 2)")
    print("=" * 75)

    n_total = len(df_test_full)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    sim_df = df_test_full.copy().reset_index(drop=True)
    sim_df["repurchase_prob"] = y_prob
    sim_df["y_true"] = y_test.values
    sim_df = sim_df.sort_values(by="repurchase_prob", ascending=False).reset_index(drop=True)

    total_repurchasers = int(sim_df["y_true"].sum())
    prevalence = total_repurchasers / n_total
    total_spend_potential = float((sim_df["y_true"] * sim_df["total_spend"]).sum())
    avg_repurchaser_spend = total_spend_potential / total_repurchasers if total_repurchasers > 0 else 0.0

    print(f"Test Cohort Size:               {n_total:,}")
    print(f"Natural Repurchasers:           {total_repurchasers:,} ({prevalence*100:.2f}%)")
    print(f"Avg Spend per Repurchaser:      R$ {avg_repurchaser_spend:,.2f}")

    # ==========================================
    # 1. Targeting Comparison: ML vs. Random at Identical N
    # ==========================================
    tiers = [
        ("Top 10% ML-Targeted", 0.10),
        ("Top 20% ML-Targeted", 0.20),
        ("Blanket Outreach (100%)", 1.00)
    ]

    strategy_rows = []
    for label, pct in tiers:
        k = int(n_total * pct)
        top_slice = sim_df.iloc[:k]

        campaign_cost = k * COUPON_COST
        ml_captured = int(top_slice["y_true"].sum())
        ml_capture_pct = (ml_captured / total_repurchasers) * 100.0 if total_repurchasers > 0 else 0.0
        slice_nat_rate = (ml_captured / k) * 100.0 if k > 0 else 0.0

        random_expected = total_repurchasers * pct
        random_capture_pct = pct * 100.0
        extra_repurchasers = ml_captured - random_expected

        strategy_rows.append({
            "Strategy": label,
            "Targeted (N)": k,
            "Campaign Cost (R$)": round(campaign_cost, 2),
            "ML Repurchasers Captured": ml_captured,
            "ML Capture Share (%)": round(ml_capture_pct, 1),
            "Random Expected Captured": round(random_expected, 1),
            "Random Capture Share (%)": round(random_capture_pct, 1),
            "Extra vs. Random (Users)": round(extra_repurchasers, 1),
            "Slice Natural Rate (%)": round(slice_nat_rate, 2)
        })

    strat_df = pd.DataFrame(strategy_rows)
    print("\n📊 TARGETING COMPARISON: ML RANKING vs. RANDOM BASELINE (R$ 15.00 Voucher):")
    print(strat_df.to_string(index=False))

    # ==========================================
    # 2. Break-Even Incremental Conversion Table
    # ==========================================
    print("\n--- Break-Even Conversion Analysis (Incremental Conversion Needed for Net Zero) ---")
    breakeven_rows = []
    for cost in SENSITIVITY_COUPON_COSTS:
        # break_even_conversion = voucher_cost / avg_repurchaser_spend
        be_conv = cost / avg_repurchaser_spend if avg_repurchaser_spend > 0 else 1.0
        multiple = be_conv / prevalence if prevalence > 0 else 0.0

        breakeven_rows.append({
            "Voucher Cost (R$)": f"R$ {cost:.2f}",
            "Avg Repurchaser Spend (R$)": round(avg_repurchaser_spend, 2),
            "Break-Even Conversion (%)": round(be_conv * 100, 2),
            "Natural Rate (%)": round(prevalence * 100, 2),
            "Multiple of Natural Rate": round(multiple, 1)
        })

    be_df = pd.DataFrame(breakeven_rows)
    print("\n📋 BREAK-EVEN CONVERSION TABLE:")
    print(be_df.to_string(index=False))

    # ==========================================
    # 3. Descriptive Persona Composition in Top 10% Slice
    # ==========================================
    top_10k = int(n_total * 0.10)
    top_10_slice = sim_df.iloc[:top_10k]
    persona_rows = []

    if "persona" in top_10_slice.columns:
        print("\n--- Descriptive Persona Composition & Natural Repurchase Rate (Top 10% Slice) ---")
        for persona, group in top_10_slice.groupby("persona"):
            n_p = len(group)
            rep_p = int(group["y_true"].sum())
            share_top10 = (n_p / top_10k) * 100.0
            nat_rate_p = (rep_p / n_p) * 100.0 if n_p > 0 else 0.0

            persona_rows.append({
                "Persona": persona,
                "Targeted in Top 10%": n_p,
                "Share of Top 10% (%)": round(share_top10, 1),
                "Repurchasers": rep_p,
                "Natural Repurchase Rate (%)": round(nat_rate_p, 2)
            })

        persona_df = pd.DataFrame(persona_rows).sort_values(by="Natural Repurchase Rate (%)", ascending=False)
        print(persona_df.to_string(index=False))
    else:
        print("\n⚠️ Persona column not present. Run src/segmentation.py first.")

    # ==========================================
    # 4. Generate 2-Panel Executive Figure 15
    # ==========================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Panel 1: Repurchasers Captured (%): ML vs Random
    deciles = ["Top 10%", "Top 20%", "Top 50%", "100% (Blanket)"]
    pcts = [0.10, 0.20, 0.50, 1.00]
    ml_shares = [
        (sim_df.iloc[:int(n_total * p)]["y_true"].sum() / total_repurchasers) * 100.0
        for p in pcts
    ]
    rand_shares = [p * 100.0 for p in pcts]

    x = np.arange(len(deciles))
    width = 0.35
    bars1 = ax1.bar(x - width/2, ml_shares, width, label="Tuned XGBoost Ranking", color="#2980b9")
    bars2 = ax1.bar(x + width/2, rand_shares, width, label="Random Targeting (Same N)", color="#95a5a6", alpha=0.8)

    for b in bars1:
        ax1.annotate(f"{b.get_height():.1f}%", (b.get_x() + b.get_width()/2, b.get_height()),
                     xytext=(0, 4), textcoords="offset points", ha="center", fontweight="bold", fontsize=9)
    for b in bars2:
        ax1.annotate(f"{b.get_height():.0f}%", (b.get_x() + b.get_width()/2, b.get_height()),
                     xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)

    ax1.set_title("Share of Natural Repurchasers Captured: ML vs. Random", pad=15, fontweight="bold")
    ax1.set_ylabel("% of Total Repurchasers Captured", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(deciles)
    ax1.set_ylim(0, 115)
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Panel 2: Break-Even Conversion Rate vs. Natural Prevalence
    be_costs = [row["Voucher Cost (R$)"] for row in breakeven_rows]
    be_rates = [row["Break-Even Conversion (%)"] for row in breakeven_rows]
    multiples = [row["Multiple of Natural Rate"] for row in breakeven_rows]

    bars_be = ax2.bar(be_costs, be_rates, color=["#27ae60", "#f39c12", "#e74c3c"], width=0.45, alpha=0.85)
    ax2.axhline(prevalence * 100, color="#2c3e50", linestyle="--", linewidth=2,
                label=f"Natural Repurchase Rate ({prevalence*100:.2f}%)")

    for b, mult in zip(bars_be, multiples):
        h = b.get_height()
        ax2.annotate(f"{h:.1f}%\n({mult:.1f}x natural)", (b.get_x() + b.get_width()/2, h),
                     xytext=(0, 6), textcoords="offset points", ha="center", fontweight="bold", fontsize=10)

    ax2.set_title("Break-Even Conversion Rate Required by Voucher Cost", pad=15, fontweight="bold")
    ax2.set_xlabel("Voucher Cost per Targeted Customer (R$)", fontweight="bold")
    ax2.set_ylabel("Required Incremental Conversion (%)", fontweight="bold")
    ax2.set_ylim(0, max(be_rates) + 4)
    ax2.legend(loc="upper left")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Commercial Scenario Analysis: Natural Capture Lift & Break-Even Thresholds", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()

    save_path = FIGURES_DIR / "15_financial_simulation_roi.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n💾 Saved updated scenario figure: {save_path}")

    # ==========================================
    # 5. Merge Clean Metrics into reports/metrics.json
    # ==========================================
    simulation_export = {
        "test_cohort_size": n_total,
        "repurchased_count": total_repurchasers,
        "prevalence_rate_pct": round(prevalence * 100, 2),
        "avg_repurchaser_spend_brl": round(avg_repurchaser_spend, 2),
        "strategy_scoreboard": strategy_rows,
        "breakeven_analysis": breakeven_rows,
        "persona_payoff_top10": persona_rows
    }

    update_metrics_json("commercial_simulation", simulation_export)
    print(f"💾 Merged commercial simulation metrics into: {METRICS_JSON_PATH}")

    return simulation_export


def main():
    if not MODEL_PATH.exists():
        print(f"❌ Model artifact not found at {MODEL_PATH}! Run src/train_xgboost.py first.")
        return

    test_snap_path = DATA_PROCESSED / "customer_features_test.parquet"
    df_test_full = pd.read_parquet(test_snap_path)

    cust_path = DATA_PROCESSED / "customer_features.parquet"
    if cust_path.exists():
        cust_df = pd.read_parquet(cust_path)
        if "persona" in cust_df.columns:
            df_test_full = df_test_full.merge(
                cust_df[["customer_unique_id", "persona"]],
                on="customer_unique_id",
                how="left"
            )
            df_test_full["persona"] = df_test_full["persona"].fillna("Unassigned")

    X_test, y_test, _, _ = prepare_features_and_target(df_test_full)

    pipeline = joblib.load(MODEL_PATH)
    run_honest_scenario_simulation(pipeline, X_test, y_test, df_test_full)


if __name__ == "__main__":
    main()