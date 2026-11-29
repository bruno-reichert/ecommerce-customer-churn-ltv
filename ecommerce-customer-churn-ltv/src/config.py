"""
Central configuration for the Olist Churn & Retention ML pipeline.
All temporal boundaries, commercial simulation constants, and random seeds are defined here.
"""
import json
from pathlib import Path
from typing import Any

# ==========================================
# 1. Project Paths
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PROCESSED = BASE_DIR / "data" / "processed"
DATA_POWERBI = BASE_DIR / "data" / "powerbi"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_JSON_PATH = REPORTS_DIR / "metrics.json"

# ==========================================
# 2. Temporal Observation Windows (Option 2: Rolling Snapshots)
# ==========================================
OUTCOME_WINDOW_DAYS = 180

# Training Snapshot 1
T0_TRAIN_TIMESTAMP = "2017-09-01 00:00:00"

# Testing Snapshot 2
T0_TEST_TIMESTAMP = "2018-03-01 00:00:00"

# Backward compatibility alias
T0_TIMESTAMP = T0_TEST_TIMESTAMP

# ==========================================
# 3. Model & Experiment Reproducibility
# ==========================================
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ==========================================
# 4. Commercial Financial Simulation
# ==========================================
COUPON_COST = 15.00
BASE_WIN_BACK_RATE = 0.25
SENSITIVITY_WIN_BACK_RATES = [0.10, 0.25, 0.40]
SENSITIVITY_COUPON_COSTS = [10.00, 15.00, 20.00]


def update_metrics_json(section_key: str, data: dict[str, Any]) -> None:
    """
    Safely merges new metrics data into reports/metrics.json without overwriting
    other sections. Creates the file if it does not exist.
    """
    METRICS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing_metrics = {}

    if METRICS_JSON_PATH.exists():
        try:
            with open(METRICS_JSON_PATH, encoding="utf-8") as f:
                existing_metrics = json.load(f)
        except (json.JSONDecodeError, OSError):
            existing_metrics = {}

    existing_metrics[section_key] = data

    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(existing_metrics, f, indent=4)
    print(f"💾 Synced section '{section_key}' into: {METRICS_JSON_PATH}")