"""
Metrics Integrity Test.
Verifies that reports/metrics.json contains every required section and key
that the README quotes, preventing silent metric drift or overwrites.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from src.config import METRICS_JSON_PATH


def test_metrics_json_has_all_required_sections():
    """
    Asserts that reports/metrics.json contains all 7 sections written
    by the pipeline without any section overwriting another.
    """
    if not METRICS_JSON_PATH.exists():
        pytest.skip("reports/metrics.json not generated yet (skipping local audit)")

    with open(METRICS_JSON_PATH, encoding="utf-8") as f:
        metrics = json.load(f)

    required_sections = [
        "dataset_snapshots",
        "descriptive_personas",
        "out_of_time_splits",
        "baseline_scoreboard",
        "tuned_xgboost",
        "model_evaluation_summary",
        "shap_top_drivers",
        "commercial_simulation"
    ]

    for section in required_sections:
        assert section in metrics, f"Missing section '{section}' in reports/metrics.json!"

    # Verify nested critical keys quoted in README
    assert "snapshot_1_train" in metrics["dataset_snapshots"]
    assert "snapshot_2_test" in metrics["dataset_snapshots"]
    assert len(metrics["descriptive_personas"]) == 4
    assert len(metrics["baseline_scoreboard"]) == 3
    assert len(metrics["shap_top_drivers"]) == 5
    assert "strategy_scoreboard" in metrics["commercial_simulation"]
    assert "breakeven_analysis" in metrics["commercial_simulation"]