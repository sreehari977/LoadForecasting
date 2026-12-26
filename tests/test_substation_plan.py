"""Unit tests for single-substation planning, pre-outage alarms, and P90 vs P50 vs Sample."""

from pathlib import Path
import sys
import unittest
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from baseline import load_config  # noqa: E402
from substation_plan import (  # noqa: E402
    build_operator_action,
    classify_substation_alarm,
    evaluate_substation_strategy,
)


class TestSubstationPlan(unittest.TestCase):
    def test_alarm_levels_and_operator_guidance(self) -> None:
        self.assertEqual(classify_substation_alarm(15.0, 18.0, 0.90), "NORMAL")
        self.assertEqual(classify_substation_alarm(16.5, 18.0, 0.90), "WARNING")
        self.assertEqual(classify_substation_alarm(18.5, 18.0, 0.90), "CRITICAL_OVERLOAD")

        msg = build_operator_action("CRITICAL_OVERLOAD", 2.0, 1.0, 0.5, "F2_Residential_North", 0.4)
        self.assertIn("CRITICAL", msg)
        self.assertIn("battery", msg)
        self.assertIn("F2_Residential_North", msg)

    def test_p90_vs_p50_vs_sample_safety_and_labels(self) -> None:
        config = load_config(PROJECT_ROOT / "config.yaml")
        sample = pd.DataFrame({
            "date": ["2025-11-10", "2025-11-11", "2025-11-12"],
            "sub_actual_mw": [17.0, 19.5, 20.8],
            "sub_sample_lw_mw": [16.5, 17.5, 18.0],
            "sub_p10_cal": [16.2, 18.0, 19.0],
            "sub_p50": [16.9, 19.0, 20.0],
            "sub_p90_cal": [17.6, 19.8, 21.0],
            "any_outage": [0, 0, 0],
            "is_synthetic": [1, 1, 1],
            "params_assumed": [1, 1, 1],
            "top_risk_feeder": ["F2_Residential_North"] * 3,
            "top_feeder_transfer_mw": [0.0, 0.3, 0.6],
        })

        _, s_lw = evaluate_substation_strategy(sample, "sample_last_week", "sub_sample_lw_mw", config["grid"], config["costs"], 5.0)
        _, s_p50 = evaluate_substation_strategy(sample, "p50", "sub_p50", config["grid"], config["costs"], 5.0)
        _, s_p90 = evaluate_substation_strategy(sample, "p90_cal", "sub_p90_cal", config["grid"], config["costs"], 5.0)

        self.assertEqual(s_p90["is_synthetic"], 1)
        self.assertEqual(s_p90["params_assumed"], 1)
        self.assertLessEqual(s_p90["unplanned_shortage_mwh"], s_p50["unplanned_shortage_mwh"])
        self.assertLessEqual(s_p50["unplanned_shortage_mwh"], s_lw["unplanned_shortage_mwh"])


if __name__ == "__main__":
    unittest.main()
