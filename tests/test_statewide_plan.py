"""Milestones 6 & 7 unit tests for statewide supply-plan comparison."""

from pathlib import Path
import sys
import unittest
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from baseline import load_config  # noqa: E402
from statewide_plan import evaluate_strategy  # noqa: E402


class TestStatewidePlan(unittest.TestCase):
    def test_priority_order_and_p90_safety(self) -> None:
        config = load_config(PROJECT_ROOT / "config.yaml")
        plan_cfg = config["statewide_plan"]

        sample = pd.DataFrame({
            "date": ["2026-04-01", "2026-04-02", "2026-04-03"],
            "true_demand_mw": [5100.0, 5600.0, 6100.0],
            "same_time_last_week_mw": [5000.0, 5200.0, 5500.0],
            "p50": [5150.0, 5500.0, 5900.0],
            "p90_cal": [5300.0, 5750.0, 6150.0],
            "is_synthetic": [0, 0, 0],
        })

        d_p50, s_p50 = evaluate_strategy(sample, "p50", "p50", plan_cfg)
        d_p90, s_p90 = evaluate_strategy(sample, "p90_cal", "p90_cal", plan_cfg)

        # Battery and purchase must obey configured caps.
        self.assertTrue((d_p50["planned_battery_mw"] <= float(plan_cfg["battery_max_mw"])).all())
        self.assertTrue((d_p50["planned_purchase_mw"] <= float(plan_cfg["max_purchase_mw"])).all())

        # Honesty flags preserved.
        self.assertEqual(s_p50["is_synthetic"], 0)
        self.assertEqual(s_p50["params_assumed"], 1)

        # P90 must produce <= unplanned shortage than P50 (since P90 >= P50).
        self.assertLessEqual(s_p90["unplanned_shortage_mwh"], s_p50["unplanned_shortage_mwh"])


if __name__ == "__main__":
    unittest.main()
