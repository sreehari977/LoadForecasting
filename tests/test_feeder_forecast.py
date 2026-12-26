"""Milestone 8 unit tests for per-feeder forecast and overload warnings."""

from pathlib import Path
import sys
import unittest
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from baseline import load_config  # noqa: E402
from feeder_forecast import classify_overload  # noqa: E402


class TestFeederOverloadMilestone8(unittest.TestCase):
    def test_overload_classification_thresholds(self) -> None:
        self.assertEqual(classify_overload(3.0, 4.0, 0.90, 1.00), "OK")
        self.assertEqual(classify_overload(3.6, 4.0, 0.90, 1.00), "WARNING")
        self.assertEqual(classify_overload(4.0, 4.0, 0.90, 1.00), "OVERLOAD")
        self.assertEqual(classify_overload(4.5, 4.0, 0.90, 1.00), "OVERLOAD")

    def test_saved_substation_outputs_are_labeled_simulated(self) -> None:
        config = load_config(PROJECT_ROOT / "config.yaml")
        preds_path = PROJECT_ROOT / config["paths"]["substation_feeder_preds_csv"]
        if not preds_path.exists():
            self.skipTest("Substation feeder forecast CSV not generated yet.")

        df = pd.read_csv(preds_path)
        self.assertTrue((df["is_synthetic"] == 1).all())
        self.assertTrue((df["params_assumed"] == 1).all())
        self.assertTrue((df["p10_cal"] <= df["p50"]).all())
        self.assertTrue((df["p50"] <= df["p90_cal"]).all())
        self.assertTrue(df["warning_level"].isin(["OK", "WARNING", "OVERLOAD"]).all())
        self.assertEqual(df["feeder_id"].nunique(), 5)


if __name__ == "__main__":
    unittest.main()
