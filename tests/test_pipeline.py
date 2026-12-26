"""Milestone 1 smoke and safety tests for LoadForecaster.

Runs with either standard unittest or pytest (zero extra dependencies):
  .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from baseline import compute_split_bounds, load_config, load_substation_hourly  # noqa: E402
from forecast import FEATURE_COLS, build_features, enforce_non_crossing  # noqa: E402
from optimize import solve_dispatch  # noqa: E402
from schedule import build_feeder_schedule  # noqa: E402

CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class TestLoadForecasterMilestone1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config(CONFIG_PATH)
        cls.sub_path = PROJECT_ROOT / cls.config["paths"]["synthetic_substation_csv"]
        cls.hourly = load_substation_hourly(cls.sub_path)

    def test_honesty_labels_on_processed_csvs(self) -> None:
        """Every processed prototype CSV must explicitly carry is_synthetic == 1."""
        csv_keys = [
            "synthetic_substation_csv",
            "baseline_predictions_csv",
            "baseline_metrics_csv",
            "forecast_predictions_csv",
            "forecast_metrics_csv",
            "dispatch_plan_csv",
            "feeder_schedule_csv",
            "feeder_fairness_csv",
        ]
        for key in csv_keys:
            path = PROJECT_ROOT / self.config["paths"][key]
            self.assertTrue(path.exists(), f"Missing expected CSV: {path}")
            df = pd.read_csv(path)
            self.assertIn("is_synthetic", df.columns, f"Missing is_synthetic column in {path.name}")
            self.assertTrue((df["is_synthetic"] == 1).all(), f"Unlabeled synthetic rows in {path.name}")

    def test_chronological_split_no_overlap(self) -> None:
        """Train/val/test split must partition chronologically with zero overlap."""
        train_end, val_end = compute_split_bounds(len(self.hourly), self.config["forecasting"])
        self.assertGreater(train_end, 0)
        self.assertGreater(val_end, train_end)
        self.assertLess(val_end, len(self.hourly))

        train_max = self.hourly.index[:train_end].max()
        val_min = self.hourly.index[train_end:val_end].min()
        val_max = self.hourly.index[train_end:val_end].max()
        test_min = self.hourly.index[val_end:].min()
        self.assertLess(train_max, val_min)
        self.assertLess(val_max, test_min)

    def test_features_are_strictly_causal(self) -> None:
        """Changing net_load_mw at hour t must not change any lag/rolling feature at hour t."""
        horizon = int(self.config["forecasting"]["horizon_hours"])
        target_idx = self.hourly.index[500]

        original = build_features(self.hourly, horizon_hours=horizon)
        mutated_hourly = self.hourly.copy()
        mutated_hourly.loc[target_idx, "net_load_mw"] = 9999.0
        mutated = build_features(mutated_hourly, horizon_hours=horizon)

        pd.testing.assert_series_equal(
            original.loc[target_idx, FEATURE_COLS],
            mutated.loc[target_idx, FEATURE_COLS],
        )

    def test_quantiles_never_cross(self) -> None:
        """Saved forecast quantiles and helper must maintain q10 <= q50 <= q90."""
        q10, q50, q90 = enforce_non_crossing(
            np.array([5.0, 2.0]),
            np.array([3.0, 4.0]),
            np.array([4.0, 1.0]),
        )
        self.assertTrue(np.all(q10 <= q50))
        self.assertTrue(np.all(q50 <= q90))

        preds = pd.read_csv(PROJECT_ROOT / self.config["paths"]["forecast_predictions_csv"])
        self.assertTrue((preds["q10_raw"] <= preds["q50"]).all())
        self.assertTrue((preds["q50"] <= preds["q90_raw"]).all())
        self.assertTrue((preds["q10_cal"] <= preds["q50"]).all())
        self.assertTrue((preds["q50"] <= preds["q90_cal"]).all())

    def test_lp_dispatch_balance_and_priority(self) -> None:
        """LP dispatch must conserve power, respect SOC bounds, and cut only as last resort."""
        preds = pd.read_csv(PROJECT_ROOT / self.config["paths"]["forecast_predictions_csv"]).head(48)
        dispatch = solve_dispatch(
            preds,
            grid_cfg=self.config["grid"],
            costs_cfg=self.config["costs"],
            demand_col=self.config["dispatch"]["demand_col"],
            supply_limit_override=15.0,
        )
        supply_total = (
            dispatch["grid_supply_mw"]
            + dispatch["battery_discharge_mw"]
            - dispatch["battery_charge_mw"]
            + dispatch["purchase_mw"]
            + dispatch["shedding_mw"]
        )
        max_imbalance = float(np.max(np.abs(supply_total - dispatch["demand_used_mw"])))
        self.assertLessEqual(max_imbalance, 0.01)

        cap = float(self.config["grid"]["battery_capacity_mwh"])
        self.assertTrue((dispatch["battery_soc_mwh"] >= -0.001).all())
        self.assertTrue((dispatch["battery_soc_mwh"] <= cap + 0.001).all())

        # Any hour with shedding must already have exhausted available grid supply and purchase cap.
        shed_rows = dispatch[dispatch["shedding_mw"] > 0.01]
        if not shed_rows.empty:
            self.assertTrue((shed_rows["grid_supply_mw"] >= 15.0 - 0.01).all())
            max_buy = float(self.config["grid"]["max_purchase_mw"])
            self.assertTrue((shed_rows["purchase_mw"] >= max_buy - 0.01).all())

    def test_critical_feeder_never_cut_under_stress(self) -> None:
        """Archived scheduler prototype must never cut critical feeders (e.g., F1_Hospital)."""
        preds = pd.read_csv(PROJECT_ROOT / self.config["paths"]["forecast_predictions_csv"]).head(72)
        dispatch = solve_dispatch(
            preds,
            grid_cfg=self.config["grid"],
            costs_cfg=self.config["costs"],
            demand_col=self.config["dispatch"]["demand_col"],
            supply_limit_override=14.0,
        )
        sub_df = pd.read_csv(self.sub_path)
        sched_df, _ = build_feeder_schedule(
            dispatch,
            sub_df,
            cut_threshold_mw=float(self.config["dispatch"]["cut_threshold_mw"]),
        )
        self.assertEqual(float(sched_df.loc[sched_df["is_critical"] == 1, "cut_mw"].sum()), 0.0)
        requested = float(dispatch["shedding_mw"].sum())
        assigned = float(sched_df["cut_mw"].sum())
        self.assertAlmostEqual(requested, assigned, delta=0.05)

    def test_repo_has_no_raw_data_or_secrets(self) -> None:
        """Git must not track raw datasets in data/raw, and .gitignore must protect secrets/raw files."""
        import subprocess
        result = subprocess.run(
            ["git", "ls-files", "data/raw"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        tracked_raw = [
            line.strip()
            for line in result.stdout.splitlines()
            if line.strip() and not line.strip().endswith(".gitkeep")
        ]
        self.assertEqual(tracked_raw, [], f"Raw data files tracked by git: {tracked_raw}")

        gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
        for required_entry in [".venv/", ".env", ".streamlit/secrets.toml", "data/raw/*"]:
            self.assertIn(required_entry, gitignore)


if __name__ == "__main__":
    unittest.main()
