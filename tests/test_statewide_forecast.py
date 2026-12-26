"""Milestones 4 & 5 unit tests for relative statewide forecasting."""

from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from baseline import load_config  # noqa: E402
from statewide_forecast import prepare_statewide_dataset, run_statewide_forecast  # noqa: E402


class TestStatewideForecast(unittest.TestCase):
    def _make_fixture(self, n_days: int = 180) -> tuple[pd.DataFrame, pd.DataFrame]:
        rng = np.random.default_rng(7)
        dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
        temp = 27.0 + 3.0 * np.sin(np.linspace(0, np.pi, n_days)) + rng.normal(0, 0.5, n_days)
        wc_df = pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"),
            "day_of_week": dates.day_of_week,
            "is_weekend": (dates.day_of_week >= 5).astype(int),
            "month": dates.month,
            "season": ["summer" if m in (3, 4, 5) else "winter" for m in dates.month],
            "is_holiday": 0,
            "temp_evening_c": temp,
            "temp_max_c": temp + 3.0,
            "humidity_evening_pct": 75.0,
            "rain_evening_mm": 0.0,
            "is_forecast_weather": 1,
            "is_synthetic": 0,
        })
        # Upward trend (record-high test period) + temp + weekday effect.
        trend = np.linspace(4400.0, 5200.0, n_days)
        demand = trend + 45.0 * (temp - 27.0) - 90.0 * wc_df["is_weekend"] + rng.normal(0, 35.0, n_days)
        psp_df = pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"),
            "true_demand_mw": np.round(demand, 2),
            "shed_adjusted": 1,
            "is_synthetic": 0,
        })
        return psp_df, wc_df

    def test_recent_avg_is_strictly_causal(self) -> None:
        psp_df, wc_df = self._make_fixture(60)
        orig, _ = prepare_statewide_dataset(psp_df, wc_df, issue_lag_days=1, recent_window_days=14)
        mutated_psp = psp_df.copy()
        mutated_psp.loc[40, "true_demand_mw"] = 99999.0
        mutated, _ = prepare_statewide_dataset(mutated_psp, wc_df, issue_lag_days=1, recent_window_days=14)
        self.assertEqual(float(orig.loc[40, "recent_avg_mw"]), float(mutated.loc[40, "recent_avg_mw"]))

    def test_relative_quantile_forecast_runs_and_extrapolates(self) -> None:
        config = load_config(PROJECT_ROOT / "config.yaml")
        psp_df, wc_df = self._make_fixture(200)
        out_df, metrics_df = run_statewide_forecast(psp_df, wc_df, config["forecasting"], config["statewide"])

        self.assertFalse(out_df.empty)
        self.assertTrue((out_df["p10_cal"] <= out_df["p50"]).all())
        self.assertTrue((out_df["p50"] <= out_df["p90_cal"]).all())

        # Record-high test mean exceeds training max? Model should still track > 4800 MW via recent_avg_mw.
        self.assertGreater(float(out_df["p50"].mean()), 4800.0)

        models = set(metrics_df["model"].tolist())
        self.assertEqual(models, {"same_time_last_week", "lightgbm_relative_quantile"})


if __name__ == "__main__":
    unittest.main()
