"""Milestone 3 unit tests for Kerala forecast weather & calendar."""

from pathlib import Path
import sys
import unittest
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fetch_weather_calendar import get_kerala_season  # noqa: E402
from baseline import load_config  # noqa: E402


class TestWeatherCalendarMilestone3(unittest.TestCase):
    def test_kerala_season_mapping(self) -> None:
        self.assertEqual(get_kerala_season(1), "winter")
        self.assertEqual(get_kerala_season(4), "summer")
        self.assertEqual(get_kerala_season(7), "sw_monsoon")
        self.assertEqual(get_kerala_season(11), "ne_monsoon")

    def test_saved_weather_calendar_outputs(self) -> None:
        config = load_config(PROJECT_ROOT / "config.yaml")
        merged_path = PROJECT_ROOT / config["paths"]["statewide_weather_calendar_csv"]
        holidays_path = PROJECT_ROOT / config["paths"]["statewide_holidays_csv"]

        if not merged_path.exists():
            self.skipTest("Weather/calendar CSV not fetched yet.")

        df = pd.read_csv(merged_path)
        self.assertGreater(len(df), 1000)
        self.assertEqual(df["date"].nunique(), len(df))
        self.assertTrue((df["is_synthetic"] == 0).all())

        # Honesty invariant: only open_meteo_prev_day1 rows may carry is_forecast_weather == 1.
        fcst_mask = df["is_forecast_weather"] == 1
        self.assertTrue((df.loc[fcst_mask, "weather_source"] == "open_meteo_prev_day1").all())
        non_fcst_mask = df["is_forecast_weather"] == 0
        self.assertTrue((df.loc[non_fcst_mask, "weather_source"] != "open_meteo_prev_day1").all())

        # Holidays review CSV exists and includes core national holidays.
        hol = pd.read_csv(holidays_path)
        self.assertTrue((hol["is_synthetic"] == 0).all())
        self.assertGreater(len(hol), 20)
        names_lower = " ".join(hol["holiday_name"].astype(str).str.lower())
        self.assertIn("republic day", names_lower)
        self.assertIn("independence day", names_lower)


if __name__ == "__main__":
    unittest.main()
