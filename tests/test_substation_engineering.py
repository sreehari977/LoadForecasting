"""Unit tests for the substation consultancy layer (adapter, audit, margins, ratings)."""

from pathlib import Path
import sys
import tempfile
import unittest
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from baseline import load_config  # noqa: E402
from feeder_forecast import compute_engineering_margins, load_feeder_ratings  # noqa: E402
from ingest_substation import standardize_substation_df  # noqa: E402


class TestSubstationEngineering(unittest.TestCase):
    def test_kw_conversion_subhourly_merge_and_zero_outage_flag(self) -> None:
        raw = pd.DataFrame({
            "datetime": [
                "2026-04-01 18:00:00",
                "2026-04-01 18:30:00",
                "2026-04-01 19:00:00",
                "2026-04-01 21:00:00",  # missing 20:00 -> missing_hours == 1
            ],
            "feeder": ["KSEB_F1", "KSEB_F1", "KSEB_F1", "KSEB_F1"],
            "load_kw": [2000, 2200, 0, 2500],
            "is_critical": [1, 1, 1, 1],
        })
        hourly, audit = standardize_substation_df(
            raw_df=raw,
            source_name="sample_kseb.csv",
            peak_start=18,
            peak_end=22,
            input_unit="kW",
            is_synthetic=0,
            min_recommended_days=180,
        )
        self.assertEqual(len(hourly), 3)
        self.assertTrue((hourly["is_synthetic"] == 0).all())
        # 18:00 & 18:30 averaged: (2.0 + 2.2) / 2 = 2.1 MW
        self.assertAlmostEqual(float(hourly.iloc[0]["net_load_mw"]), 2.1, places=3)
        # 19:00 zero reading flagged automatically as suspected outage
        self.assertEqual(int(hourly.iloc[1]["is_outage"]), 1)

        a = audit.iloc[0]
        self.assertEqual(a["unit_conversion"], "kW->MW")
        self.assertEqual(int(a["missing_hours"]), 1)
        self.assertEqual(int(a["suspected_zero_outages"]), 1)
        self.assertEqual(int(a["duplicate_subhourly_rows_merged"]), 1)
        self.assertIn("SHORT_HISTORY", str(a["history_status"]))

    def test_engineering_margins_and_real_ratings_loader(self) -> None:
        headroom, transfer = compute_engineering_margins(p90_mw=4.2, safe_limit_mw=4.0, warn_ratio=0.90)
        self.assertAlmostEqual(headroom, -0.2, places=3)
        self.assertAlmostEqual(transfer, 0.6, places=3)  # 4.2 - 3.6 = 0.6 MW

        headroom_ok, transfer_ok = compute_engineering_margins(p90_mw=3.2, safe_limit_mw=4.0, warn_ratio=0.90)
        self.assertAlmostEqual(headroom_ok, 0.8, places=3)
        self.assertAlmostEqual(transfer_ok, 0.0, places=3)

        config = load_config(PROJECT_ROOT / "config.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "feeder_ratings.csv"
            pd.DataFrame({
                "feeder_id": ["F1_Hospital"],
                "safe_limit_mw": [4.5],
                "is_critical": [1],
                "rating_source": ["KSEB_transformer_sheet"],
            }).to_csv(rpath, index=False)
            limits, crits, sources, assumed = load_feeder_ratings(rpath, config["substation_overload"])
            self.assertEqual(assumed, 0)
            self.assertEqual(limits["F1_Hospital"], 4.5)
            self.assertEqual(crits["F1_Hospital"], 1)
            self.assertEqual(sources["F1_Hospital"], "KSEB_transformer_sheet")


if __name__ == "__main__":
    unittest.main()
