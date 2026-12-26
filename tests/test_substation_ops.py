"""Unit tests for advanced substation control-room operations helpers."""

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
from substation_ops import (  # noqa: E402
    append_shift_log,
    build_lead_time_alerts,
    build_safe_transfer_map,
    classify_outage_events,
    compute_coincident_peaks,
    compute_dynamic_safe_limit,
    compute_electrical_proxies,
    load_shift_log,
)


class TestSubstationOps(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config(PROJECT_ROOT / "config.yaml")
        cls.elec = cls.config["substation_overload"]["electrical"]
        cls.adj = cls.config["substation_overload"]["feeder_adjacency"]

    def test_dynamic_rating_and_electrical_proxies(self) -> None:
        # Hot afternoon (36 C > 30 C) derates rating; cool night (24 C) boosts slightly.
        hot_lim = compute_dynamic_safe_limit(18.0, 36.0, self.elec)
        cool_lim = compute_dynamic_safe_limit(18.0, 24.0, self.elec)
        self.assertLess(hot_lim, 18.0)
        self.assertGreater(cool_lim, 18.0)

        px = compute_electrical_proxies(load_mw=18.0, safe_limit_mw=18.0, ambient_temp_c=35.0, elec_cfg=self.elec)
        self.assertGreater(px["apparent_mva"], 18.0)
        self.assertGreater(px["est_oil_temp_c"], 75.0)
        self.assertIn(px["thermal_status"], {"HIGH_TEMP", "CRITICAL_TEMP"})

    def test_coincident_peak_lte_sum_of_peaks(self) -> None:
        df = pd.DataFrame({
            "timestamp": ["2025-11-10 18:00:00", "2025-11-10 18:00:00", "2025-11-10 20:00:00", "2025-11-10 20:00:00"],
            "feeder_id": ["F1", "F2", "F1", "F2"],
            "is_evening_peak": [1, 1, 1, 1],
            "net_load_mw": [3.0, 2.0, 2.0, 4.0],
            "temperature_c": [28.0, 28.0, 27.0, 27.0],
        })
        res = compute_coincident_peaks(df)
        self.assertEqual(float(res.iloc[0]["coincident_peak_mw"]), 6.0)
        self.assertEqual(float(res.iloc[0]["sum_of_feeder_peaks_mw"]), 7.0)
        self.assertLess(float(res.iloc[0]["diversity_ratio"]), 1.0)

    def test_safe_transfer_map_respects_neighbor_headroom(self) -> None:
        day_df = pd.DataFrame({
            "feeder_id": ["F1_Hospital", "F2_Residential_North", "F4_Commercial"],
            "is_critical": [1, 0, 0],
            "p90_cal": [3.8, 3.0, 4.0],
            "safe_limit_mw": [3.8, 4.8, 4.2],  # F2 has 0.9*4.8-3.0 = 1.32 MW safe room; F4 has 0
        })
        tm = build_safe_transfer_map(day_df, self.adj, warn_ratio=0.90)
        f1 = tm[tm["source_feeder"] == "F1_Hospital"].iloc[0]
        self.assertEqual(f1["transfer_status"], "SAFE_TARGET")
        self.assertEqual(f1["best_neighbor"], "F2_Residential_North")

    def test_lead_time_alerts_and_outage_classifier(self) -> None:
        lt = build_lead_time_alerts(17.5, 18.0, 32.0, 29.0, 0.90)
        self.assertEqual(len(lt), 3)
        self.assertGreater(float(lt.iloc[2]["adjusted_p90_mw"]), float(lt.iloc[0]["adjusted_p90_mw"]))

        hourly = pd.DataFrame({
            "timestamp": ["2025-11-10 19:00:00", "2025-11-10 03:00:00"],
            "feeder_id": ["F2_Residential_North", "F3_Residential_South"],
            "is_critical": [0, 0],
            "hour": [19, 3],
            "temperature_c": [29.0, 24.0],
            "net_load_mw": [0.0, 0.0],
            "is_outage": [1, 1],
        })
        out = classify_outage_events(hourly, self.config["substation_overload"]["safe_limits_mw"])
        self.assertEqual(len(out), 2)
        self.assertEqual(out.iloc[0]["fault_class"], "unclassified_peak_outage")

    def test_shift_handover_log_persists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "shift.csv"
            append_shift_log(log_path, "2025-12-30", "Evening", "AE Nair", "CRITICAL_OVERLOAD", True, "Battery pre-charged.")
            loaded = load_shift_log(log_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded.iloc[0]["acknowledged"], "Yes")


if __name__ == "__main__":
    unittest.main()
