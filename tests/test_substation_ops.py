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
    append_audit_event,
    append_shift_log,
    assess_forecast_trust,
    build_lead_time_alerts,
    build_safe_transfer_map,
    classify_outage_events,
    compute_coincident_peaks,
    compute_dynamic_safe_limit,
    compute_electrical_proxies,
    evaluate_model_drift,
    load_audit_trail,
    load_shift_log,
    verify_audit_chain,
)


class TestSubstationOps(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config(PROJECT_ROOT / "config.yaml")
        cls.elec = cls.config["substation_overload"]["electrical"]
        cls.adj = cls.config["substation_overload"]["feeder_adjacency"]
        cls.hitl = cls.config["substation_overload"]["hitl"]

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

    def test_locked_feeder_excluded_from_transfer_targets(self) -> None:
        day_df = pd.DataFrame({
            "feeder_id": ["F1_Hospital", "F2_Residential_North", "F4_Commercial"],
            "is_critical": [1, 0, 0],
            "p90_cal": [3.8, 3.0, 3.0],
            "safe_limit_mw": [3.8, 4.8, 4.2],  # Both F2 and F4 have room; locking F2 must route to F4
        })
        tm = build_safe_transfer_map(day_df, self.adj, warn_ratio=0.90, locked_feeders=["F2_Residential_North"])
        f2 = tm[tm["source_feeder"] == "F2_Residential_North"].iloc[0]
        f1 = tm[tm["source_feeder"] == "F1_Hospital"].iloc[0]
        self.assertEqual(f2["transfer_status"], "LOCKED_OUT")
        self.assertEqual(f1["best_neighbor"], "F4_Commercial")
        self.assertIn("bypassed locked: F2_Residential_North", f1["recommendation"])

    def test_audit_trail_append_only_hash_chain_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ap = Path(tmp) / "audit.csv"
            append_audit_event(
                ap, "2025-12-28", "AE Nair", "WARNING", 17.2, 0.8,
                ["F2_Residential_North"], "CAUTION", "Event override",
                "Festival / VIP event", 17.9, "Temple festival",
            )
            append_audit_event(
                ap, "2025-12-29", "AE Nair", "NORMAL", 15.8, 0.0,
                [], "NORMAL", "Accepted model plan",
                "Routine", 15.6, "All normal",
            )
            df = load_audit_trail(ap)
            self.assertEqual(len(df), 2)
            self.assertTrue(verify_audit_chain(df))
            self.assertEqual(df.iloc[1]["prev_hash"], df.iloc[0]["entry_hash"])
            self.assertEqual(float(df.iloc[0]["effective_p90_mw"]), 18.0)

            # Tampering with a prior record must break hash-chain verification.
            tampered = df.copy()
            tampered.loc[0, "note"] = "Altered later"
            self.assertFalse(verify_audit_chain(tampered))

    def test_confidence_gated_trust_escalation(self) -> None:
        feeders_ok = pd.DataFrame({
            "feeder_id": [f"F{i}" for i in range(1, 6)],
            "p10_cal": [2.0] * 5,
            "p50": [2.2] * 5,
            "p90_cal": [2.4] * 5,
        })
        no_out = pd.DataFrame(columns=["timestamp", "is_outage"])

        normal = assess_forecast_trust("2025-12-20", 29.0, no_out, feeders_ok, [], 0.0, self.hitl)
        self.assertEqual(normal["trust_level"], "NORMAL")

        caution = assess_forecast_trust("2025-12-20", 29.0, no_out, feeders_ok, [], 0.5, self.hitl)
        self.assertEqual(caution["trust_level"], "CAUTION")

        out_df = pd.DataFrame({"timestamp": ["2025-12-19 20:00:00"], "is_outage": [1]})
        low = assess_forecast_trust("2025-12-20", 35.5, out_df, feeders_ok.iloc[:4], ["F2"], 0.0, self.hitl)
        self.assertEqual(low["trust_level"], "LOW_TRUST_VERIFY_MANUALLY")
        self.assertGreaterEqual(low["trigger_count"], 3)

    def test_model_drift_and_override_monitor(self) -> None:
        dates = pd.date_range("2025-11-01", periods=30, freq="D").strftime("%Y-%m-%d").tolist()
        errs = [0.2 if i < 16 else -0.6 for i in range(30)]
        trace = pd.DataFrame({"date": dates, "err_p50_mw": errs})
        audit = pd.DataFrame({
            "target_date": dates[-3:],
            "operator_decision": ["Event override", "Override — conservative", "Override — relaxed"],
        })
        drift = evaluate_model_drift(trace, audit, self.hitl)
        self.assertEqual(drift["status"], "RETRAIN_RECOMMENDED")
        self.assertEqual(drift["override_count"], 3)
        self.assertGreater(drift["mae_ratio"], 1.5)
        self.assertTrue(len(drift["flagged_dates"]) >= 3)


if __name__ == "__main__":
    unittest.main()
