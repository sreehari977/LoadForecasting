"""Milestone 2 unit tests for Grid-India daily PSP intake (src/ingest_grid_india.py).

Uses temporary folders (never touches data/raw/) to test CSV, XLSX, missing
shed-load logging, corrupted files, and missing-day auditing.
"""

from pathlib import Path
import sys
import tempfile
import unittest
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ingest_grid_india import ingest_raw_directory  # noqa: E402


class TestGridIndiaIntake(unittest.TestCase):
    def test_csv_xlsx_unadjusted_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)

            # 1. Valid CSV with shed load/shortage present -> shed_adjusted = 1
            csv_df = pd.DataFrame({
                "Date": ["2024-04-01", "2024-04-01"],
                "State": ["Tamil Nadu", "Kerala"],
                "Evening Peak Met (MW)": [18500, 5200],
                "Peak Shortage (MW)": [120, 80],
                "Energy Met (MU)": [410.0, 102.5],
            })
            csv_df.to_csv(raw_dir / "psp_2024-04-01.csv", index=False)

            # 2. Valid XLSX with title banner rows and missing shortage -> unadjusted_shed_load
            xlsx_path = raw_dir / "psp_2024-04-02.xlsx"
            banner_df = pd.DataFrame([
                ["Grid-India Daily PSP Report", "", ""],
                ["State", "Max Demand Met (MW)", "Energy Met (MU)"],
                ["Kerala", 5350, 105.0],
                ["Karnataka", 14200, 290.0],
            ])
            banner_df.to_excel(xlsx_path, index=False, header=False)

            # 3. Corrupted CSV -> must log parse_error without crashing batch
            (raw_dir / "psp_2024-04-03.csv").write_bytes(b"\x00\x01\x02")

            data_df, log_df = ingest_raw_directory(
                raw_dir=raw_dir,
                start_date_str="2024-04-01",
                end_date_str="2024-04-04",
                state_aliases=["kerala", "kl"],
            )

            # Parsed days: Apr 1 and Apr 2 only; is_synthetic must be 0 everywhere.
            self.assertEqual(data_df["date"].tolist(), ["2024-04-01", "2024-04-02"])
            self.assertTrue((data_df["is_synthetic"] == 0).all())

            # Apr 1: true_demand = 5200 + 80 = 5280, shed_adjusted = 1
            r1 = data_df.loc[data_df["date"] == "2024-04-01"].iloc[0]
            self.assertEqual(float(r1["true_demand_mw"]), 5280.0)
            self.assertEqual(int(r1["shed_adjusted"]), 1)

            # Apr 2: shortage missing -> kept NaN (never silently 0), shed_adjusted = 0
            r2 = data_df.loc[data_df["date"] == "2024-04-02"].iloc[0]
            self.assertTrue(pd.isna(r2["evening_shortage_mw"]))
            self.assertEqual(float(r2["true_demand_mw"]), 5350.0)
            self.assertEqual(int(r2["shed_adjusted"]), 0)

            # Audit log checks: unadjusted_shed_load on Apr 2, missing_file on Apr 3 & 4
            statuses = set(zip(log_df["date"], log_df["status"]))
            self.assertIn(("2024-04-02", "unadjusted_shed_load"), statuses)
            self.assertIn(("2024-04-03", "missing_file"), statuses)
            self.assertIn(("2024-04-04", "missing_file"), statuses)
            self.assertTrue((log_df["status"].isin(["parse_error", "kerala_row_missing"])).any())


if __name__ == "__main__":
    unittest.main()
