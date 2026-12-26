"""Unit tests for real supporting context datasets (hydro + NLDC error)."""

from pathlib import Path
import sys
import unittest
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from baseline import load_config  # noqa: E402


class TestContextDatasets(unittest.TestCase):
    def test_kerala_hydro_and_nldc_error_outputs(self) -> None:
        config = load_config(PROJECT_ROOT / "config.yaml")
        hydro_path = PROJECT_ROOT / config["paths"]["kerala_hydro_context_csv"]
        err_path = PROJECT_ROOT / config["paths"]["gridindia_error_benchmark_csv"]

        if not hydro_path.exists() or not err_path.exists():
            self.skipTest("Context CSVs not generated yet.")

        hydro = pd.read_csv(hydro_path)
        self.assertGreater(len(hydro), 1000)
        self.assertEqual(hydro["date"].nunique(), len(hydro))
        self.assertTrue((hydro["is_synthetic"] == 0).all())
        valid_pct = hydro["storage_pct_of_frl"].dropna()
        self.assertTrue((valid_pct >= 0.0).all())
        self.assertTrue((valid_pct <= 120.0).all())

        err = pd.read_csv(err_path)
        self.assertGreater(len(err), 500)
        self.assertEqual(err["date"].nunique(), len(err))
        self.assertTrue((err["is_synthetic"] == 0).all())
        self.assertIn("measure", err.columns)
        self.assertTrue(set(err["measure"].unique()).issubset({"peak", "demand_met"}))


if __name__ == "__main__":
    unittest.main()
