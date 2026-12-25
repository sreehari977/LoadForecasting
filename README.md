# LoadForecaster

Python research project modeling Kerala's (KSEB) evening peak electricity demand (6–11 pm) across 5 feeders:

1. **Synthetic data (`src/make_data.py`)** — 1 year of hourly substation data (`is_synthetic=1`, 1 critical hospital feeder `F1_Hospital`, summer cooling effects, rooftop solar dip, labeled outages).
2. **Baseline benchmarks (`src/baseline.py`)** — chronological `70/15/15` split comparing `naive_24h`, `seasonal_naive_168h`, and training-only `profile_mean`.
3. **Quantile ML forecasting (`src/forecast.py`)** — `LightGBM` (`q10`, `q50`, `q90`) + validation-set CQR interval calibration.
4. **LP dispatch (`src/optimize.py`)** — `PuLP` (CBC) cost-minimizing hourly dispatch: `battery → power purchase → load shedding`.
5. **Fair weekly scheduling (`src/schedule.py`)** — rotates any unavoidable cuts across non-critical feeders weekly (`F1_Hospital` is never cut).
6. **Dashboard (`app.py`)** — interactive Streamlit dashboard with live what-if sliders.

> **Status:** Tested on **synthetic placeholder data only** (`is_synthetic=1`). Do not treat metrics as real-world KSEB accuracy until real substation CSVs are placed in `data/raw/`.

## Setup & Run (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

.\.venv\Scripts\python.exe src\make_data.py
.\.venv\Scripts\python.exe src\baseline.py
.\.venv\Scripts\python.exe src\forecast.py
.\.venv\Scripts\python.exe src\optimize.py
.\.venv\Scripts\python.exe src\schedule.py

.\.venv\Scripts\streamlit.exe run app.py
```

All grid, battery, cost, split, and model parameters live in `config.yaml`.
To stress-test power purchase and fair feeder rotation from the CLI without editing `config.yaml`:

```powershell
.\.venv\Scripts\python.exe src\optimize.py --supply-limit 15.0 --output data\processed\stress_dispatch.csv
.\.venv\Scripts\python.exe src\schedule.py --dispatch data\processed\stress_dispatch.csv
```
