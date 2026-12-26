# LoadForecaster

Decision-support and pre-outage alarm software for **KSEB evening-peak demand (6–11 pm)**.

## Current Architecture (Two Strictly Separate Tracks)
- **Primary app (`app.py`) — Single-Substation Operations & Pre-Outage Alarm Console:**
  - Graphic single-line feeder-line schematic (active / warning / overloading + safe transfer hints)
  - Hourly evening alarm timeline (`18:00–22:00`), simultaneous (coincident) vs summed transformer peak, and diversity ratio
  - Ambient-adjusted dynamic transformer rating + electrical/thermal proxies (`MVA`, `MVAR`, `kV`, top-oil `°C`)
  - Lead-time checkpoints (`24h / 6h / 1h`), **`P90` vs `P50` vs `Sample (last week)`** efficiency comparison, and operator shift handover log
  - Feeder-to-feeder safe transfer checker, residual error trace, outage/fault classification log, and data-quality audit
  - *Honesty status:* **SIMULATED** (`is_synthetic = 1`, `params_assumed = 1`) until real KSEB feeder CSVs and `feeder_ratings.csv` are dropped into `data/raw/substation/`.
- **Statewide Kerala Track (`data/processed/statewide/` — kept separate):**
  - **REAL** Grid-India daily PSP demand (`2,844` days, `2018–2026`), Open-Meteo `prev_day1` day-ahead forecast weather, Kerala holidays (`145` days), CEA Kerala hydro reservoirs (`IDAMALAYAR`, `IDUKKI`, `SABRIGRI`), and NLDC all-India forecast error benchmark.
  - Statewide `LightGBM` relative-quantile model: **`149.22 MW` MAE (`-48.0%` vs last week)** on `271` real 2026 test days, paired with sourced BESS/DEEP/IEX planning comparison.
- **Left for later (per `PLAN.md`):** feeder cut scheduling (`src/schedule.py` archived), 15-minute forecasting, full policy simulator, separate rooftop solar model.

## Setup & Run (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 1. Substation track (auto-switches from SIMULATED to REAL if data\raw\substation\ has CSVs)
.\.venv\Scripts\python.exe src\make_data.py
.\.venv\Scripts\python.exe src\ingest_substation.py
.\.venv\Scripts\python.exe src\baseline.py
.\.venv\Scripts\python.exe src\forecast.py
.\.venv\Scripts\python.exe src\feeder_forecast.py
.\.venv\Scripts\python.exe src\substation_plan.py

# 2. Launch the Substation Operations Console (Light + Dark mode toggle in Settings)
.\.venv\Scripts\streamlit.exe run app.py

# 3. Verify all 25 unit tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Real KSEB Substation Handoff
1. Place real feeder CSVs (and optional `feeder_ratings.csv` with `feeder_id,safe_limit_mw,is_critical,rating_source`) in `data\raw\substation\` (read-only, gitignored).
2. Run `src\ingest_substation.py --unit kW` *(or `MW`)* → `src\feeder_forecast.py` → `src\substation_plan.py`.
3. Refresh `app.py` — all honesty banners automatically switch from **`SIMULATED`** to **`REAL`**.

## Claims Policy
- **Allowed:** reduces unplanned cuts, improves purchase timing, enables announced schedules.
- **Avoid:** "reduces load shedding" or claiming real-world KSEB accuracy on simulated data.
