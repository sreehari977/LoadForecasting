# LoadForecaster — Software Manual, Progress Log & Error-Reduction Roadmap

**Latest pushed commit before this manual:** `667203a`  
**Verification status:** `29/29` unit tests passing (`tests/`) · Headless Streamlit Agent API checks passing (`0` exceptions, `0` server warnings)

> **Honesty rule:** Every output is explicitly labeled **`REAL`** (`is_synthetic=0`) or **`SIMULATED`** (`is_synthetic=1`).  
> - **Statewide Kerala track (`data/processed/statewide/`):** **REAL** public datasets (Grid-India/NLDC daily reports, Open-Meteo `previous_day1` forecast weather, Kerala `IN/KL` holidays, CEA hydro, Grid-India error benchmark).  
> - **Substation feeder track (`data/processed/substation/`):** **SIMULATED** until real KSEB feeder CSVs and written permission terms are placed in `data/raw/substation/`.  
> - **Claims we can make:** *reduces unplanned cuts, improves purchase timing, and enables announced schedules.* We **never** claim real-world KSEB accuracy on synthetic data and **never** claim the tool "reduces load shedding".

---

## 1. What LoadForecaster Does

LoadForecaster is a Python + Streamlit **single-substation evening-peak (6–11 pm) pre-outage alarm & human-in-the-loop (HITL) console** paired with a separate **Kerala statewide real-data track**.

### Console Panels (`app.py`)
1. **Alarm & live schematic** — Pre-outage alarm banner, dynamic ambient-temperature transformer rating toggle, electrical proxies (`MVA`, `MVAR`, feeder-end `kV`, top-oil `°C`), simultaneous (coincident) peak & diversity factor, native ECharts single-line feeder schematic (`OK` green / `WARNING` amber / `OVERLOAD` red / `LOCKED / OOS` slate dashed / safe transfer blue dashed), hourly `18:00–22:00` timeline, `24h / 6h / 1h` lead-time checkpoints, **confidence-gated trust callout**, and 55-day peak fan chart.
2. **P90 vs P50 vs Sample** — Live comparison of `p90_cal` (conservative protection), `p50` (lowest average MW error & wasted reserve), and `sample_last_week` (simple baseline) reacting to sidebar sliders (`limit`, `battery`, `purchase`, `warn %`).
3. **Action plan & handover** — Filterable day-ahead shift brief (CSV download), **immutable append-only SHA-256 hash-chained decision audit trail** (*Model suggested → Operator decided → Actual peak*), and persistent shift handover & alarm acknowledgement log.
4. **Feeders & transfers** — Adjacent-feeder safe transfer checker respecting neighbor spare `P90` headroom and **manual feeder locks**, per-feeder what-if safe-limit slider, overload chart, CSV export, and per-feeder accuracy table.
5. **Error trace & outages** — **Feedback-driven recalibration & model drift monitor** (rolling 14-day MAE ratio, bias, operator override count, queued audit/retrain dates), residual error trace (`pred − actual MW`), top 15 worst-miss days, honest fault/outage classification log, and data-quality audit.

### Human-in-the-Loop (HITL) Controls Built In
| ID | Feature | Where | Purpose |
|---|---|---|---|
| **#2** | Manual feeder lock / OOS mode | Sidebar → *Operator HITL overrides* | Excludes locked feeders as transfer targets; renders them slate-dashed on schematic |
| **#3** | Local event override (`MW` + reason) | Sidebar → *Operator HITL overrides* | Adjusts focus-date effective peak for unmodeled local events without altering raw CSVs |
| **#5** | Feedback-driven drift monitor | *Error trace & outages* | Flags rolling 14d MAE drift (`≥ 1.25×`), bias (`|bias| ≥ 0.35 MW`), or overrides (`≥ 3`) |
| **#6** | Immutable audit trail (SHA-256 chain) | *Action plan & handover* | Append-only CSV verifying row integrity (`Chain intact` vs `Tamper detected!`) |
| **#7** | Confidence-gated escalation | Header badge + *Alarm & live schematic* | Auto-flags `CAUTION` / `LOW_TRUST_VERIFY_MANUALLY` on extreme weather, missing feeders, recent outages, wide bands, locks, or event overrides |

*(Note: Features #2 public notice generator and #10 mobile/Malayalam UI from the earlier control-room brainstorm were intentionally skipped per project scope.)*

---

## 2. Repository Structure & Separation Rules

```text
LoadForecaster/
├── .streamlit/config.toml        # Dual-mode Light/Dark control-room theme
├── config.yaml                   # All parameters, thresholds, limits, paths (no magic numbers)
├── PLAN.md                       # Revised milestone plan & open risks
├── MANUAL.md                     # This manual & error-reduction roadmap
├── app.py                        # Single-substation Streamlit operations console
├── data/
│   ├── raw/                      # READ-ONLY local datasets (gitignored; never commit!)
│   │   ├── grid_india/           # Real Grid-India/CEA/NLDC CSVs
│   │   └── substation/           # Drop real KSEB feeder CSVs + optional feeder_ratings.csv here
│   └── processed/
│       ├── statewide/            # Separate REAL Kerala outputs
│       └── substation/           # Separate substation outputs (currently SIMULATED)
├── src/
│   ├── ingest_grid_india.py      # Statewide Grid-India PSP intake + failed-day log
│   ├── fetch_weather_calendar.py # Open-Meteo previous_day1 weather + Kerala holidays
│   ├── ingest_context_data.py    # CEA hydro context + NLDC error benchmark
│   ├── statewide_forecast.py     # Real relative quantile LightGBM model
│   ├── statewide_plan.py         # Real-forecast supply plan (last-week vs P50 vs P90)
│   ├── ingest_substation.py      # Flexible KSEB feeder CSV intake + kW->MW + audit
│   ├── feeder_forecast.py        # Per-feeder quantile forecast + overload warnings
│   ├── substation_plan.py        # Substation P90 vs P50 vs Sample comparator
│   ├── substation_ops.py         # Control-room ops + HITL (#2,#3,#5,#6,#7) helpers
│   ├── make_data.py              # Synthetic substation generator (SIMULATED fallback)
│   ├── baseline.py / forecast.py / optimize.py / schedule.py  # Core prototype modules
└── tests/                        # 29 unit tests covering both tracks
```

**Hard rules:** Never commit or overwrite `data/raw/`. Keep `statewide/` and `substation/` strictly separate. Put thresholds and costs in `config.yaml`.

---

## 3. Quick Start & Verification Commands

Run from `C:\Users\sreeh\Desktop\SRP\LoadForecaster` using the project virtual environment (`.venv`, Python 3.12):

```powershell
# Launch the Substation Pre-Outage Alarm Console
.\.venv\Scripts\streamlit.exe run app.py

# Run all 29 unit tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- **Light / Dark mode:** Open the top-right **Settings** menu in Streamlit and toggle **Theme**.
- **Reset controls:** Click **Reset defaults** in the sidebar to clear slider tweaks, feeder locks, and event overrides.

---

## 4. Operator Daily Workflow (Recommended SOP)

1. **Check honesty & trust badges** at the top of the console (`SIMULATED` vs `REAL`, `Trust: Normal` / `Caution` / `Verify manually`).
2. **Inspect *Alarm & live schematic*:** Review the pre-outage alarm, ambient dynamic rating (`ON` vs nameplate `OFF`), top-oil temperature proxy, `18:00–22:00` hourly peaks, and `24h / 6h / 1h` lead-time checkpoints.
3. **Apply HITL overrides if needed** (sidebar → *Operator HITL overrides*):
   - Lock any feeder under maintenance or fault clearance (**#2**).
   - Enter any unmodeled festival/VIP/shutdown MW offset and reason (**#3**).
4. **Verify transfer headroom** in *Feeders & transfers* — ensure recommended neighbor feeders are unlocked and have spare room below `warn %`.
5. **Compare conservatism vs cost** in *P90 vs P50 vs Sample* when setting battery discharge / short-term purchase plans.
6. **Log every real decision** in *Action plan & handover*:
   - Append an entry to the **Immutable operator decision audit trail** (**#6**) with decision type and reason tag.
   - Save the **Shift handover log** entry before shift change.
7. **Review drift weekly** in *Error trace & outages* (**#5**) — if status hits `WATCH` or `RETRAIN_RECOMMENDED`, inspect queued dates for bad meters, outages, or seasonal shifts before retraining.

---

## 5. Switching from `SIMULATED` to `REAL` KSEB Substation Data

1. Confirm written **permission terms, units (`MW` or `kW`), timestamp period, and publication rules**.
2. Place real feeder CSV files (plus optional `feeder_ratings.csv` with `feeder_id,safe_limit_mw`) inside `data/raw/substation/` (gitignored; read-only).
3. Run the three substation stages in order:
   ```powershell
   .\.venv\Scripts\python.exe src\ingest_substation.py
   .\.venv\Scripts\python.exe src\feeder_forecast.py
   .\.venv\Scripts\python.exe src\substation_plan.py
   ```
4. Re-launch `app.py` — header badges automatically flip from orange **`SIMULATED`** / **`Placeholder ratings`** to green **`REAL KSEB loads`** / **`REAL feeder ratings`** once real CSVs and ratings are ingested.
5. Verify real substation parameters in `config.yaml` (`grid.supply_limit_mw`, `battery_*`, `costs.*`, `substation_overload.electrical.*`, `feeder_adjacency`).

---

## 6. Verified Progress & Current Metrics

### Milestone History (key commits)
| Commit | Summary |
|---|---|
| `a5c746b` | Initial Steps 1–6 synthetic pipeline |
| `cac0394` | Milestone 1: `PLAN.md`, aligned `AGENTS.md`, smoke tests |
| `ddb8e60` → `6cbd64d` | Milestones 2–5: **REAL** Grid-India PSP intake, Open-Meteo `previous_day1` weather, Kerala holidays, promoted weather-delta/holiday/lag features |
| `4fec839` → `7a55adc` | Milestones 6–7: Statewide plan + **REAL** CEA hydro, NLDC error benchmark, sourced BESS/DEEP/IEX params |
| `7675129` → `f9efa5c` | Milestone 8 + consultancy handoff (`ingest_substation.py`, engineering margins, dynamic `REAL`/`SIMULATED` flags) |
| `1b18e61` → `decab48` | Single-substation pre-outage alarm console + control-room features (`#1, #3–#9`) + ECharts single-line schematic |
| `17d0b8b` | Dual-mode Light/Dark theme (`.streamlit/config.toml`), polished `app.py`, synced `README.md` |
| `667203a` | HITL suite (`#2` feeder lock, `#3` event override, `#5` drift monitor, `#6` SHA-256 audit trail, `#7` trust gate) |

### Current Measured Benchmarks (from saved CSVs)

**Statewide Kerala — `REAL` (`is_synthetic=0`, 271 test days):**
| Scope | Model | MAE (MW) | RMSE (MW) | Bias (MW) | WAPE (%) | Raw Cov (%) | Cal Cov (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| All test days | `same_time_last_week` | 286.793 | 379.031 | +20.203 | 5.79 | — | — |
| All test days | `lightgbm_relative_quantile` | **149.223** | **210.344** | **−2.677** | **3.01** | 53.51 | **76.38** |
| Summer (`64d`) | `lightgbm_relative_quantile` | 197.716 | 238.125 | +13.391 | 3.66 | 45.31 | **65.62** |
| SW Monsoon (`122d`) | `lightgbm_relative_quantile` | 141.871 | 217.781 | **−20.656** | 3.01 | 57.38 | 77.87 |
| NE Monsoon (`61d`) | `lightgbm_relative_quantile` | 115.826 | 154.313 | +14.566 | 2.35 | 55.74 | 83.61 |
| Winter (`24d`) | `lightgbm_relative_quantile` | 142.167 | 216.262 | +2.045 | 2.84 | 50.00 | 79.17 |

**Substation Strategy Comparison — `SIMULATED` (`is_synthetic=1, params_assumed=1`, 55 test days):**
| Strategy | MAE (MW) | Bias (MW) | WAPE (%) | Unplanned Days | Unplanned (MWh) | Over-committed (MWh) | Est. Cost (₹) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sample_last_week` | 0.407 | −0.116 | 2.13 | 33 / 55 | 67.80 | 38.34 | 3,525,285 |
| `p50` | **0.370** | −0.292 | **1.94** | 42 / 55 | 84.47 | **9.98** | 4,336,272 |
| `p90_cal` | 0.744 | +0.722 | 3.90 | **3 / 55** | **2.93** | 198.77 | **394,185** |

**Per-Feeder Accuracy — `SIMULATED` (`is_synthetic=1`, 55 test days):**
- `F1_Hospital`: `0.106` vs `0.144` MW (`cal_cov=80.0%`, `bias=-0.043`)
- `F2_Residential_North`: `0.153` vs `0.165` MW (`cal_cov=80.0%`, `bias=-0.064`)
- `F3_Residential_South`: `0.116` vs `0.130` MW (`cal_cov=78.18%`, `bias=-0.062`)
- `F4_Commercial`: `0.139` vs `0.141` MW (`cal_cov=87.27%`, `bias=-0.068`)
- `F5_Agri_Mix`: **`0.092` vs `0.087` MW** (`cal_cov=80.0%`, `bias=-0.055`) — *currently slightly trails last-week baseline*

---

## 7. What To Do From Now On to Reduce Errors (Prioritized Roadmap)

### Priority 1 — Highest Impact: Real Substation Data & Calibration
1. **Replace synthetic substation CSVs with real KSEB feeder history** (minimum 6–12 months recommended; 2+ years ideal so seasonal cooling and monsoon cycles are learned properly).
2. **Add true feeder ratings & transformer OEM loading curves** in `data/raw/substation/feeder_ratings.csv` and `config.yaml -> substation_overload.electrical` (replaces simplified derating/oil-temp proxies).
3. **Log actual shed load & maintenance outages cleanly** — separate *planned maintenance*, *fault trips*, and *load shedding* so demand forecasting trains on **unconstrained demand** (`recorded + shed`), never artificially depressed outage zeros.

### Priority 2 — Fix Observed Statistical Errors in Current Models
4. **Season-aware conformal calibration (fixes Statewide `65.62%` summer coverage):** Calibrate `P10 / P90` intervals **per season** (or rolling recent 60 days) instead of one flat global adjustment so volatile summer peaks reach the `80%` target without over-widening NE monsoon (`83.61%`).
5. **Fix SW Monsoon under-forecast bias (`−20.656 MW` statewide):** Add forecast **rainfall / humidity / wind** features (from Open-Meteo `previous_day1`) to separate dry-hot breaks from cool rainy evenings.
6. **Fix Substation `P50` negative bias (`−0.292 MW` overall, `−0.357 MW` recent 14d):** Audit LightGBM residual centering / quantile calibration on `p50` (currently flagged by the HITL drift monitor) and inspect **`F5_Agri_Mix`** (add irrigation/day-type/rainfall signals or fall back to a simple blend if ML cannot beat `same_day_last_week` on that feeder).
7. **Forecast the simultaneous (coincident) bus peak directly:** Currently `sub_p90_cal` sums individual feeder peaks (conservative upper bound), contributing to `198.77 MWh` over-commitment. Modeling the true coincident hourly bus sum directly alongside per-feeder forecasts narrows unnecessary reserve waste while protecting feeder thermal limits.

### Priority 3 — Engineering & Feature Upgrades
8. **Use real `P90` / `P50` lead-time updates (replace illustrative `±1.5%/°C` rule):** Once historical weather forecast revisions (`previous_day1`, `previous_day0`) are collected, retrain a true `6h` and `1h` intra-day model instead of linear temperature nudges.
9. **Add remaining HITL feedback loops** when ready: **#1 Accept/Override quick buttons** right on the alarm banner and **#4 Alert acknowledgement cooldown** to prevent alarm fatigue.
10. **Keep training strictly out-of-sample:** Always evaluate on rolling forward test windows (never random shuffles) and verify report **publication cutoff times** (`issue_lag_days=1` vs `2`).

### Priority 4 — Code Hygiene & Reproducibility
11. **Clean up PuLP 3.3 → 4.0 deprecation warnings** (`prob.add_variable(...)` / `COIN_CMD`) so upgrades don't break dispatch tests.
12. **Automate a weekly audit review:** Export `operator_audit_trail.csv`, check actual peak vs operator override outcomes, and record which override reasons correlate with forecast misses.
13. **Teammate reproduction check (Milestone 10):** Have a second teammate clone the repo, run `unittest`, confirm every number traces to a `REAL` or `SIMULATED` source, and verify no secrets or raw data are tracked in Git.

---

## 8. Troubleshooting

- **`ModuleNotFoundError: No module named 'pandas' / 'yaml'`:** Always run with `.\.venv\Scripts\python.exe` and `.\.venv\Scripts\streamlit.exe` (global `python` on Windows may point to a different installation).
- **PuLP deprecation warnings in unit tests:** Benign warnings from pinned `pulp<4` (`3.3.2` for bundled CBC). Do not upgrade to `pulp>=4` until `optimize.py` and `schedule.py` are migrated.
- **`Tamper detected!` badge on audit trail:** Means an existing row in `data/processed/substation/operator_audit_trail.csv` was edited or re-saved (e.g., opened and overwritten in Excel). Restore from Git/backup; keep the CSV append-only.
