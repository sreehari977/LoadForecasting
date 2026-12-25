# AGENTS.md — LoadForecaster
## Project Overview
A Python research project modeling Kerala's (KSEB) evening peak demand (6–11 pm) in two separate tracks:
- **Statewide track (REAL public data target):**
  1. Grid-India daily report intake (2022–2026) + failed-day log
  2. Forecast (not observed) weather, holidays, and season
  3. Quantile ML forecasting (`lightgbm` for P10, P50, P90 + measured coverage, predicting relative to recent average; target = recorded demand + shed load when available)
  4. Simple supply plan (`pulp`: battery -> power purchase -> remaining shortage; comparing last-week vs P50 vs P90 plans)
- **Substation feeder track (kept separate; SIMULATED until real KSEB CSVs arrive):**
  - Per-feeder evening-peak forecast + overload warning (flag when P90 nears safe limit)
  - Note: fair weekly feeder cut scheduling (`src/schedule.py`) is **left for later** per `PLAN.md`.
- **Dashboard (`app.py`):** Shows forecast, risk range, supply plan, and feeder warnings.

Current status: prototype built and tested on synthetic data (`is_synthetic=1`). Label every result explicitly as **REAL** or **SIMULATED**.

## Editing & Token-Saving Rules
- Edit only what I ask for. Do not refactor, rename, or rewrite unrelated files.
- Keep responses concise. No long intros, boilerplate disclaimers, or repeated summaries.
- Ask before making big changes (adding dependencies, changing CSV schemas, or deleting files).
- One step at a time. Do not build multiple pipeline stages in a single turn unless explicitly requested.
- Never overwrite `data/raw/`. Treat raw datasets as read-only.
- Keep statewide data (`data/processed/statewide/`) separate from substation data (`data/processed/substation/`) for new real-data work.

## Code & Teaching Style
- Write simple, readable Python (`pandas`, `numpy`, `lightgbm`, `pulp`, `streamlit`). Avoid over-engineering or clever one-liners.
- Keep parameters (supply limit, battery size, costs, file paths) in `config.yaml` or clear constants at the top—never bury magic numbers inside logic.
- Explain simply after every change in 3–5 short bullet points: what changed and why, main inputs/outputs, and key math/logic in plain English.
- Never claim real-world KSEB accuracy on synthetic data, and never claim the tool "reduces load shedding" (only: reduces unplanned cuts, improves purchase timing, enables announced schedules). Always verify with a quick test or print statement.
