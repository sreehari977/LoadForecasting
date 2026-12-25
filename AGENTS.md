# AGENTS.md — LoadForecaster
## Project Overview
A Python research project modeling Kerala's (KSEB) evening peak demand (6–11 pm) using:
1. Quantile ML forecasting (`lightgbm` for q10, q50, q90 + interval calibration)
2. Linear programming dispatch (`pulp`: battery -> power purchase -> load shedding)
3. Rule-based fair weekly feeder scheduling (never cut critical feeders)
4. Streamlit dashboard (`app.py`)
Current status: built and tested on synthetic data until real KSEB substation CSVs arrive. Label any simulated data clearly.

## Editing & Token-Saving Rules
- Edit only what I ask for. Do not refactor, rename, or rewrite unrelated files.
- Keep responses concise. No long intros, boilerplate disclaimers, or repeated summaries.
- Ask before making big changes (adding dependencies, changing CSV schemas, or deleting files).
- One step at a time. Do not build multiple pipeline stages in a single turn unless explicitly requested.
- Never overwrite `data/raw/`. Treat raw datasets as read-only.

## Code & Teaching Style
- Write simple, readable Python (`pandas`, `numpy`, `lightgbm`, `pulp`, `streamlit`). Avoid over-engineering or clever one-liners.
- Keep parameters (supply limit, battery size, costs, file paths) in `config.yaml` or clear constants at the top—never bury magic numbers inside logic.
- Explain simply after every change in 3–5 short bullet points: what changed and why, main inputs/outputs, and key math/logic in plain English.
- Never claim real-world KSEB accuracy on synthetic data. Always verify with a quick test or print statement.
