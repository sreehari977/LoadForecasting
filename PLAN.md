# LoadForecaster: Revised Feature and Milestone Plan

**Status:** draft for team and guide review. Milestone checks are proposals. No numeric targets are set until real test results exist.

**Honesty rule:** every result is labelled **REAL** or **SIMULATED**. All results so far are simulated.

**Data scope:** Statewide Kerala inputs (Grid-India daily reports, weather, holidays) will use **REAL** public datasets. KSEB substation feeder data remains **SIMULATED** until real substation CSVs and written permission terms arrive.

## 1. What the tool does

Forecast tomorrow's 6-11 pm electricity peak for Kerala with a risk range, turn it into a simple supply plan, and warn about feeder overload using KSEB substation data.

## 2. Functional features

| # | Feature | What it does | Data source |
|---|---------|--------------|-------------|
| 1 | Data intake | Downloads and reads Grid-India daily reports; lists days that failed to parse | REAL (Grid-India) |
| 2 | Weather and calendar | Adds forecast weather, holidays and season | REAL (forecast weather API + Kerala holidays) |
| 3 | Evening forecast | Predicts tomorrow's 6-11 pm peak, shown next to "same time last week" | REAL |
| 4 | Risk range | Low (P10), middle (P50) and high (P90) estimates, with measured coverage | REAL |
| 5 | Simple plan | If the forecast exceeds supply: battery first, then purchase, then report the remaining shortage | REAL forecast + sourced/assumed grid params |
| 6 | Feeder forecast | Forecasts each feeder's next evening peak from KSEB substation data | SIMULATED (until real CSVs arrive) |
| 7 | Overload warning | Flags a feeder when its high estimate nears its safe limit | SIMULATED (needs real safe limits) |
| 8 | Dashboard | Shows forecast, range, plan and feeder warnings | Mixed (each panel clearly labelled) |
| 9 | Honesty labels | Marks every result real or simulated | Policy |

## 3. What this tool adds compared with simple methods

"Simple methods" here means the baselines we test against: *same time last week*, a recent average, or a manual estimate. We have **not verified what KSEB itself uses**, so these are design differences, not claims about KSEB.

| Capability | Simple methods | LoadForecaster (design) | Proven? |
|---|---|---|---|
| Uses weather and holidays | No | Yes | Not yet tested on real data |
| Gives a risk range | One number | P10 / P50 / P90 | Coverage still below target on simulated data |
| Handles record-high demand | Copies the past | Predicts relative to the recent average | Not yet tested on real data |
| Counts hidden demand (past cuts) | Ignores it | Target = recorded demand + shed load | Needs real shed-load records |
| Turns the forecast into a plan | Separate manual step | Built-in simple plan | Simulated only, with placeholder parameters |
| Feeder overload warning | Manual checks | Forecast plus safe-limit check | Needs feeder data and safe limits |
| Honest comparison | Rarely reported | Always against last week, evening error shown separately | Yes, by design |

Until real-data tests are done, treat these as **intended** advantages.

## 4. Success milestones

A milestone counts only when its check passes **and** a teammate reviews it.

| # | Milestone | Success check |
|---|-----------|---------------|
| 1 | Setup and rules | Tests pass; repo has no raw data or secrets |
| 2 | Real daily data | 2022-2026 reports downloaded; failed days diagnosed or listed; publication time checked |
| 3 | Weather and calendar | Forecast (not observed) weather used; holidays checked by hand |
| 4 | Daily forecast model | Beats "same time last week" on later real test days; weak periods reported |
| 5 | Risk range | Real coverage reported against the 80% goal, even if short |
| 6 | Real parameters | Supply, purchase, battery and prices sourced, or labelled as assumptions |
| 7 | Planning layer | Plan produced from the forecast; last-week, P50 and P90 plans compared |
| 8 | Feeder data and forecast | Units, period and permission terms confirmed in writing; forecast compared with last week, or labelled prototype if safe limits are missing |
| 9 | Integration and report draft | Dashboard runs from the real pipeline; report drafted |
| 10 | Final report and demo | Every number traces to a real or simulated source; a teammate reproduced the results |

## 5. Left for later

- Feeder cut scheduling (`src/schedule.py` kept as an archived prototype)
- 15-minute forecasting model
- Full policy simulator
- Separate rooftop solar estimate

## 6. Claims we can make

**Yes:** reduces unplanned cuts, improves purchase timing, enables announced schedules.
**No:** "reduces load shedding".

## 7. Open risks

- The midnight forecast may need data that isn't published yet.
- Feeder safe limits are needed for overload warnings.
- Permission terms for the substation data must be confirmed in writing, including publication.
- Keep one substation's data separate from the statewide model.
- If Grid-India reports lack shed-load figures for some dates, log those days explicitly as *unadjusted* instead of filling `0`.
