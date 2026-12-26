"""Milestones 6 & 7: Statewide Kerala supply-plan comparison (last-week vs P50 vs P90).

Uses REAL Kerala test forecasts and actuals from statewide_forecast_predictions.csv
(is_synthetic = 0) with clearly labeled ILLUSTRATIVE ASSUMPTION grid/price
parameters from config.yaml (params_assumed = 1).

For each planning strategy (same_time_last_week, p50, p90_cal):
  1. Plan ahead using only the forecast: battery -> purchase -> announced shortage
  2. Evaluate honestly against actual true_demand_mw:
       - unplanned_shortage_mw: surprise shortfall beyond planned supply
       - over_committed_mw:     reserved backup/purchase that went unused
       - estimated INR cost (using peak_hours_per_day assumption)
"""

from pathlib import Path
import numpy as np
import pandas as pd

from baseline import CONFIG_PATH, PROJECT_ROOT, load_config

STRATEGIES = [
    ("same_time_last_week", "same_time_last_week_mw"),
    ("p50", "p50"),
    ("p90_cal", "p90_cal"),
]


def evaluate_strategy(
    preds_df: pd.DataFrame,
    strategy_name: str,
    forecast_col: str,
    plan_cfg: dict,
) -> tuple[pd.DataFrame, dict]:
    """Build day-ahead plan from forecast_col and score against actual true_demand_mw."""
    df = preds_df[preds_df[forecast_col].notna() & preds_df["true_demand_mw"].notna()].copy()

    supply_limit = float(plan_cfg["supply_limit_mw"])
    bat_max = float(plan_cfg["battery_max_mw"])
    buy_max = float(plan_cfg["max_purchase_mw"])
    peak_hrs = float(plan_cfg["peak_hours_per_day"])
    c_bat = float(plan_cfg["battery_cost_per_mwh"])
    c_buy = float(plan_cfg["purchase_cost_per_mwh"])
    c_pen = float(plan_cfg["unplanned_shortage_penalty_per_mwh"])
    params_assumed = int(plan_cfg["params_assumed"])

    forecast = df[forecast_col].to_numpy(dtype=float)
    actual = df["true_demand_mw"].to_numpy(dtype=float)

    # 1. Day-ahead plan: battery first -> purchase second -> announced shortage last.
    planned_deficit = np.maximum(0.0, forecast - supply_limit)
    planned_bat = np.minimum(planned_deficit, bat_max)
    planned_buy = np.minimum(np.maximum(0.0, planned_deficit - planned_bat), buy_max)
    planned_short = np.maximum(0.0, planned_deficit - planned_bat - planned_buy)
    planned_supply = supply_limit + planned_bat + planned_buy

    # 2. Real outcome vs day-ahead plan.
    actual_deficit = np.maximum(0.0, actual - supply_limit)
    unplanned_short = np.maximum(0.0, actual - planned_supply)
    over_committed = np.maximum(0.0, (planned_bat + planned_buy) - actual_deficit)

    # Illustrative INR costs over assumed evening peak window.
    planned_cost_inr = peak_hrs * (c_bat * planned_bat + c_buy * planned_buy)
    penalty_inr = peak_hrs * (c_pen * unplanned_short)
    total_cost_inr = planned_cost_inr + penalty_inr

    daily = pd.DataFrame({
        "date": df["date"].to_numpy(),
        "strategy": strategy_name,
        "true_demand_mw": np.round(actual, 2),
        "forecast_mw": np.round(forecast, 2),
        "supply_limit_mw": supply_limit,
        "planned_battery_mw": np.round(planned_bat, 2),
        "planned_purchase_mw": np.round(planned_buy, 2),
        "announced_shortage_mw": np.round(planned_short, 2),
        "unplanned_shortage_mw": np.round(unplanned_short, 2),
        "over_committed_mw": np.round(over_committed, 2),
        "planned_cost_inr": np.round(planned_cost_inr, 0),
        "unplanned_penalty_inr": np.round(penalty_inr, 0),
        "total_cost_inr": np.round(total_cost_inr, 0),
        "is_synthetic": df["is_synthetic"].to_numpy(dtype=int),
        "params_assumed": params_assumed,
    })

    summary = {
        "strategy": strategy_name,
        "days": int(len(daily)),
        "days_actual_over_limit": int((actual_deficit > 0.1).sum()),
        "days_unplanned_shortage": int((unplanned_short > 0.1).sum()),
        "days_announced_shortage": int((planned_short > 0.1).sum()),
        "planned_battery_mwh": round(float(peak_hrs * planned_bat.sum()), 1),
        "planned_purchase_mwh": round(float(peak_hrs * planned_buy.sum()), 1),
        "announced_shortage_mwh": round(float(peak_hrs * planned_short.sum()), 1),
        "unplanned_shortage_mwh": round(float(peak_hrs * unplanned_short.sum()), 1),
        "over_committed_mwh": round(float(peak_hrs * over_committed.sum()), 1),
        "planned_cost_cr": round(float(planned_cost_inr.sum() / 1e7), 2),
        "unplanned_penalty_cr": round(float(penalty_inr.sum() / 1e7), 2),
        "total_cost_cr": round(float(total_cost_inr.sum() / 1e7), 2),
        "is_synthetic": int(daily["is_synthetic"].max()),
        "params_assumed": params_assumed,
    }
    return daily, summary


def main() -> None:
    config = load_config(CONFIG_PATH)
    preds_path = PROJECT_ROOT / config["paths"]["statewide_forecast_preds_csv"]
    daily_path = PROJECT_ROOT / config["paths"]["statewide_plan_daily_csv"]
    comp_path = PROJECT_ROOT / config["paths"]["statewide_plan_comparison_csv"]
    plan_cfg = config["statewide_plan"]

    preds_df = pd.read_csv(preds_path)
    daily_frames = []
    summaries = []
    for name, col in STRATEGIES:
        daily, summary = evaluate_strategy(preds_df, name, col, plan_cfg)
        daily_frames.append(daily)
        summaries.append(summary)

    daily_all = pd.concat(daily_frames, ignore_index=True)
    comp_df = pd.DataFrame(summaries)

    daily_path.parent.mkdir(parents=True, exist_ok=True)
    daily_all.to_csv(daily_path, index=False)
    comp_df.to_csv(comp_path, index=False)

    print("Milestones 6 & 7 complete")
    print("Demand/forecast: REAL (is_synthetic=0) | Grid/price params: ASSUMPTIONS (params_assumed=1)")
    print(
        f"Assumed limits -> supply={plan_cfg['supply_limit_mw']} MW, "
        f"battery={plan_cfg['battery_max_mw']} MW, max_purchase={plan_cfg['max_purchase_mw']} MW, "
        f"peak_hrs={plan_cfg['peak_hours_per_day']} h/day"
    )
    print("\nPlan comparison on real Kerala test days (INR in Crores):")
    print(comp_df.to_string(index=False))
    print(f"\nSaved daily plans to:  {daily_path}")
    print(f"Saved comparison to:   {comp_path}")


if __name__ == "__main__":
    main()
