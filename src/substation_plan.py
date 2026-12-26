"""Single-substation planning, pre-outage alarms, error trace, and P90 vs P50 vs Sample comparison.

Operates solely on the substation track (data/processed/substation/), keeping
it strictly separate from statewide Kerala data. Automatically preserves
is_synthetic and params_assumed honesty labels from feeder_forecast_predictions.csv.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from baseline import CONFIG_PATH, PROJECT_ROOT, calc_metrics, load_config

STRATEGIES = [
    ("sample_last_week", "sub_sample_lw_mw"),
    ("p50", "sub_p50"),
    ("p90_cal", "sub_p90_cal"),
]


def classify_substation_alarm(p90_mw: float, supply_limit_mw: float, warn_ratio: float = 0.90) -> str:
    """Pre-outage alarm based on conservative P90 peak forecast vs transformer limit."""
    ratio = p90_mw / supply_limit_mw
    if ratio >= 1.00:
        return "CRITICAL_OVERLOAD"
    if ratio >= warn_ratio:
        return "WARNING"
    return "NORMAL"


def build_operator_action(
    alarm_level: str,
    planned_bat: float,
    planned_buy: float,
    planned_short: float,
    peak_feeder: str,
    peak_transfer_mw: float,
) -> str:
    """Generate clear, plain-English pre-peak assistance for substation operators."""
    steps = []
    if alarm_level == "NORMAL":
        steps.append("Routine monitoring; keep battery topped up off-peak.")
    elif alarm_level == "WARNING":
        steps.append("Pre-peak alert: charge battery fully before 17:00 and verify backup ties.")
    else:
        steps.append("CRITICAL pre-outage alarm: prepare emergency operating plan before 17:00.")

    if planned_bat > 0.01:
        steps.append(f"Dispatch {planned_bat:.2f} MW battery.")
    if planned_buy > 0.01:
        steps.append(f"Line up {planned_buy:.2f} MW short-term purchase.")
    if planned_short > 0.01:
        steps.append(f"Issue announced schedule notice for {planned_short:.2f} MW (protect critical feeders).")
    if peak_transfer_mw > 0.01 and peak_feeder:
        steps.append(f"Check shifting {peak_transfer_mw:.2f} MW off {peak_feeder}.")
    return " ".join(steps)


def build_substation_daily_series(feeder_preds: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily feeder evening-peak forecasts to a single substation total.

    Note: Summing individual feeder daily peaks is conservative (coincident worst-case).
    """
    df = feeder_preds.copy()
    # Identify the highest-transfer feeder each day for operator assistance.
    top_idx = df.groupby("date")["recommended_transfer_mw"].idxmax()
    top_feeder = df.loc[top_idx, ["date", "feeder_id", "recommended_transfer_mw"]].rename(
        columns={
            "feeder_id": "top_risk_feeder",
            "recommended_transfer_mw": "top_feeder_transfer_mw",
        }
    )

    daily = (
        df.groupby("date", as_index=False)
        .agg(
            sub_actual_mw=("evening_peak_mw", "sum"),
            sub_sample_lw_mw=("same_day_last_week_mw", "sum"),
            sub_p10_cal=("p10_cal", "sum"),
            sub_p50=("p50", "sum"),
            sub_p90_cal=("p90_cal", "sum"),
            any_outage=("any_outage", "max"),
            is_synthetic=("is_synthetic", "max"),
            params_assumed=("params_assumed", "max"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    daily = daily.merge(top_feeder, on="date", how="left")
    for col in ("sub_actual_mw", "sub_sample_lw_mw", "sub_p10_cal", "sub_p50", "sub_p90_cal"):
        daily[col] = daily[col].round(3)
    return daily


def evaluate_substation_strategy(
    daily_df: pd.DataFrame,
    strategy_name: str,
    forecast_col: str,
    grid_cfg: dict,
    costs_cfg: dict,
    peak_hours: float,
    warn_ratio: float = 0.90,
) -> tuple[pd.DataFrame, dict]:
    """Plan battery -> purchase -> announced cut using forecast_col and score vs actual."""
    df = daily_df[daily_df[forecast_col].notna() & daily_df["sub_actual_mw"].notna()].copy()

    supply_limit = float(grid_cfg["supply_limit_mw"])
    bat_max = float(grid_cfg["battery_max_power_mw"])
    buy_max = float(grid_cfg["max_purchase_mw"])
    c_bat = float(costs_cfg["battery_per_mwh"])
    c_buy = float(costs_cfg["purchase_per_mwh"])
    c_shed = float(costs_cfg["shedding_per_mwh"])

    fcst = df[forecast_col].to_numpy(dtype=float)
    actual = df["sub_actual_mw"].to_numpy(dtype=float)
    p90 = df["sub_p90_cal"].to_numpy(dtype=float)

    # 1. Day-ahead plan: battery -> purchase -> announced shortage
    planned_def = np.maximum(0.0, fcst - supply_limit)
    planned_bat = np.minimum(planned_def, bat_max)
    planned_buy = np.minimum(np.maximum(0.0, planned_def - planned_bat), buy_max)
    planned_short = np.maximum(0.0, planned_def - planned_bat - planned_buy)
    planned_supply = supply_limit + planned_bat + planned_buy

    # 2. Actual outcome vs plan
    actual_def = np.maximum(0.0, actual - supply_limit)
    unplanned_short = np.maximum(0.0, actual - planned_supply)
    over_committed = np.maximum(0.0, (planned_bat + planned_buy) - actual_def)

    planned_cost_inr = peak_hours * (c_bat * planned_bat + c_buy * planned_buy)
    penalty_inr = peak_hours * (c_shed * unplanned_short)
    total_cost_inr = planned_cost_inr + penalty_inr

    alarms = [classify_substation_alarm(float(v), supply_limit, warn_ratio) for v in p90]
    actions = [
        build_operator_action(
            alarm_level=alarms[i],
            planned_bat=float(planned_bat[i]),
            planned_buy=float(planned_buy[i]),
            planned_short=float(planned_short[i]),
            peak_feeder=str(df["top_risk_feeder"].iloc[i]),
            peak_transfer_mw=float(df["top_feeder_transfer_mw"].iloc[i]),
        )
        for i in range(len(df))
    ]

    err = fcst - actual
    out = pd.DataFrame({
        "date": df["date"].to_numpy(),
        "strategy": strategy_name,
        "alarm_level": alarms,
        "sub_actual_mw": np.round(actual, 3),
        "forecast_mw": np.round(fcst, 3),
        "error_mw": np.round(err, 3),
        "sub_p10_cal": df["sub_p10_cal"].to_numpy(),
        "sub_p50": df["sub_p50"].to_numpy(),
        "sub_p90_cal": df["sub_p90_cal"].to_numpy(),
        "supply_limit_mw": supply_limit,
        "planned_battery_mw": np.round(planned_bat, 3),
        "planned_purchase_mw": np.round(planned_buy, 3),
        "announced_cut_mw": np.round(planned_short, 3),
        "unplanned_shortage_mw": np.round(unplanned_short, 3),
        "over_committed_mw": np.round(over_committed, 3),
        "planned_cost_inr": np.round(planned_cost_inr, 0),
        "unplanned_penalty_inr": np.round(penalty_inr, 0),
        "total_cost_inr": np.round(total_cost_inr, 0),
        "recommended_action": actions,
        "any_outage": df["any_outage"].to_numpy(dtype=int),
        "is_synthetic": df["is_synthetic"].to_numpy(dtype=int),
        "params_assumed": df["params_assumed"].to_numpy(dtype=int),
    })

    clean = out[out["any_outage"] == 0]
    m = calc_metrics(clean["sub_actual_mw"].to_numpy(), clean["forecast_mw"].to_numpy())
    summary = {
        "strategy": strategy_name,
        "days": int(len(out)),
        "mae_mw": m["mae_mw"],
        "rmse_mw": m["rmse_mw"],
        "bias_mw": m["bias_mw"],
        "wape_pct": m["wape_pct"],
        "days_actual_over_limit": int((actual_def > 0.01).sum()),
        "days_unplanned_shortage": int((unplanned_short > 0.01).sum()),
        "days_announced_cut": int((planned_short > 0.01).sum()),
        "planned_battery_mwh": round(float(peak_hours * planned_bat.sum()), 2),
        "planned_purchase_mwh": round(float(peak_hours * planned_buy.sum()), 2),
        "announced_cut_mwh": round(float(peak_hours * planned_short.sum()), 2),
        "unplanned_shortage_mwh": round(float(peak_hours * unplanned_short.sum()), 2),
        "over_committed_mwh": round(float(peak_hours * over_committed.sum()), 2),
        "planned_cost_inr": round(float(planned_cost_inr.sum()), 0),
        "unplanned_penalty_inr": round(float(penalty_inr.sum()), 0),
        "total_cost_inr": round(float(total_cost_inr.sum()), 0),
        "is_synthetic": int(out["is_synthetic"].max()),
        "params_assumed": int(out["params_assumed"].max()),
    }
    return out, summary


def main() -> None:
    config = load_config(CONFIG_PATH)
    f_preds_path = PROJECT_ROOT / config["paths"]["substation_feeder_preds_csv"]
    daily_out_path = PROJECT_ROOT / config["paths"]["substation_plan_daily_csv"]
    comp_out_path = PROJECT_ROOT / config["paths"]["substation_plan_comparison_csv"]

    peak_hours = float(config["peak_hours"]["end"] - config["peak_hours"]["start"] + 1)
    warn_ratio = float(config["substation_overload"]["warning_threshold_ratio"])

    feeder_preds = pd.read_csv(f_preds_path)
    daily_sub = build_substation_daily_series(feeder_preds)

    daily_frames = []
    summaries = []
    for name, col in STRATEGIES:
        d_df, s = evaluate_substation_strategy(
            daily_sub, name, col, config["grid"], config["costs"], peak_hours, warn_ratio
        )
        daily_frames.append(d_df)
        summaries.append(s)

    daily_all = pd.concat(daily_frames, ignore_index=True)
    comp_df = pd.DataFrame(summaries)

    daily_out_path.parent.mkdir(parents=True, exist_ok=True)
    daily_all.to_csv(daily_out_path, index=False)
    comp_df.to_csv(comp_out_path, index=False)

    tag = "SIMULATED" if int(comp_df["is_synthetic"].max()) == 1 else "REAL"
    print(f"Substation plan & efficiency comparison complete — {tag} (is_synthetic={int(comp_df['is_synthetic'].max())})")
    print(comp_df.to_string(index=False))
    print(f"\nSaved daily action plan to: {daily_out_path}")
    print(f"Saved comparison to:        {comp_out_path}")


if __name__ == "__main__":
    main()
