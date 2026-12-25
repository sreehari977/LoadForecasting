"""Step 4: Linear programming (PuLP) dispatch optimization.

Minimizes total hourly cost over the forecast test horizon using the priority:
  1. Battery storage (cheapest)
  2. Short-term power purchase (medium, capped at max_purchase_mw)
  3. Load shedding (highest penalty, last resort)

Uses the conservative demand forecast column from config.yaml (default: q90_cal).
All results are on SIMULATED data until real KSEB substation CSVs arrive.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pulp
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def solve_dispatch(
    forecast_df: pd.DataFrame,
    grid_cfg: dict,
    costs_cfg: dict,
    demand_col: str,
    supply_limit_override: float | None = None,
) -> pd.DataFrame:
    """Solve multi-period LP dispatch with battery state-of-charge tracking."""
    df = forecast_df.sort_values("timestamp").reset_index(drop=True).copy()
    demand = df[demand_col].to_numpy(dtype=float)
    n_hours = len(df)

    supply_limit = (
        float(supply_limit_override)
        if supply_limit_override is not None
        else float(grid_cfg["supply_limit_mw"])
    )
    max_purchase = float(grid_cfg["max_purchase_mw"])
    bat_cap = float(grid_cfg["battery_capacity_mwh"])
    bat_max_mw = float(grid_cfg["battery_max_power_mw"])
    eff = float(grid_cfg["battery_efficiency"])
    init_soc = float(grid_cfg["initial_soc_mwh"])

    c_bat = float(costs_cfg["battery_per_mwh"])
    c_buy = float(costs_cfg["purchase_per_mwh"])
    c_shed = float(costs_cfg["shedding_per_mwh"])

    prob = pulp.LpProblem("KSEB_Evening_Peak_Dispatch", pulp.LpMinimize)

    # Decision variables (hourly, continuous, non-negative).
    grid_supply = [
        pulp.LpVariable(f"grid_{t}", lowBound=0.0, upBound=supply_limit)
        for t in range(n_hours)
    ]
    charge = [
        pulp.LpVariable(f"chg_{t}", lowBound=0.0, upBound=bat_max_mw)
        for t in range(n_hours)
    ]
    discharge = [
        pulp.LpVariable(f"dis_{t}", lowBound=0.0, upBound=bat_max_mw)
        for t in range(n_hours)
    ]
    purchase = [
        pulp.LpVariable(f"buy_{t}", lowBound=0.0, upBound=max_purchase)
        for t in range(n_hours)
    ]
    shedding = [
        pulp.LpVariable(f"shed_{t}", lowBound=0.0, upBound=max(0.0, float(demand[t])))
        for t in range(n_hours)
    ]
    soc = [
        pulp.LpVariable(f"soc_{t}", lowBound=0.0, upBound=bat_cap)
        for t in range(n_hours)
    ]

    # Objective: minimize total INR cost across all hours.
    # Charging + discharging both carry c_bat to prevent pointless simultaneous cycling.
    prob += pulp.lpSum(
        c_bat * (charge[t] + discharge[t])
        + c_buy * purchase[t]
        + c_shed * shedding[t]
        for t in range(n_hours)
    )

    # Constraints: hourly power balance + battery state-of-charge (SOC) continuity.
    for t in range(n_hours):
        prob += (
            grid_supply[t] + discharge[t] - charge[t] + purchase[t] + shedding[t]
            == float(demand[t]),
            f"power_balance_{t}",
        )
        prev_soc = init_soc if t == 0 else soc[t - 1]
        prob += (
            soc[t] == prev_soc + eff * charge[t] - (1.0 / eff) * discharge[t],
            f"soc_balance_{t}",
        )

    solver = pulp.PULP_CBC_CMD(msg=False)
    status = prob.solve(solver)
    status_name = pulp.LpStatus[status]
    if status_name != "Optimal":
        raise RuntimeError(f"LP solver did not reach Optimal status: {status_name}")

    df["supply_limit_mw"] = round(supply_limit, 3)
    df["demand_used_mw"] = np.round(demand, 3)
    df["grid_supply_mw"] = np.round([pulp.value(v) for v in grid_supply], 3)
    df["battery_charge_mw"] = np.round([pulp.value(v) for v in charge], 3)
    df["battery_discharge_mw"] = np.round([pulp.value(v) for v in discharge], 3)
    df["battery_soc_mwh"] = np.round([pulp.value(v) for v in soc], 3)
    df["purchase_mw"] = np.round([pulp.value(v) for v in purchase], 3)
    df["shedding_mw"] = np.round([pulp.value(v) for v in shedding], 3)
    df["hourly_cost_inr"] = np.round(
        c_bat * (df["battery_charge_mw"] + df["battery_discharge_mw"])
        + c_buy * df["purchase_mw"]
        + c_shed * df["shedding_mw"],
        2,
    )
    return df


def print_summary(dispatch_df: pd.DataFrame, demand_col: str, supply_limit: float) -> None:
    peak_mask = dispatch_df["is_evening_peak"] == 1
    print("Step 4 complete — SIMULATED data (not real KSEB accuracy)")
    print(f"Demand column: {demand_col} | Supply limit: {supply_limit:.2f} MW | Hours: {len(dispatch_df)}")
    print(f"Hours demand > supply limit:   {int((dispatch_df['demand_used_mw'] > supply_limit).sum())}")
    print(f"Total battery discharged (MWh): {dispatch_df['battery_discharge_mw'].sum():.2f}")
    print(f"Total power purchased (MWh):    {dispatch_df['purchase_mw'].sum():.2f}")
    print(f"Total load shedding (MWh):      {dispatch_df['shedding_mw'].sum():.2f}")
    print(f"Hours with shedding > 0:        {int((dispatch_df['shedding_mw'] > 0.001).sum())}")
    print(f"Evening peak shedding (MWh):    {dispatch_df.loc[peak_mask, 'shedding_mw'].sum():.2f}")
    print(f"Total dispatch cost (INR):      {dispatch_df['hourly_cost_inr'].sum():,.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve KSEB evening-peak LP dispatch.")
    parser.add_argument(
        "--supply-limit",
        type=float,
        default=None,
        help="Optional override for grid supply limit (MW) to stress-test shedding.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional override path for dispatch CSV output.",
    )
    args = parser.parse_args()

    config = load_config(CONFIG_PATH)
    forecast_path = PROJECT_ROOT / config["paths"]["forecast_predictions_csv"]
    output_path = (
        Path(args.output)
        if args.output
        else PROJECT_ROOT / config["paths"]["dispatch_plan_csv"]
    )
    demand_col = config["dispatch"]["demand_col"]

    forecast_df = pd.read_csv(forecast_path)
    dispatch_df = solve_dispatch(
        forecast_df,
        config["grid"],
        config["costs"],
        demand_col=demand_col,
        supply_limit_override=args.supply_limit,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dispatch_df.to_csv(output_path, index=False)

    used_limit = float(dispatch_df["supply_limit_mw"].iloc[0])
    print_summary(dispatch_df, demand_col, used_limit)
    print(f"Saved dispatch plan to: {output_path}")


if __name__ == "__main__":
    main()
