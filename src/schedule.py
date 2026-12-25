"""Step 5: Rule-based fair weekly feeder load-shedding scheduler.

Assigns any unavoidable hourly shedding_mw from Step 4 (dispatch_plan.csv)
across NON-CRITICAL feeders only. Critical feeders (e.g., F1_Hospital) are
never cut. Within each ISO week, the feeder with the fewest cut hours so far
(tie-break: lowest cut MWh, then feeder_id) takes the next turn.

All results are on SIMULATED data until real KSEB substation CSVs arrive.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_feeder_schedule(
    dispatch_df: pd.DataFrame,
    feeder_df: pd.DataFrame,
    cut_threshold_mw: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Allocate hourly shedding_mw fairly per week across non-critical feeders."""
    dispatch = dispatch_df[["timestamp", "is_evening_peak", "shedding_mw", "is_synthetic"]].copy()
    dispatch["timestamp"] = pd.to_datetime(dispatch["timestamp"])

    feeders = feeder_df[["timestamp", "feeder_id", "is_critical", "net_load_mw", "is_outage"]].copy()
    feeders["timestamp"] = pd.to_datetime(feeders["timestamp"])

    # Keep only timestamps present in the Step 4 dispatch horizon.
    merged = feeders.merge(dispatch, on="timestamp", how="inner")
    merged = merged.sort_values(["timestamp", "feeder_id"]).reset_index(drop=True)

    iso = merged["timestamp"].dt.isocalendar()
    merged["week_id"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)

    all_feeder_ids = sorted(merged["feeder_id"].unique().tolist())
    critical_map = merged.groupby("feeder_id")["is_critical"].max().to_dict()
    non_critical_ids = [fid for fid in all_feeder_ids if critical_map[fid] == 0]

    # Prepare output arrays indexed identically to merged.
    cut_mw_col = np.zeros(len(merged), dtype=float)
    is_cut_col = np.zeros(len(merged), dtype=int)

    # Track weekly fairness per non-critical feeder (resets every ISO week).
    current_week = None
    weekly_cut_hours: dict[str, int] = {}
    weekly_cut_mwh: dict[str, float] = {}

    for timestamp, group in merged.groupby("timestamp", sort=True):
        week_id = group["week_id"].iloc[0]
        if week_id != current_week:
            current_week = week_id
            weekly_cut_hours = {fid: 0 for fid in non_critical_ids}
            weekly_cut_mwh = {fid: 0.0 for fid in non_critical_ids}

        needed_mw = float(group["shedding_mw"].iloc[0])
        if needed_mw <= cut_threshold_mw:
            continue

        # Map feeder_id -> (row index, available load MW).
        row_lookup = {
            row.feeder_id: (idx, float(row.net_load_mw))
            for idx, row in group.iterrows()
        }

        # Fair rotation: fewest cut hours this week first, then lowest MWh cut.
        ordered_candidates = sorted(
            non_critical_ids,
            key=lambda fid: (weekly_cut_hours[fid], weekly_cut_mwh[fid], fid),
        )

        remaining = needed_mw
        for fid in ordered_candidates:
            if remaining <= cut_threshold_mw:
                break
            idx, avail_mw = row_lookup[fid]
            if avail_mw <= cut_threshold_mw:
                continue

            assigned = min(remaining, avail_mw)
            cut_mw_col[idx] = round(assigned, 3)
            is_cut_col[idx] = 1
            weekly_cut_hours[fid] += 1
            weekly_cut_mwh[fid] += assigned
            remaining -= assigned

    schedule_df = merged[[
        "timestamp",
        "week_id",
        "feeder_id",
        "is_critical",
        "is_evening_peak",
        "net_load_mw",
        "shedding_mw",
        "is_outage",
        "is_synthetic",
    ]].copy()
    schedule_df = schedule_df.rename(columns={
        "net_load_mw": "feeder_load_mw",
        "shedding_mw": "substation_shedding_mw",
    })
    schedule_df["cut_mw"] = cut_mw_col
    schedule_df["is_cut"] = is_cut_col

    # Hard safety invariant: critical feeders are NEVER cut.
    critical_cuts = float(schedule_df.loc[schedule_df["is_critical"] == 1, "cut_mw"].sum())
    if critical_cuts > 0.0:
        raise AssertionError(f"Safety violation: critical feeders were cut by {critical_cuts} MW!")

    fairness_df = (
        schedule_df.groupby(["week_id", "feeder_id", "is_critical"], as_index=False)
        .agg(
            cut_hours=("is_cut", "sum"),
            cut_mwh=("cut_mw", "sum"),
        )
        .sort_values(["week_id", "feeder_id"])
        .reset_index(drop=True)
    )
    fairness_df["cut_mwh"] = fairness_df["cut_mwh"].round(3)
    fairness_df["is_synthetic"] = int(schedule_df["is_synthetic"].max())
    return schedule_df, fairness_df


def print_summary(schedule_df: pd.DataFrame, fairness_df: pd.DataFrame) -> None:
    critical_cuts = float(schedule_df.loc[schedule_df["is_critical"] == 1, "cut_mw"].sum())
    total_requested = float(
        schedule_df.groupby("timestamp")["substation_shedding_mw"].first().sum()
    )
    total_assigned = float(schedule_df["cut_mw"].sum())
    print("Step 5 complete — SIMULATED data (not real KSEB accuracy)")
    print(f"Total shedding requested (MWh): {total_requested:.2f}")
    print(f"Total shedding assigned (MWh):  {total_assigned:.2f}")
    print(f"Critical feeder cuts (MWh):     {critical_cuts:.2f} (safety check PASSED)")

    totals = (
        fairness_df.groupby(["feeder_id", "is_critical"], as_index=False)
        .agg(cut_hours=("cut_hours", "sum"), cut_mwh=("cut_mwh", "sum"))
    )
    print("\nTotal cuts per feeder across test horizon:")
    print(totals.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Assign unavoidable shedding fairly per week.")
    parser.add_argument("--dispatch", type=str, default=None, help="Optional dispatch CSV override.")
    parser.add_argument("--schedule-out", type=str, default=None, help="Optional schedule CSV override.")
    parser.add_argument("--fairness-out", type=str, default=None, help="Optional fairness CSV override.")
    args = parser.parse_args()

    config = load_config(CONFIG_PATH)
    dispatch_path = (
        Path(args.dispatch)
        if args.dispatch
        else PROJECT_ROOT / config["paths"]["dispatch_plan_csv"]
    )
    substation_path = PROJECT_ROOT / config["paths"]["synthetic_substation_csv"]
    schedule_path = (
        Path(args.schedule_out)
        if args.schedule_out
        else PROJECT_ROOT / config["paths"]["feeder_schedule_csv"]
    )
    fairness_path = (
        Path(args.fairness_out)
        if args.fairness_out
        else PROJECT_ROOT / config["paths"]["feeder_fairness_csv"]
    )
    cut_threshold = float(config["dispatch"]["cut_threshold_mw"])

    dispatch_df = pd.read_csv(dispatch_path)
    feeder_df = pd.read_csv(substation_path)

    schedule_df, fairness_df = build_feeder_schedule(dispatch_df, feeder_df, cut_threshold)

    schedule_path.parent.mkdir(parents=True, exist_ok=True)
    schedule_df.to_csv(schedule_path, index=False)
    fairness_df.to_csv(fairness_path, index=False)

    print_summary(schedule_df, fairness_df)
    print(f"Saved feeder schedule to:  {schedule_path}")
    print(f"Saved fairness summary to: {fairness_path}")


if __name__ == "__main__":
    main()
