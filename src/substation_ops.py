"""Advanced substation control-room operations helpers (#1, #3, #4, #5, #6, #7, #8, #9).

Provides pure, unit-tested calculations keeping all assumptions explicit:
  #1 Hourly evening-peak alarm timeline (18:00-22:00)
  #3 Simultaneous (coincident) vs summed transformer peak + diversity factor
  #4 Persistent shift handover & alarm acknowledgement log (CSV)
  #5 Feeder-to-feeder safe transfer compatibility checker
  #6 Lead-time alarm checks (24h / 6h / 1h) with weather-revision sensitivity
  #7 Apparent power (MVA), voltage-drop proxy, and top-oil temperature proxy
  #8 Outage / fault classification & trip history
  #9 Ambient-adjusted dynamic transformer rating
"""

from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd


def compute_dynamic_safe_limit(
    nameplate_limit_mw: float,
    ambient_temp_c: float,
    elec_cfg: dict,
) -> float:
    """Simplified ambient-temperature derating proxy around nameplate thermal rating.

    Verify against the actual transformer OEM loading guide before operational use.
    """
    ref_c = float(elec_cfg["ref_ambient_c"])
    if np.isnan(ambient_temp_c):
        return round(float(nameplate_limit_mw), 3)

    if ambient_temp_c > ref_c:
        factor = 1.0 - float(elec_cfg["derate_per_c_above_ref"]) * (ambient_temp_c - ref_c)
    else:
        factor = 1.0 + float(elec_cfg["boost_per_c_below_ref"]) * (ref_c - ambient_temp_c)

    factor = float(np.clip(factor, 0.85, 1.05))
    return round(float(nameplate_limit_mw) * factor, 3)


def compute_electrical_proxies(
    load_mw: float,
    safe_limit_mw: float,
    ambient_temp_c: float,
    elec_cfg: dict,
) -> dict:
    """Estimate MVA, feeder voltage-drop proxy, and transformer top-oil temperature proxy."""
    pf = float(elec_cfg["assumed_power_factor"])
    v_nom = float(elec_cfg["nominal_voltage_kv"])
    max_drop_pct = float(elec_cfg["max_voltage_drop_pct_at_full_load"])
    oil_rise_full = float(elec_cfg["oil_temp_rise_full_load_c"])
    oil_warn = float(elec_cfg["oil_temp_warn_c"])
    oil_crit = float(elec_cfg["oil_temp_crit_c"])

    util = max(0.0, load_mw / safe_limit_mw) if safe_limit_mw > 0 else 0.0
    mva = load_mw / pf
    mvar = float(np.sqrt(max(0.0, mva ** 2 - load_mw ** 2)))
    v_drop_pct = max_drop_pct * util
    est_voltage_kv = v_nom * (1.0 - v_drop_pct / 100.0)
    amb = 30.0 if np.isnan(ambient_temp_c) else float(ambient_temp_c)
    # I^2*R heating scales roughly with loading squared (simplified proxy).
    est_oil_c = amb + oil_rise_full * (min(util, 1.35) ** 2)

    if est_oil_c >= oil_crit:
        thermal_status = "CRITICAL_TEMP"
    elif est_oil_c >= oil_warn:
        thermal_status = "HIGH_TEMP"
    else:
        thermal_status = "NORMAL_TEMP"

    return {
        "power_factor": pf,
        "apparent_mva": round(mva, 2),
        "reactive_mvar": round(mvar, 2),
        "voltage_drop_pct": round(v_drop_pct, 2),
        "est_bus_kv": round(est_voltage_kv, 2),
        "est_oil_temp_c": round(est_oil_c, 1),
        "thermal_status": thermal_status,
    }


def compute_coincident_peaks(hourly_sub_df: pd.DataFrame) -> pd.DataFrame:
    """Compute true simultaneous (coincident) transformer peak vs sum of feeder peaks."""
    peak_df = hourly_sub_df[hourly_sub_df["is_evening_peak"] == 1].copy()
    peak_df["timestamp"] = pd.to_datetime(peak_df["timestamp"])
    peak_df["date"] = peak_df["timestamp"].dt.strftime("%Y-%m-%d")

    # Simultaneous transformer peak = max of (sum of all feeders at each hour).
    hourly_sum = peak_df.groupby(["date", "timestamp"], as_index=False).agg(
        total_mw=("net_load_mw", "sum"),
        temp_c=("temperature_c", "mean"),
    )
    coincident = hourly_sum.groupby("date", as_index=False).agg(
        coincident_peak_mw=("total_mw", "max"),
        avg_evening_temp_c=("temp_c", "mean"),
    )

    # Non-coincident sum = sum of each feeder's own daily peak (regardless of hour).
    feeder_max = peak_df.groupby(["date", "feeder_id"], as_index=False)["net_load_mw"].max()
    sum_peaks = feeder_max.groupby("date", as_index=False).agg(sum_of_feeder_peaks_mw=("net_load_mw", "sum"))

    merged = coincident.merge(sum_peaks, on="date", how="inner")
    merged["diversity_ratio"] = np.where(
        merged["sum_of_feeder_peaks_mw"] > 0,
        np.round(merged["coincident_peak_mw"] / merged["sum_of_feeder_peaks_mw"], 3),
        1.0,
    )
    merged["coincident_peak_mw"] = merged["coincident_peak_mw"].round(3)
    merged["sum_of_feeder_peaks_mw"] = merged["sum_of_feeder_peaks_mw"].round(3)
    merged["avg_evening_temp_c"] = merged["avg_evening_temp_c"].round(2)
    merged["non_coincident_gap_mw"] = (merged["sum_of_feeder_peaks_mw"] - merged["coincident_peak_mw"]).round(3)
    return merged


def build_hourly_evening_timeline(
    hourly_fcst_df: pd.DataFrame,
    focus_date: str,
    supply_limit_mw: float,
    warn_ratio: float,
) -> pd.DataFrame:
    """Return hourly (18:00-22:00) alarm timeline for a chosen date."""
    df = hourly_fcst_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")

    sub = df[(df["date"] == focus_date) & (df["is_evening_peak"] == 1)].sort_values("timestamp").copy()
    if sub.empty:
        return pd.DataFrame()

    def _status(p90: float) -> str:
        ratio = p90 / supply_limit_mw if supply_limit_mw > 0 else 0.0
        if ratio >= 1.0:
            return "CRITICAL_OVERLOAD"
        if ratio >= warn_ratio:
            return "WARNING"
        return "NORMAL"

    sub["hour_label"] = sub["timestamp"].dt.strftime("%H:%M")
    sub["utilization_p90_pct"] = (100.0 * sub["q90_cal"] / supply_limit_mw).round(1)
    sub["alarm_level"] = [_status(float(v)) for v in sub["q90_cal"]]
    return sub[["hour_label", "net_load_mw", "q10_cal", "q50", "q90_cal", "utilization_p90_pct", "alarm_level"]]


def build_safe_transfer_map(
    feeder_day_df: pd.DataFrame,
    adjacency: dict[str, list[str]],
    warn_ratio: float,
) -> pd.DataFrame:
    """Check adjacent feeders to find safe load-transfer targets with spare P90 headroom."""
    lookup = {}
    for _, row in feeder_day_df.iterrows():
        fid = str(row["feeder_id"])
        p90 = float(row["p90_cal"])
        limit = float(row["safe_limit_mw"])
        # Spare headroom BELOW the warning threshold (conservative safe receiver margin).
        safe_headroom = max(0.0, warn_ratio * limit - p90)
        need_transfer = max(0.0, p90 - warn_ratio * limit)
        lookup[fid] = {
            "p90": p90,
            "limit": limit,
            "safe_headroom": safe_headroom,
            "need_transfer": need_transfer,
            "is_critical": int(row["is_critical"]),
        }

    rows = []
    for fid in sorted(lookup.keys()):
        info = lookup[fid]
        need = info["need_transfer"]
        neighbors = adjacency.get(fid, [])
        candidates = []
        for n_id in neighbors:
            if n_id not in lookup:
                continue
            n_head = lookup[n_id]["safe_headroom"]
            if n_head > 0.01:
                candidates.append((n_id, n_head))
        candidates.sort(key=lambda item: item[1], reverse=True)

        if need <= 0.01:
            rec = "No transfer needed"
            best_neighbor = ""
            avail_mw = 0.0
            status = "SAFE"
        elif not candidates:
            rec = "NO SAFE NEIGHBOR — use battery/purchase or upstream tie"
            best_neighbor = ""
            avail_mw = 0.0
            status = "BLOCKED"
        else:
            best_neighbor, avail_mw = candidates[0]
            if avail_mw >= need:
                rec = f"Shift {need:.2f} MW → {best_neighbor} ({avail_mw:.2f} MW safe room)"
                status = "SAFE_TARGET"
            else:
                rec = f"Partial: shift {avail_mw:.2f} MW → {best_neighbor}; {need - avail_mw:.2f} MW still exposed"
                status = "PARTIAL"

        rows.append({
            "source_feeder": fid,
            "is_critical": info["is_critical"],
            "needed_transfer_mw": round(need, 2),
            "best_neighbor": best_neighbor,
            "neighbor_safe_room_mw": round(avail_mw, 2),
            "transfer_status": status,
            "recommendation": rec,
        })
    return pd.DataFrame(rows)


def build_lead_time_alerts(
    p90_mw: float,
    supply_limit_mw: float,
    temp_today_c: float,
    temp_prev_c: float,
    warn_ratio: float,
) -> pd.DataFrame:
    """Simulated 24h / 6h / 1h lead-time checkpoint alerts factoring temperature shift."""
    temp_delta = 0.0 if (np.isnan(temp_today_c) or np.isnan(temp_prev_c)) else (temp_today_c - temp_prev_c)
    # Illustrative sensitivity: +/-1.5% peak nudge per C revision for closer horizons.
    revisions = [
        ("24h day-ahead", 1.00, "Verify tomorrow's schedule & off-peak battery charge plan."),
        ("6h afternoon update", 1.0 + 0.01 * np.clip(temp_delta, -3.0, 3.0), "Re-check weather update & confirm tie-switch availability."),
        ("1h pre-peak check", 1.0 + 0.015 * np.clip(temp_delta, -3.0, 3.0), "Confirm SOC ≥ 90%, verify feeder amps, alert crew if critical."),
    ]
    rows = []
    for label, factor, note in revisions:
        adj_p90 = round(float(p90_mw * factor), 2)
        ratio = adj_p90 / supply_limit_mw if supply_limit_mw > 0 else 0.0
        status = "CRITICAL_OVERLOAD" if ratio >= 1.0 else ("WARNING" if ratio >= warn_ratio else "NORMAL")
        rows.append({
            "lead_time": label,
            "adjusted_p90_mw": adj_p90,
            "util_pct": round(ratio * 100.0, 1),
            "alarm_level": status,
            "checkpoint_action": note,
        })
    return pd.DataFrame(rows)


def classify_outage_events(hourly_sub_df: pd.DataFrame, safe_limits: dict[str, float]) -> pd.DataFrame:
    """Extract outage rows and tag probable fault class honestly (never fabricates field cause)."""
    outages = hourly_sub_df[hourly_sub_df["is_outage"] == 1].copy()
    if outages.empty:
        return pd.DataFrame(
            columns=["timestamp", "feeder_id", "is_critical", "hour", "temperature_c", "net_load_mw", "fault_class"]
        )

    outages["timestamp"] = pd.to_datetime(outages["timestamp"]).sort_values()
    classes = []
    for _, row in outages.iterrows():
        fid = str(row["feeder_id"])
        lim = float(safe_limits.get(fid, 999.0))
        hr = int(row["hour"])
        if "fault_type" in outages.columns and pd.notna(row.get("fault_type")):
            classes.append(str(row["fault_type"]))
        elif float(row["net_load_mw"]) >= 0.95 * lim:
            classes.append("suspected_overload_trip")
        elif hr in (18, 19, 20, 21, 22):
            classes.append("unclassified_peak_outage")
        else:
            classes.append("unclassified_zero_or_maintenance")

    outages["fault_class"] = classes
    outages["timestamp"] = outages["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    return outages[["timestamp", "feeder_id", "is_critical", "hour", "temperature_c", "net_load_mw", "fault_class"]].reset_index(drop=True)


def load_shift_log(log_path: Path) -> pd.DataFrame:
    cols = ["logged_at", "target_date", "shift", "operator", "alarm_level", "acknowledged", "note"]
    if log_path.exists():
        return pd.read_csv(log_path)
    return pd.DataFrame(columns=cols)


def append_shift_log(
    log_path: Path,
    target_date: str,
    shift: str,
    operator: str,
    alarm_level: str,
    acknowledged: bool,
    note: str,
) -> pd.DataFrame:
    df = load_shift_log(log_path)
    new_row = pd.DataFrame([{
        "logged_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "target_date": target_date,
        "shift": shift,
        "operator": operator.strip() or "Shift Engineer",
        "alarm_level": alarm_level,
        "acknowledged": "Yes" if acknowledged else "Pending",
        "note": note.strip(),
    }])
    updated = pd.concat([new_row, df], ignore_index=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    updated.to_csv(log_path, index=False)
    return updated
