"""Advanced substation control-room operations helpers (#1, #3-#9 + HITL #2,#3,#5,#6,#7).

Provides pure, unit-tested calculations keeping all assumptions explicit:
  #1 Hourly evening-peak alarm timeline (18:00-22:00)
  #3 Simultaneous (coincident) vs summed transformer peak + diversity factor
  #4 Persistent shift handover & alarm acknowledgement log (CSV)
  #5 Feeder-to-feeder safe transfer compatibility checker (with manual feeder lock)
  #6 Lead-time alarm checks (24h / 6h / 1h) with weather-revision sensitivity
  #7 Apparent power (MVA), voltage-drop proxy, and top-oil temperature proxy
  #8 Outage / fault classification & trip history
  #9 Ambient-adjusted dynamic transformer rating
  HITL #2 Manual feeder lock / outage mode (excluded as transfer target)
  HITL #3 Local event / override MW adjustment helper
  HITL #5 Feedback-driven recalibration / model drift monitor
  HITL #6 Immutable append-only audit trail with SHA-256 hash chain
  HITL #7 Confidence-gated forecast trust & escalation check
"""

import csv
from datetime import datetime
import hashlib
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
    locked_feeders: list[str] | set[str] | None = None,
) -> pd.DataFrame:
    """Check adjacent feeders to find safe load-transfer targets with spare P90 headroom.

    Any feeder listed in ``locked_feeders`` is treated as out-of-service / locked by the
    operator and is excluded from acting as a transfer receiver.
    """
    locked_set = {str(f) for f in (locked_feeders or [])}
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
            "is_locked": fid in locked_set,
        }

    rows = []
    for fid in sorted(lookup.keys()):
        info = lookup[fid]
        if info["is_locked"]:
            rows.append({
                "source_feeder": fid,
                "is_critical": info["is_critical"],
                "needed_transfer_mw": 0.0,
                "best_neighbor": "",
                "neighbor_safe_room_mw": 0.0,
                "transfer_status": "LOCKED_OUT",
                "recommendation": "OUT OF SERVICE — locked by operator (excluded as transfer target)",
            })
            continue

        need = info["need_transfer"]
        neighbors = adjacency.get(fid, [])
        candidates = []
        locked_neighbors = []
        for n_id in neighbors:
            if n_id not in lookup:
                continue
            if lookup[n_id]["is_locked"]:
                locked_neighbors.append(n_id)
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
            locked_note = f" (bypassed locked: {', '.join(locked_neighbors)})" if locked_neighbors else ""
            rec = f"NO SAFE NEIGHBOR — use battery/purchase or upstream tie{locked_note}"
            best_neighbor = ""
            avail_mw = 0.0
            status = "BLOCKED"
        else:
            best_neighbor, avail_mw = candidates[0]
            locked_note = f" [bypassed locked: {', '.join(locked_neighbors)}]" if locked_neighbors else ""
            if avail_mw >= need:
                rec = f"Shift {need:.2f} MW → {best_neighbor} ({avail_mw:.2f} MW safe room){locked_note}"
                status = "SAFE_TARGET"
            else:
                rec = f"Partial: shift {avail_mw:.2f} MW → {best_neighbor}; {need - avail_mw:.2f} MW still exposed{locked_note}"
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


# --- HITL #6: Immutable append-only audit trail with SHA-256 hash chain ---

AUDIT_TRAIL_COLS = [
    "entry_id",
    "logged_at",
    "target_date",
    "operator",
    "model_suggested_alarm",
    "model_p90_mw",
    "event_adj_mw",
    "effective_p90_mw",
    "locked_feeders",
    "trust_level",
    "operator_decision",
    "reason_tag",
    "actual_peak_mw",
    "note",
    "prev_hash",
    "entry_hash",
]

AUDIT_GENESIS_HASH = "GENESIS"


def _compute_audit_hash(record: dict) -> str:
    payload = "|".join(str(record.get(col, "")) for col in AUDIT_TRAIL_COLS[:-1])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_audit_trail(audit_path: Path) -> pd.DataFrame:
    if audit_path.exists():
        # Read all columns as exact strings so hash-chain verification matches byte-for-byte.
        return pd.read_csv(audit_path, dtype=str, keep_default_na=False)
    return pd.DataFrame(columns=AUDIT_TRAIL_COLS)


def verify_audit_chain(audit_df: pd.DataFrame) -> bool:
    """Verify hash-chain integrity across all audit rows (oldest -> newest)."""
    if audit_df.empty:
        return True
    expected_prev = AUDIT_GENESIS_HASH
    for _, row in audit_df.iterrows():
        rec = {col: row.get(col, "") for col in AUDIT_TRAIL_COLS[:-1]}
        if str(rec["prev_hash"]) != expected_prev:
            return False
        actual_hash = str(row.get("entry_hash", ""))
        if _compute_audit_hash(rec) != actual_hash:
            return False
        expected_prev = actual_hash
    return True


def append_audit_event(
    audit_path: Path,
    target_date: str,
    operator: str,
    model_suggested_alarm: str,
    model_p90_mw: float,
    event_adj_mw: float,
    locked_feeders: list[str],
    trust_level: str,
    operator_decision: str,
    reason_tag: str,
    actual_peak_mw: float | None,
    note: str,
) -> pd.DataFrame:
    """Strictly append one hash-chained decision row (never modifies prior rows)."""
    existing = load_audit_trail(audit_path)
    next_id = int(existing["entry_id"].astype(int).max()) + 1 if not existing.empty else 1
    prev_hash = str(existing.iloc[-1]["entry_hash"]) if not existing.empty else AUDIT_GENESIS_HASH

    eff_p90 = round(float(model_p90_mw) + float(event_adj_mw), 3)
    actual_str = "" if actual_peak_mw is None or np.isnan(actual_peak_mw) else f"{float(actual_peak_mw):.3f}"
    rec = {
        "entry_id": str(next_id),
        "logged_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "target_date": str(target_date),
        "operator": operator.strip() or "Shift Engineer",
        "model_suggested_alarm": str(model_suggested_alarm),
        "model_p90_mw": f"{float(model_p90_mw):.3f}",
        "event_adj_mw": f"{float(event_adj_mw):+.3f}",
        "effective_p90_mw": f"{eff_p90:.3f}",
        "locked_feeders": ", ".join(sorted(locked_feeders)) if locked_feeders else "None",
        "trust_level": str(trust_level),
        "operator_decision": str(operator_decision),
        "reason_tag": str(reason_tag),
        "actual_peak_mw": actual_str,
        "note": note.strip(),
        "prev_hash": prev_hash,
    }
    rec["entry_hash"] = _compute_audit_hash(rec)

    audit_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not audit_path.exists()
    with audit_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=AUDIT_TRAIL_COLS)
        if write_header:
            writer.writeheader()
        writer.writerow(rec)
    return load_audit_trail(audit_path)


# --- HITL #7: Confidence-gated escalation ---

def assess_forecast_trust(
    focus_date: str,
    ambient_temp_c: float,
    hourly_sub_df: pd.DataFrame,
    focus_feeders_df: pd.DataFrame,
    locked_feeders: list[str],
    event_adj_mw: float,
    hitl_cfg: dict,
) -> dict:
    """Label forecast trust honestly based on data quality, weather extremes, outages, and overrides."""
    reasons: list[str] = []
    severe = False

    expected_n = int(hitl_cfg["expected_feeder_count"])
    if focus_feeders_df.empty or focus_feeders_df["feeder_id"].nunique() < expected_n:
        reasons.append(f"Missing feeder data ({focus_feeders_df['feeder_id'].nunique()}/{expected_n} feeders)")
        severe = True
    elif focus_feeders_df[["p10_cal", "p50", "p90_cal"]].isna().any().any():
        reasons.append("Missing quantile prediction (NaN values)")
        severe = True

    hi_c = float(hitl_cfg["extreme_temp_high_c"])
    lo_c = float(hitl_cfg["extreme_temp_low_c"])
    if np.isnan(ambient_temp_c):
        reasons.append("Ambient evening temperature missing")
    elif ambient_temp_c >= hi_c:
        reasons.append(f"Extreme heat ({ambient_temp_c:.1f}°C ≥ {hi_c:.1f}°C)")
        severe = True
    elif ambient_temp_c <= lo_c:
        reasons.append(f"Unusually cool ({ambient_temp_c:.1f}°C ≤ {lo_c:.1f}°C)")

    lookback = int(hitl_cfg["recent_outage_lookback_days"])
    if not hourly_sub_df.empty and "is_outage" in hourly_sub_df.columns:
        ts = pd.to_datetime(hourly_sub_df["timestamp"])
        focus_dt = pd.Timestamp(focus_date)
        start_dt = focus_dt - pd.Timedelta(days=lookback)
        win = hourly_sub_df[(ts >= start_dt) & (ts <= focus_dt + pd.Timedelta(hours=23))]
        n_out = int((win["is_outage"] == 1).sum())
        if n_out > 0:
            reasons.append(f"Recent outage history ({n_out} outage hrs in last {lookback}d)")

    if not focus_feeders_df.empty:
        p50_sum = float(focus_feeders_df["p50"].sum())
        band_sum = float((focus_feeders_df["p90_cal"] - focus_feeders_df["p10_cal"]).sum())
        wide_ratio = float(hitl_cfg["wide_band_ratio"])
        if p50_sum > 0 and (band_sum / p50_sum) >= wide_ratio:
            reasons.append(f"Wide uncertainty band ({100.0 * band_sum / p50_sum:.0f}% of P50)")

    if locked_feeders:
        reasons.append(f"Manual feeder lock active ({len(locked_feeders)} out of service)")
    if abs(float(event_adj_mw)) > 1e-6:
        reasons.append(f"Local event override active ({float(event_adj_mw):+.2f} MW)")

    if not reasons:
        level = "NORMAL"
        action = "Model signals within normal operating bounds — follow standard pre-outage checklist."
    elif severe or len(reasons) >= 2:
        level = "LOW_TRUST_VERIFY_MANUALLY"
        action = "Escalate for manual engineer review: verify SCADA meters, weather update, and tie headroom."
    else:
        level = "CAUTION"
        action = "Spot-check flagged condition before acting on automated guidance."

    return {
        "trust_level": level,
        "trigger_count": len(reasons),
        "trust_reasons": reasons,
        "trust_action": action,
    }


# --- HITL #5: Feedback-driven recalibration / model drift monitor ---

def evaluate_model_drift(
    trace_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    hitl_cfg: dict,
) -> dict:
    """Detect forecast error drift and repeated operator overrides to queue retraining."""
    win = int(hitl_cfg["drift_window_days"])
    mae_ratio_thr = float(hitl_cfg["mae_drift_ratio"])
    bias_thr = float(hitl_cfg["bias_drift_mw"])
    ovr_thr = int(hitl_cfg["override_retrain_threshold"])

    reasons: list[str] = []
    flagged_dates: list[str] = []

    if trace_df.empty:
        return {
            "status": "HEALTHY",
            "recent_mae_mw": 0.0,
            "baseline_mae_mw": 0.0,
            "mae_ratio": 1.0,
            "recent_bias_mw": 0.0,
            "override_count": 0,
            "reasons": ["Insufficient error history"],
            "flagged_dates": [],
        }

    ordered = trace_df.sort_values("date").reset_index(drop=True)
    recent = ordered.tail(win)
    baseline = ordered.iloc[:-len(recent)] if len(ordered) > len(recent) else ordered

    recent_mae = float(recent["err_p50_mw"].abs().mean())
    base_mae = float(baseline["err_p50_mw"].abs().mean())
    mae_ratio = recent_mae / base_mae if base_mae > 1e-6 else 1.0
    recent_bias = float(recent["err_p50_mw"].mean())

    if len(ordered) > win and mae_ratio >= mae_ratio_thr:
        reasons.append(f"Recent {win}d MAE ({recent_mae:.3f} MW) is {mae_ratio:.2f}× baseline ({base_mae:.3f} MW)")
    if abs(recent_bias) >= bias_thr:
        direction = "over" if recent_bias > 0 else "under"
        reasons.append(f"Recent {win}d bias ({recent_bias:+.3f} MW) indicates systematic {direction}-forecast")

    # Queue worst recent days (> 1.5x baseline MAE) for data audit / retraining review.
    audit_cutoff = max(base_mae * 1.5, bias_thr)
    bad_recent = recent[recent["err_p50_mw"].abs() >= audit_cutoff]
    flagged_dates.extend(bad_recent["date"].astype(str).tolist())

    override_count = 0
    if not audit_df.empty and "operator_decision" in audit_df.columns:
        is_ovr = audit_df["operator_decision"].astype(str).str.contains("Override|Event", case=False, na=False)
        override_count = int(is_ovr.sum())
        if override_count >= ovr_thr:
            reasons.append(f"{override_count} operator overrides logged (threshold: {ovr_thr})")
        ovr_dates = audit_df.loc[is_ovr, "target_date"].astype(str).tolist()
        flagged_dates.extend(ovr_dates)

    flagged_dates = sorted(set(flagged_dates))
    if len(reasons) >= 2 or override_count >= ovr_thr or (len(ordered) > win and mae_ratio >= mae_ratio_thr):
        status = "RETRAIN_RECOMMENDED"
    elif reasons:
        status = "WATCH"
    else:
        status = "HEALTHY"

    return {
        "status": status,
        "recent_mae_mw": round(recent_mae, 3),
        "baseline_mae_mw": round(base_mae, 3),
        "mae_ratio": round(mae_ratio, 2),
        "recent_bias_mw": round(recent_bias, 3),
        "override_count": override_count,
        "reasons": reasons,
        "flagged_dates": flagged_dates,
    }
