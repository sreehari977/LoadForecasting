"""Substation / local feeder CSV adapter and data-quality auditor.

Prepares raw KSEB substation feeder logs placed in data/raw/substation/
(read-only, gitignored) into a clean hourly schema under:
  - data/processed/substation/substation_hourly.csv
  - data/processed/substation/substation_data_audit.csv

If no real files exist in data/raw/substation/, falls back explicitly to
data/processed/synthetic_substation.csv with is_synthetic = 1 so the entire
substation consultancy workflow can still be demonstrated honestly.
"""

import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd

from baseline import CONFIG_PATH, PROJECT_ROOT, load_config

TS_PATTERNS = ("timestamp", "datetime", "date_time", "time_stamp", "date")
FEEDER_PATTERNS = ("feeder_id", "feeder_name", "feeder", "line_id", "line")
LOAD_PATTERNS = ("net_load_mw", "load_mw", "mw", "net_load_kw", "load_kw", "kw", "demand_mw", "demand_kw", "load")
TEMP_PATTERNS = ("temperature_c", "temp_c", "temp")
CRIT_PATTERNS = ("is_critical", "critical", "priority")
OUTAGE_PATTERNS = ("is_outage", "outage", "tripped")

STANDARD_COLUMNS = [
    "timestamp",
    "feeder_id",
    "is_critical",
    "hour",
    "day_of_week",
    "is_evening_peak",
    "net_load_mw",
    "temperature_c",
    "is_outage",
    "is_synthetic",
]


def _norm_col(name: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _find_col(columns: list[str], patterns: tuple[str, ...]) -> str | None:
    normed = [(c, _norm_col(c)) for c in columns]
    for pat in patterns:
        for orig, low in normed:
            if low == pat:
                return orig
    for pat in patterns:
        for orig, low in normed:
            if pat in low:
                return orig
    return None


def _to_mw(series: pd.Series, load_col_name: str, input_unit: str) -> tuple[pd.Series, str]:
    vals = pd.to_numeric(series, errors="coerce")
    unit_used = input_unit.upper()
    if "kw" in _norm_col(load_col_name).split("_"):
        unit_used = "KW"
    if unit_used == "KW":
        return vals / 1000.0, "kW->MW"
    return vals, "MW"


def standardize_substation_df(
    raw_df: pd.DataFrame,
    source_name: str,
    peak_start: int,
    peak_end: int,
    input_unit: str,
    is_synthetic: int,
    min_recommended_days: int = 180,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize a raw feeder DataFrame and return (hourly_df, audit_df)."""
    cols = [str(c) for c in raw_df.columns]
    df = raw_df.copy()
    df.columns = cols

    ts_col = _find_col(cols, TS_PATTERNS)
    feeder_col = _find_col(cols, FEEDER_PATTERNS)
    load_col = _find_col(cols, LOAD_PATTERNS)
    if ts_col is None or feeder_col is None or load_col is None:
        raise ValueError(
            f"{source_name}: missing required columns (found ts={ts_col}, feeder={feeder_col}, load={load_col})."
        )

    temp_col = _find_col(cols, TEMP_PATTERNS)
    crit_col = _find_col(cols, CRIT_PATTERNS)
    outage_col = _find_col(cols, OUTAGE_PATTERNS)

    out = pd.DataFrame()
    out["timestamp"] = pd.to_datetime(df[ts_col], errors="coerce")
    out["feeder_id"] = df[feeder_col].astype(str).str.strip()
    load_mw, unit_note = _to_mw(df[load_col], load_col, input_unit)
    out["net_load_mw"] = load_mw
    out["temperature_c"] = pd.to_numeric(df[temp_col], errors="coerce") if temp_col else np.nan
    out["is_critical"] = pd.to_numeric(df[crit_col], errors="coerce").fillna(0).astype(int) if crit_col else 0
    if outage_col:
        out["is_outage"] = pd.to_numeric(df[outage_col], errors="coerce").fillna(0).astype(int)
        outage_provided = True
    else:
        out["is_outage"] = 0
        outage_provided = False

    bad_ts = int(out["timestamp"].isna().sum())
    out = out.dropna(subset=["timestamp"]).copy()

    # Aggregate sub-hourly logs (e.g. 15-min) up to hourly mean MW if present.
    out["timestamp"] = out["timestamp"].dt.floor("h")
    dup_rows = int(out.duplicated(subset=["timestamp", "feeder_id"]).sum())
    out = (
        out.groupby(["timestamp", "feeder_id"], as_index=False)
        .agg(
            net_load_mw=("net_load_mw", "mean"),
            temperature_c=("temperature_c", "mean"),
            is_critical=("is_critical", "max"),
            is_outage=("is_outage", "max"),
        )
        .sort_values(["feeder_id", "timestamp"])
        .reset_index(drop=True)
    )

    # Audit every feeder individually.
    audit_rows: list[dict] = []
    for feeder_id, grp in out.groupby("feeder_id", sort=True):
        min_ts, max_ts = grp["timestamp"].min(), grp["timestamp"].max()
        expected_hrs = int((max_ts - min_ts).total_seconds() // 3600) + 1
        actual_hrs = len(grp)
        missing_hrs = max(0, expected_hrs - actual_hrs)
        days_span = round(actual_hrs / 24.0, 1)
        neg_rows = int((grp["net_load_mw"] < 0).sum())
        nan_load = int(grp["net_load_mw"].isna().sum())
        zero_unlabeled = int(((grp["net_load_mw"] == 0) & (grp["is_outage"] == 0)).sum())

        # Flag suspected unlabeled zero-load outages cleanly without hiding them.
        if not outage_provided and zero_unlabeled > 0:
            mask = (out["feeder_id"] == feeder_id) & (out["net_load_mw"] == 0)
            out.loc[mask, "is_outage"] = 1

        # Simple IQR outlier count on positive readings.
        pos = grp.loc[grp["net_load_mw"] > 0, "net_load_mw"].dropna()
        if len(pos) >= 24:
            q1, q3 = float(pos.quantile(0.25)), float(pos.quantile(0.75))
            iqr = q3 - q1
            outliers = int(((pos < q1 - 3 * iqr) | (pos > q3 + 3 * iqr)).sum())
        else:
            outliers = 0

        history_status = "OK" if days_span >= min_recommended_days else f"SHORT_HISTORY (<{min_recommended_days}d)"
        audit_rows.append({
            "feeder_id": feeder_id,
            "source_file": source_name,
            "unit_conversion": unit_note,
            "date_start": min_ts.strftime("%Y-%m-%d"),
            "date_end": max_ts.strftime("%Y-%m-%d"),
            "hours_present": actual_hrs,
            "missing_hours": missing_hrs,
            "days_span": days_span,
            "duplicate_subhourly_rows_merged": dup_rows,
            "bad_timestamps_dropped": bad_ts,
            "nan_load_rows": nan_load,
            "negative_load_rows": neg_rows,
            "suspected_zero_outages": zero_unlabeled,
            "extreme_outliers": outliers,
            "history_status": history_status,
            "is_synthetic": is_synthetic,
        })

    out["hour"] = out["timestamp"].dt.hour
    out["day_of_week"] = out["timestamp"].dt.day_of_week
    out["is_evening_peak"] = out["hour"].between(peak_start, peak_end).astype(int)
    out["net_load_mw"] = out["net_load_mw"].round(4)
    out["temperature_c"] = out["temperature_c"].round(2)
    out["is_synthetic"] = is_synthetic
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    return out[STANDARD_COLUMNS], pd.DataFrame(audit_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standardize & audit KSEB substation feeder CSVs.")
    parser.add_argument("--unit", type=str, default=None, help="Input unit override: MW or kW.")
    args = parser.parse_args()

    config = load_config(CONFIG_PATH)
    ov_cfg = config["substation_overload"]
    peak_start = int(config["peak_hours"]["start"])
    peak_end = int(config["peak_hours"]["end"])
    input_unit = args.unit or str(ov_cfg["default_input_unit"])
    min_days = int(ov_cfg["min_recommended_days"])

    raw_dir = PROJECT_ROOT / config["paths"]["raw_substation_dir"]
    syn_csv = PROJECT_ROOT / config["paths"]["synthetic_substation_csv"]
    ratings_name = Path(config["paths"]["raw_feeder_ratings_csv"]).name
    out_hourly = PROJECT_ROOT / config["paths"]["substation_hourly_csv"]
    out_audit = PROJECT_ROOT / config["paths"]["substation_audit_csv"]

    raw_dir.mkdir(parents=True, exist_ok=True)
    out_hourly.parent.mkdir(parents=True, exist_ok=True)

    real_files = sorted(
        p for p in raw_dir.glob("*.csv") if p.is_file() and p.name.lower() != ratings_name.lower()
    )

    if real_files:
        raw_frames = [pd.read_csv(p) for p in real_files]
        combined = pd.concat(raw_frames, ignore_index=True)
        source_label = ", ".join(p.name for p in real_files)
        is_syn = 0
        print(f"Found {len(real_files)} REAL substation CSV(s) in {raw_dir}")
    else:
        combined = pd.read_csv(syn_csv)
        source_label = syn_csv.name
        is_syn = 1
        print(f"No real CSVs in {raw_dir}; falling back explicitly to SIMULATED {syn_csv.name}")

    hourly_df, audit_df = standardize_substation_df(
        raw_df=combined,
        source_name=source_label,
        peak_start=peak_start,
        peak_end=peak_end,
        input_unit=input_unit,
        is_synthetic=is_syn,
        min_recommended_days=min_days,
    )

    hourly_df.to_csv(out_hourly, index=False)
    audit_df.to_csv(out_audit, index=False)

    label = "SIMULATED" if is_syn == 1 else "REAL"
    print(f"Substation intake complete — {label} (is_synthetic={is_syn})")
    print(audit_df[["feeder_id", "days_span", "missing_hours", "suspected_zero_outages", "extreme_outliers", "history_status"]].to_string(index=False))
    print(f"Saved standardized hourly CSV to: {out_hourly}")
    print(f"Saved data-quality audit to:      {out_audit}")


if __name__ == "__main__":
    main()
