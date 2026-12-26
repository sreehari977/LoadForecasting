"""Milestone 8: Per-feeder evening-peak forecast + overload warnings.

Kept strictly separate from the statewide Kerala model (outputs saved under
data/processed/substation/). Currently SIMULATED (is_synthetic = 1) with
placeholder safe limits (params_assumed = 1) until real KSEB substation CSVs,
safe-limit ratings, and written permission terms arrive.
"""

from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd

from baseline import CONFIG_PATH, PROJECT_ROOT, calc_metrics, compute_split_bounds, load_config
from forecast import compute_cqr_adjustment, enforce_non_crossing

FEEDER_FEATURE_COLS = [
    "day_of_week",
    "is_weekend",
    "month",
    "temp_evening_c",
    "lag_1d_resid",
    "lag_7d_resid",
]


def classify_overload(p90_mw: float, safe_limit_mw: float, warn_ratio: float, crit_ratio: float) -> str:
    """Classify feeder risk based on P90 relative to its safe limit."""
    ratio = p90_mw / safe_limit_mw
    if ratio >= crit_ratio:
        return "OVERLOAD"
    if ratio >= warn_ratio:
        return "WARNING"
    return "OK"


def aggregate_daily_feeder_peaks(substation_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse hourly feeder rows into one daily evening-peak row per feeder."""
    df = substation_df[substation_df["is_evening_peak"] == 1].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.normalize()

    daily = (
        df.groupby(["date", "feeder_id"], as_index=False)
        .agg(
            evening_peak_mw=("net_load_mw", "max"),
            temp_evening_c=("temperature_c", "mean"),
            any_outage=("is_outage", "max"),
            is_critical=("is_critical", "max"),
            is_synthetic=("is_synthetic", "max"),
        )
        .sort_values(["feeder_id", "date"])
        .reset_index(drop=True)
    )
    daily["day_of_week"] = daily["date"].dt.day_of_week
    daily["is_weekend"] = (daily["day_of_week"] >= 5).astype(int)
    daily["month"] = daily["date"].dt.month
    return daily


def forecast_single_feeder(
    feeder_daily: pd.DataFrame,
    feeder_id: str,
    safe_limit_mw: float,
    fc_cfg: dict,
    ov_cfg: dict,
) -> tuple[pd.DataFrame, list[dict]]:
    """Train relative quantile LightGBM model for one feeder and flag overloads."""
    df = feeder_daily.sort_values("date").reset_index(drop=True).copy()
    window = int(ov_cfg["recent_avg_window_days"])
    warn_ratio = float(ov_cfg["warning_threshold_ratio"])
    crit_ratio = float(ov_cfg["critical_threshold_ratio"])
    params_assumed = int(ov_cfg["params_assumed"])

    # Mask outage days before computing lags/recent average so fault drops don't leak.
    clean_peak = df["evening_peak_mw"].where(df["any_outage"] == 0)
    df["recent_avg_mw"] = clean_peak.shift(1).rolling(window=window, min_periods=max(3, window // 2)).mean()
    df["target_resid_mw"] = clean_peak - df["recent_avg_mw"]
    df["same_day_last_week_mw"] = clean_peak.shift(7)
    df["lag_1d_resid"] = clean_peak.shift(1) - df["recent_avg_mw"].shift(1)
    df["lag_7d_resid"] = df["same_day_last_week_mw"] - df["recent_avg_mw"].shift(7)

    valid = df[df["recent_avg_mw"].notna()].reset_index(drop=True)
    train_end, val_end = compute_split_bounds(len(valid), fc_cfg)
    train_df = valid.iloc[:train_end]
    val_df = valid.iloc[train_end:val_end]
    test_df = valid.iloc[val_end:].copy()

    train_clean = train_df[train_df["any_outage"] == 0]
    val_clean = val_df[val_df["any_outage"] == 0]

    lgbm_cfg = fc_cfg["lgbm"]
    models = {}
    for q in fc_cfg["quantiles"]:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=float(q),
            n_estimators=int(lgbm_cfg["n_estimators"]),
            learning_rate=float(lgbm_cfg["learning_rate"]),
            num_leaves=min(15, int(lgbm_cfg["num_leaves"])),
            min_child_samples=min(15, int(lgbm_cfg["min_child_samples"])),
            random_state=int(lgbm_cfg["random_state"]),
            verbosity=-1,
        )
        model.fit(train_clean[FEEDER_FEATURE_COLS], train_clean["target_resid_mw"])
        models[float(q)] = model

    def _pred(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        base = frame["recent_avg_mw"].to_numpy()
        p10 = base + models[0.10].predict(frame[FEEDER_FEATURE_COLS])
        p50 = base + models[0.50].predict(frame[FEEDER_FEATURE_COLS])
        p90 = base + models[0.90].predict(frame[FEEDER_FEATURE_COLS])
        return enforce_non_crossing(p10, p50, p90)

    vp10, _, vp90 = _pred(val_clean)
    cqr_q = compute_cqr_adjustment(
        val_clean["evening_peak_mw"].to_numpy(),
        vp10,
        vp90,
        float(fc_cfg["target_coverage"]),
    )

    tp10_raw, tp50, tp90_raw = _pred(test_df)
    tp10_cal, tp50_cal, tp90_cal = enforce_non_crossing(
        tp10_raw - cqr_q, tp50, tp90_raw + cqr_q
    )

    out_df = pd.DataFrame({
        "date": test_df["date"].dt.strftime("%Y-%m-%d").to_numpy(),
        "feeder_id": feeder_id,
        "is_critical": test_df["is_critical"].to_numpy(dtype=int),
        "evening_peak_mw": np.round(test_df["evening_peak_mw"].to_numpy(), 3),
        "same_day_last_week_mw": np.round(test_df["same_day_last_week_mw"].to_numpy(), 3),
        "p10_cal": np.round(tp10_cal, 3),
        "p50": np.round(tp50_cal, 3),
        "p90_cal": np.round(tp90_cal, 3),
        "safe_limit_mw": safe_limit_mw,
        "utilization_p90_pct": np.round(100.0 * tp90_cal / safe_limit_mw, 1),
        "warning_level": [
            classify_overload(float(v), safe_limit_mw, warn_ratio, crit_ratio) for v in tp90_cal
        ],
        "any_outage": test_df["any_outage"].to_numpy(dtype=int),
        "is_synthetic": test_df["is_synthetic"].to_numpy(dtype=int),
        "params_assumed": params_assumed,
    })

    eval_df = out_df[(out_df["any_outage"] == 0) & out_df["same_day_last_week_mw"].notna()]
    actual = eval_df["evening_peak_mw"].to_numpy()
    cov_pct = float(
        np.mean((actual >= eval_df["p10_cal"]) & (actual <= eval_df["p90_cal"])) * 100.0
    )

    metric_rows = [
        {
            "feeder_id": feeder_id,
            "is_critical": int(eval_df["is_critical"].max()),
            "model": "same_day_last_week",
            **calc_metrics(actual, eval_df["same_day_last_week_mw"].to_numpy()),
            "cal_cov_pct": np.nan,
            "warning_days": int((out_df["warning_level"] == "WARNING").sum()),
            "overload_days": int((out_df["warning_level"] == "OVERLOAD").sum()),
            "is_synthetic": int(eval_df["is_synthetic"].max()),
            "params_assumed": params_assumed,
        },
        {
            "feeder_id": feeder_id,
            "is_critical": int(eval_df["is_critical"].max()),
            "model": "lightgbm_feeder",
            **calc_metrics(actual, eval_df["p50"].to_numpy()),
            "cal_cov_pct": round(cov_pct, 2),
            "warning_days": int((out_df["warning_level"] == "WARNING").sum()),
            "overload_days": int((out_df["warning_level"] == "OVERLOAD").sum()),
            "is_synthetic": int(eval_df["is_synthetic"].max()),
            "params_assumed": params_assumed,
        },
    ]
    return out_df, metric_rows


def main() -> None:
    config = load_config(CONFIG_PATH)
    sub_path = PROJECT_ROOT / config["paths"]["synthetic_substation_csv"]
    preds_path = PROJECT_ROOT / config["paths"]["substation_feeder_preds_csv"]
    metrics_path = PROJECT_ROOT / config["paths"]["substation_feeder_metrics_csv"]
    warnings_path = PROJECT_ROOT / config["paths"]["substation_overload_warnings_csv"]

    ov_cfg = config["substation_overload"]
    safe_limits = ov_cfg["safe_limits_mw"]

    sub_df = pd.read_csv(sub_path)
    daily_all = aggregate_daily_feeder_peaks(sub_df)

    pred_frames = []
    metric_rows = []
    for feeder_id, group in daily_all.groupby("feeder_id", sort=True):
        safe_limit = float(safe_limits[feeder_id])
        p_df, m_rows = forecast_single_feeder(group, feeder_id, safe_limit, config["forecasting"], ov_cfg)
        pred_frames.append(p_df)
        metric_rows.extend(m_rows)

    preds_df = pd.concat(pred_frames, ignore_index=True)
    metrics_df = pd.DataFrame(metric_rows)
    warnings_df = (
        preds_df[preds_df["warning_level"].isin(["WARNING", "OVERLOAD"])]
        .sort_values(["utilization_p90_pct", "date"], ascending=[False, True])
        .reset_index(drop=True)
    )

    preds_path.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_csv(preds_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)
    warnings_df.to_csv(warnings_path, index=False)

    print("Milestone 8 complete — SIMULATED substation track (is_synthetic=1, params_assumed=1)")
    print(f"Total WARNING rows: {int((preds_df['warning_level'] == 'WARNING').sum())} | OVERLOAD rows: {int((preds_df['warning_level'] == 'OVERLOAD').sum())}")
    print("\nPer-feeder metrics vs same_day_last_week:")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved predictions to: {preds_path}")
    print(f"Saved metrics to:     {metrics_path}")
    print(f"Saved warnings to:    {warnings_path}")


if __name__ == "__main__":
    main()
