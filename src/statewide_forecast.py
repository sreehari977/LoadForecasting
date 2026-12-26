"""Milestones 4 & 5: Daily statewide Kerala evening-peak quantile forecast.

Joins REAL Grid-India daily PSP data (kerala_daily_psp.csv) with REAL forecast
weather and Kerala holidays (kerala_weather_calendar.csv), predicts demand
relative to the causal recent average (to extrapolate to record-high peaks),
compares P50 against 'same time last week', and reports P10-P90 coverage
against the 80% goal plus seasonal weak-period breakdown.

Outputs are written strictly under data/processed/statewide/ with is_synthetic=0.
"""

from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd

from baseline import CONFIG_PATH, PROJECT_ROOT, calc_metrics, compute_split_bounds, load_config
from forecast import compute_cqr_adjustment, enforce_non_crossing, pinball_loss

SEASON_MAP = {
    "winter": 0,
    "summer": 1,
    "sw_monsoon": 2,
    "ne_monsoon": 3,
}

BASE_FEATURE_COLS = [
    "day_of_week",
    "is_weekend",
    "month",
    "season_code",
    "is_holiday",
    "is_pre_holiday",
    "is_post_holiday",
    "temp_evening_c",
    "temp_max_c",
    "temp_delta_1d",
    "temp_max_delta_1d",
    "cdd_26",
    "heat_proxy",
    "humidity_evening_pct",
    "rain_evening_mm",
    "lag_2d_resid",
    "lag_7d_resid",
    "lag_14d_resid",
    "same_dow_4w_resid",
    "energy_lag1_delta",
]


def prepare_statewide_dataset(
    psp_df: pd.DataFrame,
    wc_df: pd.DataFrame,
    issue_lag_days: int,
    recent_window_days: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Merge daily PSP demand with weather/calendar and build causal relative features."""
    psp = psp_df.copy()
    psp["date"] = pd.to_datetime(psp["date"])
    if "energy_met_mu" not in psp.columns:
        psp["energy_met_mu"] = np.nan

    wc = wc_df.copy()
    wc["date"] = pd.to_datetime(wc["date"])

    # Merge onto a continuous daily calendar index so shift(k) always equals k days.
    df = wc.merge(
        psp[["date", "true_demand_mw", "energy_met_mu", "shed_adjusted", "is_synthetic"]],
        on="date",
        how="left",
        suffixes=("_wc", ""),
    )
    df = df.sort_values("date").reset_index(drop=True)
    df["is_synthetic"] = df["is_synthetic"].fillna(df["is_synthetic_wc"]).astype(int)
    df["season_code"] = df["season"].map(SEASON_MAP).fillna(-1).astype(int)

    # Causal recent baseline: strictly uses days <= t - issue_lag_days.
    past_known = df["true_demand_mw"].shift(issue_lag_days)
    df["recent_avg_mw"] = past_known.rolling(
        window=recent_window_days,
        min_periods=max(3, recent_window_days // 2),
    ).mean()

    df["target_resid_mw"] = df["true_demand_mw"] - df["recent_avg_mw"]
    df["same_time_last_week_mw"] = df["true_demand_mw"].shift(7)
    df["lag_2d_resid"] = df["true_demand_mw"].shift(2) - df["recent_avg_mw"].shift(2)
    df["lag_7d_resid"] = df["same_time_last_week_mw"] - df["recent_avg_mw"].shift(7)
    df["lag_14d_resid"] = df["true_demand_mw"].shift(14) - df["recent_avg_mw"].shift(14)

    # Mean residual for the same day of week over the prior 4 weeks.
    dow_lags = pd.concat(
        [df["true_demand_mw"].shift(k) - df["recent_avg_mw"].shift(k) for k in (7, 14, 21, 28)],
        axis=1,
    )
    df["same_dow_4w_resid"] = dow_lags.mean(axis=1)

    # Causal daily energy momentum (lagged by issue_lag_days).
    e_past = df["energy_met_mu"].shift(issue_lag_days)
    e_avg = e_past.rolling(window=recent_window_days, min_periods=max(3, recent_window_days // 2)).mean()
    df["energy_lag1_delta"] = e_past - e_avg

    # Day-ahead forecast weather deltas and cooling proxies (no observed future weather).
    df["temp_delta_1d"] = df["temp_evening_c"] - df["temp_evening_c"].shift(1)
    df["temp_max_delta_1d"] = df["temp_max_c"] - df["temp_max_c"].shift(1)
    df["cdd_26"] = np.maximum(0.0, df["temp_evening_c"] - 26.0)
    df["heat_proxy"] = df["temp_evening_c"] + 0.05 * df["humidity_evening_pct"]

    # Holiday-adjacent calendar flags (known in advance).
    df["is_pre_holiday"] = df["is_holiday"].shift(-1).fillna(0).astype(int)
    df["is_post_holiday"] = df["is_holiday"].shift(1).fillna(0).astype(int)

    feature_cols = list(BASE_FEATURE_COLS)
    if issue_lag_days <= 1:
        df["lag_1d_resid"] = df["true_demand_mw"].shift(1) - df["recent_avg_mw"].shift(1)
        feature_cols.append("lag_1d_resid")

    return df, feature_cols


def run_statewide_forecast(
    psp_df: pd.DataFrame,
    wc_df: pd.DataFrame,
    fc_cfg: dict,
    sw_cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train LightGBM quantile models on relative demand and evaluate on test split."""
    issue_lag_days = int(sw_cfg["issue_lag_days"])
    recent_window = int(sw_cfg["recent_avg_window_days"])
    df, feature_cols = prepare_statewide_dataset(psp_df, wc_df, issue_lag_days, recent_window)

    # Keep only dates where real target demand and recent baseline exist.
    valid = df[df["true_demand_mw"].notna() & df["recent_avg_mw"].notna()].reset_index(drop=True)
    if len(valid) < 60:
        raise ValueError(
            f"Need at least 60 valid daily Kerala PSP rows to train/evaluate, found {len(valid)}."
        )

    train_end, val_end = compute_split_bounds(len(valid), fc_cfg)
    train_df = valid.iloc[:train_end]
    val_df = valid.iloc[train_end:val_end]
    test_df = valid.iloc[val_end:].copy()

    lgbm_cfg = fc_cfg["lgbm"]
    models = {}
    for q in fc_cfg["quantiles"]:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=float(q),
            n_estimators=int(lgbm_cfg["n_estimators"]),
            learning_rate=float(lgbm_cfg["learning_rate"]),
            num_leaves=int(lgbm_cfg["num_leaves"]),
            min_child_samples=int(lgbm_cfg["min_child_samples"]),
            random_state=int(lgbm_cfg["random_state"]),
            verbosity=-1,
        )
        model.fit(train_df[feature_cols], train_df["target_resid_mw"])
        models[float(q)] = model

    def _predict_mw(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        base = frame["recent_avg_mw"].to_numpy()
        p10 = base + models[0.10].predict(frame[feature_cols])
        p50 = base + models[0.50].predict(frame[feature_cols])
        p90 = base + models[0.90].predict(frame[feature_cols])
        return enforce_non_crossing(p10, p50, p90)

    v_p10, _, v_p90 = _predict_mw(val_df)
    cqr_q = compute_cqr_adjustment(
        val_df["true_demand_mw"].to_numpy(),
        v_p10,
        v_p90,
        float(fc_cfg["target_coverage"]),
    )

    t_p10_raw, t_p50, t_p90_raw = _predict_mw(test_df)
    t_p10_cal, t_p50_cal, t_p90_cal = enforce_non_crossing(
        t_p10_raw - cqr_q, t_p50, t_p90_raw + cqr_q
    )

    out_df = test_df[[
        "date",
        "true_demand_mw",
        "shed_adjusted",
        "recent_avg_mw",
        "same_time_last_week_mw",
        "season",
        "is_holiday",
        "is_forecast_weather",
        "is_synthetic",
    ]].copy()
    out_df["date"] = out_df["date"].dt.strftime("%Y-%m-%d")
    out_df["recent_avg_mw"] = out_df["recent_avg_mw"].round(2)
    out_df["same_time_last_week_mw"] = out_df["same_time_last_week_mw"].round(2)
    out_df["p10_raw"] = np.round(t_p10_raw, 2)
    out_df["p50"] = np.round(t_p50_cal, 2)
    out_df["p90_raw"] = np.round(t_p90_raw, 2)
    out_df["p10_cal"] = np.round(t_p10_cal, 2)
    out_df["p90_cal"] = np.round(t_p90_cal, 2)

    eval_df = out_df[out_df["same_time_last_week_mw"].notna()].copy()
    actual = eval_df["true_demand_mw"].to_numpy()
    p50_arr = eval_df["p50"].to_numpy()
    p10_arr = eval_df["p10_cal"].to_numpy()
    p90_arr = eval_df["p90_cal"].to_numpy()
    lw_arr = eval_df["same_time_last_week_mw"].to_numpy()

    metrics_rows = [
        {
            "scope": "all_test_days",
            "model": "same_time_last_week",
            "is_synthetic": int(eval_df["is_synthetic"].max()),
            **calc_metrics(actual, lw_arr),
            "pinball_p10": np.nan,
            "pinball_p50": np.nan,
            "pinball_p90": np.nan,
            "raw_cov_pct": np.nan,
            "cal_cov_pct": np.nan,
        },
        {
            "scope": "all_test_days",
            "model": "lightgbm_relative_quantile",
            "is_synthetic": int(eval_df["is_synthetic"].max()),
            **calc_metrics(actual, p50_arr),
            "pinball_p10": round(pinball_loss(actual, p10_arr, 0.10), 2),
            "pinball_p50": round(pinball_loss(actual, p50_arr, 0.50), 2),
            "pinball_p90": round(pinball_loss(actual, p90_arr, 0.90), 2),
            "raw_cov_pct": round(
                float(np.mean((actual >= eval_df["p10_raw"]) & (actual <= eval_df["p90_raw"])) * 100.0), 2
            ),
            "cal_cov_pct": round(float(np.mean((actual >= p10_arr) & (actual <= p90_arr)) * 100.0), 2),
        },
    ]

    # Weak-period breakdown by Kerala season.
    for season_name, group in eval_df.groupby("season"):
        s_act = group["true_demand_mw"].to_numpy()
        s_p50 = group["p50"].to_numpy()
        s_p10 = group["p10_cal"].to_numpy()
        s_p90 = group["p90_cal"].to_numpy()
        metrics_rows.append({
            "scope": f"season_{season_name}",
            "model": "lightgbm_relative_quantile",
            "is_synthetic": int(group["is_synthetic"].max()),
            **calc_metrics(s_act, s_p50),
            "pinball_p10": round(pinball_loss(s_act, s_p10, 0.10), 2),
            "pinball_p50": round(pinball_loss(s_act, s_p50, 0.50), 2),
            "pinball_p90": round(pinball_loss(s_act, s_p90, 0.90), 2),
            "raw_cov_pct": round(
                float(np.mean((s_act >= group["p10_raw"]) & (s_act <= group["p90_raw"])) * 100.0), 2
            ),
            "cal_cov_pct": round(float(np.mean((s_act >= s_p10) & (s_act <= s_p90)) * 100.0), 2),
        })

    return out_df, pd.DataFrame(metrics_rows)


def main() -> None:
    config = load_config(CONFIG_PATH)
    psp_path = PROJECT_ROOT / config["paths"]["kerala_daily_psp_csv"]
    wc_path = PROJECT_ROOT / config["paths"]["statewide_weather_calendar_csv"]
    preds_path = PROJECT_ROOT / config["paths"]["statewide_forecast_preds_csv"]
    metrics_path = PROJECT_ROOT / config["paths"]["statewide_forecast_metrics_csv"]

    psp_df = pd.read_csv(psp_path) if psp_path.exists() else pd.DataFrame()
    if psp_df.empty:
        print(
            "Milestone 4/5 skipped: kerala_daily_psp.csv has 0 rows.\n"
            "Drop real Grid-India PSP files into data/raw/grid_india/ and run src/ingest_grid_india.py first."
        )
        return

    wc_df = pd.read_csv(wc_path)
    out_df, metrics_df = run_statewide_forecast(psp_df, wc_df, config["forecasting"], config["statewide"])

    preds_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(preds_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)

    print("Milestones 4 & 5 complete — REAL statewide Kerala forecast (is_synthetic = 0)")
    print(f"Test days evaluated: {len(out_df)} ({out_df['date'].min()} to {out_df['date'].max()})")
    print(metrics_df.to_string(index=False))
    print(f"Saved predictions to: {preds_path}")
    print(f"Saved metrics to:     {metrics_path}")


if __name__ == "__main__":
    main()
