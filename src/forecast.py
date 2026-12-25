"""Step 3: Quantile ML forecasting (LightGBM) with CQR interval calibration.

Trains three LightGBM quantile models (q10, q50, q90) on the chronological
training split, calibrates the q10-q90 interval on the validation split using
Conformalized Quantile Regression (CQR), and evaluates on the untouched test
split (using the exact same split and outage rules as Step 2 baseline.py).

All results are on SIMULATED data until real KSEB substation CSVs arrive.
"""

from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd

from baseline import (
    CONFIG_PATH,
    PROJECT_ROOT,
    calc_metrics,
    compute_split_bounds,
    load_config,
    load_substation_hourly,
)

FEATURE_COLS = [
    "hour",
    "day_of_week",
    "is_weekend",
    "month",
    "is_evening_peak",
    "temperature_c",  # Assumption: weather forecast available day-ahead in real use
    "lag_24h",
    "lag_48h",
    "lag_168h",
    "rolling_mean_24h",
    "rolling_mean_168h",
]


def build_features(hourly: pd.DataFrame, horizon_hours: int) -> pd.DataFrame:
    """Create strictly causal features using lags >= horizon_hours."""
    df = hourly.copy()
    df["month"] = df.index.month

    # Mask outage hours as NaN before lagging so fault zeros never leak into features.
    clean_load = df["net_load_mw"].where(df["any_outage"] == 0)

    df["lag_24h"] = clean_load.shift(horizon_hours)
    df["lag_48h"] = clean_load.shift(horizon_hours * 2)
    df["lag_168h"] = clean_load.shift(168)

    # Shift by horizon_hours FIRST so rolling windows only look at known past values.
    past_known = clean_load.shift(horizon_hours)
    df["rolling_mean_24h"] = past_known.rolling(window=24, min_periods=12).mean()
    df["rolling_mean_168h"] = past_known.rolling(window=168, min_periods=48).mean()
    return df


def enforce_non_crossing(q10: np.ndarray, q50: np.ndarray, q90: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort predictions row-wise so q10 <= q50 <= q90 always holds."""
    stacked = np.sort(np.vstack([q10, q50, q90]), axis=0)
    return stacked[0], stacked[1], stacked[2]


def pinball_loss(actual: np.ndarray, predicted: np.ndarray, tau: float) -> float:
    """Mean asymmetric pinball (quantile) loss at quantile level tau."""
    diff = actual - predicted
    loss = np.where(diff >= 0, tau * diff, (1.0 - tau) * (-diff))
    return float(np.mean(loss))


def train_quantile_models(X_train: pd.DataFrame, y_train: pd.Series, fc_cfg: dict) -> dict:
    """Train one LightGBM quantile regressor per target quantile."""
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
        model.fit(X_train, y_train)
        models[float(q)] = model
    return models


def predict_quantiles(models: dict, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate non-crossing q10, q50, q90 predictions."""
    q10 = models[0.10].predict(X)
    q50 = models[0.50].predict(X)
    q90 = models[0.90].predict(X)
    return enforce_non_crossing(q10, q50, q90)


def compute_cqr_adjustment(
    y_val: np.ndarray,
    val_q10: np.ndarray,
    val_q90: np.ndarray,
    target_coverage: float,
) -> float:
    """Compute Conformalized Quantile Regression offset Q on validation residuals.

    Positive Q widens the interval when raw coverage is too narrow;
    negative Q narrows it slightly when raw coverage is too wide.
    """
    scores = np.maximum(val_q10 - y_val, y_val - val_q90)
    n_val = len(scores)
    q_level = min(1.0, np.ceil((n_val + 1) * target_coverage) / n_val)
    return float(np.quantile(scores, q_level))


def summarize_scope(df: pd.DataFrame, scope_name: str) -> dict:
    """Compute point, pinball, coverage, and interval-width metrics for one slice."""
    actual = df["net_load_mw"].to_numpy()
    q50 = df["q50"].to_numpy()
    q10_raw = df["q10_raw"].to_numpy()
    q90_raw = df["q90_raw"].to_numpy()
    q10_cal = df["q10_cal"].to_numpy()
    q90_cal = df["q90_cal"].to_numpy()

    point_metrics = calc_metrics(actual, q50)
    raw_cov = float(np.mean((actual >= q10_raw) & (actual <= q90_raw)) * 100.0)
    cal_cov = float(np.mean((actual >= q10_cal) & (actual <= q90_cal)) * 100.0)
    raw_width = float(np.mean(q90_raw - q10_raw))
    cal_width = float(np.mean(q90_cal - q10_cal))

    return {
        "scope": scope_name,
        "model": "lightgbm_quantile",
        "is_synthetic": int(df["is_synthetic"].max()),
        **point_metrics,
        "pinball_q10": round(pinball_loss(actual, q10_cal, 0.10), 3),
        "pinball_q50": round(pinball_loss(actual, q50, 0.50), 3),
        "pinball_q90": round(pinball_loss(actual, q90_cal, 0.90), 3),
        "raw_cov_pct": round(raw_cov, 2),
        "cal_cov_pct": round(cal_cov, 2),
        "raw_width_mw": round(raw_width, 3),
        "cal_width_mw": round(cal_width, 3),
    }


def main() -> None:
    config = load_config(CONFIG_PATH)
    fc_cfg = config["forecasting"]

    input_path = PROJECT_ROOT / config["paths"]["synthetic_substation_csv"]
    pred_path = PROJECT_ROOT / config["paths"]["forecast_predictions_csv"]
    metrics_path = PROJECT_ROOT / config["paths"]["forecast_metrics_csv"]
    baseline_metrics_path = PROJECT_ROOT / config["paths"]["baseline_metrics_csv"]

    hourly = load_substation_hourly(input_path)
    featured = build_features(hourly, int(fc_cfg["horizon_hours"]))

    # Split chronologically using exact same bounds as Step 2.
    train_end, val_end = compute_split_bounds(len(featured), fc_cfg)
    train_df = featured.iloc[:train_end]
    val_df = featured.iloc[train_end:val_end]
    test_df = featured.iloc[val_end:].copy()

    # Use clean (non-outage, complete-feature) rows for training and calibration.
    train_clean = train_df[(train_df["any_outage"] == 0) & train_df[FEATURE_COLS].notna().all(axis=1)]
    val_clean = val_df[(val_df["any_outage"] == 0) & val_df[FEATURE_COLS].notna().all(axis=1)]

    models = train_quantile_models(train_clean[FEATURE_COLS], train_clean["net_load_mw"], fc_cfg)

    # Calibrate q10-q90 interval on held-out validation rows.
    val_q10, _, val_q90 = predict_quantiles(models, val_clean[FEATURE_COLS])
    cqr_q = compute_cqr_adjustment(
        val_clean["net_load_mw"].to_numpy(),
        val_q10,
        val_q90,
        float(fc_cfg["target_coverage"]),
    )

    # Predict on full test slice (LightGBM handles occasional NaN lags cleanly).
    t_q10_raw, t_q50, t_q90_raw = predict_quantiles(models, test_df[FEATURE_COLS])
    t_q10_cal, t_q50_cal, t_q90_cal = enforce_non_crossing(
        t_q10_raw - cqr_q, t_q50, t_q90_raw + cqr_q
    )

    out_df = test_df[[
        "net_load_mw",
        "gross_load_mw",
        "temperature_c",
        "hour",
        "day_of_week",
        "is_weekend",
        "is_evening_peak",
        "any_outage",
        "is_synthetic",
    ]].copy()
    out_df["q10_raw"] = np.round(t_q10_raw, 3)
    out_df["q50"] = np.round(t_q50_cal, 3)
    out_df["q90_raw"] = np.round(t_q90_raw, 3)
    out_df["q10_cal"] = np.round(t_q10_cal, 3)
    out_df["q90_cal"] = np.round(t_q90_cal, 3)

    # Evaluate on clean (non-outage, complete-feature) test rows.
    test_eval = out_df[(out_df["any_outage"] == 0) & test_df[FEATURE_COLS].notna().all(axis=1)]
    metrics_df = pd.DataFrame([
        summarize_scope(test_eval, "all_hours"),
        summarize_scope(test_eval[test_eval["is_evening_peak"] == 1], "evening_peak"),
    ])

    pred_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.reset_index().to_csv(pred_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)

    print("Step 3 complete — SIMULATED data (not real KSEB accuracy)")
    print(f"Train clean rows: {len(train_clean)} | Val clean rows: {len(val_clean)} | Test eval rows: {len(test_eval)}")
    print(f"CQR interval adjustment Q (MW): {cqr_q:+.3f} (target coverage: {fc_cfg['target_coverage']*100:.0f}%)")
    print("\nLightGBM quantile metrics on test set:")
    print(metrics_df.to_string(index=False))

    if baseline_metrics_path.exists():
        b_df = pd.read_csv(baseline_metrics_path)
        s_naive = b_df[b_df["model"] == "seasonal_naive_168h"][["scope", "mae_mw", "rmse_mw", "bias_mw", "wape_pct"]]
        print("\nStep 2 best baseline (seasonal_naive_168h) for comparison:")
        print(s_naive.to_string(index=False))

    print(f"\nSaved predictions to: {pred_path}")
    print(f"Saved metrics to:     {metrics_path}")


if __name__ == "__main__":
    main()
