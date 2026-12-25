"""Step 2: Simple baseline forecasts for substation evening peak demand.

Builds three non-ML benchmarks on the chronological test split:
1. naive_24h           -> same hour yesterday (lag 24h)
2. seasonal_naive_168h -> same hour last week (lag 168h)
3. profile_mean        -> mean load per (hour, is_weekend) from training set only

All results are on SIMULATED data until real KSEB substation CSVs arrive.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_substation_hourly(csv_path: Path) -> pd.DataFrame:
    """Aggregate feeder-level CSV into one strictly hourly substation series."""
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    hourly = (
        df.groupby("timestamp", as_index=False)
        .agg(
            net_load_mw=("net_load_mw", "sum"),
            gross_load_mw=("gross_load_mw", "sum"),
            temperature_c=("temperature_c", "first"),
            hour=("hour", "first"),
            day_of_week=("day_of_week", "first"),
            is_evening_peak=("is_evening_peak", "first"),
            any_outage=("is_outage", "max"),
            is_synthetic=("is_synthetic", "max"),
        )
        .sort_values("timestamp")
        .set_index("timestamp")
    )

    # Ensure strictly uniform hourly spacing so shift(24) always equals 24 hours.
    hourly = hourly.asfreq("h")
    missing_hours = int(hourly["net_load_mw"].isna().sum())
    if missing_hours > 0:
        raise ValueError(f"Found {missing_hours} missing hourly timestamps in substation series.")

    hourly["is_weekend"] = (hourly["day_of_week"] >= 5).astype(int)
    return hourly


def compute_split_bounds(n_rows: int, fc_cfg: dict) -> tuple[int, int]:
    """Return integer indices separating train | val | test chronologically."""
    train_frac = fc_cfg["train_fraction"]
    val_frac = fc_cfg["val_fraction"]
    test_frac = fc_cfg["test_fraction"]

    total_frac = train_frac + val_frac + test_frac
    if not np.isclose(total_frac, 1.0):
        raise ValueError(f"Split fractions must sum to 1.0, got {total_frac}.")

    train_end = int(n_rows * train_frac)
    val_end = train_end + int(n_rows * val_frac)
    return train_end, val_end


def build_baseline_predictions(hourly: pd.DataFrame, fc_cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Compute naive, seasonal naive, and training-only profile mean baselines."""
    train_end, val_end = compute_split_bounds(len(hourly), fc_cfg)
    daily_lag = int(fc_cfg["daily_lag_hours"])
    weekly_lag = int(fc_cfg["weekly_lag_hours"])

    train = hourly.iloc[:train_end]
    val = hourly.iloc[train_end:val_end]
    test = hourly.iloc[val_end:].copy()

    # Mask outage hours as NaN when building lag references so fault zeros aren't copied forward.
    clean_load = hourly["net_load_mw"].where(hourly["any_outage"] == 0)

    # Lags use strictly past observations only (causal).
    lag_24 = clean_load.shift(daily_lag)
    lag_168 = clean_load.shift(weekly_lag)

    # Profile average learned ONLY from non-outage training rows (no future leakage).
    train_clean = train[train["any_outage"] == 0]
    profile_table = train_clean.groupby(["hour", "is_weekend"])["net_load_mw"].mean()
    profile_keys = list(zip(test["hour"], test["is_weekend"]))
    profile_pred = [profile_table.loc[key] for key in profile_keys]

    test["naive_24h"] = np.round(lag_24.loc[test.index].to_numpy(), 3)
    test["seasonal_naive_168h"] = np.round(lag_168.loc[test.index].to_numpy(), 3)
    test["profile_mean"] = np.round(profile_pred, 3)

    split_info = {
        "train_rows": len(train),
        "train_range": f"{train.index.min()} to {train.index.max()}",
        "val_rows": len(val),
        "val_range": f"{val.index.min()} to {val.index.max()}",
        "test_rows": len(test),
        "test_range": f"{test.index.min()} to {test.index.max()}",
    }
    return test, split_info


def calc_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Compute core point-forecast error metrics in MW and WAPE (%)."""
    error = predicted - actual
    abs_error = np.abs(error)
    mae = float(np.mean(abs_error))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    bias = float(np.mean(error))  # negative = under-forecasting
    wape = float(100.0 * np.sum(abs_error) / np.sum(np.abs(actual)))
    return {
        "n_hours": int(len(actual)),
        "mae_mw": round(mae, 3),
        "rmse_mw": round(rmse, 3),
        "bias_mw": round(bias, 3),
        "wape_pct": round(wape, 2),
    }


def evaluate_baselines(test_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Score all baseline models on identical clean (non-outage, non-NaN) test rows."""
    model_cols = ["naive_24h", "seasonal_naive_168h", "profile_mean"]

    test_outages = int((test_df["any_outage"] == 1).sum())
    eval_df = test_df[(test_df["any_outage"] == 0) & test_df[model_cols].notna().all(axis=1)]
    skipped_lag_nan = int(len(test_df) - test_outages - len(eval_df))

    rows = []
    scopes = {
        "all_hours": eval_df,
        "evening_peak": eval_df[eval_df["is_evening_peak"] == 1],
    }

    for scope_name, subset in scopes.items():
        actual = subset["net_load_mw"].to_numpy()
        for model_name in model_cols:
            predicted = subset[model_name].to_numpy()
            metrics = calc_metrics(actual, predicted)
            rows.append({
                "scope": scope_name,
                "model": model_name,
                "is_synthetic": int(subset["is_synthetic"].max()),
                **metrics,
            })

    notes = {
        "test_outage_hours_excluded": test_outages,
        "test_lag_nan_hours_excluded": skipped_lag_nan,
    }
    return pd.DataFrame(rows), notes


def main() -> None:
    config = load_config(CONFIG_PATH)
    input_path = PROJECT_ROOT / config["paths"]["synthetic_substation_csv"]
    pred_path = PROJECT_ROOT / config["paths"]["baseline_predictions_csv"]
    metrics_path = PROJECT_ROOT / config["paths"]["baseline_metrics_csv"]

    hourly = load_substation_hourly(input_path)
    test_preds, split_info = build_baseline_predictions(hourly, config["forecasting"])
    metrics_df, eval_notes = evaluate_baselines(test_preds)

    pred_path.parent.mkdir(parents=True, exist_ok=True)
    test_preds.reset_index().to_csv(pred_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)

    print("Step 2 complete — SIMULATED data (not real KSEB accuracy)")
    print(f"Train: {split_info['train_rows']} hrs ({split_info['train_range']})")
    print(f"Val:   {split_info['val_rows']} hrs ({split_info['val_range']})")
    print(f"Test:  {split_info['test_rows']} hrs ({split_info['test_range']})")
    print(
        f"Excluded from scoring -> outage hours: {eval_notes['test_outage_hours_excluded']}, "
        f"hours whose lag hit an outage: {eval_notes['test_lag_nan_hours_excluded']}"
    )
    print("\nBaseline metrics on test set:")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved predictions to: {pred_path}")
    print(f"Saved metrics to:     {metrics_path}")


if __name__ == "__main__":
    main()
