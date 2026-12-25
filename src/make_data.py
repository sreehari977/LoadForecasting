"""Generate 1 year of synthetic hourly KSEB substation data.

All outputs are SIMULATED (marked with is_synthetic=1) and meant only for
testing the pipeline until real KSEB substation CSVs arrive.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# Simple 24-hour demand shape multiplier (index = hour of day 0..23).
# Captures lower night load, moderate daytime load, and a strong 6-11 pm peak.
HOURLY_SHAPE = np.array([
    0.68, 0.64, 0.62, 0.61, 0.64, 0.74,  # 00:00 - 05:00
    0.90, 1.02, 1.06, 1.04, 1.02, 1.04,  # 06:00 - 11:00
    1.05, 1.03, 1.02, 1.05, 1.12, 1.28,  # 12:00 - 17:00
    1.48, 1.58, 1.56, 1.46, 1.24, 0.92,  # 18:00 - 23:00 (evening peak 18-22)
])


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def simulate_temperature(timestamps: pd.DatetimeIndex, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    """Create a Kerala-like hourly temperature curve (hottest around April)."""
    day_of_year = timestamps.day_of_year.to_numpy()
    hour = timestamps.hour.to_numpy()

    peak_day = (cfg["summer_peak_month"] - 0.5) * 30.4
    seasonal = cfg["temp_seasonal_amp_c"] * np.cos(2 * np.pi * (day_of_year - peak_day) / 365.0)
    # Daily temperature peaks around 14:00 (2 pm).
    daily = cfg["temp_daily_amp_c"] * np.sin(2 * np.pi * (hour - 8) / 24.0)
    noise = rng.normal(0.0, 0.8, size=len(timestamps))

    return np.round(cfg["temp_mean_c"] + seasonal + daily + noise, 2)


def simulate_solar_profile(hours: np.ndarray, day_of_year: np.ndarray, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    """Create a normalized rooftop solar curve (0 at night, peaks around noon)."""
    start_h = cfg["solar_start_hour"]
    end_h = cfg["solar_end_hour"]
    in_sun = (hours >= start_h) & (hours <= end_h)

    angle = np.zeros_like(hours, dtype=float)
    angle[in_sun] = np.pi * (hours[in_sun] - start_h) / (end_h - start_h)
    curve = np.sin(angle)

    # Mild seasonal attenuation (slightly lower solar during monsoon months Jun-Aug).
    monsoon_dip = 1.0 - 0.25 * np.exp(-0.5 * ((day_of_year - 195) / 35.0) ** 2)
    cloud_factor = rng.uniform(0.75, 1.05, size=len(hours))

    return np.clip(curve * monsoon_dip * cloud_factor, 0.0, 1.0)


def generate_substation_data(config: dict) -> pd.DataFrame:
    syn_cfg = config["synthetic_data"]
    peak_start = config["peak_hours"]["start"]
    peak_end = config["peak_hours"]["end"]

    rng = np.random.default_rng(syn_cfg["random_seed"])
    timestamps = pd.date_range(
        start=syn_cfg["start_date"],
        periods=syn_cfg["hours"],
        freq="h",
    )

    hours = timestamps.hour.to_numpy()
    day_of_week = timestamps.day_of_week.to_numpy()
    day_of_year = timestamps.day_of_year.to_numpy()
    is_evening_peak = ((hours >= peak_start) & (hours <= peak_end)).astype(int)

    temperature_c = simulate_temperature(timestamps, syn_cfg, rng)
    temp_boost = 1.0 + syn_cfg["cooling_sensitivity_per_c"] * np.maximum(
        0.0, temperature_c - syn_cfg["temp_comfort_threshold_c"]
    )
    solar_norm = simulate_solar_profile(hours, day_of_year, syn_cfg, rng)

    # Weekends are slightly lower than weekdays.
    weekend_factor = np.where(day_of_week >= 5, 0.94, 1.0)
    hourly_factor = HOURLY_SHAPE[hours]

    frames = []
    for feeder in syn_cfg["feeders"]:
        base_mw = feeder["base_mw"]
        noise = rng.normal(1.0, syn_cfg["noise_std"], size=len(timestamps))
        gross_load_mw = np.clip(
            base_mw * hourly_factor * temp_boost * weekend_factor * noise,
            a_min=0.2,
            a_max=None,
        )
        solar_mw = base_mw * syn_cfg["solar_peak_share"] * solar_norm
        net_load_mw = np.maximum(0.1, gross_load_mw - solar_mw)

        frame = pd.DataFrame({
            "timestamp": timestamps,
            "feeder_id": feeder["id"],
            "is_critical": int(feeder["is_critical"]),
            "hour": hours,
            "day_of_week": day_of_week,
            "is_evening_peak": is_evening_peak,
            "temperature_c": temperature_c,
            "solar_mw": np.round(solar_mw, 3),
            "gross_load_mw": np.round(gross_load_mw, 3),
            "net_load_mw": np.round(net_load_mw, 3),
            "is_outage": 0,
            "is_synthetic": 1,
        })
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)

    # Inject a few labeled outage events on non-critical feeders only.
    non_critical_ids = [f["id"] for f in syn_cfg["feeders"] if not f["is_critical"]]
    n_hours = len(timestamps)
    for _ in range(syn_cfg["outage_events"]):
        feeder_id = rng.choice(non_critical_ids)
        duration = int(rng.integers(syn_cfg["outage_min_hours"], syn_cfg["outage_max_hours"] + 1))
        start_idx = int(rng.integers(24, n_hours - duration - 24))
        outage_times = timestamps[start_idx : start_idx + duration]

        mask = (data["feeder_id"] == feeder_id) & (data["timestamp"].isin(outage_times))
        data.loc[mask, "is_outage"] = 1
        data.loc[mask, "net_load_mw"] = 0.0

    data = data.sort_values(["timestamp", "feeder_id"]).reset_index(drop=True)
    return data


def main() -> None:
    config = load_config(CONFIG_PATH)
    output_path = PROJECT_ROOT / config["paths"]["synthetic_substation_csv"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_substation_data(config)
    df.to_csv(output_path, index=False)

    print(f"Saved SIMULATED data to: {output_path}")
    print(f"Row count: {len(df)}")
    print(f"Outage rows (is_outage=1): {int(df['is_outage'].sum())}")
    print("\nFirst 5 rows:")
    print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
