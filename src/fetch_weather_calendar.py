"""Milestone 3: Real day-ahead forecast weather + Kerala holidays + season.

Fetches REAL public data for Kerala (statewide track, is_synthetic = 0):
1. Weather: Open-Meteo Previous Model Runs API (previous_day1 = genuine
   day-ahead forecast weather, NO look-ahead leakage) averaged across
   Thiruvananthapuram, Kochi, and Kozhikode.
   Dates before previous_day1 archive coverage (~Jan 2024) are explicitly
   filled from Open-Meteo Historical Archive and tagged:
     is_forecast_weather = 0, weather_source = "open_meteo_archive_fallback"
   so forecast vs observed fallback are never silently mixed.
2. Calendar: Kerala public holidays via the `holidays` library (IN / KL),
   exported separately to kerala_holidays_review.csv for hand checking.
"""

from datetime import date
from pathlib import Path
import time
import holidays
import numpy as np
import pandas as pd
import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

WEATHER_FCST_VARS = [
    "temperature_2m_previous_day1",
    "relative_humidity_2m_previous_day1",
    "precipitation_previous_day1",
]
WEATHER_ARCH_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
]


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_kerala_season(month: int) -> str:
    """Map calendar month to Kerala's 4 meteorological seasons."""
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "summer"
    if month in (6, 7, 8, 9):
        return "sw_monsoon"
    return "ne_monsoon"


def _fetch_open_meteo_hourly(
    url: str,
    lat: float,
    lon: float,
    start_str: str,
    end_str: str,
    hourly_vars: list[str],
    timezone: str,
    retries: int = 3,
) -> pd.DataFrame:
    """Call an Open-Meteo endpoint with retries and return an hourly DataFrame."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(hourly_vars),
        "start_date": start_str,
        "end_date": end_str,
        "timezone": timezone,
    }
    last_err = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=45)
            resp.raise_for_status()
            payload = resp.json()
            hourly = payload.get("hourly", {})
            df = pd.DataFrame(hourly)
            if df.empty or "time" not in df.columns:
                return pd.DataFrame()
            df["time"] = pd.to_datetime(df["time"])
            return df
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo request failed after {retries} attempts: {last_err}")


def _aggregate_daily_evening(
    hourly_df: pd.DataFrame,
    temp_col: str,
    hum_col: str,
    rain_col: str,
    peak_start: int,
    peak_end: int,
) -> pd.DataFrame:
    """Summarize hourly weather across cities into daily + evening-peak features."""
    df = hourly_df.copy()
    df["date"] = df["time"].dt.date.astype(str)
    df["hour"] = df["time"].dt.hour

    # First average across cities per hour so city-level missingness doesn't bias sums.
    per_hour = (
        df.groupby(["date", "hour"], as_index=False)
        .agg(
            temp_c=(temp_col, "mean"),
            hum_pct=(hum_col, "mean"),
            rain_mm=(rain_col, "mean"),
        )
    )
    daily_max = per_hour.groupby("date", as_index=False).agg(temp_max_c=("temp_c", "max"))
    evening = (
        per_hour[per_hour["hour"].between(peak_start, peak_end)]
        .groupby("date", as_index=False)
        .agg(
            temp_evening_c=("temp_c", "mean"),
            humidity_evening_pct=("hum_pct", "mean"),
            rain_evening_mm=("rain_mm", "sum"),
        )
    )
    merged = daily_max.merge(evening, on="date", how="outer")
    return merged


def fetch_city_range(
    url: str,
    cities: list[dict],
    start_dt: date,
    end_dt: date,
    hourly_vars: list[str],
    timezone: str,
    rename_map: dict[str, str],
) -> pd.DataFrame:
    """Fetch hourly weather for all cities in yearly chunks."""
    frames = []
    for year in range(start_dt.year, end_dt.year + 1):
        chunk_start = max(start_dt, date(year, 1, 1))
        chunk_end = min(end_dt, date(year, 12, 31))
        if chunk_start > chunk_end:
            continue
        for city in cities:
            df = _fetch_open_meteo_hourly(
                url=url,
                lat=float(city["lat"]),
                lon=float(city["lon"]),
                start_str=chunk_start.isoformat(),
                end_str=chunk_end.isoformat(),
                hourly_vars=hourly_vars,
                timezone=timezone,
            )
            if not df.empty:
                df = df.rename(columns=rename_map)
                df["city"] = city["name"]
                frames.append(df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def build_weather_daily(sw_cfg: dict, peak_start: int, peak_end: int) -> pd.DataFrame:
    """Build daily Kerala weather preferring real previous_day1 forecasts."""
    start_dt = pd.to_datetime(sw_cfg["start_date"]).date()
    end_dt = pd.to_datetime(sw_cfg["end_date"]).date() if sw_cfg["end_date"] else date.today()
    cities = sw_cfg["weather_cities"]
    tz = sw_cfg["weather_timezone"]

    expected_dates = [d.date().isoformat() for d in pd.date_range(start_dt, end_dt, freq="D")]
    base = pd.DataFrame({"date": expected_dates})

    # 1. Fetch genuine day-ahead forecast weather (Open-Meteo Previous Model Runs).
    fcst_rename = {
        "temperature_2m_previous_day1": "temp_c",
        "relative_humidity_2m_previous_day1": "hum_pct",
        "precipitation_previous_day1": "rain_mm",
    }
    fcst_raw = fetch_city_range(
        url=sw_cfg["weather_api_url"],
        cities=cities,
        start_dt=start_dt,
        end_dt=end_dt,
        hourly_vars=WEATHER_FCST_VARS,
        timezone=tz,
        rename_map=fcst_rename,
    )
    if not fcst_raw.empty:
        fcst_daily = _aggregate_daily_evening(fcst_raw, "temp_c", "hum_pct", "rain_mm", peak_start, peak_end)
    else:
        fcst_daily = pd.DataFrame(columns=["date", "temp_max_c", "temp_evening_c", "humidity_evening_pct", "rain_evening_mm"])

    merged = base.merge(fcst_daily, on="date", how="left")
    merged["is_forecast_weather"] = merged["temp_evening_c"].notna().astype(int)
    merged["weather_source"] = np.where(merged["is_forecast_weather"] == 1, "open_meteo_prev_day1", "missing")

    # 2. Explicitly tag archive fallback for any dates missing previous_day1 (e.g. 2022-2023).
    missing_dates = merged.loc[merged["is_forecast_weather"] == 0, "date"]
    if not missing_dates.empty:
        miss_start = pd.to_datetime(missing_dates.min()).date()
        # Open-Meteo archive lags ~5 days behind today, so cap archive query conservatively.
        arch_cap = min(pd.to_datetime(missing_dates.max()).date(), date.today() - pd.Timedelta(days=5))
        if miss_start <= arch_cap:
            arch_rename = {
                "temperature_2m": "temp_c",
                "relative_humidity_2m": "hum_pct",
                "precipitation": "rain_mm",
            }
            arch_raw = fetch_city_range(
                url=sw_cfg["weather_archive_url"],
                cities=cities,
                start_dt=miss_start,
                end_dt=arch_cap,
                hourly_vars=WEATHER_ARCH_VARS,
                timezone=tz,
                rename_map=arch_rename,
            )
            if not arch_raw.empty:
                arch_daily = _aggregate_daily_evening(arch_raw, "temp_c", "hum_pct", "rain_mm", peak_start, peak_end)
                arch_daily = arch_daily.set_index("date")
                idx_fill = merged["is_forecast_weather"] == 0
                for col in ["temp_max_c", "temp_evening_c", "humidity_evening_pct", "rain_evening_mm"]:
                    merged.loc[idx_fill, col] = merged.loc[idx_fill, "date"].map(arch_daily[col])
                filled_now = idx_fill & merged["temp_evening_c"].notna()
                merged.loc[filled_now, "weather_source"] = "open_meteo_archive_fallback"

    for col in ["temp_max_c", "temp_evening_c", "humidity_evening_pct", "rain_evening_mm"]:
        merged[col] = merged[col].round(2)

    merged["is_synthetic"] = 0
    return merged


def build_calendar_and_holidays(sw_cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build daily Kerala calendar features + holiday review CSV for hand-checking."""
    start_dt = pd.to_datetime(sw_cfg["start_date"]).date()
    end_dt = pd.to_datetime(sw_cfg["end_date"]).date() if sw_cfg["end_date"] else date.today()
    years = list(range(start_dt.year, end_dt.year + 1))

    kl_holidays = holidays.country_holidays(
        sw_cfg["holiday_country"],
        subdiv=sw_cfg["holiday_subdiv"],
        years=years,
    )

    date_index = pd.date_range(start_dt, end_dt, freq="D")
    cal_df = pd.DataFrame({"date": date_index.strftime("%Y-%m-%d")})
    cal_df["day_of_week"] = date_index.day_of_week.to_numpy()
    cal_df["is_weekend"] = (cal_df["day_of_week"] >= 5).astype(int)
    cal_df["month"] = date_index.month.to_numpy()
    cal_df["season"] = [get_kerala_season(m) for m in cal_df["month"]]
    cal_df["holiday_name"] = [kl_holidays.get(d.date(), "") for d in date_index]
    cal_df["is_holiday"] = (cal_df["holiday_name"] != "").astype(int)
    cal_df["is_synthetic"] = 0

    holiday_review_df = (
        cal_df[cal_df["is_holiday"] == 1][["date", "holiday_name", "day_of_week", "season", "is_synthetic"]]
        .copy()
        .reset_index(drop=True)
    )
    holiday_review_df["year"] = holiday_review_df["date"].str.slice(0, 4).astype(int)
    holiday_review_df["checked_by_hand"] = ""
    holiday_review_df = holiday_review_df[
        ["date", "year", "holiday_name", "day_of_week", "season", "checked_by_hand", "is_synthetic"]
    ]
    return cal_df, holiday_review_df


def main() -> None:
    config = load_config(CONFIG_PATH)
    sw_cfg = config["statewide"]
    peak_start = int(config["peak_hours"]["start"])
    peak_end = int(config["peak_hours"]["end"])

    weather_csv = PROJECT_ROOT / config["paths"]["statewide_weather_csv"]
    holidays_csv = PROJECT_ROOT / config["paths"]["statewide_holidays_csv"]
    merged_csv = PROJECT_ROOT / config["paths"]["statewide_weather_calendar_csv"]

    weather_csv.parent.mkdir(parents=True, exist_ok=True)

    weather_df = build_weather_daily(sw_cfg, peak_start, peak_end)
    cal_df, holiday_review_df = build_calendar_and_holidays(sw_cfg)
    merged_df = cal_df.merge(
        weather_df.drop(columns=["is_synthetic"]),
        on="date",
        how="left",
    )

    weather_df.to_csv(weather_csv, index=False)
    holiday_review_df.to_csv(holidays_csv, index=False)
    merged_df.to_csv(merged_csv, index=False)

    print("Milestone 3 complete — REAL statewide weather & calendar (is_synthetic = 0)")
    print(f"Total dates: {len(merged_df)} ({merged_df['date'].min()} to {merged_df['date'].max()})")
    print("Weather source breakdown:")
    for src, count in merged_df["weather_source"].value_counts().items():
        print(f"  {src}: {count} days")
    print(f"True day-ahead forecast days (is_forecast_weather=1): {int(merged_df['is_forecast_weather'].sum())}")
    print(f"Kerala holidays exported for hand-check: {len(holiday_review_df)}")
    print(f"Saved weather CSV to:   {weather_csv}")
    print(f"Saved holidays CSV to:  {holidays_csv}")
    print(f"Saved combined CSV to:  {merged_csv}")


if __name__ == "__main__":
    main()
