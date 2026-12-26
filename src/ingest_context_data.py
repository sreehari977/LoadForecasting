"""Ingest REAL supporting context datasets for Kerala's statewide track.

Reads read-only files from data/raw/grid_india/:
  1. cea_hydro_daily.csv                -> Kerala daily reservoir storage (MU, % of FRL)
  2. gridindia_forecast_error_daily.csv -> NLDC all-India forecast error benchmark
                                           (keeps 'measure' column explicit: peak vs demand_met)

Writes clean REAL outputs (is_synthetic = 0) strictly under data/processed/statewide/.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from baseline import CONFIG_PATH, PROJECT_ROOT, load_config


def build_kerala_hydro_context(raw_path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate CEA daily reservoir readings for Kerala into statewide hydro storage."""
    df = pd.read_csv(raw_path)
    kl = df[df["state"].astype(str).str.strip().str.lower() == "kerala"].copy()
    reservoirs = sorted(kl["reservoir"].dropna().unique().tolist())

    kl["date"] = pd.to_datetime(kl["date"]).dt.strftime("%Y-%m-%d")
    daily = (
        kl.groupby("date", as_index=False)
        .agg(
            reservoir_count=("reservoir", "nunique"),
            energy_now_mu=("energy_now_mu", "sum"),
            energy_frl_mu=("energy_frl_mu", "sum"),
            mean_level_m=("level_m", "mean"),
            mean_level_last_year_m=("level_last_year_m", "mean"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    daily["storage_pct_of_frl"] = np.where(
        daily["energy_frl_mu"] > 0,
        np.round(100.0 * daily["energy_now_mu"] / daily["energy_frl_mu"], 2),
        np.nan,
    )
    for col in ("energy_now_mu", "energy_frl_mu", "mean_level_m", "mean_level_last_year_m"):
        daily[col] = daily[col].round(2)
    daily["is_synthetic"] = 0
    return daily, reservoirs


def build_gridindia_error_benchmark(raw_path: Path) -> pd.DataFrame:
    """Clean NLDC all-India daily demand forecast error without mixing measure types."""
    df = pd.read_csv(raw_path)
    out = df[[
        "date",
        "measure",
        "da_demand_err_pct",
        "rt_demand_err_pct",
        "da_energy_err_pct",
        "rt_energy_err_pct",
    ]].copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out = out.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    out["scope"] = "all_india_nldc_benchmark"
    out["is_synthetic"] = 0
    return out


def main() -> None:
    config = load_config(CONFIG_PATH)
    raw_hydro = PROJECT_ROOT / config["paths"]["raw_cea_hydro_csv"]
    raw_err = PROJECT_ROOT / config["paths"]["raw_gridindia_error_csv"]
    out_hydro = PROJECT_ROOT / config["paths"]["kerala_hydro_context_csv"]
    out_err = PROJECT_ROOT / config["paths"]["gridindia_error_benchmark_csv"]

    out_hydro.parent.mkdir(parents=True, exist_ok=True)

    hydro_df, reservoirs = build_kerala_hydro_context(raw_hydro)
    err_df = build_gridindia_error_benchmark(raw_err)

    hydro_df.to_csv(out_hydro, index=False)
    err_df.to_csv(out_err, index=False)

    print("Context intake complete — REAL public data (is_synthetic = 0)")
    print(f"Kerala hydro daily rows: {len(hydro_df)} ({hydro_df['date'].min()} to {hydro_df['date'].max()})")
    print(f"Kerala reservoirs:       {reservoirs}")
    print(f"Latest hydro storage:    {hydro_df.iloc[-1]['date']} -> {hydro_df.iloc[-1]['storage_pct_of_frl']:.1f}% of FRL ({hydro_df.iloc[-1]['energy_now_mu']:.1f} MU)")

    print(f"\nGrid-India all-India error rows: {len(err_df)} ({err_df['date'].min()} to {err_df['date'].max()})")
    print("Mean abs day-ahead demand error (%) by measure (do NOT mix across Jan 2026 switch):")
    for measure, grp in err_df.groupby("measure"):
        mean_abs = float(grp["da_demand_err_pct"].dropna().abs().mean())
        print(f"  {measure:12s}: {len(grp):4d} days | mean |da_demand_err_pct| = {mean_abs:.2f}%")

    print(f"\nSaved hydro context to:    {out_hydro}")
    print(f"Saved NLDC error bench to: {out_err}")


if __name__ == "__main__":
    main()
