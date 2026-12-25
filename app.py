"""Step 6: Streamlit dashboard for LoadForecaster (KSEB evening peak modeling).

Displays forecast accuracy vs Step 2 baseline, Step 3 calibrated quantile fan
chart, Step 4 live what-if LP dispatch (PuLP), and Step 5 fair weekly feeder
rotation (never cutting critical feeders such as F1_Hospital).

All data shown is SIMULATED placeholder data until real KSEB CSVs arrive.
"""

from pathlib import Path
import sys
import pandas as pd
import streamlit as st
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimize import solve_dispatch  # noqa: E402
from schedule import build_feeder_schedule  # noqa: E402

CONFIG_PATH = PROJECT_ROOT / "config.yaml"

st.set_page_config(
    page_title="LoadForecaster — KSEB evening peak dashboard",
    page_icon=":material/bolt:",
    layout="wide",
)


@st.cache_data(ttl="15m")
def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


@st.cache_data(ttl="15m")
def load_csvs(paths: dict) -> dict[str, pd.DataFrame]:
    data = {
        "baseline_metrics": pd.read_csv(PROJECT_ROOT / paths["baseline_metrics_csv"]),
        "forecast_preds": pd.read_csv(PROJECT_ROOT / paths["forecast_predictions_csv"]),
        "forecast_metrics": pd.read_csv(PROJECT_ROOT / paths["forecast_metrics_csv"]),
        "substation": pd.read_csv(PROJECT_ROOT / paths["synthetic_substation_csv"]),
    }
    data["forecast_preds"]["timestamp"] = pd.to_datetime(data["forecast_preds"]["timestamp"])
    data["substation"]["timestamp"] = pd.to_datetime(data["substation"]["timestamp"])
    return data


@st.cache_data(ttl="15m")
def run_scenario(
    supply_limit_mw: float,
    battery_capacity_mwh: float,
    max_purchase_mw: float,
    demand_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Solve Step 4 LP dispatch and Step 5 fair feeder rotation for a scenario."""
    cfg = load_config()
    csvs = load_csvs(cfg["paths"])

    grid_cfg = dict(cfg["grid"])
    grid_cfg["supply_limit_mw"] = float(supply_limit_mw)
    grid_cfg["battery_capacity_mwh"] = float(battery_capacity_mwh)
    grid_cfg["max_purchase_mw"] = float(max_purchase_mw)
    grid_cfg["initial_soc_mwh"] = min(float(grid_cfg["initial_soc_mwh"]), float(battery_capacity_mwh))

    dispatch_df = solve_dispatch(
        csvs["forecast_preds"],
        grid_cfg=grid_cfg,
        costs_cfg=cfg["costs"],
        demand_col=demand_col,
    )
    schedule_df, fairness_df = build_feeder_schedule(
        dispatch_df=dispatch_df,
        feeder_df=csvs["substation"],
        cut_threshold_mw=float(cfg["dispatch"]["cut_threshold_mw"]),
    )
    return dispatch_df, schedule_df, fairness_df


def build_fan_chart_option(df: pd.DataFrame, supply_limit_mw: float) -> dict:
    """ECharts fan chart: q10-q90 calibrated band, q50 median, actual, supply line."""
    plot_df = df.copy()
    plot_df["timestamp_str"] = plot_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    plot_df["band_width"] = (plot_df["q90_cal"] - plot_df["q10_cal"]).clip(lower=0.0).round(3)

    band_base = {
        "type": "line",
        "name": "q10–q90 interval",
        "stack": "qband",
        "stackStrategy": "all",
        "showSymbol": False,
        "tooltip": {"show": False},
        "lineStyle": {"width": 0},
    }

    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": plot_df[["timestamp_str", "q10_cal", "band_width", "q50", "q90_cal", "net_load_mw"]]},
        "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}},
        "yAxis": {"type": "value", "name": "MW", "scale": True},
        "dataZoom": [{"type": "inside"}, {"type": "slider"}],
        "series": [
            {**band_base, "encode": {"x": "timestamp_str", "y": "q10_cal"}},
            {**band_base, "encode": {"x": "timestamp_str", "y": "band_width"}, "areaStyle": {"opacity": 0.2}},
            {
                "type": "line",
                "name": "Forecast (q50)",
                "showSymbol": False,
                "encode": {"x": "timestamp_str", "y": "q50", "tooltip": ["q90_cal", "q50", "q10_cal"]},
            },
            {
                "type": "line",
                "name": "Actual load",
                "showSymbol": False,
                "lineStyle": {"width": 1.8, "type": "dashed"},
                "encode": {"x": "timestamp_str", "y": "net_load_mw"},
                "markLine": {
                    "symbol": "none",
                    "label": {"formatter": f"Supply limit ({supply_limit_mw:.1f} MW)", "position": "insideEndTop"},
                    "data": [{"yAxis": supply_limit_mw}],
                },
            },
        ],
    }


def build_dispatch_chart_option(df: pd.DataFrame) -> dict:
    """ECharts stacked bar chart for hourly dispatch supply mix vs demand."""
    plot_df = df.copy()
    plot_df["timestamp_str"] = plot_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M")

    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "dataset": {
            "source": plot_df[
                ["timestamp_str", "grid_supply_mw", "battery_discharge_mw", "purchase_mw", "shedding_mw", "demand_used_mw"]
            ]
        },
        "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}},
        "yAxis": {"type": "value", "name": "MW"},
        "dataZoom": [{"type": "inside"}, {"type": "slider"}],
        "series": [
            {"type": "bar", "name": "Grid supply", "stack": "mix", "encode": {"x": "timestamp_str", "y": "grid_supply_mw"}},
            {"type": "bar", "name": "Battery discharge", "stack": "mix", "encode": {"x": "timestamp_str", "y": "battery_discharge_mw"}},
            {"type": "bar", "name": "Power purchase", "stack": "mix", "encode": {"x": "timestamp_str", "y": "purchase_mw"}},
            {"type": "bar", "name": "Load shedding", "stack": "mix", "encode": {"x": "timestamp_str", "y": "shedding_mw"}},
            {
                "type": "line",
                "name": "Target demand",
                "showSymbol": False,
                "lineStyle": {"width": 2},
                "encode": {"x": "timestamp_str", "y": "demand_used_mw"},
            },
        ],
    }


def build_soc_chart_option(df: pd.DataFrame, battery_capacity_mwh: float) -> dict:
    """ECharts line chart showing battery energy state of charge over time."""
    plot_df = df.copy()
    plot_df["timestamp_str"] = plot_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M")

    return {
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": plot_df[["timestamp_str", "battery_soc_mwh"]]},
        "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}},
        "yAxis": {"type": "value", "name": "MWh", "min": 0, "max": max(battery_capacity_mwh * 1.05, 1.0)},
        "dataZoom": [{"type": "inside"}, {"type": "slider"}],
        "series": [
            {
                "type": "line",
                "name": "Battery SOC (MWh)",
                "showSymbol": False,
                "areaStyle": {"opacity": 0.15},
                "encode": {"x": "timestamp_str", "y": "battery_soc_mwh"},
                "markLine": {
                    "symbol": "none",
                    "label": {"formatter": f"Capacity ({battery_capacity_mwh:.1f} MWh)", "position": "insideEndTop"},
                    "data": [{"yAxis": battery_capacity_mwh}],
                },
            }
        ],
    }


def build_fairness_bar_option(totals_df: pd.DataFrame) -> dict:
    """ECharts bar chart showing total cut hours and MWh per feeder."""
    chart_df = totals_df.copy()
    chart_df["label"] = chart_df.apply(
        lambda row: f"{row['feeder_id']} (critical)" if row["is_critical"] == 1 else row["feeder_id"],
        axis=1,
    )
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": chart_df[["label", "cut_hours", "cut_mwh"]]},
        "xAxis": {"type": "category"},
        "yAxis": [
            {"type": "value", "name": "Hours"},
            {"type": "value", "name": "MWh"},
        ],
        "series": [
            {"type": "bar", "name": "Cut hours", "yAxisIndex": 0, "encode": {"x": "label", "y": "cut_hours"}},
            {"type": "bar", "name": "Cut MWh", "yAxisIndex": 1, "encode": {"x": "label", "y": "cut_mwh"}},
        ],
    }


# --- Load config & base CSVs ---
config = load_config()
data = load_csvs(config["paths"])

min_date = data["forecast_preds"]["timestamp"].min().date()
max_date = data["forecast_preds"]["timestamp"].max().date()
default_start = max(min_date, max_date - pd.Timedelta(days=13))

DEFAULT_SUPPLY = float(config["grid"]["supply_limit_mw"])
DEFAULT_BATTERY = float(config["grid"]["battery_capacity_mwh"])
DEFAULT_PURCHASE = float(config["grid"]["max_purchase_mw"])
DEFAULT_DEMAND = str(config["dispatch"]["demand_col"])


def reset_controls() -> None:
    st.session_state["supply_limit_mw"] = DEFAULT_SUPPLY
    st.session_state["battery_capacity_mwh"] = DEFAULT_BATTERY
    st.session_state["max_purchase_mw"] = DEFAULT_PURCHASE
    st.session_state["demand_col"] = DEFAULT_DEMAND
    st.session_state["hour_filter"] = "All hours"
    st.session_state["date_range"] = (default_start, max_date)


# --- Header ---
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("LoadForecaster: KSEB evening peak", icon=":material/bolt:", anchor=False)

st.warning(
    "All numbers and charts come from synthetic placeholder data (`is_synthetic = 1`), "
    "not real KSEB substation measurements.",
    title="Simulated data",
    icon=":material/science:",
)

# --- Sidebar controls ---
with st.sidebar:
    st.header("Scenario controls", anchor=False)
    supply_limit_mw = st.slider(
        "Substation supply limit (MW)",
        min_value=12.0,
        max_value=24.0,
        value=DEFAULT_SUPPLY,
        step=0.5,
        key="supply_limit_mw",
        help="Lower this (e.g., 15.0 MW) to stress-test power purchase and fair feeder rotation.",
    )
    battery_capacity_mwh = st.slider(
        "Battery capacity (MWh)",
        min_value=2.0,
        max_value=20.0,
        value=DEFAULT_BATTERY,
        step=1.0,
        key="battery_capacity_mwh",
    )
    max_purchase_mw = st.slider(
        "Max power purchase (MW)",
        min_value=0.0,
        max_value=5.0,
        value=DEFAULT_PURCHASE,
        step=0.5,
        key="max_purchase_mw",
    )
    demand_col = st.segmented_control(
        "Dispatch demand target",
        options=["q50", "q90_cal"],
        default=DEFAULT_DEMAND,
        required=True,
        key="demand_col",
        help="q90_cal adds a conservative safety buffer against under-forecasting.",
    )
    hour_filter = st.segmented_control(
        "Hours shown",
        options=["All hours", "Evening peak (18–22)"],
        default="All hours",
        required=True,
        key="hour_filter",
    )
    date_range = st.date_input(
        "Chart date window",
        value=(default_start, max_date),
        min_value=min_date,
        max_value=max_date,
        key="date_range",
    )
    st.button(
        "Reset defaults",
        icon=":material/restart_alt:",
        on_click=reset_controls,
        width="stretch",
    )

# Resolve date input safely while user selects start/end dates.
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

# --- Run live LP dispatch & fair scheduler (cached) ---
with st.skeleton(height=120):
    dispatch_df, schedule_df, fairness_df = run_scenario(
        supply_limit_mw=supply_limit_mw,
        battery_capacity_mwh=battery_capacity_mwh,
        max_purchase_mw=max_purchase_mw,
        demand_col=demand_col,
    )

# Apply display filters outside the cache.
mask = (dispatch_df["timestamp"].dt.date >= start_date) & (dispatch_df["timestamp"].dt.date <= end_date)
if hour_filter == "Evening peak (18–22)":
    mask = mask & (dispatch_df["is_evening_peak"] == 1)
view_df = dispatch_df.loc[mask].copy()

# --- KPI row (consistent parts: all without delta except peak MAE comparison) ---
fm_peak = data["forecast_metrics"].loc[data["forecast_metrics"]["scope"] == "evening_peak"].iloc[0]
bm_peak = data["baseline_metrics"].loc[
    (data["baseline_metrics"]["scope"] == "evening_peak")
    & (data["baseline_metrics"]["model"] == "seasonal_naive_168h")
].iloc[0]
mae_diff_pct = (fm_peak["mae_mw"] - bm_peak["mae_mw"]) / bm_peak["mae_mw"] * 100.0

with st.container(horizontal=True):
    st.metric(
        "Evening peak MAE (q50)",
        f"{fm_peak['mae_mw']:.3f} MW",
        delta=f"{mae_diff_pct:+.1f}% vs lag-168 baseline",
        delta_color="inverse",
        border=True,
    )
    st.metric(
        "Peak coverage (q10–q90)",
        f"{fm_peak['cal_cov_pct']:.1f}%",
        delta=f"Target {config['forecasting']['target_coverage'] * 100:.0f}%",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Battery discharged",
        f"{dispatch_df['battery_discharge_mw'].sum():.1f} MWh",
        delta=f"{int((dispatch_df['battery_discharge_mw'] > 0.01).sum())} active hours",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Power purchased",
        f"{dispatch_df['purchase_mw'].sum():.1f} MWh",
        delta=f"Max {max_purchase_mw:.1f} MW cap",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Load shedding",
        f"{dispatch_df['shedding_mw'].sum():.1f} MWh",
        delta=f"{int((dispatch_df['shedding_mw'] > 0.001).sum())} cut hours",
        delta_color="off",
        border=True,
    )

# --- Main section switcher (avoids running hidden tab bodies on every rerun) ---
section = st.segmented_control(
    "Dashboard section",
    options=["Forecast and accuracy", "Dispatch plan", "Feeder schedule"],
    default="Forecast and accuracy",
    required=True,
    key="dashboard_section",
    label_visibility="collapsed",
)

if section == "Forecast and accuracy":
    with st.card(
        "Quantile forecast vs actual load",
        icon=":material/monitoring:",
        caption=f"Window: {start_date} to {end_date} ({len(view_df)} hours shown)",
    ):
        if view_df.empty:
            st.info("No hours match the selected filters.")
        else:
            st.echarts_chart(
                build_fan_chart_option(view_df, supply_limit_mw),
                height=380,
                alt=(
                    f"Hourly substation net load forecast with calibrated q10 to q90 band "
                    f"against actual load and {supply_limit_mw:.1f} MW supply limit"
                ),
            )

    with st.card(
        "Step 2 baselines vs Step 3 LightGBM",
        icon=":material/compare:",
        caption="Chronological test split (2025-11-07 to 2025-12-31, outage hours excluded)",
    ):
        compare_cols = ["scope", "model", "n_hours", "mae_mw", "rmse_mw", "bias_mw", "wape_pct"]
        comp_df = pd.concat(
            [
                data["baseline_metrics"][compare_cols],
                data["forecast_metrics"][compare_cols],
            ],
            ignore_index=True,
        )
        st.dataframe(
            comp_df,
            hide_index=True,
            column_config={
                "scope": st.column_config.TextColumn("Scope"),
                "model": st.column_config.TextColumn("Model"),
                "n_hours": st.column_config.NumberColumn("Hours", format="%d"),
                "mae_mw": st.column_config.NumberColumn("MAE (MW)", format="%.3f"),
                "rmse_mw": st.column_config.NumberColumn("RMSE (MW)", format="%.3f"),
                "bias_mw": st.column_config.NumberColumn("Bias (MW)", format="%+.3f"),
                "wape_pct": st.column_config.NumberColumn("WAPE (%)", format="%.2f%%"),
            },
            alt="Comparison of baseline and LightGBM quantile forecast error metrics on all hours and evening peak",
        )

elif section == "Dispatch plan":
    col_mix, col_soc = st.columns([3, 2])
    with col_mix.card(
        "Hourly supply mix",
        icon=":material/stacked_bar_chart:",
        caption=f"Priority: battery → purchase → shedding | Target: {demand_col}",
    ):
        if view_df.empty:
            st.info("No hours match the selected filters.")
        else:
            st.echarts_chart(
                build_dispatch_chart_option(view_df),
                height=360,
                alt="Hourly stacked supply mix showing grid supply, battery discharge, power purchase, and load shedding against target demand",
            )

    with col_soc.card(
        "Battery state of charge",
        icon=":material/battery_charging_full:",
        caption=f"Capacity: {battery_capacity_mwh:.1f} MWh | Total cost: INR {dispatch_df['hourly_cost_inr'].sum():,.0f}",
    ):
        if view_df.empty:
            st.info("No hours match the selected filters.")
        else:
            st.echarts_chart(
                build_soc_chart_option(view_df, battery_capacity_mwh),
                height=360,
                alt=f"Battery state of charge over time relative to {battery_capacity_mwh:.1f} MWh capacity",
            )

    with st.card("Hourly dispatch table", icon=":material/table_chart:"):
        table_cols = [
            "timestamp",
            "demand_used_mw",
            "grid_supply_mw",
            "battery_charge_mw",
            "battery_discharge_mw",
            "battery_soc_mwh",
            "purchase_mw",
            "shedding_mw",
            "hourly_cost_inr",
        ]
        st.dataframe(
            view_df[table_cols],
            hide_index=True,
            column_config={
                "timestamp": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm"),
                "demand_used_mw": st.column_config.NumberColumn("Demand (MW)", format="%.3f"),
                "grid_supply_mw": st.column_config.NumberColumn("Grid (MW)", format="%.3f"),
                "battery_charge_mw": st.column_config.NumberColumn("Charge (MW)", format="%.3f"),
                "battery_discharge_mw": st.column_config.NumberColumn("Discharge (MW)", format="%.3f"),
                "battery_soc_mwh": st.column_config.NumberColumn("SOC (MWh)", format="%.3f"),
                "purchase_mw": st.column_config.NumberColumn("Purchase (MW)", format="%.3f"),
                "shedding_mw": st.column_config.NumberColumn("Shedding (MW)", format="%.3f"),
                "hourly_cost_inr": st.column_config.NumberColumn("Cost (INR)", format="%.2f"),
            },
            alt="Hourly linear programming dispatch table showing power balance and costs",
        )

else:
    critical_cut_mwh = float(schedule_df.loc[schedule_df["is_critical"] == 1, "cut_mw"].sum())
    if critical_cut_mwh == 0.0:
        st.success(
            "Critical feeder `F1_Hospital` had 0.00 MWh cut across the entire test horizon.",
            title="Critical feeder protected",
            icon=":material/verified_user:",
        )
    else:
        st.error(
            f"Safety invariant failed: critical feeders were cut by {critical_cut_mwh:.3f} MWh.",
            title="Critical feeder violation",
        )

    total_shed_mwh = float(dispatch_df["shedding_mw"].sum())
    if total_shed_mwh <= 0.001:
        st.info(
            "No load shedding is required under the current scenario. "
            "Lower **Substation supply limit (MW)** in the sidebar (for example, to `15.0` MW) "
            "to inspect fair weekly rotation across non-critical feeders.",
            title="Zero shedding needed",
            icon=":material/info:",
        )

    totals_df = (
        fairness_df.groupby(["feeder_id", "is_critical"], as_index=False)
        .agg(cut_hours=("cut_hours", "sum"), cut_mwh=("cut_mwh", "sum"))
        .sort_values("feeder_id")
    )

    col_bar, col_week = st.columns([2, 3])
    with col_bar.card(
        "Total cuts per feeder",
        icon=":material/balance:",
        caption="Full test horizon (2025-11-07 to 2025-12-31)",
    ):
        st.echarts_chart(
            build_fairness_bar_option(totals_df),
            height=340,
            alt="Total load shedding hours and MWh by feeder, with zero cuts on critical F1_Hospital",
        )

    with col_week.card(
        "Weekly fairness breakdown",
        icon=":material/calendar_view_week:",
        caption="Counters reset every ISO week (Monday 00:00)",
    ):
        st.dataframe(
            fairness_df,
            hide_index=True,
            column_config={
                "week_id": st.column_config.TextColumn("ISO week"),
                "feeder_id": st.column_config.TextColumn("Feeder"),
                "is_critical": st.column_config.CheckboxColumn("Critical"),
                "cut_hours": st.column_config.NumberColumn("Cut hours", format="%d"),
                "cut_mwh": st.column_config.NumberColumn("Cut MWh", format="%.3f"),
                "is_synthetic": None,
            },
            alt="Weekly feeder fairness summary showing cut hours and MWh per feeder per ISO week",
        )
