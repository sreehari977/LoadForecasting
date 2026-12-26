"""Milestone 9: Integrated LoadForecaster dashboard (REAL statewide + SIMULATED substation).

Panels and honesty labels:
  1. Kerala forecast (REAL)         -> Grid-India PSP + Open-Meteo prev_day1 + KL holidays
  2. Supply plan (REAL + SOURCED)   -> Live comparison: last-week vs P50 vs P90
  3. Context: hydro & NLDC (REAL)   -> Kerala hydro reservoirs + NLDC all-India error benchmark
  4. Substation feeders (SIMULATED) -> Kept strictly separate; P90 overload warnings only
                                       (fair cut scheduling is archived / left for later)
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

from statewide_plan import STRATEGIES, evaluate_strategy  # noqa: E402

CONFIG_PATH = PROJECT_ROOT / "config.yaml"

st.set_page_config(
    page_title="LoadForecaster — Kerala evening peak dashboard",
    page_icon=":material/bolt:",
    layout="wide",
)


@st.cache_data(ttl="15m")
def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


@st.cache_data(ttl="15m")
def load_all_data(paths: dict) -> dict[str, pd.DataFrame]:
    data = {
        "sw_preds": pd.read_csv(PROJECT_ROOT / paths["statewide_forecast_preds_csv"]),
        "sw_metrics": pd.read_csv(PROJECT_ROOT / paths["statewide_forecast_metrics_csv"]),
        "sw_failed": pd.read_csv(PROJECT_ROOT / paths["failed_days_log_csv"]),
        "hydro": pd.read_csv(PROJECT_ROOT / paths["kerala_hydro_context_csv"]),
        "nldc_err": pd.read_csv(PROJECT_ROOT / paths["gridindia_error_benchmark_csv"]),
        "feeder_preds": pd.read_csv(PROJECT_ROOT / paths["substation_feeder_preds_csv"]),
        "feeder_metrics": pd.read_csv(PROJECT_ROOT / paths["substation_feeder_metrics_csv"]),
        "feeder_warnings": pd.read_csv(PROJECT_ROOT / paths["substation_overload_warnings_csv"]),
    }
    return data


@st.cache_data(ttl="15m")
def compute_live_statewide_plans(
    supply_limit_mw: float,
    battery_max_mw: float,
    max_purchase_mw: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_config()
    data = load_all_data(cfg["paths"])
    plan_cfg = dict(cfg["statewide_plan"])
    plan_cfg["supply_limit_mw"] = float(supply_limit_mw)
    plan_cfg["battery_max_mw"] = float(battery_max_mw)
    plan_cfg["max_purchase_mw"] = float(max_purchase_mw)

    daily_frames = []
    summaries = []
    for name, col in STRATEGIES:
        daily, summary = evaluate_strategy(data["sw_preds"], name, col, plan_cfg)
        daily_frames.append(daily)
        summaries.append(summary)
    return pd.concat(daily_frames, ignore_index=True), pd.DataFrame(summaries)


def build_statewide_fan_option(df: pd.DataFrame, supply_limit_mw: float) -> dict:
    plot_df = df.copy()
    plot_df["band_width"] = (plot_df["p90_cal"] - plot_df["p10_cal"]).clip(lower=0.0).round(2)

    band_base = {
        "type": "line",
        "name": "P10–P90 risk range",
        "stack": "qband",
        "stackStrategy": "all",
        "showSymbol": False,
        "tooltip": {"show": False},
        "lineStyle": {"width": 0},
    }

    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "dataset": {
            "source": plot_df[
                ["date", "p10_cal", "band_width", "p50", "p90_cal", "true_demand_mw", "same_time_last_week_mw"]
            ]
        },
        "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}},
        "yAxis": {"type": "value", "name": "MW", "scale": True},
        "dataZoom": [{"type": "inside"}, {"type": "slider"}],
        "series": [
            {**band_base, "encode": {"x": "date", "y": "p10_cal"}},
            {**band_base, "encode": {"x": "date", "y": "band_width"}, "areaStyle": {"opacity": 0.2}},
            {
                "type": "line",
                "name": "Forecast (P50)",
                "showSymbol": False,
                "encode": {"x": "date", "y": "p50", "tooltip": ["p90_cal", "p50", "p10_cal"]},
            },
            {
                "type": "line",
                "name": "Actual demand",
                "showSymbol": False,
                "lineStyle": {"width": 1.8, "type": "dashed"},
                "encode": {"x": "date", "y": "true_demand_mw"},
                "markLine": {
                    "symbol": "none",
                    "label": {"formatter": f"Supply ceiling ({supply_limit_mw:.0f} MW)", "position": "insideEndTop"},
                    "data": [{"yAxis": supply_limit_mw}],
                },
            },
            {
                "type": "line",
                "name": "Last week",
                "showSymbol": False,
                "lineStyle": {"width": 1.0, "type": "dotted"},
                "encode": {"x": "date", "y": "same_time_last_week_mw"},
            },
        ],
    }


def build_plan_bar_option(comp_df: pd.DataFrame) -> dict:
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "dataset": {
            "source": comp_df[
                ["strategy", "unplanned_shortage_mwh", "announced_shortage_mwh", "over_committed_mwh"]
            ]
        },
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "name": "MWh"},
        "series": [
            {"type": "bar", "name": "Unplanned shortage (MWh)", "encode": {"x": "strategy", "y": "unplanned_shortage_mwh"}},
            {"type": "bar", "name": "Announced shortage (MWh)", "encode": {"x": "strategy", "y": "announced_shortage_mwh"}},
            {"type": "bar", "name": "Over-committed backup (MWh)", "encode": {"x": "strategy", "y": "over_committed_mwh"}},
        ],
    }


def build_hydro_chart_option(hydro_df: pd.DataFrame) -> dict:
    plot_df = hydro_df[["date", "storage_pct_of_frl"]].dropna().copy()
    return {
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": plot_df},
        "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}},
        "yAxis": {"type": "value", "name": "% of FRL", "min": 0, "max": 100},
        "dataZoom": [{"type": "inside"}, {"type": "slider"}],
        "series": [
            {
                "type": "line",
                "name": "Kerala hydro storage (% of FRL)",
                "showSymbol": False,
                "areaStyle": {"opacity": 0.15},
                "encode": {"x": "date", "y": "storage_pct_of_frl"},
            }
        ],
    }


def build_nldc_error_option(err_df: pd.DataFrame, measure: str) -> dict:
    sub = err_df[err_df["measure"] == measure][["date", "da_demand_err_pct", "rt_demand_err_pct"]].copy()
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": sub},
        "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}},
        "yAxis": {"type": "value", "name": "Error (%)"},
        "dataZoom": [{"type": "inside"}, {"type": "slider"}],
        "series": [
            {"type": "line", "name": "Day-ahead error (%)", "showSymbol": False, "encode": {"x": "date", "y": "da_demand_err_pct"}},
            {"type": "line", "name": "Real-time error (%)", "showSymbol": False, "encode": {"x": "date", "y": "rt_demand_err_pct"}},
        ],
    }


def build_feeder_chart_option(df: pd.DataFrame, safe_limit_mw: float) -> dict:
    plot_df = df.copy()
    plot_df["band_width"] = (plot_df["p90_cal"] - plot_df["p10_cal"]).clip(lower=0.0).round(3)
    band_base = {
        "type": "line",
        "name": "P10–P90 risk range",
        "stack": "fband",
        "stackStrategy": "all",
        "showSymbol": False,
        "tooltip": {"show": False},
        "lineStyle": {"width": 0},
    }
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "dataset": {
            "source": plot_df[["date", "p10_cal", "band_width", "p50", "p90_cal", "evening_peak_mw"]]
        },
        "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}},
        "yAxis": {"type": "value", "name": "MW", "scale": True},
        "series": [
            {**band_base, "encode": {"x": "date", "y": "p10_cal"}},
            {**band_base, "encode": {"x": "date", "y": "band_width"}, "areaStyle": {"opacity": 0.2}},
            {
                "type": "line",
                "name": "Feeder forecast (P50)",
                "showSymbol": False,
                "encode": {"x": "date", "y": "p50", "tooltip": ["p90_cal", "p50", "p10_cal"]},
            },
            {
                "type": "line",
                "name": "Simulated peak",
                "showSymbol": False,
                "lineStyle": {"width": 1.8, "type": "dashed"},
                "encode": {"x": "date", "y": "evening_peak_mw"},
                "markLine": {
                    "symbol": "none",
                    "label": {"formatter": f"Placeholder safe limit ({safe_limit_mw:.1f} MW)", "position": "insideEndTop"},
                    "data": [{"yAxis": safe_limit_mw}],
                },
            },
        ],
    }


# --- Load data & defaults ---
config = load_config()
data = load_all_data(config["paths"])

DEFAULT_SUPPLY = float(config["statewide_plan"]["supply_limit_mw"])
DEFAULT_BESS = float(config["statewide_plan"]["battery_max_mw"])
DEFAULT_BUY = float(config["statewide_plan"]["max_purchase_mw"])


def reset_plan_controls() -> None:
    st.session_state["sw_supply_limit_mw"] = DEFAULT_SUPPLY
    st.session_state["sw_battery_max_mw"] = DEFAULT_BESS
    st.session_state["sw_max_purchase_mw"] = DEFAULT_BUY


# --- Header ---
st.title("LoadForecaster: Kerala evening peak", icon=":material/bolt:", anchor=False)
st.caption(
    "Statewide demand, forecast weather, holidays, hydro storage, and NLDC benchmark are **REAL** public data (`is_synthetic = 0`). "
    "Substation feeder panels are **SIMULATED** (`is_synthetic = 1`) until real KSEB CSVs arrive."
)

# --- Sidebar: statewide scenario controls ---
with st.sidebar:
    st.header("Statewide scenario", anchor=False)
    st.caption("Used only on the **Supply plan** & ceiling line (sourced BESS/DEEP defaults).")
    supply_limit_mw = st.slider(
        "Supply ceiling (MW)",
        min_value=4500.0,
        max_value=6200.0,
        value=DEFAULT_SUPPLY,
        step=50.0,
        key="sw_supply_limit_mw",
    )
    battery_max_mw = st.slider(
        "BESS buffer (MW)",
        min_value=0.0,
        max_value=500.0,
        value=DEFAULT_BESS,
        step=20.0,
        key="sw_battery_max_mw",
        help="Default 140 MW = Mylatty (125 MW) + Mulleria (15 MW) pipeline.",
    )
    max_purchase_mw = st.slider(
        "Max short-term purchase (MW)",
        min_value=0.0,
        max_value=1200.0,
        value=DEFAULT_BUY,
        step=50.0,
        key="sw_max_purchase_mw",
        help="Default 500 MW = upper end of KSEB DEEP e-bidding peak blocks.",
    )
    st.button(
        "Reset to sourced defaults",
        icon=":material/restart_alt:",
        on_click=reset_plan_controls,
        width="stretch",
    )

# --- Navigation ---
section = st.segmented_control(
    "Dashboard section",
    options=[
        "Kerala forecast (REAL)",
        "Supply plan (REAL + SOURCED)",
        "Context: hydro & NLDC (REAL)",
        "Substation feeders (SIMULATED)",
    ],
    default="Kerala forecast (REAL)",
    required=True,
    key="dashboard_section",
    label_visibility="collapsed",
)

if section == "Kerala forecast (REAL)":
    st.success(
        "Real Grid-India daily PSP demand (shed-adjusted) + Open-Meteo day-ahead forecast weather + Kerala holidays. "
        "Caveat: Grid-India `max_demand_met_mw` is daily max demand (usually evening peak in Kerala).",
        title="REAL statewide data (is_synthetic = 0)",
        icon=":material/verified:",
    )

    sw_m = data["sw_metrics"]
    m_lgb = sw_m[(sw_m["scope"] == "all_test_days") & (sw_m["model"] == "lightgbm_relative_quantile")].iloc[0]
    m_lw = sw_m[(sw_m["scope"] == "all_test_days") & (sw_m["model"] == "same_time_last_week")].iloc[0]
    mae_pct = (m_lgb["mae_mw"] - m_lw["mae_mw"]) / m_lw["mae_mw"] * 100.0
    peak_idx = data["sw_preds"]["true_demand_mw"].idxmax()
    peak_row = data["sw_preds"].loc[peak_idx]

    with st.container(horizontal=True):
        st.metric(
            "P50 MAE (real test)",
            f"{m_lgb['mae_mw']:.1f} MW",
            delta=f"{mae_pct:+.1f}% vs last week",
            delta_color="inverse",
            border=True,
        )
        st.metric(
            "WAPE (real test)",
            f"{m_lgb['wape_pct']:.2f}%",
            delta=f"vs {m_lw['wape_pct']:.2f}% last week",
            delta_color="off",
            border=True,
        )
        st.metric(
            "P10–P90 coverage",
            f"{m_lgb['cal_cov_pct']:.1f}%",
            delta=f"Raw {m_lgb['raw_cov_pct']:.1f}% → goal 80%",
            delta_color="off",
            border=True,
        )
        st.metric(
            "Peak test demand",
            f"{peak_row['true_demand_mw']:,.0f} MW",
            delta=str(peak_row["date"]),
            delta_color="off",
            border=True,
        )

    with st.card(
        "Kerala daily peak forecast vs actual",
        icon=":material/monitoring:",
        caption=f"{len(data['sw_preds'])} unseen real test days ({data['sw_preds']['date'].min()} to {data['sw_preds']['date'].max()})",
    ):
        st.echarts_chart(
            build_statewide_fan_option(data["sw_preds"], supply_limit_mw),
            height=400,
            alt="Real Kerala daily peak demand forecast with calibrated P10 to P90 risk range against actual demand and last week baseline",
        )

    with st.card(
        "Accuracy & seasonal weak-period breakdown",
        icon=":material/compare:",
        caption="Summer shows the widest errors and lowest coverage (reported honestly)",
    ):
        st.dataframe(
            sw_m,
            hide_index=True,
            column_config={
                "scope": st.column_config.TextColumn("Scope"),
                "model": st.column_config.TextColumn("Model"),
                "n_hours": st.column_config.NumberColumn("Days", format="%d"),
                "mae_mw": st.column_config.NumberColumn("MAE (MW)", format="%.2f"),
                "rmse_mw": st.column_config.NumberColumn("RMSE (MW)", format="%.2f"),
                "bias_mw": st.column_config.NumberColumn("Bias (MW)", format="%+.2f"),
                "wape_pct": st.column_config.NumberColumn("WAPE (%)", format="%.2f%%"),
                "raw_cov_pct": st.column_config.NumberColumn("Raw cov (%)", format="%.2f%%"),
                "cal_cov_pct": st.column_config.NumberColumn("Cal cov (%)", format="%.2f%%"),
                "is_synthetic": None,
                "pinball_p10": None,
                "pinball_p50": None,
                "pinball_p90": None,
            },
            alt="Statewide forecast accuracy comparison between same time last week and LightGBM across all test days and Kerala seasons",
        )

elif section == "Supply plan (REAL + SOURCED)":
    st.info(
        "Demand and forecasts are **REAL (`is_synthetic = 0`)**. BESS (`140 MW`, `₹3,675/MWh`), DEEP blocks (`500 MW`), "
        "and evening purchase price (`₹9,000/MWh`) are **sourced**. Supply ceiling (`5,200 MW` default) and VoLL (`₹80,000/MWh`) "
        "are **scenario / literature estimates (`params_assumed = 1`)** — do not quote ₹ Cr as actual KSEB spending.",
        title="Mixed real demand + sourced/estimated planning parameters",
        icon=":material/info:",
    )

    with st.skeleton(height=320):
        _, comp_df = compute_live_statewide_plans(
            supply_limit_mw=supply_limit_mw,
            battery_max_mw=battery_max_mw,
            max_purchase_mw=max_purchase_mw,
        )

    with st.card(
        "Last-week vs P50 vs P90 plan outcomes",
        icon=":material/stacked_bar_chart:",
        caption=f"Supply ceiling {supply_limit_mw:,.0f} MW | BESS {battery_max_mw:.0f} MW | Purchase cap {max_purchase_mw:.0f} MW",
    ):
        st.echarts_chart(
            build_plan_bar_option(comp_df),
            height=340,
            alt="Comparison of unplanned shortage, announced shortage, and over-committed backup MWh across last-week, P50, and P90 plans",
        )

    with st.card(
        "Cost & shortage summary (INR Crores — illustrative estimates)",
        icon=":material/table_chart:",
        caption="Supports: reduces unplanned cuts, improves purchase timing, enables announced schedules",
    ):
        st.dataframe(
            comp_df,
            hide_index=True,
            column_config={
                "strategy": st.column_config.TextColumn("Strategy"),
                "days": st.column_config.NumberColumn("Days", format="%d"),
                "days_actual_over_limit": st.column_config.NumberColumn("Days > ceiling", format="%d"),
                "days_unplanned_shortage": st.column_config.NumberColumn("Unplanned days", format="%d"),
                "days_announced_shortage": st.column_config.NumberColumn("Announced days", format="%d"),
                "planned_battery_mwh": st.column_config.NumberColumn("BESS (MWh)", format="%,.0f"),
                "planned_purchase_mwh": st.column_config.NumberColumn("Purchase (MWh)", format="%,.0f"),
                "announced_shortage_mwh": st.column_config.NumberColumn("Announced (MWh)", format="%,.0f"),
                "unplanned_shortage_mwh": st.column_config.NumberColumn("Unplanned (MWh)", format="%,.0f"),
                "over_committed_mwh": st.column_config.NumberColumn("Over-committed (MWh)", format="%,.0f"),
                "planned_cost_cr": st.column_config.NumberColumn("Planned (₹ Cr)", format="%.2f"),
                "unplanned_penalty_cr": st.column_config.NumberColumn("VoLL penalty (₹ Cr)", format="%.2f"),
                "total_cost_cr": st.column_config.NumberColumn("Total est. (₹ Cr)", format="%.2f"),
                "is_synthetic": None,
                "params_assumed": None,
            },
            alt="Summary table comparing day-ahead supply plan strategies against real Kerala demand",
        )

elif section == "Context: hydro & NLDC (REAL)":
    st.success(
        "CEA Kerala hydro reservoir levels (`IDAMALAYAR`, `IDUKKI`, `SABRIGRI`) and Grid-India all-India "
        "forecast error reports (`is_synthetic = 0`).",
        title="REAL public context datasets",
        icon=":material/verified:",
    )

    latest_hydro = data["hydro"].dropna(subset=["storage_pct_of_frl"]).iloc[-1]
    col_h, col_n = st.columns(2)
    with col_h.card(
        "Kerala hydro reservoir storage",
        icon=":material/water_drop:",
        caption=f"Latest ({latest_hydro['date']}): {latest_hydro['storage_pct_of_frl']:.1f}% of FRL ({latest_hydro['energy_now_mu']:.0f} MU)",
    ):
        st.echarts_chart(
            build_hydro_chart_option(data["hydro"]),
            height=340,
            alt="Kerala combined hydro reservoir storage percentage of full reservoir level from 2019 to 2026",
        )

    with col_n.card(
        "NLDC all-India forecast error",
        icon=":material/analytics:",
        caption="Kept separate by measure (switched peak → demand_met on 2026-01-14)",
    ) as card:
        measure = card.header_extras.segmented_control(
            "NLDC measure",
            options=["peak", "demand_met"],
            default="peak",
            required=True,
            key="nldc_measure",
            label_visibility="collapsed",
        )
        st.echarts_chart(
            build_nldc_error_option(data["nldc_err"], measure),
            height=340,
            alt=f"Grid-India all-India day-ahead and real-time forecast error percentage for {measure}",
        )

    exp = st.expander(f"Grid-India missing / failed days audit ({len(data['sw_failed'])} rows)", on_change="rerun")
    if exp.open:
        with exp:
            st.dataframe(
                data["sw_failed"],
                hide_index=True,
                alt="Audit log of missing and failed dates from Grid-India daily PSP intake",
            )

else:
    st.warning(
        "All feeder-level numbers and safe limits below are **SIMULATED (`is_synthetic = 1`, `params_assumed = 1`)** "
        "and kept strictly separate from statewide Kerala MW until real KSEB substation CSVs and written permission arrive. "
        "Fair weekly feeder cut scheduling (`src/schedule.py`) is archived / left for later per `PLAN.md`.",
        title="SIMULATED substation feeder prototype",
        icon=":material/science:",
    )

    feeders = sorted(data["feeder_preds"]["feeder_id"].unique().tolist())
    selected_feeder = st.segmented_control(
        "Select feeder",
        options=feeders,
        default=feeders[0],
        required=True,
        key="selected_feeder",
    )
    f_df = data["feeder_preds"][data["feeder_preds"]["feeder_id"] == selected_feeder].copy()
    safe_lim = float(f_df["safe_limit_mw"].iloc[0])
    crit_label = " (critical feeder)" if int(f_df["is_critical"].max()) == 1 else ""

    with st.card(
        f"{selected_feeder}{crit_label} — evening peak vs safe limit",
        icon=":material/warning:",
        caption=f"Placeholder safe limit: {safe_lim:.1f} MW | WARNING ≥ 90%, OVERLOAD ≥ 100% of safe limit",
    ):
        st.echarts_chart(
            build_feeder_chart_option(f_df, safe_lim),
            height=360,
            alt=f"Simulated evening peak forecast with P10 to P90 range for {selected_feeder} relative to placeholder {safe_lim:.1f} MW safe limit",
        )

    col_fm, col_fw = st.columns(2)
    with col_fm.card("Per-feeder forecast accuracy", icon=":material/compare:"):
        st.dataframe(
            data["feeder_metrics"],
            hide_index=True,
            column_config={
                "feeder_id": st.column_config.TextColumn("Feeder"),
                "is_critical": st.column_config.CheckboxColumn("Critical"),
                "model": st.column_config.TextColumn("Model"),
                "mae_mw": st.column_config.NumberColumn("MAE (MW)", format="%.3f"),
                "wape_pct": st.column_config.NumberColumn("WAPE (%)", format="%.2f%%"),
                "cal_cov_pct": st.column_config.NumberColumn("Cal cov (%)", format="%.1f%%"),
                "warning_days": st.column_config.NumberColumn("Warn", format="%d"),
                "overload_days": st.column_config.NumberColumn("Overload", format="%d"),
                "n_hours": None,
                "rmse_mw": None,
                "bias_mw": None,
                "is_synthetic": None,
                "params_assumed": None,
            },
            alt="Simulated per-feeder evening peak forecast accuracy and warning counts",
        )

    with col_fw.card("Top overload warning days (P90)", icon=":material/notifications_active:"):
        st.dataframe(
            data["feeder_warnings"].head(50),
            hide_index=True,
            column_config={
                "date": st.column_config.TextColumn("Date"),
                "feeder_id": st.column_config.TextColumn("Feeder"),
                "warning_level": st.column_config.TextColumn("Level"),
                "p90_cal": st.column_config.NumberColumn("P90 (MW)", format="%.2f"),
                "safe_limit_mw": st.column_config.NumberColumn("Limit (MW)", format="%.1f"),
                "utilization_p90_pct": st.column_config.NumberColumn("P90 / limit (%)", format="%.1f%%"),
                "is_critical": None,
                "evening_peak_mw": None,
                "same_day_last_week_mw": None,
                "p10_cal": None,
                "p50": None,
                "any_outage": None,
                "is_synthetic": None,
                "params_assumed": None,
            },
            alt="Top 50 simulated feeder overload warning and overload days ranked by P90 utilization",
        )
