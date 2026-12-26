"""LoadForecaster — Single-Substation Operations & Pre-Outage Alarm Console.

Oriented solely around ONE substation (5 feeders, transformer ceiling, battery,
short-term purchase, and pre-outage alarms). Automatically flips banners from
SIMULATED -> REAL when real KSEB CSVs (data/raw/substation/) and feeder ratings
(data/raw/substation/feeder_ratings.csv) are ingested.

Statewide Kerala scripts/data remain intact in the repo under
data/processed/statewide/ and are intentionally kept separate from substation MW.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import streamlit as st
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from feeder_forecast import classify_overload, compute_engineering_margins  # noqa: E402
from substation_plan import (  # noqa: E402
    STRATEGIES,
    build_substation_daily_series,
    evaluate_substation_strategy,
)

CONFIG_PATH = PROJECT_ROOT / "config.yaml"

st.set_page_config(
    page_title="LoadForecaster — Substation pre-outage alarm console",
    page_icon=":material/electric_bolt:",
    layout="wide",
)


@st.cache_data(ttl="15m")
def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


@st.cache_data(ttl="15m")
def load_substation_data(paths: dict) -> dict[str, pd.DataFrame]:
    data = {
        "feeder_preds": pd.read_csv(PROJECT_ROOT / paths["substation_feeder_preds_csv"]),
        "feeder_metrics": pd.read_csv(PROJECT_ROOT / paths["substation_feeder_metrics_csv"]),
        "feeder_warnings": pd.read_csv(PROJECT_ROOT / paths["substation_overload_warnings_csv"]),
    }
    audit_path = PROJECT_ROOT / paths["substation_audit_csv"]
    data["feeder_audit"] = pd.read_csv(audit_path) if audit_path.exists() else pd.DataFrame()
    data["sub_daily"] = build_substation_daily_series(data["feeder_preds"])
    return data


@st.cache_data(ttl="15m")
def run_live_substation_plans(
    supply_limit_mw: float,
    battery_max_mw: float,
    max_purchase_mw: float,
    warn_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_config()
    data = load_substation_data(cfg["paths"])

    grid_cfg = dict(cfg["grid"])
    grid_cfg["supply_limit_mw"] = float(supply_limit_mw)
    grid_cfg["battery_max_power_mw"] = float(battery_max_mw)
    grid_cfg["max_purchase_mw"] = float(max_purchase_mw)
    peak_hours = float(cfg["peak_hours"]["end"] - cfg["peak_hours"]["start"] + 1)

    daily_frames = []
    summaries = []
    for name, col in STRATEGIES:
        d_df, s = evaluate_substation_strategy(
            daily_df=data["sub_daily"],
            strategy_name=name,
            forecast_col=col,
            grid_cfg=grid_cfg,
            costs_cfg=cfg["costs"],
            peak_hours=peak_hours,
            warn_ratio=warn_ratio,
        )
        daily_frames.append(d_df)
        summaries.append(s)
    return pd.concat(daily_frames, ignore_index=True), pd.DataFrame(summaries)


def build_sub_fan_option(df: pd.DataFrame, supply_limit_mw: float, warn_ratio: float) -> dict:
    plot_df = df.copy()
    plot_df["band_width"] = (plot_df["sub_p90_cal"] - plot_df["sub_p10_cal"]).clip(lower=0.0).round(3)
    warn_mw = round(supply_limit_mw * warn_ratio, 2)

    band_base = {
        "type": "line",
        "name": "P10–P90 risk range",
        "stack": "sband",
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
                ["date", "sub_p10_cal", "band_width", "sub_p50", "sub_p90_cal", "sub_actual_mw", "sub_sample_lw_mw"]
            ]
        },
        "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}},
        "yAxis": {"type": "value", "name": "MW", "scale": True},
        "dataZoom": [{"type": "inside"}, {"type": "slider"}],
        "series": [
            {**band_base, "encode": {"x": "date", "y": "sub_p10_cal"}},
            {**band_base, "encode": {"x": "date", "y": "band_width"}, "areaStyle": {"opacity": 0.2}},
            {
                "type": "line",
                "name": "Forecast (P50)",
                "showSymbol": False,
                "encode": {"x": "date", "y": "sub_p50", "tooltip": ["sub_p90_cal", "sub_p50", "sub_p10_cal"]},
            },
            {
                "type": "line",
                "name": "Actual peak",
                "showSymbol": False,
                "lineStyle": {"width": 1.8, "type": "dashed"},
                "encode": {"x": "date", "y": "sub_actual_mw"},
                "markLine": {
                    "symbol": "none",
                    "data": [
                        {"yAxis": supply_limit_mw, "label": {"formatter": f"Critical limit ({supply_limit_mw:.1f} MW)", "position": "insideEndTop"}},
                        {"yAxis": warn_mw, "label": {"formatter": f"Warn ({warn_mw:.1f} MW)", "position": "insideEndBottom"}},
                    ],
                },
            },
            {
                "type": "line",
                "name": "Sample (last week)",
                "showSymbol": False,
                "lineStyle": {"width": 1.0, "type": "dotted"},
                "encode": {"x": "date", "y": "sub_sample_lw_mw"},
            },
        ],
    }


def build_efficiency_bar_option(comp_df: pd.DataFrame) -> dict:
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "dataset": {
            "source": comp_df[
                ["strategy", "unplanned_shortage_mwh", "planned_battery_mwh", "over_committed_mwh"]
            ]
        },
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "name": "MWh"},
        "series": [
            {"type": "bar", "name": "Unplanned shortage (MWh)", "encode": {"x": "strategy", "y": "unplanned_shortage_mwh"}},
            {"type": "bar", "name": "Battery used (MWh)", "encode": {"x": "strategy", "y": "planned_battery_mwh"}},
            {"type": "bar", "name": "Over-committed (MWh)", "encode": {"x": "strategy", "y": "over_committed_mwh"}},
        ],
    }


def build_error_trace_option(trace_df: pd.DataFrame) -> dict:
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": trace_df[["date", "err_p50_mw", "err_sample_mw"]]},
        "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}},
        "yAxis": {"type": "value", "name": "Error (pred - actual MW)"},
        "dataZoom": [{"type": "inside"}, {"type": "slider"}],
        "series": [
            {
                "type": "line",
                "name": "P50 error (MW)",
                "showSymbol": False,
                "encode": {"x": "date", "y": "err_p50_mw"},
                "markLine": {"symbol": "none", "data": [{"yAxis": 0}]},
            },
            {
                "type": "line",
                "name": "Sample last-week error (MW)",
                "showSymbol": False,
                "lineStyle": {"width": 1.3, "type": "dashed"},
                "encode": {"x": "date", "y": "err_sample_mw"},
            },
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
        "dataset": {"source": plot_df[["date", "p10_cal", "band_width", "p50", "p90_cal", "evening_peak_mw"]]},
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
                "name": "Evening peak",
                "showSymbol": False,
                "lineStyle": {"width": 1.8, "type": "dashed"},
                "encode": {"x": "date", "y": "evening_peak_mw"},
                "markLine": {
                    "symbol": "none",
                    "label": {"formatter": f"Safe limit ({safe_limit_mw:.1f} MW)", "position": "insideEndTop"},
                    "data": [{"yAxis": safe_limit_mw}],
                },
            },
        ],
    }


# --- Load data & defaults ---
config = load_config()
data = load_substation_data(config["paths"])

DEFAULT_SUPPLY = float(config["grid"]["supply_limit_mw"])
DEFAULT_BAT = float(config["grid"]["battery_max_power_mw"])
DEFAULT_BUY = float(config["grid"]["max_purchase_mw"])
DEFAULT_WARN_PCT = int(float(config["substation_overload"]["warning_threshold_ratio"]) * 100)


def reset_controls() -> None:
    st.session_state["sub_supply_limit"] = DEFAULT_SUPPLY
    st.session_state["sub_battery_mw"] = DEFAULT_BAT
    st.session_state["sub_purchase_mw"] = DEFAULT_BUY
    st.session_state["sub_warn_pct"] = DEFAULT_WARN_PCT


# --- Header + Dynamic Honesty Status ---
is_syn = int(data["sub_daily"]["is_synthetic"].max()) == 1
is_assumed = int(data["sub_daily"]["params_assumed"].max()) == 1
load_label = "SIMULATED" if is_syn else "REAL"
rating_label = "PLACEHOLDER" if is_assumed else "REAL"

st.title("Substation Pre-Outage Alarm & Forecast Console", icon=":material/electric_bolt:", anchor=False)
if is_syn or is_assumed:
    st.warning(
        f"Loads: **{load_label}** (`is_synthetic = {int(is_syn)}`) | Ratings & prices: **{rating_label}** "
        f"(`params_assumed = {int(is_assumed)}`). Drop real KSEB feeder CSVs and `feeder_ratings.csv` into "
        "`data/raw/substation/` and run `ingest_substation.py` → `feeder_forecast.py` → `substation_plan.py` "
        "to switch automatically to REAL.",
        title=f"{load_label} single-substation mode",
        icon=":material/science:",
    )
else:
    st.success(
        "Running on **REAL KSEB substation logs** (`is_synthetic = 0`) and **REAL feeder ratings** (`params_assumed = 0`).",
        title="REAL single-substation operations mode",
        icon=":material/verified:",
    )

# --- Sidebar: Substation Control-Room Levers ---
with st.sidebar:
    st.header("Substation controls", anchor=False)
    supply_limit_mw = st.slider(
        "Transformer safe limit (MW)",
        min_value=12.0,
        max_value=26.0,
        value=DEFAULT_SUPPLY,
        step=0.5,
        key="sub_supply_limit",
        help="Substation-wide safe evening-peak ceiling before backup/purchase is required.",
    )
    battery_max_mw = st.slider(
        "Battery discharge cap (MW)",
        min_value=0.0,
        max_value=10.0,
        value=DEFAULT_BAT,
        step=0.5,
        key="sub_battery_mw",
    )
    max_purchase_mw = st.slider(
        "Max short-term purchase (MW)",
        min_value=0.0,
        max_value=8.0,
        value=DEFAULT_BUY,
        step=0.5,
        key="sub_purchase_mw",
    )
    warn_pct = st.slider(
        "Pre-outage alarm threshold (%)",
        min_value=70,
        max_value=98,
        value=DEFAULT_WARN_PCT,
        step=1,
        key="sub_warn_pct",
    )
    st.button(
        "Reset substation defaults",
        icon=":material/restart_alt:",
        on_click=reset_controls,
        width="stretch",
    )

warn_ratio = warn_pct / 100.0
with st.skeleton(height=120):
    daily_all, comp_df = run_live_substation_plans(
        supply_limit_mw=supply_limit_mw,
        battery_max_mw=battery_max_mw,
        max_purchase_mw=max_purchase_mw,
        warn_ratio=warn_ratio,
    )

p90_daily = daily_all[daily_all["strategy"] == "p90_cal"].reset_index(drop=True)
p50_daily = daily_all[daily_all["strategy"] == "p50"].reset_index(drop=True)
lw_daily = daily_all[daily_all["strategy"] == "sample_last_week"].reset_index(drop=True)

# --- Top Navigation ---
section = st.segmented_control(
    "Console section",
    options=[
        "Pre-outage alarm & forecast",
        "P90 vs P50 vs Sample",
        "Operator action plan",
        "Feeders & transfers",
        "Error trace & data audit",
    ],
    default="Pre-outage alarm & forecast",
    required=True,
    key="console_section",
    label_visibility="collapsed",
)

if section == "Pre-outage alarm & forecast":
    # Pick focus evening (defaults to latest forecasted day).
    all_dates = p90_daily["date"].tolist()
    focus_date = st.selectbox("Inspect evening forecast date", options=all_dates, index=len(all_dates) - 1, key="focus_date")
    focus_row = p90_daily[p90_daily["date"] == focus_date].iloc[0]
    alarm = str(focus_row["alarm_level"])

    if alarm == "CRITICAL_OVERLOAD":
        st.error(
            f"**{focus_date}:** Conservative P90 peak (`{focus_row['sub_p90_cal']:.2f} MW`) exceeds transformer safe limit "
            f"(`{supply_limit_mw:.1f} MW`). **Action:** {focus_row['recommended_action']}",
            title="CRITICAL PRE-OUTAGE ALARM",
            icon=":material/crisis_alert:",
        )
    elif alarm == "WARNING":
        st.warning(
            f"**{focus_date}:** P90 peak (`{focus_row['sub_p90_cal']:.2f} MW`) crossed the {warn_pct}% warning level. "
            f"**Action:** {focus_row['recommended_action']}",
            title="PRE-OUTAGE WARNING",
            icon=":material/warning:",
        )
    else:
        st.success(
            f"**{focus_date}:** P90 peak (`{focus_row['sub_p90_cal']:.2f} MW`) is safely below {warn_pct}% of "
            f"`{supply_limit_mw:.1f} MW`. **Action:** {focus_row['recommended_action']}",
            title="NORMAL — NO ALARM",
            icon=":material/check_circle:",
        )

    c_p90 = comp_df[comp_df["strategy"] == "p90_cal"].iloc[0]
    c_p50 = comp_df[comp_df["strategy"] == "p50"].iloc[0]
    c_lw = comp_df[comp_df["strategy"] == "sample_last_week"].iloc[0]
    crit_days = int((p90_daily["alarm_level"] == "CRITICAL_OVERLOAD").sum())
    warn_days = int((p90_daily["alarm_level"] == "WARNING").sum())
    mae_delta_pct = (c_p50["mae_mw"] - c_lw["mae_mw"]) / c_lw["mae_mw"] * 100.0

    with st.container(horizontal=True):
        st.metric("Focus P90 peak", f"{focus_row['sub_p90_cal']:.2f} MW", delta=f"Limit {supply_limit_mw:.1f} MW", delta_color="off", border=True)
        st.metric("Critical / warning days", f"{crit_days} / {warn_days}", delta=f"Warn ≥ {warn_pct}%", delta_color="off", border=True)
        st.metric("P50 MAE vs Sample", f"{c_p50['mae_mw']:.3f} MW", delta=f"{mae_delta_pct:+.1f}% vs last week", delta_color="inverse", border=True)
        st.metric("P90 unplanned days", f"{int(c_p90['days_unplanned_shortage'])} / {int(c_p90['days'])}", delta=f"vs {int(c_lw['days_unplanned_shortage'])} sample", delta_color="off", border=True)

    with st.card(
        "Substation evening-peak forecast vs safe limit",
        icon=":material/monitoring:",
        caption="Coincident upper sum of feeder peaks (conservative safety margin)",
    ):
        st.echarts_chart(
            build_sub_fan_option(data["sub_daily"], supply_limit_mw, warn_ratio),
            height=400,
            alt="Substation daily evening peak forecast with P10 to P90 risk band against actual load, sample last week, and transformer limit",
        )

elif section == "P90 vs P50 vs Sample":
    st.info(
        "Honest trade-off: **P90** minimizes surprise unplanned outages (higher backup reserve); "
        "**P50** gives the lowest point error and least wasted reserve; **Sample (`last week`)** is the simple baseline. "
        "Adjust sidebar sliders to see how each strategy reacts.",
        title="Efficiency comparison: P90 vs P50 vs Sample (same day last week)",
        icon=":material/compare:",
    )

    with st.card(
        "Shortage, battery use & over-committed backup (MWh)",
        icon=":material/bar_chart:",
        caption=f"Limit {supply_limit_mw:.1f} MW | Battery {battery_max_mw:.1f} MW | Purchase {max_purchase_mw:.1f} MW",
    ):
        st.echarts_chart(
            build_efficiency_bar_option(comp_df),
            height=360,
            alt="Grouped bar comparison of unplanned shortage, battery used, and over-committed reserve MWh for sample last week, P50, and P90",
        )

    with st.card("Full efficiency scorecard", icon=":material/table_chart:"):
        st.dataframe(
            comp_df,
            hide_index=True,
            column_config={
                "strategy": st.column_config.TextColumn("Strategy"),
                "days": st.column_config.NumberColumn("Days", format="%d"),
                "mae_mw": st.column_config.NumberColumn("MAE (MW)", format="%.3f"),
                "rmse_mw": st.column_config.NumberColumn("RMSE (MW)", format="%.3f"),
                "bias_mw": st.column_config.NumberColumn("Bias (MW)", format="%+.3f"),
                "wape_pct": st.column_config.NumberColumn("WAPE (%)", format="%.2f%%"),
                "days_actual_over_limit": st.column_config.NumberColumn("Days > limit", format="%d"),
                "days_unplanned_shortage": st.column_config.NumberColumn("Unplanned days", format="%d"),
                "days_announced_cut": st.column_config.NumberColumn("Announced days", format="%d"),
                "planned_battery_mwh": st.column_config.NumberColumn("Battery (MWh)", format="%.1f"),
                "planned_purchase_mwh": st.column_config.NumberColumn("Purchase (MWh)", format="%.1f"),
                "announced_cut_mwh": st.column_config.NumberColumn("Announced (MWh)", format="%.1f"),
                "unplanned_shortage_mwh": st.column_config.NumberColumn("Unplanned (MWh)", format="%.1f"),
                "over_committed_mwh": st.column_config.NumberColumn("Over-committed (MWh)", format="%.1f"),
                "planned_cost_inr": st.column_config.NumberColumn("Planned (₹)", format="%,.0f"),
                "unplanned_penalty_inr": st.column_config.NumberColumn("Penalty (₹)", format="%,.0f"),
                "total_cost_inr": st.column_config.NumberColumn("Total est. (₹)", format="%,.0f"),
                "is_synthetic": None,
                "params_assumed": None,
            },
            alt="Substation efficiency comparison table across sample last week, P50, and P90 planning strategies",
        )

elif section == "Operator action plan":
    alarm_filter = st.segmented_control(
        "Filter by alarm level",
        options=["All", "CRITICAL_OVERLOAD", "WARNING", "NORMAL"],
        default="All",
        required=True,
        key="action_alarm_filter",
    )
    act_df = p90_daily if alarm_filter == "All" else p90_daily[p90_daily["alarm_level"] == alarm_filter]

    with st.card(
        "Day-ahead shift brief (P90 conservative plan)",
        icon=":material/checklist:",
        caption=f"{len(act_df)} days shown | Always protect critical feeders (e.g., F1_Hospital)",
    ) as acard:
        acard.header_extras.download_button(
            "Download shift brief CSV",
            data=act_df.to_csv(index=False).encode("utf-8"),
            file_name="substation_shift_brief.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.dataframe(
            act_df[
                [
                    "date",
                    "alarm_level",
                    "sub_p90_cal",
                    "sub_actual_mw",
                    "planned_battery_mw",
                    "planned_purchase_mw",
                    "announced_cut_mw",
                    "unplanned_shortage_mw",
                    "recommended_action",
                ]
            ],
            hide_index=True,
            column_config={
                "date": st.column_config.TextColumn("Date"),
                "alarm_level": st.column_config.TextColumn("Alarm"),
                "sub_p90_cal": st.column_config.NumberColumn("P90 (MW)", format="%.2f"),
                "sub_actual_mw": st.column_config.NumberColumn("Actual (MW)", format="%.2f"),
                "planned_battery_mw": st.column_config.NumberColumn("Battery (MW)", format="%.2f"),
                "planned_purchase_mw": st.column_config.NumberColumn("Purchase (MW)", format="%.2f"),
                "announced_cut_mw": st.column_config.NumberColumn("Announced cut (MW)", format="%.2f"),
                "unplanned_shortage_mw": st.column_config.NumberColumn("Unplanned gap (MW)", format="%.2f"),
                "recommended_action": st.column_config.TextColumn("Operator assistance", width="large"),
            },
            alt="Substation operator action plan with alarm levels, battery and purchase targets, and plain-English guidance",
        )

elif section == "Feeders & transfers":
    feeders = sorted(data["feeder_preds"]["feeder_id"].unique().tolist())
    selected_feeder = st.segmented_control(
        "Select feeder",
        options=feeders,
        default=feeders[0],
        required=True,
        key="selected_feeder",
    )
    f_raw = data["feeder_preds"][data["feeder_preds"]["feeder_id"] == selected_feeder].copy()
    default_lim = float(f_raw["safe_limit_mw"].iloc[0])
    crit_label = " (critical feeder — never cut)" if int(f_raw["is_critical"].max()) == 1 else ""

    safe_lim = st.slider(
        f"What-if feeder safe limit for {selected_feeder} (MW)",
        min_value=round(max(0.5, default_lim * 0.5), 1),
        max_value=round(default_lim * 1.5, 1),
        value=default_lim,
        step=0.1,
        key=f"safe_lim_{selected_feeder}",
    )

    crit_ratio = float(config["substation_overload"]["critical_threshold_ratio"])
    live_margins = [compute_engineering_margins(float(v), safe_lim, warn_ratio) for v in f_raw["p90_cal"]]
    f_df = f_raw.copy()
    f_df["safe_limit_mw"] = safe_lim
    f_df["utilization_p90_pct"] = (100.0 * f_df["p90_cal"] / safe_lim).round(1)
    f_df["headroom_p90_mw"] = [m[0] for m in live_margins]
    f_df["recommended_transfer_mw"] = [m[1] for m in live_margins]
    f_df["warning_level"] = [
        classify_overload(float(v), safe_lim, warn_ratio, crit_ratio) for v in f_df["p90_cal"]
    ]

    with st.container(horizontal=True):
        st.metric("Max P90 peak", f"{f_df['p90_cal'].max():.2f} MW", delta=f"Limit {safe_lim:.1f} MW", delta_color="off", border=True)
        st.metric("Min P90 headroom", f"{f_df['headroom_p90_mw'].min():+.2f} MW", delta="Negative = overload", delta_color="off", border=True)
        st.metric("Warning / overload days", f"{int((f_df['warning_level'] == 'WARNING').sum())} / {int((f_df['warning_level'] == 'OVERLOAD').sum())}", delta=f"Warn ≥ {warn_pct}%", delta_color="off", border=True)
        st.metric("Peak transfer needed", f"{f_df['recommended_transfer_mw'].max():.2f} MW", delta="Shift to stay safe", delta_color="off", border=True)

    with st.card(
        f"{selected_feeder}{crit_label}",
        icon=":material/cable:",
        caption=f"Active rating: {safe_lim:.1f} MW ({f_df['rating_source'].iloc[0]})",
    ) as fcard:
        fcard.header_extras.download_button(
            "Download feeder brief CSV",
            data=f_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_feeder}_overload_brief.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.echarts_chart(
            build_feeder_chart_option(f_df, safe_lim),
            height=350,
            alt=f"Evening peak forecast with P10 to P90 range for {selected_feeder} relative to {safe_lim:.1f} MW safe limit",
        )

    col_fm, col_fw = st.columns(2)
    with col_fm.card("Per-feeder forecast accuracy", icon=":material/compare:"):
        st.dataframe(data["feeder_metrics"], hide_index=True, alt="Per-feeder accuracy metrics comparing last week and LightGBM")
    with col_fw.card(f"Active overload warnings — {selected_feeder}", icon=":material/notifications_active:"):
        sel_warns = f_df[f_df["warning_level"].isin(["WARNING", "OVERLOAD"])].sort_values(
            ["utilization_p90_pct", "date"], ascending=[False, True]
        )
        if sel_warns.empty:
            st.success("No warning or overload days at current safe limit.")
        else:
            st.dataframe(
                sel_warns[["date", "warning_level", "p90_cal", "utilization_p90_pct", "headroom_p90_mw", "recommended_transfer_mw"]],
                hide_index=True,
                alt=f"Active overload warnings and recommended load transfer MW for {selected_feeder}",
            )

else:
    trace_df = pd.DataFrame({
        "date": p50_daily["date"].to_numpy(),
        "actual_mw": p50_daily["sub_actual_mw"].to_numpy(),
        "p50_mw": p50_daily["sub_p50"].to_numpy(),
        "sample_mw": lw_daily["forecast_mw"].to_numpy(),
        "err_p50_mw": p50_daily["error_mw"].to_numpy(),
        "err_sample_mw": lw_daily["error_mw"].to_numpy(),
        "any_outage": p50_daily["any_outage"].to_numpy(),
    })
    trace_df["abs_err_p50"] = trace_df["err_p50_mw"].abs().round(3)
    trace_df["diagnosis"] = np.where(
        trace_df["any_outage"] == 1,
        "Outage day — inspect meter/trip log",
        np.where(trace_df["err_p50_mw"] < 0, "Under-forecast (shortage risk)", "Over-forecast (safe side)"),
    )

    with st.card(
        "Forecast error trace over time (pred − actual MW)",
        icon=":material/troubleshoot:",
        caption="Below zero = under-forecast (risk of surprise deficit); above zero = over-forecast (safe side)",
    ):
        st.echarts_chart(
            build_error_trace_option(trace_df),
            height=360,
            alt="Daily residual error trace comparing P50 forecast error and sample last week error in MW",
        )

    with st.card(
        "Worst-miss days to investigate",
        icon=":material/bug_report:",
        caption="Sorted by largest absolute P50 miss (MW)",
    ):
        worst = trace_df.sort_values("abs_err_p50", ascending=False).head(15)
        st.dataframe(
            worst[["date", "actual_mw", "p50_mw", "sample_mw", "err_p50_mw", "err_sample_mw", "diagnosis"]],
            hide_index=True,
            column_config={
                "date": st.column_config.TextColumn("Date"),
                "actual_mw": st.column_config.NumberColumn("Actual (MW)", format="%.2f"),
                "p50_mw": st.column_config.NumberColumn("P50 (MW)", format="%.2f"),
                "sample_mw": st.column_config.NumberColumn("Sample (MW)", format="%.2f"),
                "err_p50_mw": st.column_config.NumberColumn("P50 err (MW)", format="%+.2f"),
                "err_sample_mw": st.column_config.NumberColumn("Sample err (MW)", format="%+.2f"),
                "diagnosis": st.column_config.TextColumn("Hint"),
            },
            alt="Top 15 largest substation forecast errors with diagnostic hints",
        )

    if not data["feeder_audit"].empty:
        aud_exp = st.expander("Substation data-quality audit (missing hours, outages, outliers)", on_change="rerun")
        if aud_exp.open:
            with aud_exp:
                st.dataframe(
                    data["feeder_audit"],
                    hide_index=True,
                    alt="Data quality audit per feeder covering missing hours, suspected outages, and outliers",
                )
