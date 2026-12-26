"""LoadForecaster — Single-Substation Operations & Pre-Outage Alarm Console.

Oriented solely around ONE substation with:
  - Graphic single-line feeder status diagram (active / warning / overloading + safe transfers)
  - Hourly evening-peak alarm timeline (18:00-22:00)
  - Simultaneous (coincident) vs summed peak & diversity ratio
  - Ambient-adjusted dynamic transformer rating + electrical/thermal proxies (MVA, kV, oil °C)
  - 24h / 6h / 1h lead-time alert checkpoints
  - P90 vs P50 vs Sample (last week) efficiency comparison
  - Shift handover & alarm acknowledgement log (CSV)
  - Feeder-to-feeder safe transfer compatibility checker
  - Error trace, outage/fault classification log, and data-quality audit

Statewide Kerala scripts/data remain intact under data/processed/statewide/ and
are kept strictly separate from substation MW.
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
from substation_ops import (  # noqa: E402
    append_shift_log,
    build_hourly_evening_timeline,
    build_lead_time_alerts,
    build_safe_transfer_map,
    classify_outage_events,
    compute_coincident_peaks,
    compute_dynamic_safe_limit,
    compute_electrical_proxies,
    load_shift_log,
)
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
        "hourly_fcst": pd.read_csv(PROJECT_ROOT / paths["forecast_predictions_csv"]),
    }
    hourly_path = PROJECT_ROOT / paths["substation_hourly_csv"]
    data["hourly_sub"] = pd.read_csv(hourly_path) if hourly_path.exists() else pd.read_csv(
        PROJECT_ROOT / paths["synthetic_substation_csv"]
    )
    audit_path = PROJECT_ROOT / paths["substation_audit_csv"]
    data["feeder_audit"] = pd.read_csv(audit_path) if audit_path.exists() else pd.DataFrame()
    data["sub_daily"] = build_substation_daily_series(data["feeder_preds"])
    data["coincident"] = compute_coincident_peaks(data["hourly_sub"])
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


def _status_color(level: str) -> str:
    if level in ("OVERLOAD", "CRITICAL_OVERLOAD"):
        return "#c62828"
    if level == "WARNING":
        return "#ed6c02"
    return "#2e7d32"


def build_feeder_schematic_option(
    feeder_day_df: pd.DataFrame,
    transfer_df: pd.DataFrame,
    sub_p90_mw: float,
    dynamic_limit_mw: float,
    sub_alarm: str,
    warn_ratio: float,
) -> dict:
    """Native ECharts single-line substation schematic (bus -> 5 feeder lines + safe transfers)."""
    bus_name = "Substation Bus\n110/11 kV"
    sub_util = 100.0 * sub_p90_mw / dynamic_limit_mw if dynamic_limit_mw > 0 else 0.0
    nodes = [
        {
            "name": bus_name,
            "x": 300,
            "y": 170,
            "symbol": "roundRect",
            "symbolSize": [155, 58],
            "itemStyle": {"color": _status_color(sub_alarm), "borderWidth": 2, "borderColor": "#ffffff"},
            "label": {
                "show": True,
                "position": "inside",
                "color": "#ffffff",
                "fontWeight": "bold",
                "formatter": f"BUS ({sub_alarm.replace('_OVERLOAD', '')})\n{sub_p90_mw:.1f}/{dynamic_limit_mw:.1f} MW ({sub_util:.0f}%)",
            },
        }
    ]
    links = []

    positions = [
        (75, 45),
        (525, 45),
        (555, 175),
        (75, 295),
        (525, 295),
    ]
    sorted_df = feeder_day_df.sort_values("feeder_id").reset_index(drop=True)
    for i, row in sorted_df.iterrows():
        fid = str(row["feeder_id"])
        p90 = float(row["p90_cal"])
        lim = float(row["safe_limit_mw"])
        util = 100.0 * p90 / lim if lim > 0 else 0.0
        lvl = classify_overload(p90, lim, warn_ratio, 1.00)
        color = _status_color(lvl)
        crit_tag = " [CRIT]" if int(row["is_critical"]) == 1 else ""
        px, py = positions[i % len(positions)]
        short_lvl = "OVERLOAD" if lvl == "OVERLOAD" else ("WARN" if lvl == "WARNING" else "ACTIVE OK")
        width = 8 if lvl == "OVERLOAD" else (5 if lvl == "WARNING" else 3)

        nodes.append({
            "name": fid,
            "x": px,
            "y": py,
            "symbol": "rect",
            "symbolSize": [168, 50],
            "itemStyle": {"color": color, "borderColor": "#ffffff", "borderWidth": 1.5},
            "label": {
                "show": True,
                "position": "inside",
                "color": "#ffffff",
                "fontSize": 11,
                "formatter": f"{fid}{crit_tag}\n{short_lvl} · {p90:.2f}/{lim:.1f} MW ({util:.0f}%)",
            },
        })
        links.append({
            "source": bus_name,
            "target": fid,
            "lineStyle": {"color": color, "width": width, "type": "solid"},
            "label": {"show": True, "formatter": f"{p90:.2f} MW", "fontSize": 10},
        })

    # Dashed blue transfer hints between overloaded feeder and safe neighbor.
    for _, trow in transfer_df.iterrows():
        if trow["transfer_status"] in ("SAFE_TARGET", "PARTIAL") and trow["best_neighbor"]:
            links.append({
                "source": str(trow["source_feeder"]),
                "target": str(trow["best_neighbor"]),
                "lineStyle": {"color": "#1565c0", "width": 2.5, "type": "dashed", "curveness": 0.2},
                "label": {"show": True, "formatter": f"shift {trow['needed_transfer_mw']:.2f} MW", "fontSize": 10},
            })

    return {
        "tooltip": {"show": True, "formatter": "{b}"},
        "series": [
            {
                "type": "graph",
                "layout": "none",
                "roam": False,
                "data": nodes,
                "links": links,
                "edgeSymbol": ["none", "arrow"],
                "edgeSymbolSize": [4, 10],
            }
        ],
    }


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
                "name": "Actual summed peak",
                "showSymbol": False,
                "lineStyle": {"width": 1.8, "type": "dashed"},
                "encode": {"x": "date", "y": "sub_actual_mw"},
                "markLine": {
                    "symbol": "none",
                    "data": [
                        {"yAxis": supply_limit_mw, "label": {"formatter": f"Dynamic limit ({supply_limit_mw:.1f} MW)", "position": "insideEndTop"}},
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


def build_hourly_timeline_option(tl_df: pd.DataFrame, limit_mw: float, warn_ratio: float) -> dict:
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": tl_df[["hour_label", "q10_cal", "q50", "q90_cal", "net_load_mw"]]},
        "xAxis": {"type": "category", "name": "Hour (IST)"},
        "yAxis": {"type": "value", "name": "MW", "scale": True},
        "series": [
            {"type": "bar", "name": "P90 forecast", "encode": {"x": "hour_label", "y": "q90_cal"}},
            {"type": "line", "name": "P50 forecast", "encode": {"x": "hour_label", "y": "q50"}},
            {
                "type": "line",
                "name": "Actual load",
                "lineStyle": {"width": 2, "type": "dashed"},
                "encode": {"x": "hour_label", "y": "net_load_mw"},
                "markLine": {
                    "symbol": "none",
                    "data": [
                        {"yAxis": limit_mw, "label": {"formatter": f"Limit ({limit_mw:.1f} MW)"}},
                        {"yAxis": round(limit_mw * warn_ratio, 2), "label": {"formatter": f"Warn ({limit_mw * warn_ratio:.1f} MW)"}},
                    ],
                },
            },
        ],
    }


def build_efficiency_bar_option(comp_df: pd.DataFrame) -> dict:
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "dataset": {
            "source": comp_df[["strategy", "unplanned_shortage_mwh", "planned_battery_mwh", "over_committed_mwh"]]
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
ov_cfg = config["substation_overload"]
elec_cfg = ov_cfg["electrical"]
adjacency = ov_cfg["feeder_adjacency"]
shift_log_path = PROJECT_ROOT / config["paths"]["shift_handover_log_csv"]

DEFAULT_SUPPLY = float(config["grid"]["supply_limit_mw"])
DEFAULT_BAT = float(config["grid"]["battery_max_power_mw"])
DEFAULT_BUY = float(config["grid"]["max_purchase_mw"])
DEFAULT_WARN_PCT = int(float(ov_cfg["warning_threshold_ratio"]) * 100)


def reset_controls() -> None:
    st.session_state["sub_supply_limit"] = DEFAULT_SUPPLY
    st.session_state["sub_battery_mw"] = DEFAULT_BAT
    st.session_state["sub_purchase_mw"] = DEFAULT_BUY
    st.session_state["sub_warn_pct"] = DEFAULT_WARN_PCT
    st.session_state["use_dynamic_rating"] = True


# --- Header + Dynamic Honesty Status ---
is_syn = int(data["sub_daily"]["is_synthetic"].max()) == 1
is_assumed = int(data["sub_daily"]["params_assumed"].max()) == 1
load_label = "SIMULATED" if is_syn else "REAL"
rating_label = "PLACEHOLDER" if is_assumed else "REAL"

st.title("Substation Pre-Outage Alarm & Forecast Console", icon=":material/electric_bolt:", anchor=False)
if is_syn or is_assumed:
    st.warning(
        f"Loads: **{load_label}** (`is_synthetic = {int(is_syn)}`) | Ratings & electrical proxies: **{rating_label}** "
        f"(`params_assumed = {int(is_assumed)}`). Drop real KSEB feeder CSVs and `feeder_ratings.csv` into "
        "`data/raw/substation/` to auto-switch to REAL.",
        title=f"{load_label} single-substation mode",
        icon=":material/science:",
    )
else:
    st.success(
        "Running on **REAL KSEB substation logs** (`is_synthetic = 0`) and **REAL feeder ratings** (`params_assumed = 0`).",
        title="REAL single-substation operations mode",
        icon=":material/verified:",
    )

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Substation controls", anchor=False)
    supply_limit_mw = st.slider("Nameplate safe limit (MW)", 12.0, 26.0, DEFAULT_SUPPLY, 0.5, key="sub_supply_limit")
    use_dynamic = st.toggle(
        "Ambient-adjusted dynamic rating",
        value=True,
        key="use_dynamic_rating",
        help="Derates rating -1.5%/°C above 30°C and boosts +0.8%/°C below 30°C (simplified proxy).",
    )
    battery_max_mw = st.slider("Battery discharge cap (MW)", 0.0, 10.0, DEFAULT_BAT, 0.5, key="sub_battery_mw")
    max_purchase_mw = st.slider("Max short-term purchase (MW)", 0.0, 8.0, DEFAULT_BUY, 0.5, key="sub_purchase_mw")
    warn_pct = st.slider("Pre-outage alarm threshold (%)", 70, 98, DEFAULT_WARN_PCT, 1, key="sub_warn_pct")
    all_dates = data["sub_daily"]["date"].tolist()
    focus_date = st.selectbox("Focus evening date", options=all_dates, index=len(all_dates) - 1, key="focus_date")
    st.button("Reset defaults", icon=":material/restart_alt:", on_click=reset_controls, width="stretch")

warn_ratio = warn_pct / 100.0
coinc_df = data["coincident"]
c_row_match = coinc_df[coinc_df["date"] == focus_date]
ambient_temp = float(c_row_match["avg_evening_temp_c"].iloc[0]) if not c_row_match.empty else 30.0
prev_idx = max(0, all_dates.index(focus_date) - 1)
prev_date = all_dates[prev_idx]
p_row_match = coinc_df[coinc_df["date"] == prev_date]
prev_temp = float(p_row_match["avg_evening_temp_c"].iloc[0]) if not p_row_match.empty else ambient_temp

effective_limit_mw = (
    compute_dynamic_safe_limit(supply_limit_mw, ambient_temp, elec_cfg) if use_dynamic else supply_limit_mw
)

with st.skeleton(height=110):
    daily_all, comp_df = run_live_substation_plans(
        supply_limit_mw=effective_limit_mw,
        battery_max_mw=battery_max_mw,
        max_purchase_mw=max_purchase_mw,
        warn_ratio=warn_ratio,
    )

p90_daily = daily_all[daily_all["strategy"] == "p90_cal"].reset_index(drop=True)
p50_daily = daily_all[daily_all["strategy"] == "p50"].reset_index(drop=True)
lw_daily = daily_all[daily_all["strategy"] == "sample_last_week"].reset_index(drop=True)

focus_row = p90_daily[p90_daily["date"] == focus_date].iloc[0]
focus_feeders = data["feeder_preds"][data["feeder_preds"]["date"] == focus_date].copy()
focus_transfers = build_safe_transfer_map(focus_feeders, adjacency, warn_ratio)

# --- Navigation ---
section = st.segmented_control(
    "Console section",
    options=[
        "Alarm & live schematic",
        "P90 vs P50 vs Sample",
        "Action plan & handover",
        "Feeders & transfers",
        "Error trace & outages",
    ],
    default="Alarm & live schematic",
    required=True,
    key="console_section",
    label_visibility="collapsed",
)

if section == "Alarm & live schematic":
    alarm = str(focus_row["alarm_level"])
    if alarm == "CRITICAL_OVERLOAD":
        st.error(
            f"**{focus_date}:** P90 peak (`{focus_row['sub_p90_cal']:.2f} MW`) exceeds active limit "
            f"(`{effective_limit_mw:.1f} MW`). **Action:** {focus_row['recommended_action']}",
            title="CRITICAL PRE-OUTAGE ALARM",
            icon=":material/crisis_alert:",
        )
    elif alarm == "WARNING":
        st.warning(
            f"**{focus_date}:** P90 peak (`{focus_row['sub_p90_cal']:.2f} MW`) crossed {warn_pct}% of "
            f"`{effective_limit_mw:.1f} MW`. **Action:** {focus_row['recommended_action']}",
            title="PRE-OUTAGE WARNING",
            icon=":material/warning:",
        )
    else:
        st.success(
            f"**{focus_date}:** P90 peak (`{focus_row['sub_p90_cal']:.2f} MW`) is safely below {warn_pct}% of "
            f"`{effective_limit_mw:.1f} MW`.",
            title="NORMAL — NO ALARM",
            icon=":material/check_circle:",
        )

    elec = compute_electrical_proxies(float(focus_row["sub_p90_cal"]), effective_limit_mw, ambient_temp, elec_cfg)
    coinc_val = float(c_row_match["coincident_peak_mw"].iloc[0]) if not c_row_match.empty else float("nan")
    div_ratio = float(c_row_match["diversity_ratio"].iloc[0]) if not c_row_match.empty else float("nan")

    with st.container(horizontal=True):
        st.metric("Active limit (dynamic)", f"{effective_limit_mw:.2f} MW", delta=f"Nameplate {supply_limit_mw:.1f} MW @ {ambient_temp:.1f}°C", delta_color="off", border=True)
        st.metric("Apparent power (est.)", f"{elec['apparent_mva']:.1f} MVA", delta=f"PF {elec['power_factor']:.2f} | {elec['reactive_mvar']:.1f} MVAR", delta_color="off", border=True)
        st.metric("Top-oil temp (est.)", f"{elec['est_oil_temp_c']:.1f} °C", delta=f"{elec['thermal_status']} | {elec['est_bus_kv']:.2f} kV", delta_color="off", border=True)
        st.metric("Simultaneous peak", f"{coinc_val:.2f} MW", delta=f"Diversity {div_ratio:.3f} vs sum", delta_color="off", border=True)

    with st.card(
        f"Live feeder-line status schematic — {focus_date}",
        icon=":material/hub:",
        caption="Solid green = ACTIVE OK | Amber = WARNING (≥ warn %) | Red = OVERLOAD (≥ 100%) | Dashed blue = safe transfer",
    ):
        st.echarts_chart(
            build_feeder_schematic_option(
                focus_feeders, focus_transfers, float(focus_row["sub_p90_cal"]), effective_limit_mw, alarm, warn_ratio
            ),
            height=380,
            alt=f"Single-line substation feeder status schematic for {focus_date} showing active, warning, and overloading feeders and safe transfer links",
        )

    col_tl, col_lt = st.columns([3, 2])
    with col_tl.card("Hourly evening alarm timeline (18:00–22:00)", icon=":material/schedule:"):
        tl_df = build_hourly_evening_timeline(data["hourly_fcst"], focus_date, effective_limit_mw, warn_ratio)
        if tl_df.empty:
            st.info("No hourly timeline available for this date.")
        else:
            st.echarts_chart(
                build_hourly_timeline_option(tl_df, effective_limit_mw, warn_ratio),
                height=300,
                alt=f"Hourly evening alarm timeline from 18:00 to 22:00 on {focus_date} against safe limit",
            )

    with col_lt.card(
        "Lead-time checkpoints (24h / 6h / 1h)",
        icon=":material/update:",
        caption=f"Simulated weather revision ({prev_temp:.1f}°C → {ambient_temp:.1f}°C)",
    ):
        lt_df = build_lead_time_alerts(float(focus_row["sub_p90_cal"]), effective_limit_mw, ambient_temp, prev_temp, warn_ratio)
        st.dataframe(lt_df, hide_index=True, alt="Lead-time checkpoint alerts for 24h, 6h, and 1h before evening peak")

    with st.card(
        "Substation evening-peak forecast (summed vs simultaneous)",
        icon=":material/monitoring:",
        caption="Sum of feeder peaks gives a conservative upper bound; coincident peak avoids false alarms",
    ):
        st.echarts_chart(
            build_sub_fan_option(data["sub_daily"], effective_limit_mw, warn_ratio),
            height=330,
            alt="Substation daily evening peak forecast with P10 to P90 range against actual load and dynamic safe limit",
        )

elif section == "P90 vs P50 vs Sample":
    st.info(
        "**P90** minimizes surprise unplanned shortages; **P50** minimizes average MW error and wasted backup; "
        "**Sample (last week)** is the simple baseline. All values react live to sidebar sliders.",
        title="Efficiency comparison: P90 vs P50 vs Sample",
        icon=":material/compare:",
    )
    with st.card("Shortage, battery use & over-committed reserve (MWh)", icon=":material/bar_chart:"):
        st.echarts_chart(
            build_efficiency_bar_option(comp_df),
            height=350,
            alt="Grouped bar comparison of unplanned shortage, battery used, and over-committed MWh for sample, P50, and P90",
        )
    with st.card("Full efficiency scorecard", icon=":material/table_chart:"):
        st.dataframe(
            comp_df,
            hide_index=True,
            column_config={
                "is_synthetic": None,
                "params_assumed": None,
                "planned_cost_inr": st.column_config.NumberColumn("Planned (₹)", format="%,.0f"),
                "unplanned_penalty_inr": st.column_config.NumberColumn("Penalty (₹)", format="%,.0f"),
                "total_cost_inr": st.column_config.NumberColumn("Total est. (₹)", format="%,.0f"),
            },
            alt="Substation efficiency comparison scorecard for sample last week, P50, and P90",
        )

elif section == "Action plan & handover":
    alarm_filter = st.segmented_control(
        "Filter by alarm level",
        options=["All", "CRITICAL_OVERLOAD", "WARNING", "NORMAL"],
        default="All",
        required=True,
        key="action_alarm_filter",
    )
    act_df = p90_daily if alarm_filter == "All" else p90_daily[p90_daily["alarm_level"] == alarm_filter]

    with st.card("Day-ahead shift brief (P90 plan)", icon=":material/checklist:") as acard:
        acard.header_extras.download_button(
            "Download shift brief CSV",
            data=act_df.to_csv(index=False).encode("utf-8"),
            file_name="substation_shift_brief.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.dataframe(
            act_df[
                ["date", "alarm_level", "sub_p90_cal", "planned_battery_mw", "planned_purchase_mw", "announced_cut_mw", "recommended_action"]
            ],
            hide_index=True,
            alt="Substation day-ahead operator action plan with alarm levels and plain-English guidance",
        )

    with st.card("Shift handover & alarm acknowledgement log", icon=":material/assignment_turned_in:"):
        with st.form("shift_handover_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            shift_val = c1.selectbox("Shift", ["Morning (06–14)", "Afternoon (14–22)", "Night (22–06)"])
            operator_val = c2.text_input("Operator name", placeholder="e.g., AE Nair")
            ack_val = c3.checkbox("Alarm acknowledged for focus date", value=True)
            note_val = st.text_input("Handover note", placeholder="e.g., Battery pre-charged to 95%, informed section officer.")
            submitted = st.form_submit_button("Save handover entry", icon=":material/save:")
            if submitted:
                append_shift_log(shift_log_path, focus_date, shift_val, operator_val, str(focus_row["alarm_level"]), ack_val, note_val)
                st.success(f"Saved handover acknowledgement for {focus_date}.")

        log_df = load_shift_log(shift_log_path)
        if log_df.empty:
            st.info("No shift handover entries logged yet.")
        else:
            st.dataframe(log_df, hide_index=True, alt="Persistent shift handover and alarm acknowledgement log")

elif section == "Feeders & transfers":
    with st.card(
        f"Feeder-to-feeder safe transfer check — {focus_date}",
        icon=":material/swap_horiz:",
        caption="Recommends only adjacent neighbors with spare P90 room below their warning limit",
    ):
        st.dataframe(focus_transfers, hide_index=True, alt="Adjacent feeder safe load-transfer compatibility check")

    feeders = sorted(data["feeder_preds"]["feeder_id"].unique().tolist())
    selected_feeder = st.segmented_control("Select feeder", options=feeders, default=feeders[0], required=True, key="selected_feeder")
    f_raw = data["feeder_preds"][data["feeder_preds"]["feeder_id"] == selected_feeder].copy()
    default_lim = float(f_raw["safe_limit_mw"].iloc[0])
    safe_lim = st.slider(
        f"What-if safe limit for {selected_feeder} (MW)",
        round(max(0.5, default_lim * 0.5), 1),
        round(default_lim * 1.5, 1),
        default_lim,
        0.1,
        key=f"safe_lim_{selected_feeder}",
    )

    live_margins = [compute_engineering_margins(float(v), safe_lim, warn_ratio) for v in f_raw["p90_cal"]]
    f_df = f_raw.copy()
    f_df["safe_limit_mw"] = safe_lim
    f_df["utilization_p90_pct"] = (100.0 * f_df["p90_cal"] / safe_lim).round(1)
    f_df["headroom_p90_mw"] = [m[0] for m in live_margins]
    f_df["recommended_transfer_mw"] = [m[1] for m in live_margins]
    f_df["warning_level"] = [classify_overload(float(v), safe_lim, warn_ratio, 1.00) for v in f_df["p90_cal"]]

    with st.card(f"{selected_feeder} — evening peak vs safe limit", icon=":material/cable:") as fcard:
        fcard.header_extras.download_button(
            "Download feeder brief CSV",
            data=f_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_feeder}_overload_brief.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.echarts_chart(
            build_feeder_chart_option(f_df, safe_lim),
            height=340,
            alt=f"Evening peak forecast with P10 to P90 range for {selected_feeder} against {safe_lim:.1f} MW safe limit",
        )

    st.dataframe(data["feeder_metrics"], hide_index=True, alt="Per-feeder accuracy metrics comparing last week and LightGBM")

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

    with st.card("Forecast error trace (pred − actual MW)", icon=":material/troubleshoot:"):
        st.echarts_chart(
            build_error_trace_option(trace_df),
            height=330,
            alt="Daily residual error trace comparing P50 forecast error and sample last week error in MW",
        )

    with st.card("Worst-miss days to investigate", icon=":material/bug_report:"):
        worst = trace_df.sort_values("abs_err_p50", ascending=False).head(15)
        st.dataframe(
            worst[["date", "actual_mw", "p50_mw", "sample_mw", "err_p50_mw", "err_sample_mw", "diagnosis"]],
            hide_index=True,
            alt="Top 15 largest substation forecast errors with diagnostic hints",
        )

    with st.card(
        "Outage / fault classification log",
        icon=":material/report_problem:",
        caption="Probable class tagged from load/hour only — never invents unlogged field causes",
    ):
        outages_df = classify_outage_events(data["hourly_sub"], ov_cfg["safe_limits_mw"])
        if outages_df.empty:
            st.success("No outage events logged in the current dataset.")
        else:
            st.dataframe(outages_df, hide_index=True, alt="Classified substation outage and trip history log")

    if not data["feeder_audit"].empty:
        aud_exp = st.expander("Substation data-quality audit (missing hours, outages, outliers)", on_change="rerun")
        if aud_exp.open:
            with aud_exp:
                st.dataframe(data["feeder_audit"], hide_index=True, alt="Data quality audit per feeder covering missing hours, outages, and outliers")
