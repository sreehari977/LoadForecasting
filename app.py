"""LoadForecaster — Single-Substation Operations & Pre-Outage Alarm Console.

Polished dual-mode (light/dark via .streamlit/config.toml) Streamlit console
centered solely on ONE substation:
  1. Alarm & live schematic  -> single-line feeder diagram, dynamic rating,
                                MVA/kV/oil °C proxies, hourly timeline, 24h/6h/1h checks
  2. P90 vs P50 vs Sample    -> live efficiency comparison & scorecard
  3. Action plan & handover  -> day-ahead shift brief + persistent handover log
  4. Feeders & transfers     -> safe transfer compatibility + live derating
  5. Error trace & outages   -> residual trace, worst misses, fault log, data audit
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
    append_audit_event,
    append_shift_log,
    assess_forecast_trust,
    build_hourly_evening_timeline,
    build_lead_time_alerts,
    build_safe_transfer_map,
    classify_outage_events,
    compute_coincident_peaks,
    compute_dynamic_safe_limit,
    compute_electrical_proxies,
    evaluate_model_drift,
    load_audit_trail,
    load_shift_log,
    verify_audit_chain,
)
from substation_plan import (  # noqa: E402
    STRATEGIES,
    build_substation_daily_series,
    evaluate_substation_strategy,
)

CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# Palette matched to .streamlit/config.toml semantic status tokens
COLOR_OK = "#059669"
COLOR_WARN = "#D97706"
COLOR_CRIT = "#DC2626"
COLOR_TRANSFER = "#1D4ED8"
COLOR_LOCKED = "#64748B"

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
    data["hourly_sub"] = (
        pd.read_csv(hourly_path)
        if hourly_path.exists()
        else pd.read_csv(PROJECT_ROOT / paths["synthetic_substation_csv"])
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
        return COLOR_CRIT
    if level == "WARNING":
        return COLOR_WARN
    return COLOR_OK


def build_feeder_schematic_option(
    feeder_day_df: pd.DataFrame,
    transfer_df: pd.DataFrame,
    sub_p90_mw: float,
    dynamic_limit_mw: float,
    sub_alarm: str,
    warn_ratio: float,
    locked_feeders: list[str] | None = None,
) -> dict:
    """Single-line substation schematic (110/11 kV bus -> 5 feeder lines + safe transfer hints)."""
    locked_set = {str(f) for f in (locked_feeders or [])}
    bus_name = "Substation Bus\n110/11 kV"
    sub_util = 100.0 * sub_p90_mw / dynamic_limit_mw if dynamic_limit_mw > 0 else 0.0
    sub_short = "OVERLOAD" if sub_alarm == "CRITICAL_OVERLOAD" else ("WARNING" if sub_alarm == "WARNING" else "OK")
    nodes = [
        {
            "name": bus_name,
            "x": 360,
            "y": 175,
            "symbol": "roundRect",
            "symbolSize": [182, 66],
            "itemStyle": {"color": _status_color(sub_alarm), "borderWidth": 2, "borderColor": "#FFFFFF"},
            "label": {
                "show": True,
                "position": "inside",
                "color": "#FFFFFF",
                "fontWeight": "bold",
                "fontSize": 12,
                "formatter": f"110/11 kV BUS · {sub_short}\n{sub_p90_mw:.1f} / {dynamic_limit_mw:.1f} MW ({sub_util:.0f}%)",
            },
        }
    ]
    links = []
    positions = [(95, 42), (625, 42), (655, 175), (95, 308), (625, 308)]

    sorted_df = feeder_day_df.sort_values("feeder_id").reset_index(drop=True)
    for i, row in sorted_df.iterrows():
        fid = str(row["feeder_id"])
        p90 = float(row["p90_cal"])
        lim = float(row["safe_limit_mw"])
        util = 100.0 * p90 / lim if lim > 0 else 0.0
        lvl = classify_overload(p90, lim, warn_ratio, 1.00)
        is_locked = fid in locked_set
        color = COLOR_LOCKED if is_locked else _status_color(lvl)
        crit_tag = " [CRITICAL]" if int(row["is_critical"]) == 1 else ""
        px, py = positions[i % len(positions)]
        if is_locked:
            short_lvl = "LOCKED / OOS"
            width = 2
            line_type = "dashed"
            edge_label = "OOS"
            node_label = f"{fid}{crit_tag}\nLOCKED / OUT OF SERVICE"
        else:
            short_lvl = "OVERLOAD" if lvl == "OVERLOAD" else ("WARN" if lvl == "WARNING" else "ACTIVE OK")
            width = 8 if lvl == "OVERLOAD" else (5 if lvl == "WARNING" else 3)
            line_type = "solid"
            edge_label = f"{p90:.2f} MW"
            node_label = f"{fid}{crit_tag}\n{short_lvl} · {p90:.2f}/{lim:.1f} MW ({util:.0f}%)"

        nodes.append({
            "name": fid,
            "x": px,
            "y": py,
            "symbol": "roundRect",
            "symbolSize": [184, 54],
            "itemStyle": {"color": color, "borderColor": "#FFFFFF", "borderWidth": 1.5},
            "label": {
                "show": True,
                "position": "inside",
                "color": "#FFFFFF",
                "fontSize": 11,
                "formatter": node_label,
            },
        })
        links.append({
            "source": bus_name,
            "target": fid,
            "lineStyle": {"color": color, "width": width, "type": line_type},
            "label": {"show": True, "formatter": edge_label, "fontSize": 10},
        })

    for _, trow in transfer_df.iterrows():
        if trow["transfer_status"] in ("SAFE_TARGET", "PARTIAL") and trow["best_neighbor"]:
            links.append({
                "source": str(trow["source_feeder"]),
                "target": str(trow["best_neighbor"]),
                "lineStyle": {"color": COLOR_TRANSFER, "width": 2.5, "type": "dashed", "curveness": 0.22},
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
            {**band_base, "encode": {"x": "date", "y": "band_width"}, "areaStyle": {"opacity": 0.18}},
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
                        {"yAxis": supply_limit_mw, "lineStyle": {"color": COLOR_CRIT}, "label": {"formatter": f"Limit ({supply_limit_mw:.1f} MW)", "position": "insideEndTop"}},
                        {"yAxis": warn_mw, "lineStyle": {"color": COLOR_WARN}, "label": {"formatter": f"Warn ({warn_mw:.1f} MW)", "position": "insideEndBottom"}},
                    ],
                },
            },
            {
                "type": "line",
                "name": "Sample (last week)",
                "showSymbol": False,
                "lineStyle": {"width": 1.1, "type": "dotted"},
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
                        {"yAxis": limit_mw, "lineStyle": {"color": COLOR_CRIT}, "label": {"formatter": f"Limit ({limit_mw:.1f} MW)"}},
                        {"yAxis": round(limit_mw * warn_ratio, 2), "lineStyle": {"color": COLOR_WARN}, "label": {"formatter": f"Warn ({limit_mw * warn_ratio:.1f} MW)"}},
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
            {"type": "bar", "name": "Unplanned shortage (MWh)", "itemStyle": {"color": COLOR_CRIT}, "encode": {"x": "strategy", "y": "unplanned_shortage_mwh"}},
            {"type": "bar", "name": "Battery used (MWh)", "itemStyle": {"color": COLOR_OK}, "encode": {"x": "strategy", "y": "planned_battery_mwh"}},
            {"type": "bar", "name": "Over-committed (MWh)", "itemStyle": {"color": COLOR_WARN}, "encode": {"x": "strategy", "y": "over_committed_mwh"}},
        ],
    }


def build_error_trace_option(trace_df: pd.DataFrame) -> dict:
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": trace_df[["date", "err_p50_mw", "err_sample_mw"]]},
        "xAxis": {"type": "category", "axisLabel": {"hideOverlap": True}},
        "yAxis": {"type": "value", "name": "Error (pred − actual MW)"},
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
            {**band_base, "encode": {"x": "date", "y": "band_width"}, "areaStyle": {"opacity": 0.18}},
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
                    "lineStyle": {"color": COLOR_CRIT},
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
hitl_cfg = ov_cfg["hitl"]
adjacency = ov_cfg["feeder_adjacency"]
shift_log_path = PROJECT_ROOT / config["paths"]["shift_handover_log_csv"]
audit_trail_path = PROJECT_ROOT / config["paths"]["audit_trail_csv"]
all_feeder_ids = sorted(data["feeder_preds"]["feeder_id"].unique().tolist())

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
    st.session_state["locked_feeders"] = []
    st.session_state["event_adj_mw"] = 0.0
    st.session_state["event_note"] = ""


# --- Sidebar Controls ---
with st.sidebar:
    st.subheader("Substation controls", icon=":material/tune:", anchor=False)
    all_dates = data["sub_daily"]["date"].tolist()
    focus_date = st.selectbox("Focus evening date", options=all_dates, index=len(all_dates) - 1, key="focus_date")
    supply_limit_mw = st.slider("Nameplate safe limit (MW)", 12.0, 26.0, DEFAULT_SUPPLY, 0.5, key="sub_supply_limit")
    use_dynamic = st.toggle(
        "Ambient dynamic rating",
        value=True,
        key="use_dynamic_rating",
        help="Derates −1.5%/°C above 30°C and boosts +0.8%/°C below 30°C (simplified proxy).",
    )
    battery_max_mw = st.slider("Battery discharge cap (MW)", 0.0, 10.0, DEFAULT_BAT, 0.5, key="sub_battery_mw")
    max_purchase_mw = st.slider("Max short-term purchase (MW)", 0.0, 8.0, DEFAULT_BUY, 0.5, key="sub_purchase_mw")
    warn_pct = st.slider("Pre-outage alarm threshold (%)", 70, 98, DEFAULT_WARN_PCT, 1, key="sub_warn_pct")

    with st.expander("Operator HITL overrides", icon=":material/engineering:", expanded=False):
        locked_feeders = st.multiselect(
            "Lock feeder / out of service",
            options=all_feeder_ids,
            default=[],
            key="locked_feeders",
            help="Marks a feeder out of service so transfer hints immediately route around it.",
        )
        event_adj_mw = st.number_input(
            "Local event override (MW)",
            min_value=float(hitl_cfg["event_adj_min_mw"]),
            max_value=float(hitl_cfg["event_adj_max_mw"]),
            value=0.0,
            step=0.1,
            key="event_adj_mw",
            help="Adjust focus-date peak for unmodeled local events (festival, VIP load, industrial shutdown). Does not modify raw CSVs.",
        )
        event_note = st.text_input(
            "Event reason (optional)",
            placeholder="e.g., Temple festival crowd",
            key="event_note",
        )

    st.button("Reset defaults", icon=":material/restart_alt:", on_click=reset_controls, width="stretch")
    st.caption("Tip: Switch between **Light** and **Dark** mode from the top-right Settings menu.")

# --- Resolve focus-date context & live plans ---
warn_ratio = warn_pct / 100.0
coinc_df = data["coincident"]
c_row_match = coinc_df[coinc_df["date"] == focus_date]
ambient_temp = float(c_row_match["avg_evening_temp_c"].iloc[0]) if not c_row_match.empty else 30.0
prev_date = all_dates[max(0, all_dates.index(focus_date) - 1)]
p_row_match = coinc_df[coinc_df["date"] == prev_date]
prev_temp = float(p_row_match["avg_evening_temp_c"].iloc[0]) if not p_row_match.empty else ambient_temp
effective_limit_mw = (
    compute_dynamic_safe_limit(supply_limit_mw, ambient_temp, elec_cfg) if use_dynamic else supply_limit_mw
)

with st.skeleton(height=96):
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
focus_transfers = build_safe_transfer_map(focus_feeders, adjacency, warn_ratio, locked_feeders=locked_feeders)

# Apply transparent operator local event adjustment (#3) to focus-date effective peak
model_p90_mw = float(focus_row["sub_p90_cal"])
effective_p90_mw = max(0.0, round(model_p90_mw + float(event_adj_mw), 3))
eff_ratio = effective_p90_mw / effective_limit_mw if effective_limit_mw > 0 else 0.0
effective_alarm = (
    "CRITICAL_OVERLOAD" if eff_ratio >= 1.0 else ("WARNING" if eff_ratio >= warn_ratio else "NORMAL")
)
model_alarm = str(focus_row["alarm_level"])

# Assess confidence-gated trust level (#7) & load audit trail (#6)
trust_info = assess_forecast_trust(
    focus_date=focus_date,
    ambient_temp_c=ambient_temp,
    hourly_sub_df=data["hourly_sub"],
    focus_feeders_df=focus_feeders,
    locked_feeders=locked_feeders,
    event_adj_mw=event_adj_mw,
    hitl_cfg=hitl_cfg,
)
audit_df = load_audit_trail(audit_trail_path)
audit_chain_ok = verify_audit_chain(audit_df)

# --- Clean Header + Status Badges ---
is_syn = int(data["sub_daily"]["is_synthetic"].max()) == 1
is_assumed = int(data["sub_daily"]["params_assumed"].max()) == 1
trust_lvl = trust_info["trust_level"]
trust_badge_label = (
    "Trust: Normal" if trust_lvl == "NORMAL" else ("Trust: Caution" if trust_lvl == "CAUTION" else "Trust: Verify manually")
)
trust_badge_color = "green" if trust_lvl == "NORMAL" else ("orange" if trust_lvl == "CAUTION" else "red")

with st.container(horizontal=True, vertical_alignment="center"):
    st.title("Substation pre-outage alarm console", icon=":material/electric_bolt:", anchor=False)
with st.container(horizontal=True):
    st.badge(
        "SIMULATED loads" if is_syn else "REAL KSEB loads",
        icon=":material/science:" if is_syn else ":material/verified:",
        color="orange" if is_syn else "green",
    )
    st.badge(
        "Placeholder ratings & proxies" if is_assumed else "REAL feeder ratings",
        icon=":material/info:" if is_assumed else ":material/verified_user:",
        color="orange" if is_assumed else "green",
    )
    st.badge(trust_badge_label, icon=":material/verified_user:" if trust_lvl == "NORMAL" else ":material/warning:", color=trust_badge_color)
    st.badge(f"Focus: {focus_date}", icon=":material/calendar_today:", color="blue")
    st.badge("F1_Hospital protected", icon=":material/local_hospital:", color="green")
    if locked_feeders:
        st.badge(f"{len(locked_feeders)} feeder(s) locked", icon=":material/lock:", color="violet")
    if abs(float(event_adj_mw)) > 1e-6:
        st.badge(f"Event adj: {event_adj_mw:+.2f} MW", icon=":material/edit_calendar:", color="blue")

if is_syn or is_assumed:
    st.caption(
        "Drop real KSEB feeder CSVs and `feeder_ratings.csv` into `data/raw/substation/` and run "
        "`ingest_substation.py` → `feeder_forecast.py` → `substation_plan.py` to auto-switch all badges to **REAL**."
    )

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
    alarm = effective_alarm
    adj_suffix = (
        f" (includes {event_adj_mw:+.2f} MW local event override"
        + (f": {event_note}" if event_note.strip() else "")
        + ")"
        if abs(float(event_adj_mw)) > 1e-6
        else ""
    )
    if alarm == "CRITICAL_OVERLOAD":
        st.error(
            f"**{focus_date}:** Effective P90 peak (`{effective_p90_mw:.2f} MW`{adj_suffix}) exceeds active limit "
            f"(`{effective_limit_mw:.1f} MW`). **Next action:** {focus_row['recommended_action']}",
            title="Critical pre-outage alarm",
            icon=":material/crisis_alert:",
        )
    elif alarm == "WARNING":
        st.warning(
            f"**{focus_date}:** Effective P90 peak (`{effective_p90_mw:.2f} MW`{adj_suffix}) crossed {warn_pct}% of "
            f"`{effective_limit_mw:.1f} MW`. **Next action:** {focus_row['recommended_action']}",
            title="Pre-outage warning",
            icon=":material/warning:",
        )
    else:
        st.success(
            f"**{focus_date}:** Effective P90 peak (`{effective_p90_mw:.2f} MW`{adj_suffix}) is safely below {warn_pct}% of "
            f"`{effective_limit_mw:.1f} MW`.",
            title="Normal — no alarm",
            icon=":material/check_circle:",
        )

    if trust_info["trust_level"] == "LOW_TRUST_VERIFY_MANUALLY":
        st.warning(
            "**Triggers:** " + " · ".join(trust_info["trust_reasons"]) + f"\n\n**Action:** {trust_info['trust_action']}",
            title="Confidence gate: LOW TRUST — verify manually",
            icon=":material/gpp_maybe:",
        )
    elif trust_info["trust_level"] == "CAUTION":
        st.info(
            "**Trigger:** " + " · ".join(trust_info["trust_reasons"]) + f"\n\n**Action:** {trust_info['trust_action']}",
            title="Confidence gate: CAUTION",
            icon=":material/info:",
        )

    elec = compute_electrical_proxies(effective_p90_mw, effective_limit_mw, ambient_temp, elec_cfg)
    coinc_val = float(c_row_match["coincident_peak_mw"].iloc[0]) if not c_row_match.empty else float("nan")
    div_ratio = float(c_row_match["diversity_ratio"].iloc[0]) if not c_row_match.empty else float("nan")

    with st.grid(4, gap="medium"):
        st.metric("Active limit (dynamic)", f"{effective_limit_mw:.2f} MW", delta=f"Nameplate {supply_limit_mw:.1f} MW @ {ambient_temp:.1f}°C", delta_color="off", border=True, height="stretch")
        st.metric("Apparent power (est.)", f"{elec['apparent_mva']:.1f} MVA", delta=f"PF {elec['power_factor']:.2f} · {elec['reactive_mvar']:.1f} MVAR", delta_color="off", border=True, height="stretch")
        st.metric("Top-oil temp (est.)", f"{elec['est_oil_temp_c']:.1f} °C", delta=f"{elec['thermal_status']} · {elec['est_bus_kv']:.2f} kV", delta_color="off", border=True, height="stretch")
        st.metric("Simultaneous peak", f"{coinc_val:.2f} MW", delta=f"Diversity {div_ratio:.3f} vs sum", delta_color="off", border=True, height="stretch")

    with st.card(
        f"Live feeder-line status schematic — {focus_date}",
        icon=":material/hub:",
        caption="Green = active OK · Amber = warning (≥ warn %) · Red = overload (≥ 100%) · Slate dashed = locked/OOS · Blue dashed = safe transfer",
    ):
        st.echarts_chart(
            build_feeder_schematic_option(
                focus_feeders,
                focus_transfers,
                effective_p90_mw,
                effective_limit_mw,
                alarm,
                warn_ratio,
                locked_feeders=locked_feeders,
            ),
            height=390,
            alt=f"Single-line substation feeder status schematic for {focus_date} showing active, warning, overloading, and locked feeders and safe transfer links",
        )

    col_tl, col_lt = st.columns([3, 2])
    with col_tl.card("Hourly evening alarm timeline (18:00–22:00)", icon=":material/schedule:", caption="Pinpoints exact peak hours for battery dispatch"):
        tl_df = build_hourly_evening_timeline(data["hourly_fcst"], focus_date, effective_limit_mw, warn_ratio)
        if tl_df.empty:
            st.info("No hourly timeline available for this date.")
        else:
            st.echarts_chart(
                build_hourly_timeline_option(tl_df, effective_limit_mw, warn_ratio),
                height=300,
                alt=f"Hourly evening alarm timeline from 18:00 to 22:00 on {focus_date} against safe limit",
            )

    with col_lt.card("Lead-time checkpoints (24h / 6h / 1h)", icon=":material/update:", caption=f"Simulated weather shift ({prev_temp:.1f}°C → {ambient_temp:.1f}°C)"):
        lt_df = build_lead_time_alerts(effective_p90_mw, effective_limit_mw, ambient_temp, prev_temp, warn_ratio)
        st.dataframe(
            lt_df,
            hide_index=True,
            column_config={
                "lead_time": st.column_config.TextColumn("Lead time"),
                "adjusted_p90_mw": st.column_config.NumberColumn("Adj. P90 (MW)", format="%.2f"),
                "util_pct": st.column_config.ProgressColumn("Load %", min_value=0, max_value=130, format="%.1f%%"),
                "alarm_level": st.column_config.TextColumn("Alarm"),
                "checkpoint_action": st.column_config.TextColumn("Check"),
            },
            alt="Lead-time checkpoint alerts for 24h, 6h, and 1h before evening peak",
        )

    with st.card("Substation evening-peak forecast (55 days)", icon=":material/monitoring:", caption="Sum of feeder peaks (conservative upper bound) with P10–P90 risk range"):
        st.echarts_chart(
            build_sub_fan_option(data["sub_daily"], effective_limit_mw, warn_ratio),
            height=330,
            alt="Substation daily evening peak forecast with P10 to P90 range against actual load and dynamic safe limit",
        )

elif section == "P90 vs P50 vs Sample":
    st.caption(
        "**P90** minimizes surprise unplanned shortages · **P50** minimizes average MW error and wasted backup · "
        "**Sample (last week)** is the simple baseline. Move sidebar sliders to test live."
    )
    c_p90 = comp_df[comp_df["strategy"] == "p90_cal"].iloc[0]
    c_p50 = comp_df[comp_df["strategy"] == "p50"].iloc[0]
    c_lw = comp_df[comp_df["strategy"] == "sample_last_week"].iloc[0]

    with st.grid(4, gap="medium"):
        st.metric("P90 unplanned days", f"{int(c_p90['days_unplanned_shortage'])} / {int(c_p90['days'])}", delta=f"vs {int(c_lw['days_unplanned_shortage'])} sample", delta_color="off", border=True, height="stretch")
        st.metric("P50 MAE", f"{c_p50['mae_mw']:.3f} MW", delta=f"vs {c_lw['mae_mw']:.3f} MW sample", delta_color="off", border=True, height="stretch")
        st.metric("P50 over-committed", f"{c_p50['over_committed_mwh']:.1f} MWh", delta=f"vs {c_p90['over_committed_mwh']:.1f} MWh P90", delta_color="off", border=True, height="stretch")
        st.metric("P90 est. total cost", f"₹ {c_p90['total_cost_inr']:,.0f}", delta=f"vs ₹ {c_lw['total_cost_inr']:,.0f} sample", delta_color="off", border=True, height="stretch")

    with st.card("Shortage, battery use & over-committed reserve (MWh)", icon=":material/bar_chart:", caption=f"Active limit {effective_limit_mw:.1f} MW · Battery {battery_max_mw:.1f} MW · Purchase {max_purchase_mw:.1f} MW"):
        st.echarts_chart(
            build_efficiency_bar_option(comp_df),
            height=350,
            alt="Grouped bar comparison of unplanned shortage, battery used, and over-committed MWh for sample, P50, and P90",
        )

    with st.card("Full efficiency scorecard", icon=":material/table_chart:", caption="Estimated costs use placeholder tariffs in config.yaml"):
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

    with st.card("Day-ahead shift brief (P90 plan)", icon=":material/checklist:", caption=f"{len(act_df)} days shown · Critical feeders always protected") as acard:
        acard.header_extras.download_button(
            "Download CSV",
            data=act_df.to_csv(index=False).encode("utf-8"),
            file_name="substation_shift_brief.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.dataframe(
            act_df[["date", "alarm_level", "sub_p90_cal", "planned_battery_mw", "planned_purchase_mw", "announced_cut_mw", "recommended_action"]],
            hide_index=True,
            column_config={
                "date": st.column_config.TextColumn("Date"),
                "alarm_level": st.column_config.TextColumn("Alarm"),
                "sub_p90_cal": st.column_config.NumberColumn("P90 (MW)", format="%.2f"),
                "planned_battery_mw": st.column_config.NumberColumn("Battery (MW)", format="%.2f"),
                "planned_purchase_mw": st.column_config.NumberColumn("Purchase (MW)", format="%.2f"),
                "announced_cut_mw": st.column_config.NumberColumn("Announced cut (MW)", format="%.2f"),
                "recommended_action": st.column_config.TextColumn("Operator guidance", width="large"),
            },
            alt="Substation day-ahead operator action plan with alarm levels and plain-English guidance",
        )

    with st.card("Immutable operator decision audit trail", icon=":material/policy:", caption="Append-only hash-chained record: Model suggested → Operator decided → Actual peak") as aucard:
        aucard.header_extras.badge(
            "Chain intact" if audit_chain_ok else "Tamper detected!",
            icon=":material/verified:" if audit_chain_ok else ":material/gpp_bad:",
            color="green" if audit_chain_ok else "red",
        )
        if not audit_df.empty:
            aucard.header_extras.download_button(
                "Export audit CSV",
                data=audit_df.to_csv(index=False).encode("utf-8"),
                file_name="operator_audit_trail.csv",
                mime="text/csv",
                icon=":material/download:",
            )
        with st.form("audit_trail_form", clear_on_submit=True):
            a1, a2, a3 = st.columns(3, vertical_alignment="bottom")
            aud_operator = a1.text_input("Operator name", placeholder="e.g., AE Nair", key="aud_op")
            aud_decision = a2.selectbox(
                "Decision",
                [
                    "Accepted model plan",
                    "Override — conservative",
                    "Override — relaxed",
                    "Event override",
                    "Feeder lock applied",
                ],
                key="aud_dec",
            )
            aud_reason = a3.selectbox(
                "Reason tag",
                ["Routine", "Maintenance", "Festival / VIP event", "Local fault", "Weather uncertainty", "Other"],
                key="aud_reason",
            )
            aud_note = st.text_input(
                "Audit note (optional)",
                placeholder="e.g., Temple festival +0.8 MW; F2 locked for jumper maintenance.",
                key="aud_note",
            )
            if st.form_submit_button("Append immutable audit entry", icon=":material/lock:", type="primary"):
                actual_val = float(focus_row["sub_actual_mw"]) if "sub_actual_mw" in focus_row.index else None
                combined_note = aud_note.strip()
                if event_note.strip() and event_note.strip() not in combined_note:
                    combined_note = f"{combined_note} | Event: {event_note.strip()}".strip(" |")
                append_audit_event(
                    audit_path=audit_trail_path,
                    target_date=focus_date,
                    operator=aud_operator,
                    model_suggested_alarm=model_alarm,
                    model_p90_mw=model_p90_mw,
                    event_adj_mw=float(event_adj_mw),
                    locked_feeders=locked_feeders,
                    trust_level=trust_info["trust_level"],
                    operator_decision=aud_decision,
                    reason_tag=aud_reason,
                    actual_peak_mw=actual_val,
                    note=combined_note,
                )
                st.toast(f"Audit entry appended for {focus_date}", icon=":material/verified:")
                st.success(f"Appended immutable audit entry for {focus_date}.")

        audit_latest = load_audit_trail(audit_trail_path)
        if audit_latest.empty:
            st.caption("No audit decisions logged yet. Submit an entry above to start the append-only hash chain.")
        else:
            st.dataframe(
                audit_latest.iloc[::-1],
                hide_index=True,
                alt="Immutable append-only audit trail recording model suggestion, operator decision, and actual peak",
            )

    with st.card("Shift handover & alarm acknowledgement log", icon=":material/assignment_turned_in:", caption=f"Logging against focus date: {focus_date}"):
        with st.form("shift_handover_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
            shift_val = c1.selectbox("Shift", ["Morning (06–14)", "Afternoon (14–22)", "Night (22–06)"])
            operator_val = c2.text_input("Operator name", placeholder="e.g., AE Nair")
            ack_val = c3.checkbox("Alarm acknowledged", value=True)
            note_val = st.text_input("Handover note", placeholder="e.g., Battery pre-charged to 95%, informed section officer.")
            if st.form_submit_button("Save handover entry", icon=":material/save:", type="primary"):
                append_shift_log(shift_log_path, focus_date, shift_val, operator_val, effective_alarm, ack_val, note_val)
                st.toast(f"Saved handover log for {focus_date}", icon=":material/check_circle:")
                st.success(f"Saved handover acknowledgement for {focus_date}.")

        log_df = load_shift_log(shift_log_path)
        if log_df.empty:
            st.caption("No shift handover entries logged yet.")
        else:
            st.dataframe(log_df, hide_index=True, alt="Persistent shift handover and alarm acknowledgement log")

elif section == "Feeders & transfers":
    with st.card(
        f"Feeder-to-feeder safe transfer check — {focus_date}",
        icon=":material/swap_horiz:",
        caption="Recommends only adjacent neighbors with spare P90 headroom below their warning threshold",
    ):
        st.dataframe(
            focus_transfers,
            hide_index=True,
            column_config={
                "source_feeder": st.column_config.TextColumn("Feeder"),
                "is_critical": st.column_config.CheckboxColumn("Critical"),
                "needed_transfer_mw": st.column_config.NumberColumn("Need shift (MW)", format="%.2f"),
                "best_neighbor": st.column_config.TextColumn("Safe neighbor"),
                "neighbor_safe_room_mw": st.column_config.NumberColumn("Neighbor room (MW)", format="%.2f"),
                "transfer_status": st.column_config.TextColumn("Status"),
                "recommendation": st.column_config.TextColumn("Guidance", width="large"),
            },
            alt="Adjacent feeder safe load-transfer compatibility check",
        )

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

    with st.grid(4, gap="medium"):
        st.metric("Max P90 peak", f"{f_df['p90_cal'].max():.2f} MW", delta=f"Limit {safe_lim:.1f} MW", delta_color="off", border=True, height="stretch")
        st.metric("Min P90 headroom", f"{f_df['headroom_p90_mw'].min():+.2f} MW", delta="Negative = overload", delta_color="off", border=True, height="stretch")
        st.metric("Warning / overload days", f"{int((f_df['warning_level'] == 'WARNING').sum())} / {int((f_df['warning_level'] == 'OVERLOAD').sum())}", delta=f"Warn ≥ {warn_pct}%", delta_color="off", border=True, height="stretch")
        st.metric("Peak transfer needed", f"{f_df['recommended_transfer_mw'].max():.2f} MW", delta="To stay under warn %", delta_color="off", border=True, height="stretch")

    with st.card(f"{selected_feeder} — evening peak vs safe limit", icon=":material/cable:", caption=f"Rating source: {f_df['rating_source'].iloc[0]}") as fcard:
        fcard.header_extras.download_button(
            "Download CSV",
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

    with st.card("Per-feeder forecast accuracy", icon=":material/compare:"):
        st.dataframe(
            data["feeder_metrics"],
            hide_index=True,
            column_config={
                "feeder_id": st.column_config.TextColumn("Feeder"),
                "is_critical": st.column_config.CheckboxColumn("Critical"),
                "model": st.column_config.TextColumn("Model"),
                "mae_mw": st.column_config.NumberColumn("MAE (MW)", format="%.3f"),
                "rmse_mw": st.column_config.NumberColumn("RMSE (MW)", format="%.3f"),
                "bias_mw": st.column_config.NumberColumn("Bias (MW)", format="%+.3f"),
                "wape_pct": st.column_config.NumberColumn("WAPE (%)", format="%.2f%%"),
                "cal_cov_pct": st.column_config.NumberColumn("Cal cov (%)", format="%.1f%%"),
                "warning_days": st.column_config.NumberColumn("Warn", format="%d"),
                "overload_days": st.column_config.NumberColumn("Overload", format="%d"),
                "n_hours": None,
                "is_synthetic": None,
                "params_assumed": None,
            },
            alt="Per-feeder accuracy metrics comparing last week and LightGBM",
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

    # HITL #5: Feedback-driven recalibration & model drift monitor
    drift = evaluate_model_drift(trace_df, audit_df, hitl_cfg)
    d_color = "green" if drift["status"] == "HEALTHY" else ("orange" if drift["status"] == "WATCH" else "red")
    with st.card(
        "Feedback-driven recalibration & model drift monitor",
        icon=":material/model_training:",
        caption=f"Rolling {hitl_cfg['drift_window_days']}-day window vs earlier baseline + logged operator overrides",
    ) as dcard:
        dcard.header_extras.badge(drift["status"].replace("_", " "), color=d_color)
        with st.grid(4, gap="medium"):
            st.metric(f"Recent {hitl_cfg['drift_window_days']}d MAE", f"{drift['recent_mae_mw']:.3f} MW", delta=f"{drift['mae_ratio']:.2f}× baseline", delta_color="off", border=True, height="stretch")
            st.metric("Baseline MAE", f"{drift['baseline_mae_mw']:.3f} MW", delta="Earlier window", delta_color="off", border=True, height="stretch")
            st.metric(f"Recent {hitl_cfg['drift_window_days']}d bias", f"{drift['recent_bias_mw']:+.3f} MW", delta="pred − actual", delta_color="off", border=True, height="stretch")
            st.metric("Operator overrides", f"{drift['override_count']}", delta=f"Retrain trigger: {hitl_cfg['override_retrain_threshold']}", delta_color="off", border=True, height="stretch")
        if drift["reasons"]:
            st.warning("**Drift / feedback triggers:** " + " · ".join(drift["reasons"]))
        else:
            st.success("No systematic error drift or excessive overrides detected.")
        if drift["flagged_dates"]:
            st.caption("Queued dates for data audit / retraining: `" + "`, `".join(drift["flagged_dates"][-12:]) + "`")

    with st.card("Forecast error trace (pred − actual MW)", icon=":material/troubleshoot:", caption="Below zero = under-forecast (surprise deficit risk) · Above zero = over-forecast (safe side)"):
        st.echarts_chart(
            build_error_trace_option(trace_df),
            height=330,
            alt="Daily residual error trace comparing P50 forecast error and sample last week error in MW",
        )

    col_wm, col_out = st.columns([3, 2])
    with col_wm.card("Worst-miss days to investigate", icon=":material/bug_report:"):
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

    with col_out.card("Outage / fault classification log", icon=":material/report_problem:", caption="Probable class only — never invents unlogged field causes"):
        outages_df = classify_outage_events(data["hourly_sub"], ov_cfg["safe_limits_mw"])
        if outages_df.empty:
            st.success("No outage events logged in the current dataset.")
        else:
            st.dataframe(outages_df, hide_index=True, alt="Classified substation outage and trip history log")

    if not data["feeder_audit"].empty:
        aud_exp = st.expander("Substation data-quality audit (missing hours, outages, outliers)", icon=":material/fact_check:", on_change="rerun")
        if aud_exp.open:
            with aud_exp:
                st.dataframe(data["feeder_audit"], hide_index=True, alt="Data quality audit per feeder covering missing hours, outages, and outliers")
