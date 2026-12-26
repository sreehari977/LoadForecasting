"""Milestone 2: Grid-India daily PSP report intake for Kerala (statewide track).

Reads downloaded REAL Grid-India / NLDC daily Power Supply Position files from
data/raw/grid_india/ (read-only: .csv, .xlsx, .xls, and legacy .pdf) and writes:
  - data/processed/statewide/kerala_daily_psp.csv  (is_synthetic = 0)
  - data/processed/statewide/failed_days_log.csv   (missing, failed, unadjusted)

Never silently fills missing shed-load/shortage values with 0. Missing values
are kept as NaN with shed_adjusted = 0 and logged explicitly in failed_days_log.csv.
"""

from datetime import date
from pathlib import Path
import re
import numpy as np
import pandas as pd
import pdfplumber
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

SUPPORTED_EXTS = {".csv", ".xlsx", ".xls", ".pdf"}

OUTPUT_COLUMNS = [
    "date",
    "state",
    "evening_peak_met_mw",
    "evening_shortage_mw",
    "true_demand_mw",
    "shed_adjusted",
    "energy_met_mu",
    "source_file",
    "is_synthetic",
]

LOG_COLUMNS = [
    "date",
    "source_file",
    "status",
    "detail",
]

# Flexible column-name matching patterns for official Grid-India XLS/PDF and Kaggle CSV exports.
DATE_PATTERNS = ("date", "report_date", "day")
STATE_PATTERNS = ("state", "entity", "constituent", "state/ut", "states/uts")
PEAK_MET_PATTERNS = (
    "evening_peak_met",
    "max_demand_met",
    "peak_demand_met",
    "evening_peak",
    "max_demand",
    "peak_met",
    "demand_met",
)
SHORTAGE_PATTERNS = (
    "evening_shortage",
    "peak_shortage",
    "shortage_during_peak",
    "load_shedding",
    "shortage_mw",
    "shortage",
)
ENERGY_PATTERNS = ("energy_met", "energy_consumption", "energy_mu", "mu_met")

DATE_IN_NAME_RE = re.compile(
    r"(?P<y>20\d{2})[-_.]?(?P<m>\d{2})[-_.]?(?P<d>\d{2})"
    r"|(?P<d2>\d{2})[-_.](?P<m2>\d{2})[-_.](?P<y2>20\d{2})"
)
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def _norm_col(name: object) -> str:
    text = str(name).strip().lower()
    text = re.sub(r"[^a-z0-9/]+", "_", text)
    return text.strip("_")


def _find_col(columns: list[str], patterns: tuple[str, ...]) -> str | None:
    normed = [(col, _norm_col(col)) for col in columns]
    for pattern in patterns:
        for orig, low in normed:
            if pattern in low:
                return orig
    return None


def _to_float(value: object) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("nan")
    text = str(value).strip().replace(",", "")
    if text in ("", "-", "--", "NA", "N/A", "na", "null", "None"):
        return float("nan")
    try:
        return float(text)
    except ValueError:
        match = NUM_RE.search(text)
        return float(match.group(0)) if match else float("nan")


def _infer_date_from_filename(filename: str) -> str | None:
    match = DATE_IN_NAME_RE.search(filename)
    if not match:
        return None
    if match.group("y"):
        y, m, d = int(match.group("y")), int(match.group("m")), int(match.group("d"))
    else:
        y, m, d = int(match.group("y2")), int(match.group("m2")), int(match.group("d2"))
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return None


def _normalize_date(value: object, fallback: str | None) -> str | None:
    if value is not None and not (isinstance(value, float) and np.isnan(value)):
        text = str(value).strip()
        # Parse ISO YYYY-MM-DD explicitly with dayfirst=False so months/days never swap.
        is_iso_year_first = bool(re.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}", text))
        parsed = pd.to_datetime(value, errors="coerce", dayfirst=not is_iso_year_first)
        if pd.notna(parsed):
            return parsed.date().isoformat()
    return fallback


def _is_target_state(value: object, aliases: set[str]) -> bool:
    if value is None:
        return False
    text = str(value).strip().lower()
    return any(text == alias or alias in text for alias in aliases)


def _extract_from_dataframe(
    df: pd.DataFrame,
    source_name: str,
    state_aliases: set[str],
    fallback_date: str | None,
) -> tuple[list[dict], list[dict]]:
    """Extract Kerala rows from a tabular DataFrame (CSV or Excel sheet)."""
    records: list[dict] = []
    logs: list[dict] = []

    if df.empty:
        return records, logs

    columns = [str(c) for c in df.columns]
    df = df.copy()
    df.columns = columns

    state_col = _find_col(columns, STATE_PATTERNS)
    peak_col = _find_col(columns, PEAK_MET_PATTERNS)
    if state_col is None or peak_col is None:
        return records, logs

    date_col = _find_col(columns, DATE_PATTERNS)
    shortage_col = _find_col(columns, SHORTAGE_PATTERNS)
    energy_col = _find_col(columns, ENERGY_PATTERNS)

    kerala_rows = df[df[state_col].apply(lambda v: _is_target_state(v, state_aliases))]
    for _, row in kerala_rows.iterrows():
        rec_date = _normalize_date(row[date_col], fallback_date) if date_col else fallback_date
        if rec_date is None:
            logs.append({
                "date": "",
                "source_file": source_name,
                "status": "parse_error",
                "detail": "Found Kerala row but could not determine date.",
            })
            continue

        peak_met = _to_float(row[peak_col])
        shortage = _to_float(row[shortage_col]) if shortage_col else float("nan")
        energy_mu = _to_float(row[energy_col]) if energy_col else float("nan")

        if np.isnan(peak_met):
            logs.append({
                "date": rec_date,
                "source_file": source_name,
                "status": "parse_error",
                "detail": f"Kerala row found but peak met column '{peak_col}' was empty/invalid.",
            })
            continue

        if np.isnan(shortage):
            true_demand = peak_met
            shed_adjusted = 0
            logs.append({
                "date": rec_date,
                "source_file": source_name,
                "status": "unadjusted_shed_load",
                "detail": "Evening shortage/shed load missing; kept NaN and left true_demand_mw unadjusted.",
            })
        else:
            true_demand = peak_met + shortage
            shed_adjusted = 1

        records.append({
            "date": rec_date,
            "state": "Kerala",
            "evening_peak_met_mw": round(peak_met, 3),
            "evening_shortage_mw": np.nan if np.isnan(shortage) else round(shortage, 3),
            "true_demand_mw": round(true_demand, 3),
            "shed_adjusted": shed_adjusted,
            "energy_met_mu": np.nan if np.isnan(energy_mu) else round(energy_mu, 3),
            "source_file": source_name,
            "is_synthetic": 0,
        })

    return records, logs


def parse_csv_file(path: Path, state_aliases: set[str]) -> tuple[list[dict], list[dict]]:
    fallback_date = _infer_date_from_filename(path.name)
    df = pd.read_csv(path)
    return _extract_from_dataframe(df, path.name, state_aliases, fallback_date)


def parse_excel_file(path: Path, state_aliases: set[str]) -> tuple[list[dict], list[dict]]:
    fallback_date = _infer_date_from_filename(path.name)
    engine = "openpyxl" if path.suffix.lower() == ".xlsx" else "xlrd"
    sheets = pd.read_excel(path, sheet_name=None, engine=engine)

    all_records: list[dict] = []
    all_logs: list[dict] = []

    for _, raw_sheet in sheets.items():
        # Try default header row first, then scan the top 15 rows for Grid-India title blocks.
        recs, logs = _extract_from_dataframe(raw_sheet, path.name, state_aliases, fallback_date)
        if recs:
            all_records.extend(recs)
            all_logs.extend(logs)
            continue

        raw_vals = raw_sheet.values
        max_scan = min(15, len(raw_vals))
        for header_idx in range(max_scan):
            candidate_cols = [str(x) for x in raw_vals[header_idx]]
            if _find_col(candidate_cols, STATE_PATTERNS) and _find_col(candidate_cols, PEAK_MET_PATTERNS):
                body = pd.DataFrame(raw_vals[header_idx + 1 :], columns=candidate_cols)
                recs, logs = _extract_from_dataframe(body, path.name, state_aliases, fallback_date)
                all_records.extend(recs)
                all_logs.extend(logs)
                break

    return all_records, all_logs


def parse_pdf_file(path: Path, state_aliases: set[str]) -> tuple[list[dict], list[dict]]:
    """Extract Kerala row from legacy 2022-2023 Grid-India PSP PDF tables."""
    fallback_date = _infer_date_from_filename(path.name)
    all_records: list[dict] = []
    all_logs: list[dict] = []

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables() or []
            for table in tables:
                if not table or len(table) < 2:
                    continue
                header = [str(c or "").replace("\n", " ").strip() for c in table[0]]
                body = pd.DataFrame(table[1:], columns=header)
                recs, logs = _extract_from_dataframe(body, path.name, state_aliases, fallback_date)
                all_records.extend(recs)
                all_logs.extend(logs)

    return all_records, all_logs


def ingest_raw_directory(
    raw_dir: Path,
    start_date_str: str,
    end_date_str: str | None,
    state_aliases: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read all supported files in raw_dir (read-only) and audit missing/failed days."""
    aliases = {a.strip().lower() for a in state_aliases}
    raw_files = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    ) if raw_dir.exists() else []

    records: list[dict] = []
    logs: list[dict] = []

    for path in raw_files:
        try:
            ext = path.suffix.lower()
            if ext == ".csv":
                recs, file_logs = parse_csv_file(path, aliases)
            elif ext in (".xlsx", ".xls"):
                recs, file_logs = parse_excel_file(path, aliases)
            else:
                recs, file_logs = parse_pdf_file(path, aliases)

            if not recs and not file_logs:
                logs.append({
                    "date": _infer_date_from_filename(path.name) or "",
                    "source_file": path.name,
                    "status": "kerala_row_missing",
                    "detail": "File parsed but no matching Kerala peak-demand row was found.",
                })
            else:
                records.extend(recs)
                logs.extend(file_logs)
        except Exception as exc:
            logs.append({
                "date": _infer_date_from_filename(path.name) or "",
                "source_file": path.name,
                "status": "parse_error",
                "detail": f"{type(exc).__name__}: {exc}",
            })

    if records:
        data_df = pd.DataFrame(records, columns=OUTPUT_COLUMNS)
        # Keep the last parsed entry if duplicate dates appear, preferring shed_adjusted == 1.
        data_df = data_df.sort_values(["date", "shed_adjusted", "source_file"]).drop_duplicates(
            subset=["date"], keep="last"
        ).reset_index(drop=True)
    else:
        data_df = pd.DataFrame(columns=OUTPUT_COLUMNS)

    # Audit every expected calendar date from start_date to end_date.
    start_dt = pd.to_datetime(start_date_str).date()
    end_dt = pd.to_datetime(end_date_str).date() if end_date_str else date.today()
    expected_dates = [d.date().isoformat() for d in pd.date_range(start_dt, end_dt, freq="D")]
    present_dates = set(data_df["date"].tolist()) if not data_df.empty else set()

    for d_str in expected_dates:
        if d_str not in present_dates:
            logs.append({
                "date": d_str,
                "source_file": "",
                "status": "missing_file",
                "detail": "No parsed Grid-India report for this date in data/raw/grid_india/.",
            })

    log_df = pd.DataFrame(logs, columns=LOG_COLUMNS)
    if not log_df.empty:
        log_df = log_df.sort_values(["date", "status", "source_file"]).reset_index(drop=True)
    return data_df, log_df


def main() -> None:
    config = load_config(CONFIG_PATH)
    sw_cfg = config["statewide"]

    raw_dir = PROJECT_ROOT / config["paths"]["raw_grid_india_dir"]
    out_csv = PROJECT_ROOT / config["paths"]["kerala_daily_psp_csv"]
    log_csv = PROJECT_ROOT / config["paths"]["failed_days_log_csv"]

    raw_dir.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    log_csv.parent.mkdir(parents=True, exist_ok=True)

    data_df, log_df = ingest_raw_directory(
        raw_dir=raw_dir,
        start_date_str=sw_cfg["start_date"],
        end_date_str=sw_cfg["end_date"],
        state_aliases=sw_cfg["target_state_aliases"],
    )

    data_df.to_csv(out_csv, index=False)
    log_df.to_csv(log_csv, index=False)

    print("Milestone 2 intake complete — REAL statewide track (is_synthetic = 0)")
    print(f"Raw folder scanned (read-only): {raw_dir}")
    print(f"Parsed Kerala days:             {len(data_df)}")
    if not data_df.empty:
        adjusted = int((data_df["shed_adjusted"] == 1).sum())
        unadjusted = int((data_df["shed_adjusted"] == 0).sum())
        print(f"  Shed-adjusted days:           {adjusted}")
        print(f"  Unadjusted days (NaN shed):   {unadjusted}")
        print(f"  Date range parsed:            {data_df['date'].min()} to {data_df['date'].max()}")

    print(f"Log rows by status:")
    if log_df.empty:
        print("  (none)")
    else:
        for status, count in log_df["status"].value_counts().items():
            print(f"  {status}: {count}")

    print(f"Publication-time note:          {sw_cfg['publication_time_note']}")
    print(f"Saved statewide CSV to:         {out_csv}")
    print(f"Saved failed-days log to:       {log_csv}")


if __name__ == "__main__":
    main()
