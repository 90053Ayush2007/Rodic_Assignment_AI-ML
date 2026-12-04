"""Load the assigned state's US Accidents records without machine-specific paths."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .config import DATA_DIR, DEFAULT_STATE

KEEP_COLS = [
    "ID", "Severity", "Start_Time", "End_Time", "Start_Lat", "Start_Lng",
    "Distance(mi)", "Street", "City", "County", "State", "Zipcode",
    "Temperature(F)", "Visibility(mi)", "Precipitation(in)", "Weather_Condition",
    "Source", "Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit",
    "Railway", "Roundabout", "Station", "Stop", "Traffic_Calming",
    "Traffic_Signal", "Turning_Loop", "Sunrise_Sunset",
]
REQUIRED_COLS = ["ID", "Severity", "Start_Time", "Start_Lat", "Start_Lng", "State"]


def _read_state_from_source(source_path: Path, state: str) -> pd.DataFrame:
    """Filter a Kaggle CSV or Parquet source to one state using DuckDB."""
    suffix = source_path.suffix.lower()
    reader = "read_parquet(?)" if suffix in {".parquet", ".pq"} else "read_csv_auto(?, header=true, sample_size=-1)"
    con = duckdb.connect()
    try:
        schema = con.execute(f"DESCRIBE SELECT * FROM {reader}", [str(source_path)]).df()
        available = set(schema["column_name"].astype(str))
        missing = sorted(set(REQUIRED_COLS) - available)
        if missing:
            raise ValueError(f"Input file is missing required US Accidents fields: {missing}")
        selected = [col for col in KEEP_COLS if col in available]
        columns_sql = ", ".join(f'"{col}"' for col in selected)
        return con.execute(
            f"SELECT {columns_sql} FROM {reader} WHERE State = ?",
            [str(source_path), state],
        ).df()
    finally:
        con.close()


def load_state_accidents(
    state: str = DEFAULT_STATE,
    force_refresh: bool = False,
    input_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load and clean one state's records for the assignment's 2016-2021 window.

    The supplied CO cache is used by default. For another state, pass the downloaded
    Kaggle CSV/Parquet path with ``input_path``. No private machine path or mirror is
    assumed.
    """
    state = state.upper().strip()
    if len(state) != 2 or not state.isalpha():
        raise ValueError("--state must be a two-letter US state code, such as CO")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    state_file = DATA_DIR / f"us_accidents_{state}.parquet"
    if input_path is not None:
        source_path = Path(input_path).expanduser().resolve()
        if not source_path.exists():
            raise FileNotFoundError(f"Input dataset not found: {source_path}")
        df = _read_state_from_source(source_path, state)
        if source_path != state_file.resolve():
            df.to_parquet(state_file, index=False)
            print(f"Cached {len(df):,} {state} records at {state_file}")
    elif state_file.exists() and not force_refresh:
        df = pd.read_parquet(state_file)
        print(f"Loaded {len(df):,} cached records for state={state} from {state_file}")
    else:
        raise FileNotFoundError(
            f"No cached {state} dataset is available. Download the US Accidents "
            "(2016-2023) Kaggle CSV/Parquet and rerun with --input-parquet PATH. "
            "The assignment already provides the source link."
        )

    df = df.copy()
    quality_audit: dict[str, object] = {
        "state": state,
        "rows_loaded_before_cleaning": int(len(df)),
        "exact_duplicate_rows_before_cleaning": int(df.duplicated().sum()),
        "duplicate_ids_before_cleaning": int(df["ID"].duplicated().sum()),
        "input_columns": list(df.columns),
        "missing_values_before_cleaning": {
            str(col): int(value) for col, value in df.isna().sum().items()
        },
    }
    # Keep the local wall-clock date represented in the source string. Converting
    # mixed local offsets to UTC can move late-night records into a different year.
    local_start = df["Start_Time"].astype(str).str.slice(0, 19)
    df["Start_Time"] = pd.to_datetime(local_start, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    for col in ["Start_Lat", "Start_Lng"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    quality_audit["start_time_parse_failures"] = int(df["Start_Time"].isna().sum())
    quality_audit["missing_core_fields_before_cleaning"] = int(
        df[["ID", "Start_Time", "Start_Lat", "Start_Lng"]].isna().any(axis=1).sum()
    )
    finite_geo = np.isfinite(df[["Start_Lat", "Start_Lng"]].to_numpy(dtype=float)).all(axis=1)
    global_geo = (
        df["Start_Lat"].between(-90, 90)
        & df["Start_Lng"].between(-180, 180)
        & finite_geo
    )
    quality_audit["invalid_global_coordinates"] = int((~global_geo).sum())
    df = df.dropna(subset=["ID", "Start_Time", "Start_Lat", "Start_Lng"])
    df = df.loc[global_geo].copy()
    df["Year"] = df["Start_Time"].dt.year
    state_mask = df["State"].astype(str).str.upper() == state
    quality_audit["rows_with_state_label_mismatch"] = int((~state_mask).sum())
    window_mask = df["Year"].between(2016, 2021)
    quality_audit["rows_outside_2016_2021"] = int((~window_mask).sum())
    df = df.loc[state_mask & window_mask].copy()
    quality_audit["duplicate_ids_in_analysis_window"] = int(df["ID"].duplicated().sum())
    df = df.drop_duplicates(subset=["ID"], keep="first")

    bool_cols = [
        "Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit", "Railway",
        "Roundabout", "Station", "Stop", "Traffic_Calming", "Traffic_Signal", "Turning_Loop",
    ]
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].fillna(False).astype(bool)

    df["Severity"] = pd.to_numeric(df["Severity"], errors="coerce")
    quality_audit["invalid_severity_rows"] = int((~df["Severity"].between(1, 4)).sum())
    df = df[df["Severity"].between(1, 4)].copy()
    df["Severity"] = df["Severity"].astype(int)
    for col in ["Street", "City", "County"]:
        if col in df.columns:
            df[col] = df[col].fillna("UNKNOWN").astype(str).str.strip()
    if "Source" in df.columns:
        df["Source"] = df["Source"].fillna("UNKNOWN").astype(str).str.strip()
    df["Is_Night"] = (df.get("Sunrise_Sunset", pd.Series("Day", index=df.index)).fillna("Day") == "Night").astype(int)
    if "End_Time" in df.columns:
        local_end = df["End_Time"].astype(str).str.slice(0, 19)
        parsed_end = pd.to_datetime(local_end, format="%Y-%m-%d %H:%M:%S", errors="coerce")
        duration_hours = (parsed_end - df["Start_Time"]).dt.total_seconds() / 3600.0
        quality_audit["end_time_parse_failures"] = int(parsed_end.isna().sum())
        quality_audit["negative_duration_rows"] = int((duration_hours < 0).sum())
        quality_audit["duration_over_24h_rows"] = int((duration_hours > 24).sum())
        quality_audit["duration_over_7d_rows"] = int((duration_hours > 168).sum())
    else:
        quality_audit.update({
            "end_time_parse_failures": None,
            "negative_duration_rows": None,
            "duration_over_24h_rows": None,
            "duration_over_7d_rows": None,
        })
    if state == "CO":
        quality_audit["south_of_colorado_boundary_lat_37_rows"] = int((df["Start_Lat"] < 37.0).sum())
        quality_audit["north_of_colorado_boundary_lat_41_rows"] = int((df["Start_Lat"] > 41.0).sum())

    result = df.sort_values(["Year", "Start_Time", "ID"]).reset_index(drop=True)
    quality_audit["rows_after_cleaning"] = int(len(result))
    quality_audit["years_after_cleaning"] = sorted(int(y) for y in result["Year"].unique())
    quality_audit["source_field_present"] = "Source" in result.columns
    result.attrs["quality_audit"] = quality_audit
    return result
