"""Dataset quality ledger and descriptive EDA outputs."""

from __future__ import annotations

import json
from pathlib import Path

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from folium.plugins import HeatMap

from .config import CHARTS_DIR, MAPS_DIR, OUTPUT_DIR, TABLES_DIR


def generate_data_quality_deliverables(crashes: pd.DataFrame, state: str) -> dict:
    """Write quality tables, a concise report, and descriptive EDA figures.

    No rows are removed here. The loader's cleaning ledger is retained so users
    can see which values were missing before locality labels were filled.
    """
    for path in (CHARTS_DIR, MAPS_DIR, TABLES_DIR, OUTPUT_DIR):
        path.mkdir(parents=True, exist_ok=True)
    df = crashes.copy()
    if df.empty:
        raise ValueError("Cannot generate data-quality outputs from an empty dataframe")

    load_audit = dict(crashes.attrs.get("quality_audit", {}))
    year_counts = df.groupby("Year", as_index=False).agg(
        records=("ID", "count"), counties=("County", "nunique"), cities=("City", "nunique")
    )
    severity_counts = (
        df.groupby("Severity", as_index=False).size().rename(columns={"size": "records"})
    )
    severity_by_year = (
        df.pivot_table(index="Year", columns="Severity", values="ID", aggfunc="count", fill_value=0)
        .rename_axis(columns="Severity")
        .reset_index()
    )
    monthly_counts = (
        df.assign(Month=df["Start_Time"].dt.month)
        .groupby(["Year", "Month"], as_index=False).size().rename(columns={"size": "records"})
    )
    month_values = df["Start_Time"].dt.month
    season = pd.Series(
        np.select(
            [month_values.isin([12, 1, 2]), month_values.isin([3, 4, 5]),
             month_values.isin([6, 7, 8]), month_values.isin([9, 10, 11])],
            ["Winter", "Spring", "Summer", "Fall"], default="Unknown",
        ), index=df.index, name="Season",
    )
    season_counts = (
        df.assign(Season=season)
        .groupby(["Year", "Season"], as_index=False).size().rename(columns={"size": "records"})
    )
    county_counts = (
        df.groupby("County", as_index=False).size().rename(columns={"size": "records"})
        .sort_values("records", ascending=False)
    )
    missing_before = load_audit.get("missing_values_before_cleaning", {})
    missing_rows = []
    for col in df.columns:
        missing_rows.append({
            "column": col,
            "missing_before_cleaning": int(missing_before.get(col, 0)),
            "missing_after_cleaning": int(df[col].isna().sum()),
            "missing_pct_after_cleaning": float(100 * df[col].isna().mean()),
        })
    missing_table = pd.DataFrame(missing_rows).sort_values(
        ["missing_before_cleaning", "missing_after_cleaning"], ascending=False
    )
    missing_table.to_csv(TABLES_DIR / "missing_values.csv", index=False)
    year_counts.to_csv(TABLES_DIR / "yearly_coverage.csv", index=False)
    severity_counts.to_csv(TABLES_DIR / "severity_distribution.csv", index=False)
    severity_by_year.to_csv(TABLES_DIR / "severity_by_year.csv", index=False)
    monthly_counts.to_csv(TABLES_DIR / "monthly_accidents.csv", index=False)
    season_counts.to_csv(TABLES_DIR / "seasonal_accidents.csv", index=False)
    county_counts.to_csv(TABLES_DIR / "county_accidents.csv", index=False)

    end_time = pd.to_datetime(
        df.get("End_Time", pd.Series(index=df.index, dtype=object)).astype(str).str.slice(0, 19),
        format="%Y-%m-%d %H:%M:%S", errors="coerce",
    )
    duration_hours = (end_time - df["Start_Time"]).dt.total_seconds() / 3600.0
    coord_valid = (
        df["Start_Lat"].between(-90, 90) & df["Start_Lng"].between(-180, 180)
    )
    south_boundary_flags = (df["Start_Lat"] < 37.0) if state.upper() == "CO" else pd.Series(False, index=df.index)
    north_boundary_flags = (df["Start_Lat"] > 41.0) if state.upper() == "CO" else pd.Series(False, index=df.index)
    quality = {
        "state": state.upper(),
        "rows_after_cleaning": int(len(df)),
        "columns_after_cleaning": list(df.columns),
        "years": [int(x) for x in sorted(df["Year"].unique())],
        "rows_by_year": {str(int(r.Year)): int(r.records) for r in year_counts.itertuples()},
        "severity_counts": {str(int(r.Severity)): int(r.records) for r in severity_counts.itertuples()},
        "missing_values_before_cleaning": missing_before,
        "missing_values_after_cleaning": {
            str(col): int(n) for col, n in df.isna().sum().items()
        },
        "exact_duplicates_after_cleaning": int(df.duplicated().sum()),
        "duplicate_ids_after_cleaning": int(df["ID"].duplicated().sum()),
        "invalid_global_coordinates_after_cleaning": int((~coord_valid).sum()),
        "south_of_colorado_boundary_lat_37_retained": int(south_boundary_flags.sum()),
        "north_of_colorado_boundary_lat_41_retained": int(north_boundary_flags.sum()),
        "start_time_missing_after_cleaning": int(df["Start_Time"].isna().sum()),
        "end_time_parse_failures_after_cleaning": int(end_time.isna().sum()),
        "negative_durations": int((duration_hours < 0).sum()),
        "durations_over_24h": int((duration_hours > 24).sum()),
        "durations_over_7d": int((duration_hours > 168).sum()),
        "duration_hours_quantiles": {
            str(q): (float(duration_hours.quantile(q)) if duration_hours.notna().any() else None)
            for q in (0.5, 0.9, 0.99, 1.0)
        },
        "unique_counties": int(df["County"].nunique()),
        "unique_cities": int(df["City"].nunique()),
        "unique_street_labels": int(df["Street"].nunique()),
        "exact_coordinate_repeat_share": float(df.duplicated(["Start_Lat", "Start_Lng"]).mean()),
        "source_field_present": "Source" in df.columns,
        "load_cleaning_ledger": load_audit,
    }
    with open(TABLES_DIR / "data_quality.json", "w", encoding="utf-8") as stream:
        json.dump(quality, stream, indent=2, allow_nan=False)

    _plot_yearly_trend(year_counts, state)
    _plot_severity(severity_counts, severity_by_year, state)
    _plot_monthly_pattern(monthly_counts, state)
    _plot_geography(df, state)
    _plot_counties(county_counts, state)
    density_map_path = _make_density_map(df, state)

    missing_markdown = "\n".join(
        f"| `{r.column}` | {r.missing_before_cleaning:,} | {r.missing_after_cleaning:,} |"
        for r in missing_table.itertuples() if r.missing_before_cleaning or r.missing_after_cleaning
    )
    year_markdown = "\n".join(
        f"| {int(r.Year)} | {int(r.records):,} | {int(r.counties)} | {int(r.cities)} |"
        for r in year_counts.itertuples()
    )
    report = f"""# Data quality and exploratory analysis: {state.upper()}

## Scope and cleaning

This run contains {len(df):,} {state.upper()} records from {int(df['Year'].min())} through {int(df['Year'].max())}. The input extract does not include 2022-2023. `Start_Time` is parsed as the source's local wall-clock time so late-night records are not shifted across calendar years. Rows with unusable IDs, start times, coordinates outside global latitude/longitude bounds, or severity outside 1-4 are excluded by the loader. Weather and roadway feature missingness does not remove a record. The loader's exact row counts are in `outputs/tables/data_quality.json`.

| Check | Result |
|---|---:|
| Exact duplicate rows before cleaning | {int(load_audit.get('exact_duplicate_rows_before_cleaning', 0)):,} |
| Duplicate IDs before cleaning | {int(load_audit.get('duplicate_ids_before_cleaning', 0)):,} |
| Invalid global coordinates before cleaning | {int(load_audit.get('invalid_global_coordinates', 0)):,} |
| Start-time parse failures | {int(load_audit.get('start_time_parse_failures', 0)):,} |
| Negative incident-clearance durations | {int(load_audit.get('negative_duration_rows', 0) or 0):,} |
| Durations over 24 hours | {int(load_audit.get('duration_over_24h_rows', 0) or 0):,} |
| Durations over 7 days | {int(load_audit.get('duration_over_7d_rows', 0) or 0):,} |
| CO-labeled coordinates south of latitude 37 (retained and flagged) | {int(load_audit.get('south_of_colorado_boundary_lat_37_rows', 0)):,} |
| CO-labeled coordinates north of latitude 41 (retained and flagged) | {int(load_audit.get('north_of_colorado_boundary_lat_41_rows', 0)):,} |

`End_Time - Start_Time` can represent how long an incident affected traffic. Long values are flagged for review and retained because this field is not a verified crash-occurrence duration. The Colorado boundary check is a simple latitude screen, not a polygon validation. Twelve records lie outside the 37-41 degree latitude range in the supplied extract: six south of 37 degrees and six north of 41 degrees. They remain in the analysis with that limitation visible.

## Missing values before cleaning

| Column | Missing before cleaning | Missing after cleaning |
|---|---:|---:|
{missing_markdown}

## Annual coverage

| Year | Records | Counties | Cities |
|---:|---:|---:|---:|
{year_markdown}

The sharp rise in recorded volume and changes in the Severity distribution are consistent with changing data coverage or reporting. The `Source` column is absent, so this extract cannot identify which provider produced a record. Severity is a traffic-impact label, not an injury or fatality outcome.

## Generated EDA

- Annual trend: `outputs/charts/annual_accident_trend.png`
- Severity distribution by class and year: `outputs/charts/severity_distribution.png`
- Monthly and seasonal patterns: `outputs/charts/monthly_accidents_by_year.png`
- Geographic crash distribution and county concentration: `outputs/charts/geographic_accident_distribution.png`, `outputs/charts/county_concentration.png`
- Point density map: `{Path(density_map_path).as_posix()}`
- Missingness and detailed data checks: `outputs/tables/missing_values.csv`, `outputs/tables/data_quality.json`

## Interpretation limits

The supplied extract has no traffic volume and no complete road inventory. Counts describe records in this source, not exposure-adjusted crash risk. The 2022-2023 period is absent from the local extract, so no later-year robustness claim is made.
"""
    (OUTPUT_DIR / "data_quality_report.md").write_text(report, encoding="utf-8")
    return quality


def _plot_yearly_trend(years: pd.DataFrame, state: str) -> None:
    fig, ax = plt.subplots(figsize=(8.7, 4.8), dpi=180)
    ax.plot(years["Year"], years["records"], color="#007F86", linewidth=2.5, marker="o")
    for row in years.itertuples():
        ax.annotate(f"{row.records:,}", (row.Year, row.records), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
    ax.set(title=f"Recorded accidents by year in {state.upper()}", xlabel="Start year", ylabel="Records in supplied extract")
    ax.set_xticks(years["Year"])
    ax.grid(axis="y", alpha=0.22)
    fig.text(0.5, 0.01, "Record volume reflects dataset coverage and reporting as well as road safety.", ha="center", fontsize=8, color="#52606D")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(CHARTS_DIR / "annual_accident_trend.png", bbox_inches="tight")
    plt.close(fig)


def _plot_severity(counts: pd.DataFrame, by_year: pd.DataFrame, state: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=180)
    palette = ["#6B7C93", "#007F86", "#E07A32", "#9B3A45"]
    bars = axes[0].bar(counts["Severity"].astype(str), counts["records"], color=palette)
    axes[0].set(title="All records by Severity label", xlabel="Dataset Severity class", ylabel="Records")
    axes[0].grid(axis="y", alpha=0.2)
    for bar, value in zip(bars, counts["records"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}", ha="center", va="bottom", fontsize=8)
    classes = [c for c in by_year.columns if c != "Year"]
    bottom = np.zeros(len(by_year), dtype=float)
    for cls, color in zip(classes, palette):
        values = by_year[cls].to_numpy(dtype=float)
        axes[1].bar(by_year["Year"].astype(str), values, bottom=bottom, label=f"Severity {cls}", color=color)
        bottom += values
    axes[1].set(title="Severity label mix by year", xlabel="Year", ylabel="Records")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.2)
    fig.suptitle(f"Severity labels in {state.upper()} (traffic impact, not injury level)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "severity_distribution.png", bbox_inches="tight")
    plt.close(fig)


def _plot_monthly_pattern(months: pd.DataFrame, state: str) -> None:
    pivot = months.pivot(index="Year", columns="Month", values="records").fillna(0)
    matrix = pivot.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)
    image = axes[0].imshow(matrix, aspect="auto", cmap="YlGnBu")
    axes[0].set(title="Records by year and month", xlabel="Month", ylabel="Year")
    axes[0].set_xticks(np.arange(12), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    axes[0].set_yticks(np.arange(len(pivot)), pivot.index)
    fig.colorbar(image, ax=axes[0], label="Records")
    monthly_total = months.groupby("Month")["records"].sum().reindex(range(1, 13), fill_value=0)
    axes[1].bar(monthly_total.index, monthly_total.values, color="#007F86")
    axes[1].set(title="Monthly total across supplied years", xlabel="Month", ylabel="Records")
    axes[1].set_xticks(range(1, 13))
    axes[1].grid(axis="y", alpha=0.2)
    fig.suptitle(f"Monthly pattern in {state.upper()} (counts, not exposure-adjusted rates)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "monthly_accidents_by_year.png", bbox_inches="tight")
    plt.close(fig)


def _plot_geography(df: pd.DataFrame, state: str) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 7.0), dpi=180)
    scatter = ax.scatter(
        df["Start_Lng"], df["Start_Lat"], c=df["Year"], cmap="viridis",
        s=6, alpha=0.38, linewidths=0, rasterized=True,
    )
    ax.set(title=f"Crash coordinates in the supplied {state.upper()} extract", xlabel="Longitude (degrees)", ylabel="Latitude (degrees)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.16)
    fig.colorbar(scatter, ax=ax, label="Start year")
    fig.text(0.5, 0.01, "Each point is a recorded incident; points do not show traffic exposure or road geometry.", ha="center", fontsize=8, color="#52606D")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(CHARTS_DIR / "geographic_accident_distribution.png", bbox_inches="tight")
    plt.close(fig)


def _plot_counties(counties: pd.DataFrame, state: str) -> None:
    top = counties.head(15).sort_values("records")
    fig, ax = plt.subplots(figsize=(8.5, 6.3), dpi=180)
    ax.barh(top["County"], top["records"], color="#007F86")
    ax.set(title=f"Top 15 counties by recorded incidents in {state.upper()}", xlabel="Records", ylabel="County")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "county_concentration.png", bbox_inches="tight")
    plt.close(fig)


def _make_density_map(df: pd.DataFrame, state: str) -> str:
    center = [float(df["Start_Lat"].median()), float(df["Start_Lng"].median())]
    m = folium.Map(location=center, zoom_start=6, tiles="OpenStreetMap", control_scale=True)
    points = df[["Start_Lat", "Start_Lng"]].dropna().to_numpy().tolist()
    HeatMap(points, name="Recorded incident density", radius=11, blur=9, min_opacity=0.25).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    title = f"{state.upper()} recorded incident density (2016-2021)"
    m.get_root().html.add_child(folium.Element(
        f'<div style="position:fixed;top:14px;left:50px;z-index:9999;background:white;padding:8px 12px;border:1px solid #aaa;">'
        f'<b>{title}</b><br><span style="font-size:12px">Point density of source records, not exposure-adjusted risk</span></div>'
    ))
    path = MAPS_DIR / "accident_density_map.html"
    m.save(str(path))
    return str(path)
