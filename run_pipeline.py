"""Run the complete data, model, validation, map, and report pipeline."""

import argparse
import json
from datetime import datetime, timezone

from src.config import (
    DEFAULT_STATE, TOP_K_SITES, TABLES_DIR, TRAIN_YEARS, TEST_YEARS,
    INTERSECTION_EPS_M, STRETCH_BIN_M, STRETCH_CROSS_BIN_M,
    INTERSECTION_MATCH_M, STRETCH_MATCH_M,
    RANDOM_SEED,
)
from src.data_loader import load_state_accidents
from src.site_grouping import build_sites_and_assign, generate_all_sites_map, spatial_threshold_sensitivity
from src.data_quality import generate_data_quality_deliverables
from src.expected_model import fit_and_compare_spf
from src.empirical_bayes import compute_empirical_bayes
from src.validation import evaluate_rankings_2020_2021
from src.deliverables import (
    generate_analysis_report,
    generate_indian_highway_design,
    generate_top3_site_sheet_pdf,
    generate_top50_map,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Case Study 3: Empirical Bayes Accident Blackspots")
    parser.add_argument("--state", default=DEFAULT_STATE, help="Two-letter US state code (default: CO)")
    parser.add_argument("--top-k", type=int, default=TOP_K_SITES, help="Number of sites in the safety ranking")
    parser.add_argument(
        "--input", "--input-parquet", dest="input_path",
        help="Optional Kaggle CSV or Parquet path for a state without a local cache",
    )
    args = parser.parse_args()
    state = args.state.upper()
    if args.top_k < 3:
        parser.error("--top-k must be at least 3 so the top-three site sheet can be generated")

    print(f"[1/6] Loading {state} records for 2016-2021")
    crashes = load_state_accidents(state=state, input_path=args.input_path)
    train_n = int(crashes["Year"].isin(TRAIN_YEARS).sum())
    test_n = int(crashes["Year"].isin(TEST_YEARS).sum())
    if train_n == 0 or test_n == 0:
        raise ValueError(f"State {state} needs records in both training years {TRAIN_YEARS} and test years {TEST_YEARS}")
    load_audit = crashes.attrs.get("quality_audit", {})
    source_values = crashes["Source"].fillna("").astype(str).str.strip().str.upper() if "Source" in crashes else None
    missing_source_labels = {"", "UNKNOWN", "NOT_PROVIDED", "NOT PROVIDED", "NAN", "NONE"}
    data_summary = {
        "total_records": int(len(crashes)),
        "first_year": int(crashes["Year"].min()),
        "last_year": int(crashes["Year"].max()),
        "train_records": train_n,
        "test_records": test_n,
        "source_field_available": bool(source_values is not None and (~source_values.isin(missing_source_labels)).any()),
        "exact_duplicate_rows": int(load_audit.get("exact_duplicate_rows_before_cleaning", 0)),
        "duplicate_ids": int(load_audit.get("duplicate_ids_before_cleaning", 0)),
        "duration_over_24h": int(load_audit.get("duration_over_24h_rows", 0) or 0),
        "duration_over_7d": int(load_audit.get("duration_over_7d_rows", 0) or 0),
        "loader_quality_audit": load_audit,
    }

    print("[2/6] Writing data-quality and EDA outputs")
    data_quality = generate_data_quality_deliverables(crashes, state)

    print("[3/6] Defining training sites and attaching the held-out period")
    sites, assigned = build_sites_and_assign(crashes)
    all_sites_map = generate_all_sites_map(sites, state)
    spatial_sensitivity = spatial_threshold_sensitivity(crashes)

    print("[4/6] Fitting Poisson and Negative Binomial SPFs")
    sites_spf, diagnostics = fit_and_compare_spf(sites, exposure_years=len(TRAIN_YEARS))
    print(
        f"Poisson AIC={diagnostics['poisson_aic']:,.1f}, dispersion={diagnostics['poisson_pearson_dispersion']:.2f}; "
        f"NB2 AIC={diagnostics['nb_aic']:,.1f}, alpha={diagnostics['nb_alpha']:.4f}, "
        f"dispersion={diagnostics['nb_pearson_dispersion']:.2f}"
    )
    sites_eb = compute_empirical_bayes(
        sites_spf, diagnostics["nb_alpha"], diagnostics["severity_nb_alpha"]
    )

    print("[5/6] Scoring the 2020-2021 holdout and robustness checks")
    metrics = evaluate_rankings_2020_2021(
        sites_eb,
        assigned,
        top_k=args.top_k,
        state=state,
        spatial_sensitivity=spatial_sensitivity,
        nb_alpha=diagnostics["nb_alpha"],
        model_parameter_count=diagnostics["n_model_parameters"],
    )

    print("[6/6] Writing maps, site sheets, and reports")
    top_map = generate_top50_map(sites_eb, state, top_k=args.top_k)
    site_sheet = generate_top3_site_sheet_pdf(sites_eb, state)
    design_doc = generate_indian_highway_design(state)
    report = generate_analysis_report(state, data_summary, diagnostics, metrics, sites_eb)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLES_DIR / "spf_diagnostics.json", "w", encoding="utf-8") as stream:
        json.dump(diagnostics, stream, indent=2)
    metadata = {
        "state": state,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_summary": data_summary,
        "training_years": list(TRAIN_YEARS),
        "test_years": list(TEST_YEARS),
        "top_k": args.top_k,
        "site_count": int(len(sites_eb)),
        "site_grouping": {
            "intersection_radius_m": INTERSECTION_EPS_M,
            "stretch_bin_m": STRETCH_BIN_M,
            "stretch_cross_track_band_m": STRETCH_CROSS_BIN_M,
            "intersection_match_m": INTERSECTION_MATCH_M,
            "stretch_match_m": STRETCH_MATCH_M,
            "catalog_period": list(TRAIN_YEARS),
            "test_assignment": "same site type, nearest centroid within distance; street/county consistency flagged",
        },
        "model": "NB2 with road class, county, site type, and mapped controls; no AADT available",
        "data_source_path": args.input_path or f"data/us_accidents_{state}.parquet",
        "random_seed": RANDOM_SEED,
        "data_quality_summary": {
            "exact_duplicate_rows_after_cleaning": data_quality["exact_duplicates_after_cleaning"],
            "invalid_global_coordinates_after_cleaning": data_quality["invalid_global_coordinates_after_cleaning"],
            "south_of_colorado_boundary_lat_37_retained": data_quality["south_of_colorado_boundary_lat_37_retained"],
            "north_of_colorado_boundary_lat_41_retained": data_quality["north_of_colorado_boundary_lat_41_retained"],
        },
        "outputs": {
            "density_map": "outputs/maps/accident_density_map.html",
            "analysis_report": "outputs/analysis_report.md",
            "data_quality_report": "outputs/data_quality_report.md",
            "top3_site_sheet": "output/pdf/top3_site_sheet.pdf",
            "dashboard": "app/app.py",
        },
    }
    with open(TABLES_DIR / "run_metadata.json", "w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)

    print("\nPipeline complete")
    print(f"All-sites map: {all_sites_map}")
    print(f"Top-{args.top_k} map: {top_map}")
    print(f"Top-three sheet: {site_sheet}")
    print(f"Indian highway design: {design_doc}")
    print(f"Analysis report: {report}")
    print(
        f"Top-{args.top_k} holdout counts: raw={metrics['raw_top50']['test_crashes_2020_2021']:,}, "
        f"EB frequency={metrics['eb_psi_top50']['test_crashes_2020_2021']:,}, "
        f"EB severity-weighted={metrics['eb_sev_top50']['test_crashes_2020_2021']:,}; "
        f"catalog match={metrics['test_catalog_match_rate_pct']:.1f}%"
    )
    print("The submitted PowerPoint is a separate deliverable in presentation/.")


if __name__ == "__main__":
    main()
