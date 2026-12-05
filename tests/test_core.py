"""Regression tests for the data, spatial, model, EB, ranking, and report paths."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import data_loader, data_quality, deliverables, empirical_bayes, expected_model, site_grouping, validation


def make_crash(
    crash_id: str,
    start: str,
    lat: float,
    lng: float,
    street: str = "Main St",
    severity: int = 2,
    state: str = "CO",
    county: str = "Denver",
    weather: str | None = "Clear",
) -> dict:
    end = start if start == "invalid" else f"{start[:10]} 01:00:00"
    row = {
        "ID": crash_id,
        "Severity": severity,
        "Start_Time": start,
        "End_Time": end,
        "Start_Lat": lat,
        "Start_Lng": lng,
        "State": state,
        "Street": street,
        "City": "Denver",
        "County": county,
        "Weather_Condition": weather,
        "Visibility(mi)": 10.0,
        "Precipitation(in)": 0.0,
        "Sunrise_Sunset": "Day",
    }
    for feature in [
        "Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit",
        "Railway", "Roundabout", "Station", "Stop", "Traffic_Calming",
        "Traffic_Signal", "Turning_Loop",
    ]:
        row[feature] = False
    return row


def make_sites(n: int = 70) -> pd.DataFrame:
    rows = []
    for i in range(n):
        observed = max(0, 25 - i // 3)
        future = 1 if i < 12 else 0
        rows.append({
            "site_id": f"S{i:03d}",
            "site_type": "Road Stretch" if i % 2 else "Intersection",
            "street": f"Route {i}", "city": "Denver", "county": "Denver",
            "lat": 39.0 + i * 0.001, "lng": -105.0,
            "obs_2016_2019": observed, "obs_2019": observed // 2,
            "expected_4yr_pois": max(observed * 0.75, 0.5),
            "expected_4yr_nb": max(observed * 0.8, 0.5),
            "expected_sev1_4yr": max(observed * 0.005, 0.001),
            "expected_sev2_4yr": max(observed * 0.60, 0.001),
            "expected_sev3_4yr": max(observed * 0.25, 0.001),
            "expected_sev4_4yr": max(observed * 0.03, 0.001),
            "eb_expected_4yr": max(observed * 0.9, 0.5),
            "eb_variance_4yr": 1.0, "eb_ci95_low_4yr": 0.1,
            "eb_ci95_high_4yr": max(observed * 1.2, 0.6),
            "eb_std_error_4yr": 1.0,
            "psi_excess_4yr": 1.0, "psi_excess_ci95_low_4yr": -1.0,
            "psi_excess_ci95_high_4yr": 2.0, "eb_weight": 0.5,
            "psi_sev_weighted": float(100 - i),
            "rank_raw": i + 1, "rank_raw_2019": i + 1,
            "rank_eb_psi": n - i, "rank_eb_sev": i + 1,
            "rank_eb_sev_linear_1_2_3_4": i + 1,
            "rank_eb_sev_moderate_1_2_4_8": i + 1,
            "rank_eb_sev_primary_1_2_5_10": i + 1,
            "psi_sev_weighted_linear_1_2_3_4": float(100 - i),
            "psi_sev_weighted_moderate_1_2_4_8": float(100 - i),
            "psi_sev_weighted_primary_1_2_5_10": float(100 - i),
            "obs_2020_2021": future,
            "obs_2020_2021_high_confidence": future,
            "sev1_train": 0, "sev2_train": max(observed - 2, 0),
            "sev3_train": 2 if observed else 0, "sev4_train": 0,
            "sev1_test": 0, "sev2_test": future, "sev3_test": 0, "sev4_test": 0,
            "sev3_4_test": 0,
            "sev1_test_high_confidence": 0, "sev2_test_high_confidence": future,
            "sev3_test_high_confidence": 0, "sev4_test_high_confidence": 0,
            "sev3_4_test_high_confidence": 0,
            "has_signal": 0.0, "has_junction": 0.0, "has_crossing": 0.0,
            "has_stop": 0.0, "has_roundabout": 0.0, "has_railway": 0.0,
            "first_accident_date": pd.Timestamp("2016-01-01"),
            "last_accident_date": pd.Timestamp("2019-12-31"),
            "mean_visibility": 10.0, "precip_share": 0.0,
        })
    return pd.DataFrame(rows)


class DataLoadingTests(unittest.TestCase):
    def test_preprocessing_filters_core_errors_but_keeps_missing_weather(self):
        rows = [
            make_crash("keep-1", "2016-01-01 00:30:00", 39.0, -105.0, weather=None),
            make_crash("keep-1", "2016-01-01 00:30:00", 39.0, -105.0, weather=None),
            make_crash("bad-coordinate", "2017-01-01 00:30:00", 100.0, -105.0),
            make_crash("bad-time", "invalid", 39.0, -105.0),
            make_crash("bad-severity", "2018-01-01 00:30:00", 39.0, -105.0, severity=5),
            make_crash("out-year", "2022-01-01 00:30:00", 39.0, -105.0),
            make_crash("out-state", "2019-01-01 00:30:00", 40.0, -111.0, state="UT"),
            make_crash("keep-2", "2020-02-01 00:30:00", 39.0001, -105.0, severity=3),
        ]
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            csv_path = temp_path / "synthetic.csv"
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            with patch.object(data_loader, "DATA_DIR", temp_path / "cache"):
                result = data_loader.load_state_accidents("CO", input_path=csv_path)
        self.assertEqual(len(result), 2)
        self.assertTrue(result["Weather_Condition"].isna().any())
        self.assertEqual(result["State"].unique().tolist(), ["CO"])
        self.assertTrue(result["Year"].between(2016, 2021).all())
        audit = result.attrs["quality_audit"]
        self.assertEqual(audit["exact_duplicate_rows_before_cleaning"], 1)
        self.assertEqual(audit["duplicate_ids_before_cleaning"], 1)
        self.assertEqual(audit["invalid_global_coordinates"], 1)
        self.assertEqual(audit["start_time_parse_failures"], 1)
        self.assertEqual(audit["invalid_severity_rows"], 1)
        self.assertEqual(audit["rows_outside_2016_2021"], 1)


class SpatialTests(unittest.TestCase):
    def test_intersection_dbscan_preserves_singletons(self):
        frame = pd.DataFrame({
            "Start_Lat": [39.0, 39.0001, 39.01],
            "Start_Lng": [-105.0, -105.0, -105.0],
        }, index=[1, 5, 9])
        labels = site_grouping._cluster_intersections(frame, eps_m=50)
        self.assertEqual(labels.loc[1], labels.loc[5])
        self.assertNotEqual(labels.loc[1], labels.loc[9])
        self.assertEqual(labels.nunique(), 2)

    def test_stretch_bins_follow_road_distance(self):
        frame = pd.DataFrame({
            "Start_Lat": [39.0, 39.0, 39.0, 39.0],
            "Start_Lng": [-105.0, -104.998, -104.996, -104.994],
            "Street": ["Main St"] * 4,
        })
        labels = site_grouping._cluster_road_stretches(frame, bin_m=250)
        self.assertGreaterEqual(labels.nunique(), 2)
        self.assertTrue(labels.notna().all())

    def test_cross_track_bands_split_parallel_road_rows(self):
        frame = pd.DataFrame({
            "Start_Lat": [39.0, 39.0, 39.0 + 300 / 111_194, 39.0 + 300 / 111_194],
            "Start_Lng": [-105.0, -104.9955, -105.0, -104.9955],
            "Street": ["Parallel Rd"] * 4,
        })
        labels = site_grouping._cluster_road_stretches(frame, bin_m=500, cross_bin_m=250)
        self.assertEqual(labels.nunique(), 2)
        self.assertEqual(labels.iloc[0], labels.iloc[1])
        self.assertEqual(labels.iloc[2], labels.iloc[3])
        self.assertNotEqual(labels.iloc[0], labels.iloc[2])

    def test_catalog_is_frozen_and_future_match_quality_is_exposed(self):
        rows = [
            make_crash("train-1", "2016-01-01 00:30:00", 39.0, -105.0),
            make_crash("train-2", "2019-01-01 00:30:00", 39.0001, -105.0),
            make_crash("future-match", "2020-01-01 00:30:00", 39.00012, -105.0),
            make_crash("future-far", "2021-01-01 00:30:00", 40.0, -104.0),
        ]
        crashes = pd.DataFrame(rows)
        crashes["Start_Time"] = pd.to_datetime(crashes["Start_Time"])
        crashes["Year"] = crashes["Start_Time"].dt.year
        crashes["Is_Night"] = 0
        sites, assigned = site_grouping.build_sites_and_assign(crashes)
        test = assigned[assigned["Year"] >= 2020]
        self.assertEqual(len(sites), 1)
        self.assertAlmostEqual(float(sites.iloc[0]["lat"]), np.mean([39.0, 39.0001]), places=6)
        self.assertEqual(int(sites.iloc[0]["obs_2016_2019"]), 2)
        self.assertEqual(int(sites.iloc[0]["obs_2020_2021"]), 1)
        self.assertIn("max_site_radius_m", sites.columns)
        self.assertFalse(bool(sites.iloc[0]["spatial_extent_flag"]))
        matched = test.loc[test["ID"] == "future-match"].iloc[0]
        unmatched = test.loc[test["ID"] == "future-far"].iloc[0]
        self.assertTrue(bool(matched["match_high_confidence"]))
        self.assertEqual(matched["match_quality"], "road_and_county_consistent")
        self.assertTrue(pd.isna(unmatched["site_id"]))
        self.assertEqual(unmatched["match_status"], "unmatched")

    def test_skewed_stretch_centroid_is_flagged_against_match_radius(self):
        lat = 39.0
        longitude_step = 450.0 / (6_371_000.0 * np.pi / 180.0 * np.cos(np.deg2rad(lat)))
        rows = [
            make_crash(f"skew-{i}", f"2016-01-{(i % 28) + 1:02d} 00:30:00", lat, -105.0)
            for i in range(20)
        ]
        rows.append(make_crash("skew-end", "2016-02-01 00:30:00", lat, -105.0 + longitude_step))
        crashes = pd.DataFrame(rows)
        crashes["Start_Time"] = pd.to_datetime(crashes["Start_Time"])
        crashes["Year"] = crashes["Start_Time"].dt.year
        crashes["Is_Night"] = 0
        sites, _ = site_grouping.build_sites_and_assign(crashes)
        self.assertEqual(len(sites), 1)
        self.assertGreater(sites.iloc[0]["max_site_radius_m"], site_grouping.STRETCH_MATCH_M)
        self.assertTrue(bool(sites.iloc[0]["spatial_extent_flag"]))


class ModelAndEmpiricalBayesTests(unittest.TestCase):
    def test_count_model_predictions_are_finite_and_nonnegative(self):
        rng = np.random.default_rng(44)
        n = 120
        frame = pd.DataFrame({
            "site_type": np.where(np.arange(n) % 2, "Road Stretch", "Intersection"),
            "street": np.where(np.arange(n) % 3, "Main St", "I-25 N"),
            "county": np.where(np.arange(n) % 4, "Denver", "Adams"),
            "has_signal": (np.arange(n) % 5 == 0).astype(float),
            "has_junction": (np.arange(n) % 7 == 0).astype(float),
            "has_crossing": (np.arange(n) % 6 == 0).astype(float),
            "has_stop": (np.arange(n) % 8 == 0).astype(float),
            "has_roundabout": 0.0,
            "has_railway": 0.0,
        })
        latent = rng.gamma(shape=2.0, scale=0.8, size=n)
        frame["sev1_train"] = 0
        frame["sev2_train"] = rng.poisson(1.1 * latent)
        frame["sev3_train"] = rng.poisson(0.65 * latent)
        frame["sev4_train"] = rng.poisson(0.25 * latent)
        frame["obs_2016_2019"] = frame[["sev1_train", "sev2_train", "sev3_train", "sev4_train"]].sum(axis=1)
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(expected_model, "CHARTS_DIR", Path(temp)):
                fitted, diagnostics = expected_model.fit_and_compare_spf(frame, exposure_years=4)
        self.assertTrue(np.isfinite(fitted["expected_4yr_nb"]).all())
        self.assertTrue((fitted["expected_4yr_nb"] >= 0).all())
        self.assertGreater(diagnostics["nb_alpha"], 0)
        self.assertEqual(diagnostics["expected_4yr_nb_negative_or_nonfinite"], 0)
        self.assertEqual(diagnostics["severity_models"]["1"]["status"], "unestimable_no_training_observations")
        for severity in (2, 3, 4):
            self.assertTrue(np.isfinite(fitted[f"expected_sev{severity}_4yr"]).all())
            self.assertTrue(diagnostics["severity_models"][str(severity)]["converged"])
        self.assertEqual(
            diagnostics["training_catalog_all_positive"],
            bool((fitted["obs_2016_2019"] > 0).all()),
        )
        self.assertEqual(
            diagnostics["training_catalog_zero_count_sites"],
            int((fitted["obs_2016_2019"] == 0).sum()),
        )

    def test_eb_posterior_mean_variance_and_severity_sensitivity(self):
        sites = make_sites(60)
        sites.loc[0, "obs_2016_2019"] = 12
        sites.loc[0, "expected_4yr_nb"] = 4.0
        sites.loc[0, "sev2_train"] = 10
        sites.loc[0, "sev3_train"] = 2
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            with patch.object(empirical_bayes, "TABLES_DIR", temp_path / "tables"), patch.object(empirical_bayes, "CHARTS_DIR", temp_path / "charts"):
                result = empirical_bayes.compute_empirical_bayes(
                    sites,
                    alpha_nb=0.5,
                    alpha_by_severity={1: 0.0, 2: 0.2, 3: 0.4, 4: 0.7},
                )
        row = result.loc[result["site_id"] == "S000"].iloc[0]
        expected_mean = 4.0 * (2.0 + 12.0) / (2.0 + 4.0)
        expected_variance = 4.0 ** 2 * (2.0 + 12.0) / (2.0 + 4.0) ** 2
        self.assertAlmostEqual(row["eb_expected_4yr"], expected_mean, places=10)
        self.assertAlmostEqual(row["eb_variance_4yr"], expected_variance, places=10)
        self.assertLess(row["eb_ci95_low_4yr"], row["eb_ci95_high_4yr"])
        expected_weighted = 0.0
        for severity, weight in {1: 1, 2: 2, 3: 5, 4: 10}.items():
            expected_class = row[f"expected_sev{severity}_4yr"]
            observed_class = row[f"sev{severity}_train"]
            alpha_class = {1: 0.0, 2: 0.2, 3: 0.4, 4: 0.7}[severity]
            class_w = 1.0 / (1.0 + alpha_class * expected_class)
            posterior_class = class_w * expected_class + (1.0 - class_w) * observed_class
            expected_weighted += weight * max(posterior_class - expected_class, 0.0)
            self.assertAlmostEqual(row[f"eb_sev{severity}_4yr"], posterior_class, places=10)
            self.assertAlmostEqual(row[f"eb_weight_sev{severity}"], class_w, places=10)
        self.assertAlmostEqual(row["psi_sev_weighted"], expected_weighted, places=10)
        self.assertTrue(np.isfinite(result["psi_sev_weighted_linear_1_2_3_4"]).all())
        self.assertTrue(np.isfinite(result["rank_eb_sev_primary_1_2_5_10"]).all())


class ValidationAndDeliverableTests(unittest.TestCase):
    def test_site_sheet_exports_centroid_extent_review_flags(self):
        sites = make_sites(5)
        sites["max_site_radius_m"] = [310.0, 100.0, 410.0, 0.0, 0.0]
        sites["spatial_extent_flag"] = [True, False, True, False, False]
        sites["road_class"] = "Interstate"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tables = root / "tables"
            tables.mkdir()
            with patch.object(deliverables, "PDF_DIR", root / "pdf"), patch.object(deliverables, "TABLES_DIR", tables):
                pdf_path = Path(deliverables.generate_top3_site_sheet_pdf(sites, "CO"))
            self.assertTrue(pdf_path.is_file())
            self.assertGreater(pdf_path.stat().st_size, 0)
            import re
            page_count = len(re.findall(rb"/Type\s*/Page\b", pdf_path.read_bytes()))
            self.assertEqual(page_count, 1)
            exported = pd.read_csv(tables / "top3_site_findings.csv")
            self.assertEqual(exported["max_site_radius_m"].tolist(), [310.0, 100.0, 410.0])
            self.assertEqual(exported["spatial_extent_flag"].tolist(), [True, False, True])

    def test_future_ranking_metrics_and_report_generation(self):
        sites = make_sites(70)
        events = []
        for row in sites.itertuples():
            for _ in range(int(row.obs_2020_2021)):
                events.append({
                    "ID": f"event-{row.site_id}", "Year": 2020, "site_id": row.site_id,
                    "Severity": 2, "County": "Denver", "match_high_confidence": True,
                    "match_reason": "within_stretch_radius", "match_quality": "road_and_county_consistent",
                })
        events.append({
            "ID": "unmatched", "Year": 2021, "site_id": None, "Severity": 4,
            "County": "Denver", "match_high_confidence": False,
            "match_reason": "beyond_stretch_radius", "match_quality": "unmatched",
        })
        crashes = pd.DataFrame(events)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(validation, "TABLES_DIR", root / "tables"), patch.object(validation, "CHARTS_DIR", root / "charts"):
                metrics = validation.evaluate_rankings_2020_2021(
                    sites, crashes, top_k=5, state="CO", nb_alpha=0.5, model_parameter_count=3
                )
            self.assertEqual(metrics["test_records_unmatched_to_training_catalog"], 1)
            self.assertEqual(metrics["raw_vs_eb_severity_overlap"], 5)
            self.assertGreaterEqual(metrics["raw_top50"]["precision_at_k"], 0.0)
            self.assertIn("lower_95", metrics["paired_site_bootstrap_95pct_ci"]["eb_frequency_minus_raw_future_records"])
            self.assertIn("NB2", metrics["heldout_model_metrics"])
            yearly = metrics["yearly_topk_outcomes"]
            self.assertEqual(sum(row["total_records"] for row in yearly.values()), metrics["test_records_total"])
            self.assertEqual(sum(row["matched_records"] for row in yearly.values()), metrics["test_records_matched_to_training_catalog"])
            for method, metric_key in [
                ("raw_top50", "raw_top50"),
                ("eb_psi_top50", "eb_psi_top50"),
                ("eb_sev_top50", "eb_sev_top50"),
            ]:
                for yearly_field, overall_field in [
                    ("matched_records", "test_crashes_2020_2021"),
                    ("severity_3_4_records", "test_severity_3_4_records"),
                    ("weighted_burden", "future_severity_weighted_burden"),
                ]:
                    self.assertEqual(
                        sum(row["top_k_outcomes"][method][yearly_field] for row in yearly.values()),
                        metrics[metric_key][overall_field],
                    )
            self.assertEqual(yearly["2021"]["matched_records"], 0)

            model_diagnostics = {
                "n_sites": len(sites),
                "poisson_aic": 20.0, "poisson_bic": 22.0, "poisson_pearson_dispersion": 3.0,
                "nb_aic": 15.0, "nb_bic": 18.0, "nb_pearson_dispersion": 1.2,
                "nb_alpha": 0.5, "cameron_trivedi_pval": 0.01,
            }
            data_summary = {
                "total_records": 20, "first_year": 2016, "last_year": 2021,
                "train_records": 10, "test_records": 10, "exact_duplicate_rows": 0,
                "duplicate_ids": 0, "duration_over_24h": 0, "duration_over_7d": 0,
            }
            with patch.object(deliverables, "OUTPUT_DIR", root / "reports"):
                report_path = Path(deliverables.generate_analysis_report("CO", data_summary, model_diagnostics, metrics, sites))
            report_text = report_path.read_text(encoding="utf-8")
            self.assertIn("Future-period comparison", report_text)
            self.assertIn("Top-50 outcomes split by holdout year", report_text)
            self.assertIn("Top three screening candidates", report_text)

    def test_data_quality_report_and_eda_outputs(self):
        rows = [
            make_crash("a", "2016-01-01 00:30:00", 39.0, -105.0),
            make_crash("b", "2017-05-01 00:30:00", 39.01, -105.01, severity=3),
            make_crash("c", "2020-12-01 00:30:00", 39.02, -105.02, severity=4),
        ]
        df = pd.DataFrame(rows)
        df["Start_Time"] = pd.to_datetime(df["Start_Time"])
        df["End_Time"] = pd.to_datetime(df["End_Time"])
        df["Year"] = df["Start_Time"].dt.year
        df["Is_Night"] = 0
        df.attrs["quality_audit"] = {
            "exact_duplicate_rows_before_cleaning": 0,
            "duplicate_ids_before_cleaning": 0,
            "missing_values_before_cleaning": {"Weather_Condition": 1},
            "south_of_colorado_boundary_lat_37_rows": 0,
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(data_quality, "OUTPUT_DIR", root / "outputs"), \
                 patch.object(data_quality, "TABLES_DIR", root / "tables"), \
                 patch.object(data_quality, "CHARTS_DIR", root / "charts"), \
                 patch.object(data_quality, "MAPS_DIR", root / "maps"):
                summary = data_quality.generate_data_quality_deliverables(df, "CO")
            self.assertEqual(summary["rows_after_cleaning"], 3)
            self.assertTrue((root / "outputs" / "data_quality_report.md").exists())
            self.assertTrue((root / "tables" / "missing_values.csv").exists())
            self.assertTrue((root / "maps" / "accident_density_map.html").exists())


if __name__ == "__main__":
    unittest.main()
