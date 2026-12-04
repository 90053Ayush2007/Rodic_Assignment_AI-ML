"""Leakage-aware out-of-time validation and sensitivity analysis."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import gammaln
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance, mean_squared_error

from .config import (
    CHARTS_DIR,
    RANDOM_SEED,
    SEVERITY_WEIGHT_SCHEMES,
    SEVERITY_WEIGHTS,
    TABLES_DIR,
    TEST_YEARS,
    TRAIN_YEARS,
    TOP_K_SITES,
)


def evaluate_rankings_2020_2021(
    sites_eb: pd.DataFrame,
    crashes_df: pd.DataFrame,
    top_k: int = TOP_K_SITES,
    state: str = "CO",
    spatial_sensitivity: pd.DataFrame | None = None,
    nb_alpha: float | None = None,
    model_parameter_count: int = 1,
) -> dict:
    """Score frozen train-period rankings on 2020-2021 records.

    The primary evaluation preserves the distance-only nearest-site assignment
    for comparability and reports label-consistent assignments as a sensitivity
    analysis. All catalog sites are defined from 2016-2019 data only.
    """
    if top_k < 1 or top_k > len(sites_eb):
        raise ValueError(f"top_k must be between 1 and {len(sites_eb)}")
    required = {"obs_2020_2021", "expected_4yr_nb", "expected_4yr_pois"}
    missing = required - set(sites_eb.columns)
    if missing:
        raise ValueError(f"Site table is missing validation fields: {sorted(missing)}")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    sites = sites_eb.copy()
    severity_cols = [f"sev{s}_test" for s in sorted(SEVERITY_WEIGHTS)]
    high_conf_severity_cols = [f"sev{s}_test_high_confidence" for s in sorted(SEVERITY_WEIGHTS)]
    for col in severity_cols + high_conf_severity_cols:
        if col not in sites:
            sites[col] = 0
    sites["future_severity_weighted_burden"] = sum(
        sites[f"sev{s}_test"].fillna(0) * SEVERITY_WEIGHTS[s] for s in SEVERITY_WEIGHTS
    )
    sites["future_severity_weighted_burden_high_confidence"] = sum(
        sites[f"sev{s}_test_high_confidence"].fillna(0) * SEVERITY_WEIGHTS[s]
        for s in SEVERITY_WEIGHTS
    )

    rank_columns = {
        "raw_2019_top50": "rank_raw_2019",
        "raw_top50": "rank_raw",
        "eb_psi_top50": "rank_eb_psi",
        "eb_sev_top50": "rank_eb_sev",
    }
    ranked = {key: sites.nsmallest(top_k, col) for key, col in rank_columns.items()}
    test = crashes_df.loc[crashes_df["Year"].isin(TEST_YEARS)].copy()
    test_total = int(len(test))
    matched_test = test["site_id"].notna() if "site_id" in test else pd.Series(False, index=test.index)
    matched_records = int(matched_test.sum())
    high_conf = test.get("match_high_confidence", pd.Series(False, index=test.index)).fillna(False).astype(bool)
    high_conf_records = int((matched_test & high_conf).sum())
    catalog_matched_total = int(sites["obs_2020_2021"].sum())
    catalog_high_conf_total = int(sites["obs_2020_2021_high_confidence"].sum()) if "obs_2020_2021_high_confidence" in sites else 0

    def ranking_stats(
        sub: pd.DataFrame,
        all_sites: pd.DataFrame,
        outcome_col: str = "obs_2020_2021",
        severe_col: str = "sev3_4_test",
        burden_col: str = "future_severity_weighted_burden",
        denominator_catalog: int = catalog_matched_total,
    ) -> dict:
        future = int(sub[outcome_col].sum())
        severe = int(sub[severe_col].sum()) if severe_col in sub else 0
        hotspot_mask = all_sites[outcome_col].fillna(0) > 0
        selected_hits = int((sub[outcome_col].fillna(0) > 0).sum())
        total_hotspots = int(hotspot_mask.sum())
        return {
            "train_crashes_2016_2019": int(sub["obs_2016_2019"].sum()),
            "test_crashes_2020_2021": future,
            "mean_test_crashes_per_site": float(sub[outcome_col].mean()),
            "median_test_crashes_per_site": float(sub[outcome_col].median()),
            "test_severity_3_4_records": severe,
            "future_severity_weighted_burden": float(sub[burden_col].sum()) if burden_col in sub else 0.0,
            "pct_sites_with_test_crashes": float(100.0 * selected_hits / len(sub)) if len(sub) else 0.0,
            "pct_all_test_records_captured": float(100.0 * future / test_total) if test_total else 0.0,
            "pct_matched_catalog_records_captured": float(100.0 * future / denominator_catalog) if denominator_catalog else 0.0,
            "precision_at_k": float(selected_hits / len(sub)) if len(sub) else 0.0,
            "recall_at_k": float(selected_hits / total_hotspots) if total_hotspots else 0.0,
            "future_hotspot_definition": "At least one matched 2020-2021 incident at a training-catalog site.",
        }

    primary_stats = {
        key: ranking_stats(sub, sites)
        for key, sub in ranked.items()
    }
    high_conf_stats = {
        key: ranking_stats(
            sub,
            sites,
            outcome_col="obs_2020_2021_high_confidence",
            severe_col="sev3_4_test_high_confidence",
            burden_col="future_severity_weighted_burden_high_confidence",
            denominator_catalog=catalog_high_conf_total,
        )
        for key, sub in ranked.items()
    }

    raw_ids = set(ranked["raw_top50"]["site_id"])
    psi_ids = set(ranked["eb_psi_top50"]["site_id"])
    severity_ids = set(ranked["eb_sev_top50"]["site_id"])
    raw2019_ids = set(ranked["raw_2019_top50"]["site_id"])
    count_difference_ci = _paired_site_bootstrap_difference(
        sites, "rank_raw", "rank_eb_psi", "obs_2020_2021", top_k
    )
    severity_difference_ci = _paired_site_bootstrap_difference(
        sites, "rank_raw", "rank_eb_sev", "obs_2020_2021", top_k
    )
    weighted_difference_ci = _paired_site_bootstrap_difference(
        sites, "rank_raw", "rank_eb_sev", "future_severity_weighted_burden", top_k
    )

    sensitivity_rows = []
    primary_set = set(ranked["eb_sev_top50"]["site_id"])
    for scheme_name in SEVERITY_WEIGHT_SCHEMES:
        rank_col = f"rank_eb_sev_{scheme_name}"
        if rank_col not in sites:
            continue
        top = sites.nsmallest(top_k, rank_col)
        overlap = len(primary_set & set(top["site_id"]))
        sensitivity_rows.append({
            "weight_scheme": scheme_name,
            "weights": "/".join(str(int(SEVERITY_WEIGHT_SCHEMES[scheme_name][s])) for s in sorted(SEVERITY_WEIGHT_SCHEMES[scheme_name])),
            "top_k": top_k,
            "top_k_overlap_with_primary": overlap,
            "top_k_jaccard_with_primary": float(overlap / max(2 * top_k - overlap, 1)),
            "future_records_primary_match": int(top["obs_2020_2021"].sum()),
            "future_records_high_confidence": int(top["obs_2020_2021_high_confidence"].sum()),
            "future_severe_records_primary_match": int(top["sev3_4_test"].sum()),
        })
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(TABLES_DIR / "severity_weight_sensitivity.csv", index=False)

    match_quality = {}
    if "match_reason" in test:
        match_quality = {
            str(key): int(value)
            for key, value in test["match_reason"].fillna("unknown").value_counts().items()
        }
    match_quality_counts = {}
    if "match_quality" in test:
        match_quality_counts = {
            str(key): int(value)
            for key, value in test["match_quality"].fillna("unknown").value_counts().items()
        }

    yearly = (
        crashes_df.loc[crashes_df["Year"].between(min(TRAIN_YEARS), max(TEST_YEARS))]
        .groupby("Year", as_index=False)
        .agg(
            total_records=("ID", "count"),
            severity_3_4_share_pct=("Severity", lambda s: float((s >= 3).mean() * 100.0)),
            unique_counties=("County", "nunique"),
        )
        .sort_values("Year")
    )
    yearly_topk_outcomes: dict[str, dict] = {}
    for year in TEST_YEARS:
        year_records = test.loc[test["Year"] == year].copy()
        year_matched = (
            year_records.loc[year_records["site_id"].notna()].copy()
            if "site_id" in year_records else year_records.iloc[0:0].copy()
        )
        severity_counts = year_records["Severity"].value_counts().reindex(
            sorted(SEVERITY_WEIGHTS), fill_value=0
        )
        if year_matched.empty:
            by_site = pd.DataFrame(columns=[
                "matched_records", "severity_3_4_records", "weighted_burden"
            ])
            by_site.index.name = "site_id"
        else:
            by_site = year_matched.groupby("site_id").agg(
                matched_records=("Severity", "size"),
                severity_3_4_records=("Severity", lambda values: int(values.isin([3, 4]).sum())),
                weighted_burden=(
                    "Severity",
                    lambda values: int(values.map(SEVERITY_WEIGHTS).sum()),
                ),
            )
        yearly_rankings: dict[str, dict] = {}
        for key in ("raw_top50", "eb_psi_top50", "eb_sev_top50"):
            selected_ids = ranked[key]["site_id"].tolist()
            selected = by_site.reindex(selected_ids).fillna(0)
            yearly_rankings[key] = {
                "matched_records": int(selected["matched_records"].sum()),
                "severity_3_4_records": int(selected["severity_3_4_records"].sum()),
                "weighted_burden": int(selected["weighted_burden"].sum()),
            }
        year_total = len(year_records)
        yearly_topk_outcomes[str(int(year))] = {
            "total_records": int(year_total),
            "matched_records": int(len(year_matched)),
            "match_rate_pct": float(100.0 * len(year_matched) / year_total) if year_total else 0.0,
            "severity_counts": {str(int(k)): int(v) for k, v in severity_counts.items()},
            "severity_3_4_share_pct": float(100.0 * severity_counts.loc[[3, 4]].sum() / year_total) if year_total else 0.0,
            "top_k_outcomes": yearly_rankings,
        }

    source_records = []
    source_field_available = False
    if "Source" in crashes_df.columns:
        source_values = crashes_df["Source"].fillna("").astype(str).str.strip()
        missing_source_labels = {"", "UNKNOWN", "NOT_PROVIDED", "NOT PROVIDED", "NAN", "NONE"}
        known_source = ~source_values.str.upper().isin(missing_source_labels)
        source_field_available = bool(known_source.any())
        if source_field_available:
            source_data = crashes_df.loc[crashes_df["Year"].between(min(TRAIN_YEARS), max(TEST_YEARS))].copy()
            source_data["Source"] = source_values.loc[source_data.index].where(known_source.loc[source_data.index], "(unknown)")
            source_mix = source_data.groupby(["Year", "Source"], dropna=False).size().rename("records").reset_index()
            source_records = source_mix.to_dict(orient="records")

    heldout_models, calibration_rows = _evaluate_heldout_models(
        sites,
        nb_alpha=nb_alpha,
        model_parameter_count=model_parameter_count,
    )
    if spatial_sensitivity is not None:
        spatial_sensitivity.to_csv(TABLES_DIR / "spatial_threshold_sensitivity.csv", index=False)

    metrics = {
        "state": state,
        "top_k": top_k,
        "training_years": list(TRAIN_YEARS),
        "test_years": list(TEST_YEARS),
        "candidate_sites_defined_from_training": int(len(sites)),
        "test_records_total": test_total,
        "test_records_matched_to_training_catalog": matched_records,
        "test_catalog_match_rate_pct": float(100.0 * matched_records / test_total) if test_total else 0.0,
        "test_records_high_confidence_match": high_conf_records,
        "test_high_confidence_match_rate_pct": float(100.0 * high_conf_records / test_total) if test_total else 0.0,
        "high_confidence_share_of_radius_matches_pct": float(100.0 * high_conf_records / matched_records) if matched_records else 0.0,
        "test_records_unmatched_to_training_catalog": test_total - matched_records,
        "test_catalog_matched_records": catalog_matched_total,
        "test_catalog_high_confidence_records": catalog_high_conf_total,
        "test_match_reason_counts": match_quality,
        "test_match_quality_counts": match_quality_counts,
        "source_field_available": source_field_available,
        **primary_stats,
        "high_confidence_sensitivity": high_conf_stats,
        "raw_vs_eb_psi_overlap": len(raw_ids & psi_ids),
        "raw_vs_eb_severity_overlap": len(raw_ids & severity_ids),
        "raw_2019_vs_eb_psi_overlap": len(raw2019_ids & psi_ids),
        "eb_severity_minus_raw_future_crashes": int(ranked["eb_sev_top50"]["obs_2020_2021"].sum() - ranked["raw_top50"]["obs_2020_2021"].sum()),
        "eb_frequency_minus_raw_future_crashes": int(ranked["eb_psi_top50"]["obs_2020_2021"].sum() - ranked["raw_top50"]["obs_2020_2021"].sum()),
        "paired_site_bootstrap_95pct_ci": {
            "eb_frequency_minus_raw_future_records": count_difference_ci,
            "eb_severity_minus_raw_future_records": severity_difference_ci,
            "eb_severity_minus_raw_weighted_burden": weighted_difference_ci,
        },
        "severity_weight_sensitivity": sensitivity.to_dict(orient="records"),
        "yearly_coverage": yearly.to_dict(orient="records"),
        "yearly_topk_outcomes": yearly_topk_outcomes,
        "source_mix_by_year": source_records,
        "heldout_model_metrics": heldout_models,
        "spatial_threshold_sensitivity": spatial_sensitivity.to_dict(orient="records") if spatial_sensitivity is not None else [],
        "interpretation_note": (
            "Primary outcomes use the nearest same-type site within the stated distance. "
            "Street/county consistency is reported as a high-confidence sensitivity. "
            "Unmatched and ambiguous records remain visible. Severity is a traffic-impact label, not an injury outcome."
        ),
    }

    with open(TABLES_DIR / "validation_metrics.json", "w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, allow_nan=False)
    pd.DataFrame(calibration_rows).to_csv(TABLES_DIR / "heldout_prediction_deciles.csv", index=False)

    example = sites.copy()
    example["rank_change_raw_to_eb"] = example["rank_eb_psi"] - example["rank_raw"]
    examples = example.loc[
        (example["obs_2016_2019"] >= 5) & (example["rank_change_raw_to_eb"] >= 10)
    ].sort_values(["rank_change_raw_to_eb", "obs_2016_2019"], ascending=[False, False]).head(20)
    example_columns = [
        "site_id", "site_type", "street", "city", "county", "obs_2016_2019",
        "expected_4yr_nb", "eb_expected_4yr", "psi_excess_4yr", "eb_weight",
        "rank_raw", "rank_eb_psi", "rank_change_raw_to_eb",
        "eb_ci95_low_4yr", "eb_ci95_high_4yr",
    ]
    examples[example_columns].to_csv(TABLES_DIR / "regression_to_mean_examples.csv", index=False)

    columns = [
        "site_id", "site_type", "street", "city", "county", "lat", "lng",
        "obs_2016_2019", "expected_4yr_pois", "expected_4yr_nb", "eb_expected_4yr",
        "eb_variance_4yr", "eb_ci95_low_4yr", "eb_ci95_high_4yr", "psi_excess_4yr",
        "psi_excess_ci95_low_4yr", "psi_excess_ci95_high_4yr", "psi_sev_weighted",
        "rank_raw", "rank_eb_psi", "rank_eb_sev", "obs_2020_2021", "sev3_4_test",
        "obs_2020_2021_high_confidence", "sev3_4_test_high_confidence",
    ]
    comparison = pd.concat(
        [
            ranked["raw_top50"].assign(method="Raw count, 2016-2019"),
            ranked["eb_psi_top50"].assign(method="EB excess, frequency"),
            ranked["eb_sev_top50"].assign(method="EB severity-weighted"),
        ], ignore_index=True,
    )[["method", *columns]]
    comparison.to_csv(TABLES_DIR / "top50_eb_vs_raw.csv", index=False)
    _plot_validation_comparison(metrics)
    _plot_yearly_coverage(metrics)
    _plot_heldout_prediction(calibration_rows, heldout_models)
    _plot_severity_sensitivity(sensitivity)
    return metrics


def _paired_site_bootstrap_difference(
    sites: pd.DataFrame,
    left_rank: str,
    right_rank: str,
    outcome_col: str,
    top_k: int,
    n_boot: int = 4000,
) -> dict:
    """Paired site bootstrap for right-list minus left-list future burden."""
    left_ids = set(sites.nsmallest(top_k, left_rank)["site_id"])
    right_ids = set(sites.nsmallest(top_k, right_rank)["site_id"])
    union_ids = sorted(left_ids | right_ids)
    if not union_ids:
        return {"difference": 0.0, "lower_95": 0.0, "upper_95": 0.0, "sites_in_union": 0}
    values = sites.set_index("site_id")[outcome_col].reindex(union_ids).fillna(0).to_numpy(dtype=float)
    contrast = np.array([int(site in right_ids) - int(site in left_ids) for site in union_ids], dtype=float)
    point = float(np.sum(values * contrast))
    rng = np.random.default_rng(RANDOM_SEED)
    indices = rng.integers(0, len(union_ids), size=(n_boot, len(union_ids)))
    draws = np.sum((values * contrast)[indices], axis=1)
    return {
        "difference": point,
        "lower_95": float(np.quantile(draws, 0.025)),
        "upper_95": float(np.quantile(draws, 0.975)),
        "sites_in_union": len(union_ids),
        "bootstrap_replicates": n_boot,
        "seed": RANDOM_SEED,
        "unit": "candidate site",
    }


def _evaluate_heldout_models(
    sites: pd.DataFrame,
    nb_alpha: float | None,
    model_parameter_count: int,
) -> tuple[dict, list[dict]]:
    """Evaluate fixed training predictions over the two-year matched holdout."""
    observed = sites["obs_2020_2021"].fillna(0).to_numpy(dtype=float)
    train_years = max(len(TRAIN_YEARS), 1)
    test_years = max(len(TEST_YEARS), 1)
    results: dict[str, dict] = {}
    calibration: list[dict] = []
    for name, pred_col in [("Poisson", "expected_4yr_pois"), ("NB2", "expected_4yr_nb")]:
        mu = np.maximum(sites[pred_col].to_numpy(dtype=float) * test_years / train_years, 1e-9)
        residual = observed - mu
        if name == "Poisson" or nb_alpha is None or nb_alpha <= 0:
            log_p = observed * np.log(mu) - mu - gammaln(observed + 1)
            variance = mu
        else:
            alpha = float(nb_alpha)
            size = 1.0 / alpha
            p = size / (size + mu)
            log_p = (
                gammaln(observed + size) - gammaln(size) - gammaln(observed + 1)
                + size * np.log(p) + observed * np.log1p(-p)
            )
            variance = mu + alpha * mu ** 2
        pearson = float(np.sum((residual ** 2) / np.maximum(variance, 1e-9)) / max(len(observed) - model_parameter_count, 1))
        results[name] = {
            "n_catalog_sites": int(len(observed)),
            "observed_matched_records": int(observed.sum()),
            "predicted_mean_two_year_count": float(mu.mean()),
            "observed_mean_two_year_count": float(observed.mean()),
            "mean_absolute_error": float(mean_absolute_error(observed, mu)),
            "root_mean_squared_error": float(np.sqrt(mean_squared_error(observed, mu))),
            "mean_poisson_deviance": float(mean_poisson_deviance(observed, mu)),
            "mean_log_score_per_site": float(np.mean(log_p)),
            "pearson_residual_dispersion": pearson,
        }
        bins = pd.qcut(mu, q=10, duplicates="drop")
        grouped = (
            pd.DataFrame({"model": name, "observed": observed, "predicted": mu, "bin": bins})
            .groupby("bin", observed=True)
            .agg(observed_mean=("observed", "mean"), predicted_mean=("predicted", "mean"), sites=("observed", "size"))
            .reset_index(drop=True)
        )
        for row in grouped.itertuples():
            calibration.append({
                "model": name,
                "decile": len([x for x in calibration if x["model"] == name]) + 1,
                "predicted_mean": float(row.predicted_mean),
                "observed_mean": float(row.observed_mean),
                "sites": int(row.sites),
            })
    return results, calibration


def _plot_validation_comparison(metrics: dict) -> None:
    labels = ["Raw count\n2016-2019", "EB frequency\nexcess", "EB severity\nweighted"]
    keys = ["raw_top50", "eb_psi_top50", "eb_sev_top50"]
    values = [metrics[key]["test_crashes_2020_2021"] for key in keys]
    severe = [metrics[key]["test_severity_3_4_records"] for key in keys]
    colors = ["#6B7C93", "#007F86", "#D95F02"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.3), dpi=180)
    for ax, series, title, ylabel in [
        (axes[0], values, "All matched held-out records", "Records, 2020-2021"),
        (axes[1], severe, "Severity labels 3-4", "Records, 2020-2021"),
    ]:
        bars = ax.bar(labels, series, color=colors, width=0.58)
        ax.set(title=title, ylabel=ylabel)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ymax = max(series) if series else 1
        for bar, value in zip(bars, series):
            ax.text(bar.get_x() + bar.get_width() / 2, value + ymax * 0.025,
                    f"{value:,}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_ylim(0, ymax * 1.18 if ymax else 1)
    ci = metrics["paired_site_bootstrap_95pct_ci"]["eb_frequency_minus_raw_future_records"]
    fig.suptitle(f"Historical top-{metrics['top_k']} lists scored on the 2020-2021 holdout", fontsize=13, fontweight="bold")
    fig.text(
        0.5, 0.01,
        f"Radius-matched only. EB frequency minus raw: {ci['difference']:+.0f} records; paired site bootstrap 95% CI [{ci['lower_95']:.0f}, {ci['upper_95']:.0f}]. Severity labels are traffic impact.",
        ha="center", fontsize=8, color="#52606D",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.savefig(CHARTS_DIR / "validation_2020_2021_comparison.png", bbox_inches="tight")
    plt.close(fig)


def _plot_yearly_coverage(metrics: dict) -> None:
    yearly = pd.DataFrame(metrics.get("yearly_coverage", []))
    if yearly.empty:
        return
    fig, ax1 = plt.subplots(figsize=(9, 4.8), dpi=180)
    colors = ["#4E79A7" if year <= max(TRAIN_YEARS) else "#E07A32" for year in yearly["Year"]]
    ax1.bar(yearly["Year"], yearly["total_records"], color=colors, width=0.7)
    ax1.set(xlabel="Year", ylabel=f"Records in {metrics['state']} extract", title="Coverage and recorded severity mix change over time")
    ax1.grid(axis="y", alpha=0.2)
    ax1.set_axisbelow(True)
    ax2 = ax1.twinx()
    ax2.plot(yearly["Year"], yearly["severity_3_4_share_pct"], color="#B23A48", marker="o", linewidth=2)
    ax2.set_ylabel("Records labeled Severity 3 or 4 (%)", color="#B23A48")
    ax2.set_ylim(0, 100)
    for year, share in zip(yearly["Year"], yearly["severity_3_4_share_pct"]):
        ax2.annotate(f"{share:.0f}%", (year, share), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color="#8B2635")
    fig.text(0.5, 0.01, "Severity is a traffic-impact label; 2022-2023 are absent from this local extract.", ha="center", fontsize=8, color="#52606D")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(CHARTS_DIR / "yearly_coverage_shift.png", bbox_inches="tight")
    plt.close(fig)


def _plot_heldout_prediction(calibration: list[dict], model_metrics: dict) -> None:
    data = pd.DataFrame(calibration)
    if data.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.9), dpi=180)
    for name, color in [("Poisson", "#6B7C93"), ("NB2", "#007F86")]:
        part = data.loc[data["model"] == name]
        axes[0].plot(part["predicted_mean"], part["observed_mean"], marker="o", linewidth=1.8, color=color, label=name)
    upper = max(float(data[["predicted_mean", "observed_mean"]].to_numpy().max()), 1.0)
    axes[0].plot([0, upper], [0, upper], "--", color="#52606D", linewidth=1.1)
    axes[0].set(title="2020-2021 calibration by training-prediction decile", xlabel="Predicted mean per site (two years)", ylabel="Observed matched mean")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.18)
    metric_names = ["mean_absolute_error", "root_mean_squared_error", "mean_poisson_deviance"]
    x = np.arange(len(metric_names))
    width = 0.34
    for i, (name, color) in enumerate([("Poisson", "#6B7C93"), ("NB2", "#007F86")]):
        axes[1].bar(x + (i - 0.5) * width, [model_metrics[name][m] for m in metric_names], width, label=name, color=color)
    axes[1].set_xticks(x, ["MAE", "RMSE", "Poisson\ndeviance"])
    axes[1].set(title="Out-of-time error metrics", ylabel="Lower is better")
    axes[1].grid(axis="y", alpha=0.18)
    axes[1].legend(frameon=False)
    fig.text(0.5, 0.01, "Expected counts are scaled from four training years to two test years. Outcomes include only radius-matched records.", ha="center", fontsize=8, color="#52606D")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(CHARTS_DIR / "heldout_model_validation.png", bbox_inches="tight")
    plt.close(fig)


def _plot_severity_sensitivity(sensitivity: pd.DataFrame) -> None:
    if sensitivity.empty:
        return
    fig, ax = plt.subplots(figsize=(8.5, 4.7), dpi=180)
    bars = ax.bar(
        sensitivity["weight_scheme"], sensitivity["top_k_overlap_with_primary"],
        color=["#007F86" if "primary" in x else "#6B7C93" for x in sensitivity["weight_scheme"]],
    )
    ax.axhline(sensitivity["top_k"].iloc[0], color="#52606D", linestyle="--", linewidth=1)
    for bar, value in zip(bars, sensitivity["top_k_overlap_with_primary"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.5, f"{int(value)}/{int(sensitivity['top_k'].iloc[0])}", ha="center", va="bottom", fontsize=9)
    ax.set(title="Top-k overlap under alternative severity weights", xlabel="Severity weights for classes 1, 2, 3, 4", ylabel="Sites shared with primary ranking")
    ax.tick_params(axis="x", rotation=12)
    ax.set_ylim(0, int(sensitivity["top_k"].iloc[0]) * 1.15)
    ax.grid(axis="y", alpha=0.18)
    fig.text(0.5, 0.01, "Scores use positive class-specific EB excess. These weights are sensitivity cases, not injury-cost weights.", ha="center", fontsize=8, color="#52606D")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(CHARTS_DIR / "severity_weight_sensitivity.png", bbox_inches="tight")
    plt.close(fig)
