"""NB2-compatible Empirical Bayes estimates and transparent site rankings."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gamma

from .config import (
    SEVERITY_WEIGHTS,
    SEVERITY_WEIGHT_SCHEMES,
    TOP_K_SITES,
    CHARTS_DIR,
    TABLES_DIR,
    TRAIN_YEARS,
)


def compute_empirical_bayes(
    sites_df: pd.DataFrame,
    alpha_nb: float,
    alpha_by_severity: dict[str | int, float],
) -> pd.DataFrame:
    """Compute NB2 posterior site counts, uncertainty, and severity sensitivity.

    Under NB2, the site multiplier theta has a Gamma(1/alpha, rate=1/alpha)
    prior and Y|theta is Poisson(mu*theta). Therefore theta|Y is
    Gamma(1/alpha + Y, rate=1/alpha + mu). Severity scores are separate
    positive class-specific excess counts with documented assignment weights.
    """
    if not np.isfinite(alpha_nb) or alpha_nb < 0:
        raise ValueError("Negative Binomial alpha must be finite and nonnegative")
    df = sites_df.copy()
    n_obs = pd.to_numeric(df["obs_2016_2019"], errors="coerce").fillna(0).astype(float)
    n_exp = pd.to_numeric(df["expected_4yr_nb"], errors="coerce").fillna(0).clip(lower=1e-9)

    df["eb_weight"] = 1.0 / (1.0 + alpha_nb * n_exp)
    df["eb_expected_4yr"] = df["eb_weight"] * n_exp + (1.0 - df["eb_weight"]) * n_obs
    df["eb_expected_per_year"] = df["eb_expected_4yr"] / len(TRAIN_YEARS)
    df["psi_excess_4yr"] = df["eb_expected_4yr"] - n_exp

    # Conditional posterior interval for the site's underlying four-year count.
    # It conditions on the fitted SPF mean and alpha and excludes parameter error.
    if alpha_nb > 0:
        posterior_shape = (1.0 / alpha_nb) + n_obs
        posterior_rate = (1.0 / alpha_nb) + n_exp
        posterior_scale = n_exp / posterior_rate
        df["eb_variance_4yr"] = (n_exp ** 2) * posterior_shape / (posterior_rate ** 2)
        df["eb_std_error_4yr"] = np.sqrt(df["eb_variance_4yr"])
        df["eb_ci95_low_4yr"] = gamma.ppf(0.025, a=posterior_shape, scale=posterior_scale)
        df["eb_ci95_high_4yr"] = gamma.ppf(0.975, a=posterior_shape, scale=posterior_scale)
    else:
        df["eb_variance_4yr"] = 0.0
        df["eb_std_error_4yr"] = 0.0
        df["eb_ci95_low_4yr"] = n_exp
        df["eb_ci95_high_4yr"] = n_exp
    df["psi_excess_ci95_low_4yr"] = df["eb_ci95_low_4yr"] - n_exp
    df["psi_excess_ci95_high_4yr"] = df["eb_ci95_high_4yr"] - n_exp

    positive_class_excess: dict[int, np.ndarray] = {}
    severity_mix: dict[str, float] = {}
    total_train = max(float(n_obs.sum()), 1.0)
    for severity in sorted(SEVERITY_WEIGHTS):
        observed_col = f"sev{severity}_train"
        expected_col = f"expected_sev{severity}_4yr"
        if expected_col not in df:
            raise ValueError(f"Missing class-specific expected count column: {expected_col}")
        alpha_key = str(severity) if str(severity) in alpha_by_severity else severity
        if alpha_key not in alpha_by_severity:
            raise ValueError(f"Missing class-specific NB2 alpha for severity {severity}")
        alpha_class = float(alpha_by_severity[alpha_key])
        if not np.isfinite(alpha_class) or alpha_class < 0:
            raise ValueError(f"Severity {severity} NB2 alpha must be finite and nonnegative")
        observed = pd.to_numeric(df.get(observed_col, 0), errors="coerce")
        if not isinstance(observed, pd.Series):
            observed = pd.Series(float(observed), index=df.index)
        observed = observed.fillna(0).astype(float)
        share = float(observed.sum() / total_train)
        severity_mix[str(severity)] = share

        expected_class = pd.to_numeric(df[expected_col], errors="coerce").fillna(0).clip(lower=0)
        class_weight = 1.0 / (1.0 + alpha_class * expected_class)
        eb_class = class_weight * expected_class + (1.0 - class_weight) * observed
        class_excess = eb_class.to_numpy() - expected_class.to_numpy()
        positive_class_excess[severity] = np.maximum(class_excess, 0.0)
        df[f"eb_sev{severity}_4yr"] = eb_class
        df[f"psi_sev{severity}_4yr"] = eb_class - expected_class
        df[f"eb_weight_sev{severity}"] = class_weight
        df[f"alpha_sev{severity}"] = alpha_class

    primary_score = sum(
        SEVERITY_WEIGHTS[s] * positive_class_excess[s] for s in SEVERITY_WEIGHTS
    )
    df["psi_sev_weighted"] = primary_score
    df["rank_eb_sev"] = pd.Series(primary_score, index=df.index).rank(
        ascending=False, method="first"
    ).astype(int)
    df["severity_weight_scheme"] = "primary_1_2_5_10"
    for scheme_name, weights in SEVERITY_WEIGHT_SCHEMES.items():
        score = sum(weights[s] * positive_class_excess[s] for s in weights)
        score_series = pd.Series(score, index=df.index)
        df[f"psi_sev_weighted_{scheme_name}"] = score_series
        df[f"rank_eb_sev_{scheme_name}"] = score_series.rank(
            ascending=False, method="first"
        ).astype(int)

    df["severity_mix_train"] = str(severity_mix)
    df["rank_raw_2019"] = df["obs_2019"].rank(ascending=False, method="first").astype(int)
    df["rank_raw"] = n_obs.rank(ascending=False, method="first").astype(int)
    df["rank_eb_psi"] = df["psi_excess_4yr"].rank(ascending=False, method="first").astype(int)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    ordered = df.sort_values("rank_eb_sev")
    ordered.to_csv(TABLES_DIR / "eb_ranked_sites.csv", index=False)
    ordered.head(TOP_K_SITES).to_csv(TABLES_DIR / "top50_eb_ranked_sites.csv", index=False)
    _plot_eb_shrinkage(df)
    _plot_top20(df)
    _plot_raw_vs_eb_ranks(df)
    return df


def _plot_eb_shrinkage(df: pd.DataFrame) -> None:
    """Compare observed and EB-adjusted counts at the highest-count sites."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    sample = df.sort_values("obs_2016_2019", ascending=False).head(500)
    fig, ax = plt.subplots(figsize=(8.5, 5.6), dpi=180)
    sc = ax.scatter(
        sample["obs_2016_2019"], sample["eb_expected_4yr"],
        c=sample["eb_weight"], cmap="viridis_r", s=30, alpha=0.78,
        edgecolors="white", linewidths=0.25,
    )
    max_val = max(float(sample["obs_2016_2019"].max()), float(sample["eb_expected_4yr"].max()), 1.0)
    ax.plot([0, max_val], [0, max_val], "--", color="#52606D", linewidth=1.2, label="No adjustment")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Weight on SPF prediction (w)")
    ax.set(
        xlabel=f"Observed crashes, {min(TRAIN_YEARS)}-{max(TRAIN_YEARS)}",
        ylabel="EB posterior mean, same four-year period",
        title="NB2 Empirical Bayes adjustment at the 500 highest-count sites",
    )
    ax.text(0.99, 0.02, "Intervals condition on fitted SPF and alpha", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7, color="#52606D")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "rtm_and_eb_shrinkage.png", bbox_inches="tight")
    plt.close(fig)


def _plot_top20(df: pd.DataFrame) -> None:
    top = df.nsmallest(20, "rank_eb_sev").sort_values("psi_sev_weighted")
    colors = ["#D95F02" if value == "Intersection" else "#007F86" for value in top["site_type"]]
    fig, ax = plt.subplots(figsize=(9.2, 7.0), dpi=180)
    ax.barh(top["site_id"].astype(str), top["psi_sev_weighted"], color=colors)
    ax.set(title="Top 20 candidate sites by severity-weighted EB excess",
           xlabel="Weighted excess score (assignment heuristic)", ylabel="Training-defined site ID")
    ax.grid(axis="x", alpha=0.2)
    fig.text(0.5, 0.01, "Severity classes describe traffic impact; this score is not injury cost or official EPDO.",
             ha="center", fontsize=8, color="#52606D")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(CHARTS_DIR / "top20_eb_blackspots.png", bbox_inches="tight")
    plt.close(fig)


def _plot_raw_vs_eb_ranks(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=180)
    scatter = ax.scatter(
        df["rank_raw"], df["rank_eb_psi"], c=df["obs_2020_2021"],
        cmap="magma", s=15, alpha=0.55, linewidths=0,
    )
    ax.plot([1, len(df)], [1, len(df)], linestyle="--", color="#52606D", linewidth=1)
    for row in df.nsmallest(3, "rank_eb_sev").itertuples():
        ax.annotate(str(row.site_id), (row.rank_raw, row.rank_eb_psi),
                    xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set(title="Raw-count and EB frequency ranks",
           xlabel="Raw 2016-2019 rank (higher rank at left)",
           ylabel="EB frequency-excess rank (higher rank at top)")
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Matched 2020-2021 records at site")
    ax.grid(alpha=0.16)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "raw_vs_eb_rank_comparison.png", bbox_inches="tight")
    plt.close(fig)
