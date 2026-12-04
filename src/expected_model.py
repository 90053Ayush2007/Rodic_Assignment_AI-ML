"""Fit Poisson and Negative Binomial safety performance functions (SPFs)."""

import numpy as np
import pandas as pd
from scipy.linalg import qr
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import NegativeBinomial
import matplotlib.pyplot as plt

from .config import CHARTS_DIR
from .config import SEVERITY_WEIGHTS


def add_site_context_covariates(sites_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build coarse, outcome-independent covariates for the SPF.

    US Accidents has no AADT. We therefore use recorded road class, county, site
    type, and mapped control features as imperfect peer-group descriptors. We do
    not use nearby crash counts as a traffic proxy because that reuses the response
    variable from neighboring sites.
    """
    df = sites_df.copy()
    street = df["street"].fillna("").astype(str).str.upper()
    interstate = street.str.contains(r"\bI\s*-\s*\d+\b|\bINTERSTATE\b", regex=True)
    highway = street.str.contains(
        r"\b(?:US|U\.S\.|CO|SH|SR)\s*-?\s*\d+\b|\bHWY\b|\bHIGHWAY\b|\bEXPY\b|\bFWY\b",
        regex=True,
    ) & ~interstate
    arterial = street.str.contains(r"\bBLVD\b|\bAVE\b|\bPKWY\b|\bPARKWAY\b", regex=True) & ~interstate & ~highway
    df["road_class"] = np.select(
        [interstate, highway, arterial],
        ["Interstate", "Highway", "Arterial"],
        default="Local_or_unknown",
    )
    df["county_model"] = df["county"].fillna("UNKNOWN").astype(str).str.upper()

    context_cols = [
        "has_signal", "has_junction", "has_crossing", "has_stop", "has_roundabout", "has_railway",
    ]
    for col in context_cols:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(0.0, 1.0)

    categorical = pd.get_dummies(
        df[["site_type", "road_class", "county_model"]].fillna("UNKNOWN"),
        prefix=["site", "road", "county"],
        drop_first=True,
        dtype=float,
    )
    numeric = df[context_cols].astype(float)
    X = pd.concat([numeric.reset_index(drop=True), categorical.reset_index(drop=True)], axis=1)
    X = sm.add_constant(X, has_constant="add").astype(float)
    # Remove exact/near-linear dependencies before fitting the count models.
    # The state extract can have empty mapped tags or counties that align with
    # one road class, making the raw one-hot matrix rank deficient.
    matrix = X.to_numpy(dtype=float)
    _, R, pivots = qr(matrix, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(R))
    tolerance = (max(matrix.shape) * np.finfo(float).eps * diagonal.max()) if len(diagonal) else 0.0
    rank = int(np.sum(diagonal > tolerance))
    selected = list(X.columns[np.asarray(pivots[:rank], dtype=int)])
    if "const" not in selected:
        selected[-1] = "const"
    X = X.loc[:, [column for column in X.columns if column in set(selected)]]
    return df, X


def fit_and_compare_spf(sites_df: pd.DataFrame, exposure_years: float = 4.0) -> tuple[pd.DataFrame, dict]:
    """Fit train-period Poisson and NB2 count models and report diagnostics."""
    if exposure_years <= 0:
        raise ValueError("exposure_years must be positive")
    df, X = add_site_context_covariates(sites_df)
    y = pd.to_numeric(df["obs_2016_2019"], errors="coerce").fillna(0).astype(float)
    if len(df) <= X.shape[1] + 2:
        raise ValueError("Too few candidate sites for the configured SPF features")
    offset = np.full(len(df), np.log(exposure_years), dtype=float)

    pois_res = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit()
    mu_pois = np.maximum(np.asarray(pois_res.predict(X, offset=offset)), 1e-9)
    pearson_pois = np.sum(((y.to_numpy() - mu_pois) ** 2) / mu_pois)
    dispersion_pois = float(pearson_pois / max(float(pois_res.df_resid), 1.0))

    # Cameron-Trivedi auxiliary regression for extra-Poisson variation.
    z_ct = (((y.to_numpy() - mu_pois) ** 2) - y.to_numpy()) / mu_pois
    ct_res = sm.OLS(z_ct, mu_pois).fit()

    nb_res = NegativeBinomial(y, X, offset=offset, loglike_method="nb2").fit(
        method="bfgs", maxiter=1000, disp=False,
    )
    alpha_nb = float(nb_res.params["alpha"])
    mu_nb = np.maximum(np.asarray(nb_res.predict(X, offset=offset)), 1e-9)
    var_nb = mu_nb + alpha_nb * (mu_nb ** 2)
    pearson_nb = np.sum(((y.to_numpy() - mu_nb) ** 2) / np.maximum(var_nb, 1e-9))
    dispersion_nb = float(pearson_nb / max(len(df) - X.shape[1] - 1, 1))

    # Severity counts have different distributions. Fit one NB2 count model per
    # class instead of allocating the total-count mean by a global class share
    # and reusing the total-count alpha. A class absent from training data is
    # explicitly unestimable and receives zero expected count (no invented fit).
    severity_diagnostics: dict[str, dict] = {}
    severity_alpha: dict[str, float] = {}
    for severity in sorted(SEVERITY_WEIGHTS):
        observed_col = f"sev{severity}_train"
        if observed_col not in df:
            raise ValueError(f"Missing training severity count column: {observed_col}")
        y_severity = pd.to_numeric(df[observed_col], errors="coerce").fillna(0).astype(float)
        if (y_severity < 0).any():
            raise ValueError(f"Negative observations in {observed_col}")
        if float(y_severity.sum()) == 0.0:
            df[f"expected_sev{severity}_4yr"] = 0.0
            severity_diagnostics[str(severity)] = {
                "status": "unestimable_no_training_observations",
                "training_count": 0,
                "alpha": 0.0,
                "converged": None,
                "aic": None,
                "bic": None,
            }
            severity_alpha[str(severity)] = 0.0
            continue

        class_res = NegativeBinomial(
            y_severity, X, offset=offset, loglike_method="nb2"
        ).fit(method="bfgs", maxiter=1000, disp=False)
        class_alpha = float(class_res.params["alpha"])
        class_mu = np.maximum(np.asarray(class_res.predict(X, offset=offset)), 1e-9)
        class_converged = bool(class_res.mle_retvals.get("converged", False))
        if not class_converged or not np.isfinite(class_alpha) or class_alpha < 0:
            raise RuntimeError(
                f"Severity {severity} NB2 fit did not converge to a valid alpha; "
                "refusing to produce a severity-weighted ranking"
            )
        if not np.isfinite(class_mu).all() or (class_mu < 0).any():
            raise RuntimeError(f"Severity {severity} NB2 produced invalid predictions")
        df[f"expected_sev{severity}_4yr"] = class_mu
        severity_alpha[str(severity)] = class_alpha
        severity_diagnostics[str(severity)] = {
            "status": "fitted_nb2",
            "training_count": int(y_severity.sum()),
            "alpha": class_alpha,
            "converged": class_converged,
            "aic": float(class_res.aic),
            "bic": float(class_res.bic),
            "expected_count_sum": float(class_mu.sum()),
            "expected_min": float(class_mu.min()),
            "expected_max": float(class_mu.max()),
        }

    df["expected_4yr_pois"] = mu_pois
    df["expected_4yr_nb"] = mu_nb
    df["expected_per_year_nb"] = mu_nb / exposure_years

    params = {str(k): float(v) for k, v in nb_res.params.items()}
    diagnostics = {
        "n_sites": int(len(df)),
        "n_model_parameters": int(X.shape[1] + 1),
        "model_features": list(X.columns),
        "mean_obs_4yr": float(y.mean()),
        "var_obs_4yr": float(y.var()),
        "poisson_llf": float(pois_res.llf),
        "poisson_aic": float(pois_res.aic),
        # Compare log-likelihood BIC with the discrete NB2 model's BIC.
        # The GLM deviance BIC is on a different scale and must not be mixed here.
        "poisson_bic": float(pois_res.bic_llf),
        "poisson_pearson_dispersion": dispersion_pois,
        "poisson_deviance": float(pois_res.deviance),
        "cameron_trivedi_tstat": float(np.asarray(ct_res.tvalues).ravel()[0]),
        "cameron_trivedi_pval": float(np.asarray(ct_res.pvalues).ravel()[0]),
        "nb_llf": float(nb_res.llf),
        "nb_aic": float(nb_res.aic),
        "nb_bic": float(nb_res.bic),
        "nb_alpha": alpha_nb,
        "nb_pearson_dispersion": dispersion_nb,
        "aic_improvement_nb2_over_poisson": float(pois_res.aic - nb_res.aic),
        "expected_4yr_nb_min": float(mu_nb.min()),
        "expected_4yr_nb_max": float(mu_nb.max()),
        "expected_4yr_nb_negative_or_nonfinite": int((~np.isfinite(mu_nb) | (mu_nb < 0)).sum()),
        "nb_converged": bool(nb_res.mle_retvals.get("converged", False)),
        "nb_params": params,
        "exposure_years": float(exposure_years),
        "traffic_volume_available": False,
        "training_catalog_all_positive": bool((y > 0).all()),
        "training_catalog_zero_count_sites": int((y == 0).sum()),
        "selection_caveat": (
            "Candidate catalog is built from training crashes; ordinary Poisson/NB2 "
            "likelihood is conditional on this crash-selected positive-count sample. "
            "A complete zero-crash site inventory is unavailable."
        ),
        "severity_nb_alpha": severity_alpha,
        "severity_models": severity_diagnostics,
    }
    _plot_spf_diagnostics(y, mu_pois, mu_nb, alpha_nb, diagnostics)
    return df, diagnostics


def _plot_spf_diagnostics(
    observed: pd.Series,
    mu_pois: np.ndarray,
    mu_nb: np.ndarray,
    alpha_nb: float,
    diag: dict,
) -> None:
    """Create fit-comparison, calibration, and residual-diagnostic panels."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.0), dpi=180)
    y = observed.to_numpy()

    calibration_handles = []
    for name, prediction, color in [
        ("Poisson", mu_pois, "#6B7C93"),
        ("NB2", mu_nb, "#007F86"),
    ]:
        bins = pd.qcut(prediction, q=10, duplicates="drop")
        fit = pd.DataFrame({"observed": y, "predicted": prediction, "bin": bins})
        grouped = fit.groupby("bin", observed=True).agg(
            observed_mean=("observed", "mean"), predicted_mean=("predicted", "mean")
        )
        line = axes[0, 0].plot(
            grouped["predicted_mean"], grouped["observed_mean"],
            marker="o", color=color, linewidth=1.8, label=name,
        )[0]
        calibration_handles.append(line)
    upper = max(float(mu_nb.max()), float(y.max()), 1.0)
    axes[0, 0].plot([0, upper], [0, upper], linestyle="--", color="#52606D", linewidth=1.2, label="Observed = predicted")
    axes[0, 0].set(xlabel="Mean predicted count per site (4 years)", ylabel="Observed mean per site", title="In-sample calibration by predicted-count decile")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 0].grid(alpha=0.2)

    models = ["Poisson", "NB2"]
    aics = [diag["poisson_aic"], diag["nb_aic"]]
    disps = [diag["poisson_pearson_dispersion"], diag["nb_pearson_dispersion"]]
    bars = axes[0, 1].bar(models, aics, color=["#A0AEC0", "#D95F02"], width=0.55)
    axes[0, 1].set_ylabel("AIC (lower is better)")
    axes[0, 1].set_title("Training fit and Pearson dispersion")
    axes[0, 1].grid(axis="y", alpha=0.2)
    for bar, aic, dispersion in zip(bars, aics, disps):
        axes[0, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                        f"AIC {aic:,.0f}\nχ²/df {dispersion:.2f}", ha="center", va="bottom", fontsize=8)
    axes[0, 1].set_ylim(0, max(aics) * 1.24)

    pearson_residual = (y - mu_nb) / np.sqrt(np.maximum(mu_nb + alpha_nb * mu_nb ** 2, 1e-9))
    axes[1, 0].hist(pearson_residual, bins=45, color="#007F86", alpha=0.85, edgecolor="white")
    axes[1, 0].axvline(0, color="#52606D", linewidth=1.1, linestyle="--")
    axes[1, 0].set(title="NB2 Pearson residual distribution", xlabel="Pearson residual", ylabel="Sites")
    axes[1, 0].grid(axis="y", alpha=0.18)

    axes[1, 1].scatter(mu_nb, pearson_residual, color="#007F86", s=11, alpha=0.42, linewidths=0)
    axes[1, 1].axhline(0, color="#52606D", linewidth=1.1, linestyle="--")
    axes[1, 1].set(title="NB2 Pearson residuals vs fitted mean", xlabel="NB2 expected count per site (4 years)", ylabel="Pearson residual")
    axes[1, 1].grid(alpha=0.18)
    fig.suptitle(f"Count-model diagnostics | NB2 α={alpha_nb:.3f} | ΔAIC={diag['poisson_aic'] - diag['nb_aic']:,.0f}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "poisson_vs_nb_diagnostics.png", bbox_inches="tight")
    plt.close(fig)
