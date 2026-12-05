"""Streamlit dashboard backed only by the generated project outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
TABLES = OUTPUTS / "tables"
CHARTS = OUTPUTS / "charts"
MAPS = OUTPUTS / "maps"
PDFS = ROOT / "output" / "pdf"

st.set_page_config(page_title="Accident Blackspot Analysis", page_icon="🚦", layout="wide")


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


@st.cache_data(show_spinner=False)
def read_csv(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


metadata = read_json(TABLES / "run_metadata.json")
validation = read_json(TABLES / "validation_metrics.json")
spf = read_json(TABLES / "spf_diagnostics.json")
quality = read_json(TABLES / "data_quality.json")
ranked = read_csv(str(TABLES / "eb_ranked_sites.csv"))
comparison = read_csv(str(TABLES / "top50_eb_vs_raw.csv"))
sensitivity = read_csv(str(TABLES / "severity_weight_sensitivity.csv"))
examples = read_csv(str(TABLES / "regression_to_mean_examples.csv"))

if not metadata or ranked.empty:
    st.error("Generated analysis files are missing. Run `python run_pipeline.py --state CO` first.")
    st.stop()

state = str(metadata.get("state", "CO"))
pages = [
    "Overview",
    "Blackspot analysis",
    "Maps",
    "Model performance",
    "Empirical Bayes",
    "Future validation",
    "Engineering reports",
]
page = st.sidebar.radio("Dashboard", pages)
st.sidebar.caption(f"{state} | generated from the latest pipeline run")
st.sidebar.caption("No traffic volume is available. Scores describe recorded-crash frequency.")


def show_chart(filename: str, caption: str | None = None) -> None:
    path = CHARTS / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Run the pipeline to generate `{filename}`.")


def show_map(filename: str, height: int = 690) -> None:
    path = MAPS / filename
    if not path.exists():
        st.info(f"Run the pipeline to generate `{filename}`.")
        return
    st.iframe(
        path.read_text(encoding="utf-8"),
        height=height,
        width="stretch",
        alt=f"Interactive {filename.replace('_', ' ').removesuffix('.html')} map",
    )


def site_table(data: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "rank_eb_sev", "site_id", "site_type", "street", "city", "county",
        "obs_2016_2019", "expected_4yr_nb", "eb_expected_4yr", "eb_ci95_low_4yr",
        "eb_ci95_high_4yr", "psi_excess_4yr", "psi_sev_weighted", "rank_raw",
        "rank_eb_psi", "obs_2020_2021", "obs_2020_2021_high_confidence",
    ]
    return data[[c for c in columns if c in data.columns]].copy()


if page == "Overview":
    st.title(f"{state} accident blackspot analysis")
    st.caption("Empirical Bayes screening with a frozen 2016-2019 catalog and a 2020-2021 holdout")
    summary = metadata.get("data_summary", {})
    metrics = st.columns(4)
    metrics[0].metric("Accident records", f"{summary.get('total_records', 0):,}")
    metrics[1].metric("Training-defined sites", f"{metadata.get('site_count', 0):,}")
    metrics[2].metric("Holdout records matched", f"{validation.get('test_catalog_match_rate_pct', 0):.1f}%")
    metrics[3].metric("NB2 alpha", f"{spf.get('nb_alpha', 0):.3f}")
    st.markdown("The ranking screens observed recorded counts. This dataset contains no AADT and no complete inventory of zero-crash locations.")
    left, right = st.columns(2)
    with left:
        show_chart("annual_accident_trend.png")
    with right:
        show_chart("severity_distribution.png")
    st.subheader("Project files")
    st.markdown(
        "- Analysis: `outputs/analysis_report.md`\n"
        "- Data quality: `outputs/data_quality_report.md`\n"
        "- Ranked sites: `outputs/tables/eb_ranked_sites.csv`\n"
        "- Presentation: `presentation/Case3_Accident_Blackspots_Ayush_Singh.pptx`"
    )

elif page == "Blackspot analysis":
    st.title("Blackspot analysis")
    ranking_choice = st.selectbox(
        "Rank sites by",
        ["EB severity-weighted score", "EB frequency excess", "Raw 2016-2019 count"],
    )
    rank_col = {
        "EB severity-weighted score": "rank_eb_sev",
        "EB frequency excess": "rank_eb_psi",
        "Raw 2016-2019 count": "rank_raw",
    }[ranking_choice]
    left, middle, right = st.columns(3)
    types = ["All"] + sorted(ranked["site_type"].dropna().unique().tolist())
    cities = ["All"] + sorted(ranked["city"].dropna().astype(str).unique().tolist())
    site_type = left.selectbox("Site type", types)
    city = middle.selectbox("City", cities)
    query = right.text_input("Find site or street")
    data = ranked.sort_values(rank_col).copy()
    if site_type != "All":
        data = data[data["site_type"] == site_type]
    if city != "All":
        data = data[data["city"].astype(str) == city]
    if query:
        mask = data[["site_id", "street", "city", "county"]].astype(str).apply(
            lambda col: col.str.contains(query, case=False, na=False)
        ).any(axis=1)
        data = data.loc[mask]
    data = data.head(50)
    st.dataframe(site_table(data), width="stretch", hide_index=True)
    st.download_button(
        "Download filtered sites",
        data.to_csv(index=False).encode("utf-8"),
        file_name=f"{state.lower()}_blackspots.csv",
        mime="text/csv",
    )
    show_chart("top20_eb_blackspots.png")

elif page == "Maps":
    st.title("Maps")
    selected = st.selectbox(
        "Map layer",
        ["Top 50 blackspots", "All training-defined sites", "Accident density"],
    )
    filename = {
        "Top 50 blackspots": "top50_blackspots_map.html",
        "All training-defined sites": "all_sites_map.html",
        "Accident density": "accident_density_map.html",
    }[selected]
    st.caption("OpenStreetMap basemaps and map controls require an internet connection.")
    show_map(filename)

elif page == "Model performance":
    st.title("Expected-count model performance")
    st.caption("Models were fit on 2016-2019 site counts. Held-out counts cover 2020-2021 matched records.")
    left, right = st.columns(2)
    with left:
        st.write("Training diagnostics")
        st.dataframe(pd.DataFrame([
            {"Model": "Poisson", "AIC": spf.get("poisson_aic"), "BIC": spf.get("poisson_bic"), "Pearson dispersion": spf.get("poisson_pearson_dispersion")},
            {"Model": "NB2", "AIC": spf.get("nb_aic"), "BIC": spf.get("nb_bic"), "Pearson dispersion": spf.get("nb_pearson_dispersion")},
        ]), hide_index=True, width="stretch")
        st.write(f"NB2 alpha: {spf.get('nb_alpha', float('nan')):.4f}; converged: {spf.get('nb_converged', False)}")
        st.write(f"Cameron-Trivedi auxiliary test p-value: {spf.get('cameron_trivedi_pval', float('nan')):.3g}")
    with right:
        heldout = validation.get("heldout_model_metrics", {})
        st.write("Out-of-time metrics")
        st.dataframe(pd.DataFrame.from_dict(heldout, orient="index").rename_axis("Model").reset_index(), hide_index=True, width="stretch")
    show_chart("poisson_vs_nb_diagnostics.png")
    show_chart("heldout_model_validation.png")

elif page == "Empirical Bayes":
    st.title("Empirical Bayes and severity sensitivity")
    st.markdown(
        "The NB2 Gamma-Poisson update shrinks observed counts toward each site's fitted peer expectation. "
        "The posterior interval conditions on the fitted mean and alpha."
    )
    show_chart("rtm_and_eb_shrinkage.png")
    show_chart("raw_vs_eb_rank_comparison.png")
    st.subheader("Top-50 stability across severity weights")
    if not sensitivity.empty:
        st.dataframe(sensitivity, hide_index=True, width="stretch")
    show_chart("severity_weight_sensitivity.png")
    st.subheader("Sites with large raw-to-EB rank reductions")
    st.dataframe(examples, hide_index=True, width="stretch")

elif page == "Future validation":
    st.title("2020-2021 future-period validation")
    c = st.columns(4)
    c[0].metric("Radius match rate", f"{validation.get('test_catalog_match_rate_pct', 0):.1f}%")
    c[1].metric("Strict label-consistent rate", f"{validation.get('test_high_confidence_match_rate_pct', 0):.1f}%")
    c[2].metric("Raw / EB frequency overlap", f"{validation.get('raw_vs_eb_psi_overlap', 0)}/50")
    c[3].metric("Raw / EB severity overlap", f"{validation.get('raw_vs_eb_severity_overlap', 0)}/50")
    st.write("Ranking outcomes")
    rows = []
    for key, label in [("raw_top50", "Raw count"), ("eb_psi_top50", "EB frequency"), ("eb_sev_top50", "EB severity weighted")]:
        entry = validation.get(key, {})
        rows.append({
            "Ranking": label,
            "Future records": entry.get("test_crashes_2020_2021"),
            "Future severity 3-4": entry.get("test_severity_3_4_records"),
            "Weighted future burden": entry.get("future_severity_weighted_burden"),
            "Precision@50": entry.get("precision_at_k"),
            "Recall@50": entry.get("recall_at_k"),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.write("Paired site-bootstrap intervals, EB minus raw:")
    st.json(validation.get("paired_site_bootstrap_95pct_ci", {}))
    st.write("Future match-quality counts")
    st.json(validation.get("test_match_quality_counts", {}))
    show_chart("validation_2020_2021_comparison.png")
    show_chart("yearly_coverage_shift.png")

else:
    st.title("Engineering reports")
    st.markdown(
        "The one-page top-3 site sheet is a screening prompt for field verification. It includes training counts, NB2 expectations, "
        "EB estimates and conditional intervals, severity labels, raw-rank comparison, matched holdout records, extent flags, and inspection questions."
    )
    pdf_path = PDFS / "top3_site_sheet.pdf"
    if pdf_path.exists():
        st.download_button(
            "Download the one-page top-3 site sheet (PDF)",
            data=pdf_path.read_bytes(),
            file_name="top3_site_sheet.pdf",
            mime="application/pdf",
        )
    top3 = ranked.nsmallest(3, "rank_eb_sev")
    st.dataframe(site_table(top3), width="stretch", hide_index=True)
    st.subheader("Top-50 comparison file")
    if not comparison.empty:
        st.dataframe(comparison, width="stretch", hide_index=True)
        st.download_button("Download the top-50 comparison CSV", comparison.to_csv(index=False).encode("utf-8"), "top50_comparison.csv", "text/csv")
