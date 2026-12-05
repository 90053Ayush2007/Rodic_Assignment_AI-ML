# Accident Blackspot Identification with Empirical Bayes

**Case study:** AI/ML Case Study 3  
**Author:** Ayush Singh, IIIT Kota  
**State analyzed:** Colorado (CO), selected as a documented assumption because the assignment did not specify a state  
**Primary period:** Train on 2016-2019; evaluate on 2020-2021

## Problem and objective

Raw crash totals can over-rank sites that had a temporary high count. This project builds a reproducible screen that compares raw-count rankings with a Negative Binomial safety performance function and an Empirical Bayes adjustment. The main question is whether the adjusted rankings identify locations with more future recorded crashes than historical counts alone.

This is a screening analysis of recorded crash locations. The dataset has no traffic volume and no complete roadway inventory, including zero-crash sites. The model estimates expected recorded crash counts among training-defined candidate locations. It does not estimate exposure-adjusted risk or replace engineering judgment.

## Dataset and use terms

- Source: [US Accidents (2016-2023), Kaggle](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents).
- Dataset author: Sobhan Moosavi and co-authors.
- Kaggle describes the dataset as research-only under the [CC BY-NC-SA 4.0 license](https://www.kaggle.com/sobhanmoosavi/us-accidents/metadata). Review the current terms before redistribution or commercial use.
- The checked-in `data/us_accidents_CO.parquet` contains 25,340 Colorado records from 2016-2021. It is a small state extract, not the full US dataset. It does not contain 2022-2023 records, so those years are not used for robustness analysis.
- The supplied extract has 31 columns. It has no usable `Source` or traffic-volume field. The `Severity` field describes traffic impact, not injury or fatality severity.
- Kaggle requests that users cite the dataset papers listed on its page. The project also uses FHWA road safety guidance referenced below.

## Data preparation and quality

`src/data_loader.py` filters to one state, parses the source's local wall-clock start time, keeps 2016-2021, validates global coordinates, and keeps Severity 1-4. It removes rows missing core identifiers, time, or coordinates and duplicate IDs. Missing weather and road features do not remove records. Missing locality labels are filled with `UNKNOWN` and are reported.

The pipeline writes a cleaning ledger, missing-value table, duplicate checks, coordinate checks, duration flags, annual coverage, severity mix, monthly and seasonal counts, county concentration, a coordinate plot, and a point-density map. Long `End_Time - Start_Time` values are retained: `End_Time` represents incident clearance in this source and is not a verified crash occurrence duration. Twelve Colorado-labelled coordinates fall outside the 37°–41° latitude range in the provided file (six south and six north); they remain in the analysis with a boundary warning because no state polygon is supplied.

See `outputs/data_quality_report.md` and `outputs/tables/data_quality.json` for the run-specific checks.

## Methodology

### Geospatial candidate sites

Site definitions use 2016-2019 training records only and remain frozen for evaluation.

- **Intersection candidates:** crashes carrying signal, junction, stop, crossing, roundabout, or give-way tags are clustered with 50 m Haversine DBSCAN. A singleton remains a candidate. The tags are proxies, not a verified intersection inventory.
- **Road-stretch candidates:** other crashes are grouped by normalized street label. Spatial components with gaps over 1.5 km are split and each component is projected into 500 m along-track by 250 m cross-track bins. The cross-track band reduces mergers between parallel roads; it does not replace a verified road network.
- **Future assignment:** a 2020-2021 crash is attached to the nearest same-type training centroid within 75 m for intersections or 250 m for road stretches. The primary comparison preserves this rule. Street and county agreement are reported as match-quality flags; requiring exact street equality rejects many apparent route aliases in this extract.
- The pipeline tests intersection radii of 25/50/75 m, along-track lengths of 250/500/1000 m, and cross-track bands of 125/250/500 m. IDs are deterministic for the same sorted source extract, but are not permanent roadway asset IDs. Site popups expose maximum training-point radius and an extent-review flag.
- In this run, 105 of 3,642 road-stretch sites have at least one training crash more than 250 m from the centroid; the maximum is 429.9 m, and none exceed 500 m. Eight top-50 candidates are flagged. The site sheets now display the radius and review flag, but these remain coarse crash clusters rather than verified road assets.

### Expected accident counts

The model aggregates each site's 2016-2019 count and uses a four-year offset. It compares:

- Poisson: `Y_i ~ Poisson(mu_i)` with conditional mean and variance `mu_i`.
- NB2: `Var(Y_i) = mu_i + alpha * mu_i^2` to account for overdispersion.

Predictors are site type, a coarse road class parsed from street labels, county, and shares of mapped control-feature tags. Nearby crash totals are excluded because they reuse the response variable. Every training site has a positive crash count because the candidate catalog is built from crash records. The ordinary Poisson/NB2 fits do not correct for selection into this positive-count catalog. No complete site inventory exists to estimate crash-free locations, so the model may be selection-biased and does not estimate network-wide risk. Without AADT, the fitted values are peer expectations for recorded counts, not volume-adjusted crash risk.

Model comparison includes AIC, log-likelihood BIC, Pearson dispersion, a Cameron-Trivedi auxiliary overdispersion test, in-sample residual plots, and two-year out-of-time prediction metrics on matched catalog sites. The remaining NB2 residual dispersion is disclosed.

### Empirical Bayes

The NB2 random effect is represented by a Gamma-Poisson model:

```text
theta_i ~ Gamma(shape=1/alpha, rate=1/alpha)
Y_i | theta_i ~ Poisson(mu_i * theta_i)
E[mu_i * theta_i | Y_i] = mu_i * (1/alpha + Y_i) / (1/alpha + mu_i)
Var[mu_i * theta_i | Y_i] = mu_i^2 * (1/alpha + Y_i) / (1/alpha + mu_i)^2
```

The implementation reports the posterior mean, conditional variance, and a 95% Gamma interval. These intervals condition on the fitted SPF mean and NB2 alpha; they do not propagate parameter-estimation uncertainty. Frequency excess is the EB mean minus the NB2 expected count.

### Severity-aware ranking

Separate NB2 models estimate the class-specific counts, with a distinct dispersion estimate for each class. EB shrinkage uses each class's fitted expectation and dispersion; positive class excesses are floored at zero and summed using weights 1/2/5/10. Severity 1 has no training records, so its model is unestimable and its expected count is set to zero; the ranking cannot infer risk for that unobserved class. The marginal class models are fitted independently, so their predictions are not constrained to sum to the total-count SPF expectation. Alternative linear 1/2/3/4 and moderate 1/2/4/8 schedules are also reported. These weights are an assignment heuristic, not injury-cost or official EPDO weights. Frequency EB and severity-weighted excess are separate ranking scores.

### Future validation

The raw-count and EB rankings are frozen from 2016-2019 and evaluated against 2020-2021 records. The future-hotspot definition for precision and recall is at least one matched holdout incident at a training-defined candidate site. The report includes top-50 outcomes, severity labels, weighted burden, ranking overlap, a paired site bootstrap interval, and a strict street/county consistency sensitivity.

The bootstrap resamples the union of the fixed selected sites. It describes site-level outcome variation conditional on the selected rankings; it does not include re-fitting or re-ranking uncertainty. Unmatched records remain in the overall match-rate denominator and are not counted at a site.

## Colorado result in the checked-in run

The refreshed pipeline run on the checked-in extract reports:

- 25,340 records; 12,919 training and 12,421 holdout records.
- 4,590 candidate sites built from training records; all 4,590 have positive historical counts.
- 7,650 of 12,421 holdout records matched a training-defined site by radius (61.6%); 3,965 records (31.9% of all holdout records) pass strict street/county checks.
- Poisson: AIC 24,259.2; Pearson dispersion 4.95.
- NB2: AIC 18,731.7; BIC 19,201.2; Pearson dispersion 1.71; alpha 0.4869; converged.
- Raw-count top 50 captured 366 matched future records. EB frequency top 50 captured 373. EB severity-weighted top 50 captured 355, including 168 Severity 3-4 records versus 159 for raw.
- The frequency EB difference is +7 records, with a paired 95% site-bootstrap interval of [0, 21]. The severity-weighted list captures 11 fewer records but 9 more Severity 3-4 records; its future weighted burden is 16 points higher, with a paired interval of [-378, 458]. Neither comparison establishes a reliable general EB advantage.
- The holdout mix is unstable by year: Severity 3-4 share is 92.1% in 2019, 55.2% in 2020, and 9.9% in 2021; the 2021 extract has no Severity-3 labels, and the 2020 holdout has 427 Severity-1 labels despite none in training. The `Source` field is absent, so the shift cannot be attributed. Year-separated top-50 metrics are in `outputs/tables/validation_metrics.json` and `outputs/analysis_report.md`.

Final run outputs, paired uncertainty, strict match counts, and weight sensitivity are in `outputs/tables/validation_metrics.json` and `outputs/analysis_report.md`.

## Outputs

| Output | Path |
|---|---|
| Audit and initial findings | `outputs/audit_report.md` |
| Independent rejection-risk review and remediation status | `outputs/rejection_risk_report.md` |
| Requirement traceability | `outputs/requirement_traceability.md` |
| Final technical report | `outputs/analysis_report.md` |
| Data-quality report | `outputs/data_quality_report.md` |
| Ranked candidate sites | `outputs/tables/eb_ranked_sites.csv` |
| Top 50 EB sites | `outputs/tables/top50_eb_ranked_sites.csv` |
| Top-50 method comparison | `outputs/tables/top50_eb_vs_raw.csv` |
| Regression-to-mean examples | `outputs/tables/regression_to_mean_examples.csv` |
| Severity weight sensitivity | `outputs/tables/severity_weight_sensitivity.csv` |
| Validation and model diagnostics | `outputs/tables/validation_metrics.json`, `outputs/tables/spf_diagnostics.json` |
| Missingness and annual coverage | `outputs/tables/missing_values.csv`, `outputs/tables/yearly_coverage.csv` |
| Top-50 map | `outputs/maps/top50_blackspots_map.html` |
| All candidate sites map | `outputs/maps/all_sites_map.html` |
| Accident density map | `outputs/maps/accident_density_map.html` |
| One-page top-3 site sheet | `output/pdf/top3_site_sheet.pdf` |
| Interactive dashboard | `app/app.py` |
| Presentation | `presentation/Case3_Accident_Blackspots_Ayush_Singh.pptx` |
| Indian highway design proposal | `outputs/indian_highway_design.md` |

Folium maps use OpenStreetMap tiles and need an internet connection for basemap tiles. Site locations and counts come from the generated Colorado extract.

## Installation and execution

Python 3.14 is supported by the pinned dependencies. From the project root:

```powershell
python -m pip install -r requirements.txt
python run_pipeline.py --state CO
python -m streamlit run app/app.py
```

For another assigned state, download the Kaggle file and provide its path:

```powershell
python run_pipeline.py --state XX --input "C:\path\to\US_Accidents.csv"
```

The pipeline filters the requested state and caches it under `data/`. Keep the full nationwide source under `data/raw/`; `.gitignore` excludes that directory and typical full-dataset filenames. The compact Colorado extract is retained so the documented default run works without another download.

## Repository structure

```text
app/app.py                     Streamlit dashboard
data/us_accidents_CO.parquet   Compact Colorado extract
output/pdf/                    One-page top-3 site-sheet PDF
outputs/charts/                EDA, model, EB, and validation figures
outputs/maps/                  Folium maps
outputs/tables/                Rankings, diagnostics, and QA tables
src/data_loader.py             State filtering and cleaning
src/data_quality.py            QA ledger and EDA outputs
src/site_grouping.py           Frozen spatial catalog and future assignment
src/expected_model.py          Poisson and NB2 count models
src/empirical_bayes.py         NB2 posterior, uncertainty, rankings
src/validation.py              Out-of-time evaluation and robustness
src/deliverables.py            Maps, PDF reports, and written analysis
tests/                         Automated tests
run_pipeline.py                End-to-end pipeline
requirements.txt               Pinned direct dependencies
```

## References and attribution

- Moosavi, Sobhan et al. [US Accidents (2016-2023)](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents), Kaggle. Review the [dataset metadata and license](https://www.kaggle.com/sobhanmoosavi/us-accidents/metadata).
- FHWA, [Road Safety Fundamentals, Unit 4](https://highways.fhwa.dot.gov/sites/fhwa.dot.gov/files/2022-08/rspcb_Road_Safety_Fundamentals_Unit4.pdf).
- FHWA, [Safety Performance Function Development Guide](https://highways.fhwa.dot.gov/safety/data-analysis-tools/rsdp/rsdp-tools/safety-performance-function-development-guide-0).

**Software and AI assistance:** Python, DuckDB, pandas, NumPy, SciPy, statsmodels, scikit-learn, Matplotlib, Folium, ReportLab, python-pptx, Streamlit, Google Antigravity, and OpenAI Codex desktop were used to build, format, and review the project. The author should verify every assumption, result, license condition, and interpretation before submission.
