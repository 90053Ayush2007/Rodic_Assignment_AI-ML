# Case Study 3: Colorado accident blackspot screening

## Decision summary

The analysis defines 4,590 candidate sites from 2016-2019 records, fits a negative binomial count model, and evaluates frozen rankings on 2020-2021 records. The raw-count top 50 captured 366 radius-matched holdout records. EB frequency excess captured 373 and EB severity weighting captured 355. The frequency EB difference was +7 records, with a paired site-bootstrap 95% interval of [0, 21]. This one split does not establish general predictive superiority.

The primary match rate is 61.6% (7,650/12,421). Only 31.9% (3,965) also pass the strict county and, for road stretches, street-label consistency check. The large difference makes road-name/site matching a central result limitation.

## Data and quality

- **State:** CO. Colorado is the documented working assumption because the assignment did not name a state.
- **Input window:** 25,340 records in 2016-2021; the supplied state extract ends in 2021 and does not support a 2022-2023 robustness run.
- **Split:** 12,919 training records in 2016-2019 and 12,421 holdout records in 2020-2021.
- **Duplicates and coordinates:** 0 exact duplicate rows and 0 duplicate IDs before cleaning; global coordinate checks are in `outputs/tables/data_quality.json`. Twelve CO-labelled coordinates fall outside the 37-41 latitude range (six south, six north) and are retained with boundary flags.
- **Long incident records:** 120 records have `End_Time - Start_Time` over 24 hours and 4 exceed seven days. These are retained because `End_Time` is an incident-clearance time, not a verified crash-occurrence duration.
- **Missing weather values:** the cleaning process does not drop records for missing weather or road features. See `outputs/tables/missing_values.csv` and `outputs/data_quality_report.md`.
- **Coverage:** annual record counts and Severity mix change sharply. The dataset's Severity field records traffic impact, not injury or fatality level. The extract lacks `Source`, so no provider-specific explanation is possible.

The source page describes the dataset as research-only under CC BY-NC-SA 4.0. Review the current [Kaggle dataset terms](https://www.kaggle.com/sobhanmoosavi/us-accidents/metadata) before redistribution or commercial use. The project credits the dataset and its cited papers in the README.

## Exploratory analysis

The pipeline writes annual, severity, monthly/seasonal, county, coordinate-distribution, and point-density outputs. See `outputs/data_quality_report.md`, `outputs/charts/annual_accident_trend.png`, `outputs/charts/severity_distribution.png`, `outputs/charts/monthly_accidents_by_year.png`, `outputs/charts/geographic_accident_distribution.png`, `outputs/charts/county_concentration.png`, and `outputs/maps/accident_density_map.html`.

## Geospatial site definitions

Training records with signal, junction, stop, crossing, roundabout, or give-way tags are grouped as intersection candidates with 50 m Haversine DBSCAN. A tagged record is a location proxy, not a surveyed intersection. Other records are grouped by normalized street label, disconnected components over 1.5 km are separated, and 500 m bins are projected along a local principal axis. Singletons are retained. IDs are deterministic for the same sorted extract but are not permanent roadway asset IDs.

| Site type | Tested parameter | Candidate sites |
|---|---:|---:|
| Intersection-tagged candidate | DBSCAN radius (m): 25 m | 1,010 |
| Intersection-tagged candidate | DBSCAN radius (m): 50 m | 948 |
| Intersection-tagged candidate | DBSCAN radius (m): 75 m | 929 |
| Road stretch candidate | principal-axis along-track bin length (m): 250 m | 4,119 |
| Road stretch candidate | principal-axis along-track bin length (m): 500 m | 3,642 |
| Road stretch candidate | principal-axis along-track bin length (m): 1000 m | 3,119 |
| Road stretch candidate | principal-axis cross-track band (m): 125 m | 3,761 |
| Road stretch candidate | principal-axis cross-track band (m): 250 m | 3,642 |
| Road stretch candidate | principal-axis cross-track band (m): 500 m | 3,574 |

The test catalog is frozen from training records. Future records are assigned to the nearest same-type centroid within 75 m for intersections or 250 m for road stretches. Road stretches use 500 m principal-axis along-track bins and 250 m cross-track bands. Street and county agreement are reported separately because requiring exact street equality would reject records that may represent route aliases or imperfect labels. The primary scores retain radius-matched records for comparability; ambiguous matches are not hidden. The full match-quality counts are in `outputs/tables/validation_metrics.json`.

## Expected-count model

For site count Y_i and peer expectation mu_i, the Poisson model assumes independent counts with conditional mean and variance mu_i. NB2 allows Var(Y_i)=mu_i+alpha*mu_i^2. Both models use the four-year offset from 2016-2019. Predictors are site type, a street-name road class, county, and mapped control-feature shares. No AADT is present, so this is a model of expected recorded counts at crash-derived candidate sites, not exposure-adjusted risk. All 4,590 training sites have positive crash counts because sites are built from crashes. Ordinary Poisson/NB2 fits do not correct for zero-truncated catalog selection; no complete site inventory exists to estimate crash-free locations. The fitted means and EB scores may therefore be selection-biased and must not be read as network-wide risk.

| Model | AIC | BIC | Pearson chi-square / df |
|---|---:|---:|---:|
| Poisson | 24,259.2 | 24,722.3 | 4.95 |
| NB2 | 18,731.7 | 19,201.2 | 1.71 |

NB2 alpha is 0.4869; the Cameron-Trivedi auxiliary overdispersion test p-value is 1.86e-18. NB2 improves AIC and BIC substantially, but Pearson dispersion remains 1.71, indicating remaining lack of fit. The decile plot in `poisson_vs_nb_diagnostics.png` is training-only. The separate held-out metrics below use two-year predictions at the training catalog and only radius-matched outcomes.

| Model | MAE | RMSE | Mean Poisson deviance | Mean log score / site |
|---|---:|---:|---:|---:|
| Poisson | 1.858 | 3.339 | 3.709 | -2.455 |
| NB2 | 1.858 | 3.343 | 3.717 | -1.787 |

Predictions are scaled from four training years to two test years. Unmatched future records are not represented in site-level prediction metrics. See `outputs/charts/heldout_model_validation.png` and `outputs/tables/heldout_prediction_deciles.csv`.

## Empirical Bayes formulation

The fitted NB2 model corresponds to a Gamma-Poisson random effect:

```text
theta_i ~ Gamma(shape=1/alpha, rate=1/alpha)
Y_i | theta_i ~ Poisson(mu_i * theta_i)
E[mu_i * theta_i | Y_i] = mu_i * (1/alpha + Y_i) / (1/alpha + mu_i)
Var[mu_i * theta_i | Y_i] = mu_i^2 * (1/alpha + Y_i) / (1/alpha + mu_i)^2
```

This gives the implemented shrinkage `w=1/(1+alpha*mu)` and `EB=w*mu+(1-w)*Y`. `eb_variance_4yr` and the 95% Gamma posterior interval are conditional on fitted mu and alpha; they do not include coefficient or alpha estimation error. `psi_excess_4yr` is EB mean minus SPF expectation. Actual rank-shift examples are in `outputs/tables/regression_to_mean_examples.csv` and the adjusted-count chart is `outputs/charts/rtm_and_eb_shrinkage.png`.

## Severity-weighted ranking

Separate NB2 models estimate each severity-class count using the same covariates. For each class, EB shrinkage uses that model's expected count and class-specific dispersion parameter; its excess is floored at zero and multiplied by the documented 1/2/5/10 schedule. Severity 1 has no training observations, so no model can be fit and its expected count is set to zero; the resulting ranking does not infer unobserved class-1 risk. The class labels are traffic impact, and the weights are not validated injury costs or official EPDO.

| Severity | Training records | Model status | NB2 alpha | Sum expected, 4 years |
|---:|---:|---|---:|---:|
| 1 | 0 | unestimable_no_training_observations | 0.000 | 0.0 |
| 2 | 3,648 | fitted_nb2 | 1.112 | 3,658.6 |
| 3 | 6,318 | fitted_nb2 | 1.857 | 6,354.8 |
| 4 | 2,953 | fitted_nb2 | 0.470 | 2,955.0 |

Alternative linear 1/2/3/4 and moderate 1/2/4/8 schedules produce:

| Weights (classes 1/2/3/4) | Sites shared with primary top 50 | Jaccard | Matched future records |
|---|---:|---:|---:|
| linear_1_2_3_4 (1/2/3/4) | 47/50 | 0.887 | 359 |
| moderate_1_2_4_8 (1/2/4/8) | 48/50 | 0.923 | 337 |
| primary_1_2_5_10 (1/2/5/10) | 50/50 | 1.000 | 355 |

The score and frequency EB ranking remain distinct: one estimates total frequency, the other ranks weighted positive class-specific excess. See `outputs/charts/severity_weight_sensitivity.png` and `outputs/charts/top20_eb_blackspots.png`.

## Future-period comparison

The future-hotspot label for precision and recall is at least one matched incident during 2020-2021 at a training-defined site.

| Frozen 2016-2019 method | Matched future records | Severity labels 3-4 | Weighted future burden | Precision@50 | Recall@50 | Strict-label records |
|---|---:|---:|---:|---:|---:|---:|
| Raw count | 366 | 159 | 1254.0 | 84.0% | 2.2% | 266 |
| EB frequency excess | 373 | 160 | 1271.0 | 86.0% | 2.3% | 267 |
| EB severity weighted | 355 | 168 | 1270.0 | 74.0% | 2.0% | 248 |

Top-50 overlaps are 49 sites (raw vs frequency EB) and 40 sites (raw vs severity EB). Severity EB captures +9 class 3-4 records and +16.0 weighted burden versus raw; the paired weighted-burden interval is [-378.0, 458.0], so the result is inconclusive. Bootstrap intervals resample the union of the fixed selected sites and therefore quantify site-level outcome variation conditional on these rankings; they do not account for re-fitting or re-ranking uncertainty. The 61.6% radius match rate and only 51.8% strict-consistency share among matches limit conclusions.

| Year | Records | Severity 3-4 share | Counties represented |
|---:|---:|---:|---:|
| 2016 | 1,286 | 47.3% | 54 |
| 2017 | 2,147 | 46.4% | 53 |
| 2018 | 3,492 | 61.5% | 60 |
| 2019 | 5,994 | 92.1% | 61 |
| 2020 | 5,531 | 55.2% | 54 |
| 2021 | 6,890 | 9.9% | 61 |

Top-50 outcomes split by holdout year are descriptive slices, not independent replications:

| Year | Frozen method | Matched records | Severity 3-4 labels | Weighted burden |
|---:|---|---:|---:|---:|
| 2020 | Raw count | 201 | 154 | 884 |
| 2020 | EB frequency | 204 | 155 | 893 |
| 2020 | EB severity-weighted | 193 | 162 | 898 |
| 2021 | Raw count | 165 | 5 | 370 |
| 2021 | EB frequency | 169 | 5 | 378 |
| 2021 | EB severity-weighted | 162 | 6 | 372 |

Severity 3-4 accounts for 92.1% of 2019 records, 55.2% in 2020, and 9.9% in 2021. The 2021 extract contains no class-3 labels. The 2020 holdout has 427 class-1 labels, while class 1 has no training observations. These changes could reflect provider coverage or label coding; the pooled validation does not establish stable severity performance across years.

The local extract has no usable `Source` field, so provider shifts cannot be attributed.

## Top three screening candidates

| Rank | Site | Location | Train count | NB2 expected | EB mean (95% interval) | Severity score | Raw rank | Future matched (strict) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| #1 | SEG_01110 | I-25 S, Denver | 106 | 5.2 | 77.5 [63.6, 92.8] | 447.9 | 1 | 6 (6) |
| #2 | SEG_00318 | E 104th Ave, Denver | 77 | 3.0 | 46.7 [37.0, 57.6] | 276.5 | 2 | 0 (0) |
| #3 | SEG_01070 | I-25 S, Denver | 60 | 6.9 | 47.8 [36.7, 60.4] | 243.4 | 5 | 0 (0) |

One-page-per-site sheets are in `output/pdf/top3_site_sheet.pdf`. These are field-review prompts; recorded feature tags do not establish a cause or prove that a suggested treatment fits the site.

## Indian State Highway extension

`outputs/indian_highway_design.md` describes a proposed chainage-based site register, direction-specific 500 m segments, toll-count exposure anchors with uncertainty, route access adjustments, injury-data use, and out-of-time validation. This is a design proposal and has not been implemented on the US records.

## Limitations and reproducibility

1. Add a complete network inventory, zero-crash sites, measured AADT, functional class, and stable asset IDs.
2. Validate candidate locations and route aliases with a road network or field inspection. The current thresholds are practical screening units, tested over the listed alternatives.
3. Use police injury outcomes and locally approved severity weights. The current field is traffic impact only.
4. Calibrate SPFs to homogeneous facility groups and validate on a second untouched period.
5. The state extract ends in 2021, so 2022-2023 checks remain unavailable.

Reproduce the checked-in run with `python -m pip install -r requirements.txt` and `python run_pipeline.py --state CO`. Launch the dashboard with `python -m streamlit run app/app.py`. Codex assisted with implementation and review; the author is responsible for checking assumptions and interpreting results.
