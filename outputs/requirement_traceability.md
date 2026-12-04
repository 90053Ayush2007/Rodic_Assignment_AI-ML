# Requirement-to-Evidence Traceability

**Reviewed:** 2026-12-04  
**End-to-end run:** `python run_pipeline.py --state CO`  
**Automated verification:** 11 unit tests passed with `python -m unittest discover -s tests -v` in both the active environment and the pinned clean virtual environment after the final code changes.

## Assignment acceptance checklist

| Acceptance criterion | Code and evidence | Status / limit |
|---|---|---|
| State isolation | `src/data_loader.py`; `outputs/tables/run_metadata.json` | Complete for CO. CO is the documented assumption because the prompt did not name an assigned state. |
| Reproducible cleaning | `src/data_loader.py`; `outputs/tables/data_quality.json`; `outputs/data_quality_report.md` | Complete. Keeps missing weather fields, filters invalid core rows, records exclusions and flags. |
| Duplicate, coordinate, duration, and missingness review | `outputs/tables/data_quality.json`; `outputs/tables/missing_values.csv` | Complete for the supplied extract. Latitude boundary checks are coarse screens, not polygon validation. |
| Year, severity, month/season, and geography EDA | `src/data_quality.py`; `outputs/charts/`; `outputs/tables/yearly_coverage.csv`, `seasonal_accidents.csv`, `county_accidents.csv` | Complete for 2016-2021. The local extract has no 2022-2023 records. |
| Intersection and road-stretch candidates | `src/site_grouping.py`; `outputs/tables/spatial_threshold_sensitivity.csv`; `outputs/maps/all_sites_map.html` | Implemented with tagged intersections and street-constrained 500 m along × 250 m cross-track bins. Of 3,642 stretch sites, 105 have a training point >250 m from centroid (max 429.9 m); none exceed 500 m. Eight top-50 sites carry the flag. Candidate sites are not surveyed assets. |
| Spatial threshold rationale and sensitivity | `src/config.py`; `outputs/tables/spatial_threshold_sensitivity.csv` | Sensitivity is reported. 50 m DBSCAN gives 948 intersection candidates; 500 × 250 m bins give 3,642 stretches. Alternative settings change counts materially. |
| Frozen training catalog | `src/site_grouping.py`; `outputs/tables/run_metadata.json` | Complete: site definitions use 2016-2019; 2020-2021 records are assigned afterward. IDs are deterministic for this extract, not a permanent road-asset identifier. |
| Future matching and unmatched reporting | `src/site_grouping.py`; `outputs/tables/validation_metrics.json` | 7,650/12,421 match by radius (61.6%); 3,965/12,421 pass street/county consistency (31.9%); 4,771 remain unmatched. |
| Poisson and NB2 comparison | `src/expected_model.py`; `outputs/tables/spf_diagnostics.json` | Complete. AIC: Poisson 24,259.2; NB2 18,731.7. NB2 converged. |
| Overdispersion and residual checks | `src/expected_model.py`; `outputs/charts/poisson_vs_nb_diagnostics.png`; `outputs/tables/spf_diagnostics.json` | Complete, with residual limitation: training Pearson dispersion is 1.71 for NB2 and held-out matched-site dispersion is 3.73. |
| Expected frequency per site | `outputs/tables/eb_ranked_sites.csv` | Four-year expected counts use the selected NB2 model; no traffic-volume offset is fabricated. |
| NB2-consistent EB estimate and uncertainty | `src/empirical_bayes.py`; `outputs/tables/eb_ranked_sites.csv` | Complete under the Gamma-Poisson random-effect form matching NB2 variance. Intervals are conditional on fitted SPF means and alpha. |
| Regression-to-the-mean examples | `outputs/tables/regression_to_mean_examples.csv`; `outputs/charts/rtm_and_eb_shrinkage.png` | Complete with observed, expected, posterior, and uncertainty values. |
| Severity meaning and sensitivity | `src/expected_model.py`; `src/empirical_bayes.py`; `outputs/tables/spf_diagnostics.json` | Severity-specific NB2 fits and dispersions now inform class EB. Severity 1 has no training records and is unestimable. Marginal class predictions are not constrained to sum to the total SPF mean. The primary weights remain a heuristic, not an injury or official EPDO scale. |
| Top-50 raw and EB comparison | `outputs/tables/top50_eb_vs_raw.csv`; `outputs/tables/validation_metrics.json` | Refreshed results: raw 366, EB frequency 373, severity-weighted EB 355 future matched records. Severity EB captures 168 class 3-4 records vs 159 for raw, but not more total records. |
| Paired uncertainty and future hotspot metrics | `src/validation.py`; `outputs/tables/validation_metrics.json`; `outputs/analysis_report.md` | Complete with 4,000 site-bootstrap replicates and year-separated top-50 outcomes. Frequency EB minus raw is +7 records (95% CI 0 to 21); severity weighted-burden difference is +16 (95% CI -378 to 458). The 2019/2020/2021 class 3-4 share shifts materially, including no class-3 labels in 2021. No reliable general advantage or stable severity comparison is established. |
| Top-50 geographic map | `src/deliverables.py`; `outputs/maps/top50_blackspots_map.html` | Generated with rank, site-type, and score encoding; OpenStreetMap basemap tiles need internet access. |
| Three site engineering sheets | `src/deliverables.py`; `output/pdf/top3_site_sheet.pdf` | Three separate pages, visually rendered and inspected after the final update. Each displays maximum training-point radius and whether centroid extent needs review; 2 of the top 3 are flagged. Sheets are field-review prompts, not treatment recommendations validated by engineering inventory. |
| Indian highway extension | `outputs/indian_highway_design.md` | Documented design proposal; no Indian highway data or working toll/chainage deployment is included. |
| Modular code and tests | `src/`, `tests/test_core.py` | 11 automated tests pass for cleaning, along/cross-track grouping, centroid extent flags and their site-sheet output, model, EB score math, validation, and report paths. No CI/linter or independent second-state test. |
| README, dependencies, and reproducibility | `README.md`, `requirements.txt`, `.gitignore` | Setup, commands, licensing note, methodology, limits, and AI disclosure documented. The final 11-test suite and CO pipeline run successfully in the pinned CPython 3.14.7 virtual environment. |
| Dashboard uses generated results | `app/app.py`; seven dashboard sections | All seven AppTest sections execute after the final pipeline run; the app reads the generated tables/charts/maps and does not use sample statistics. |
| 12-15 slide presentation | `presentation/Case3_Accident_Blackspots_Ayush_Singh.pptx`; `outputs/presentation_validation.md`; `outputs/presentation_finalization_receipt.json` | 14 slides synchronized with the refreshed run. All slides were imported and rendered through Artifact Tool, visually inspected, and checked for current figures; slide 13 calls out the annual severity-label shift. Four charts have embedded workbooks sourced from generated outputs. Package/layout finalizer reports zero warnings. Native PowerPoint execution was not performed. |
| Honest limitations and conclusions | `README.md`; `outputs/analysis_report.md`; `outputs/final_review.md` | AADT, source/coverage shifts, missing 2022-2023, limited match coverage, heuristic severity, and conditional uncertainty are disclosed. |

## Remaining acceptance caveats

1. The assignment's named state was not supplied in the prompt; the project continues the existing Colorado analysis. Confirm CO is the intended assignment state before submission.
2. The cached extract covers 2016-2021 even though the Kaggle source title spans 2016-2023. No 2022-2023 robustness result is claimed.
3. The absence of AADT and a complete zero-crash roadway inventory means the output screens recorded crash concentration among observed candidate sites; it does not estimate exposure-adjusted network risk.
4. Every training site has a positive count: the ordinary Poisson/NB2 fit does not correct the crash-selected catalog. A complete zero-crash roadway inventory is needed to model the full site universe.
5. Matching coverage is 61.6% using the primary distance-only rule and 31.9% of all test records after strict road/county consistency. Any future-ranking claim is conditional on that catalog and matching process.
6. The refreshed holdout is mixed. Frequency EB captures 7 extra matched records (95% interval 0 to 21); severity EB captures fewer total but more class 3-4 records. Its weighted-burden interval is wide and includes gains and losses.
