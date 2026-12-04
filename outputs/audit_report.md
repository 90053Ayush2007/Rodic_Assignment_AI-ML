# Initial Project Audit

**Audit date:** 2026-12-04  
**Scope:** Existing source, configuration, documentation, dataset extract, generated outputs, and presentation. This report records the baseline before remediation.

## Executive finding

The existing project is a substantial and mostly evidence-led implementation. It already separates 2016-2019 from 2020-2021, builds sites from training records, compares Poisson and NB2 count models, applies NB2-compatible Empirical Bayes shrinkage, and reports an honest holdout result. The main result does not support a broad claim that EB beats raw counts: the frequency EB top 50 capture two more matched future records, while the severity-weighted EB top 50 capture 44 fewer.

The checked-in Colorado extract has 25,340 records and ends in 2021, so 2022-2023 robustness cannot be assessed from the supplied file. The result is a screening analysis of locations with training crashes, not a network-wide risk study. AADT and a complete zero-crash road inventory are absent. A formal quality report, prediction uncertainty, severity-weight sensitivity, held-out count-model diagnostics, automated tests, and an interactive dashboard are missing. The existing PDF compresses all three sites onto one page rather than providing one page per site.

## Baseline inventory and data checks

- State: Colorado (`CO`). The project explicitly documents this as an assumption because the brief supplied no assigned state.
- Dataset: `data/us_accidents_CO.parquet`, 25,340 rows by 31 columns; all rows have `State=CO`. The file contains 2016-2021 only.
- Temporal split: 12,919 training records (2016-2019) and 12,421 test records (2020-2021).
- Exact duplicate rows: 0. Duplicate `ID` values: 0. Start timestamp parsing failures: 0. Invalid latitude/longitude under global coordinate bounds: 0.
- Twelve Colorado-labelled coordinates fall outside the 37-41 degree latitude range (six below 37 and six above 41). They are retained by the baseline loader and need a visible location-quality flag. The north check is an approximate straight-latitude screen, not polygon validation.
- No negative `End_Time - Start_Time` values occur. 120 records exceed 24 hours and 4 exceed 7 days. `End_Time` is retained as an incident-clearance time; long durations are flagged for review, not assumed to be impossible or deleted.
- Missing values in the supplied extract: `Precipitation(in)` 8,783; `Visibility(mi)` 619; `Weather_Condition` 525; `Temperature(F)` 434; `Sunrise_Sunset` 22; `City` 2. The current model does not use weather columns. Missing values must remain visible and must not trigger broad row deletion.
- The `Source` field is absent. Annual volume rises from 1,286 records in 2016 to 6,890 in 2021, while the Severity label mix shifts sharply. Provider attribution cannot be tested with this extract.
- Coordinates repeat frequently (about 50.6% of rows share an exact coordinate with another row), making spatial grouping necessary. County and city coverage are 64 and 292 unique values, respectively.

## Existing functionality verified

1. `src/data_loader.py` filters one state, keeps 2016-2021, parses the source's local wall-clock start time, removes missing core fields and duplicate IDs, constrains severity to 1-4, and fills locality labels. It does not yet emit a cleaning ledger or duration and boundary flags.
2. `src/site_grouping.py` uses 50 m Haversine DBSCAN for records carrying intersection-control tags. For other records, it groups normalized street names, separates spatial components at 1.5 km, and creates 500 m bins along a local principal axis. It freezes catalog construction to 2016-2019 and counts 2020-2021 matches separately. Future matches currently use only site type and nearest-centroid distance; nearby records on another street or in another county can be misassigned.
3. `src/expected_model.py` fits Poisson and NB2 to the four-year training count with a four-year offset. It uses street-derived road class, county, site type, and mapped-control features. It reports AIC, log-likelihood BIC, Pearson dispersion, Cameron-Trivedi auxiliary-test evidence, and NB2 convergence. It plots in-sample calibration by predicted-count decile but does not report held-out count prediction metrics or residual plots.
4. `src/empirical_bayes.py` uses `w=1/(1+alpha*mu)` and `EB=w*mu+(1-w)*y`, which is the posterior mean for a Gamma-Poisson random effect matching NB2 variance `mu + alpha*mu^2`. It separately applies the documented 1/2/5/10 assignment weights to positive severity-class excesses. It does not calculate posterior uncertainty or compare alternative weight schedules.
5. `src/validation.py` freezes historical rankings and scores them on 2020-2021 site matches. It reports unmatched volume and ranking overlap, and avoids claiming that the severity ranking wins. It lacks paired uncertainty, precision/recall definitions, sensitivity analysis, and held-out expected-count calibration.
6. Existing outputs include two Folium maps, four charts, a ranked-site CSV, a top-50 comparison CSV, model diagnostics, validation metrics, a one-page consolidated PDF, an Indian-highway design note, and a 14-slide presentation. The maps and reports are based on actual generated Colorado results.

## Verified baseline results

- Candidate sites: 4,477, all originating from 2016-2019 records.
- 2020-2021 catalog match: 7,613 of 12,421 records (61.3%); 4,808 unmatched.
- Poisson: AIC 24,007.9; Pearson chi-square/df 4.97.
- NB2: AIC 18,386.2; log-likelihood BIC 18,853.9; Pearson chi-square/df 1.67; alpha 0.4892; converged. Cameron-Trivedi auxiliary test p=2.28e-19.
- Held-out matched records in the selected top 50: raw four-year count 482; EB frequency excess 484; EB severity-weighted 438. Raw and EB frequency top-50 overlap is 49 sites; raw and severity-weighted overlap is 41.
- Existing severity weights are assignment heuristics applied to the dataset's traffic-impact classes, not injury/fatality or official EPDO weights.

## Technical, statistical, and presentation gaps

- No data-quality ledger, missing-value table, duplicate report, monthly/seasonal EDA, or accident density map exists.
- Spatial thresholds are stated but the site-generation sensitivity to alternate thresholds is not reported. Control tags are proxies for intersection locations; the data has no surveyed intersection or road inventory.
- Future matching does not check street or county consistency. Site IDs are unique within this fixed run, but the dataset has no asset IDs and cannot guarantee permanent identity across refreshed extracts.
- NB2 residual dispersion remains 1.67. AIC/BIC and the auxiliary overdispersion test support NB2 over Poisson, but model fit is not fully adequate. Existing calibration is in-sample only.
- EB posterior mean is mathematically coherent with the fitted NB2 variance. Posterior uncertainty is absent.
- Severity-weighted excess is a heuristic and currently has only one weight schedule. No stability measure is reported.
- Future rankings are evaluated only on matched sites. The coverage gap is large (38.7% unmatched), and missing records are not a random sample of all network locations.
- The PDF has one page for all three locations and omits EB uncertainty, raw-rank comparison, and a clear evidence-to-recommendation chain for each site.
- No automated tests or dashboard exist. The README does not disclose AI coding assistance or summarize the dataset's non-commercial share-alike license terms.
- The existing presentation has 14 slides and includes actual baseline results. It meets the requested slide count; it needs to stay consistent with any future changes to the ranking or validation definitions.
- The workspace is not a Git repository, so tracked-file status cannot be verified. `.gitignore` does not yet exclude likely full-dataset downloads.

## Implementation plan

1. Add a reproducible data-quality ledger, EDA charts, a density map, and source/coverage caveats. Retain records with missing weather or road features.
2. Improve future assignment diagnostics and add a match-quality audit. Keep unmatched records in the denominator and report why they failed to match.
3. Report the NB2 posterior mean, variance, and interval, plus out-of-time Poisson/NB2 predictive metrics at matched training-defined sites.
4. Add severity-weight sensitivity, top-50 stability, paired site bootstrap intervals, precision/recall with a declared future-hotspot rule, and spatial threshold sensitivity.
5. Produce one-page-per-site top-three engineering sheets and improve map popups/legends if the audit shows a gap.
6. Add a lightweight dashboard backed only by generated files and automated tests for core calculations, assignment, ranking, validation, and report generation.
7. Update README, dependency and data-ignore rules, traceability evidence, and final reviewer scores. Preserve the existing 14-slide presentation if its figures and claims remain valid; otherwise refresh its affected slides.

## Scope decision

The supplied state extract stops in 2021. The primary evaluation remains the required 2016-2019 versus 2020-2021 split. 2022-2023 checks will be documented as unavailable for this extract rather than inferred or fabricated.

## Audit correction

The baseline notes above initially described all 12 out-of-range coordinates as south of Colorado. A direct check of the cached dataset showed six below 37 degrees and six above 41 degrees. The final quality ledger records both flags; all 12 are retained and the screen remains a coarse check rather than polygon-based validation.

## Post-remediation verification

The implementation plan was completed for the available extract. The pipeline now writes a cleaning ledger and EDA, spatial grouping sensitivity, road/county match flags, NB2 posterior intervals, held-out count metrics, paired site-bootstrap intervals, severity-weight sensitivity, top-three one-page site sheets, a seven-section Streamlit dashboard, and a requirement traceability matrix. The current run is `python run_pipeline.py --state CO`; it produced 4,477 training-defined sites and matched 7,613 of 12,421 holdout records (61.3%) by the primary radius rule. Only 3,866 holdout records (31.1%) pass the stricter road/county consistency screen.

The complete pipeline ran successfully after the boundary-count correction. All eight tests in `tests/test_core.py` passed. The three-page PDF was rendered and each page inspected. The 13 generated charts were inspected as a contact sheet. Final scores, evidence, caveats, and evaluator questions are in `outputs/final_review.md`; acceptance evidence is mapped in `outputs/requirement_traceability.md`.

The primary conclusion remains deliberately limited: EB frequency ranks capture 484 matched future records in their top 50 versus 482 for raw counts, a paired difference of +2 (95% site-bootstrap interval -12 to 18). Severity-weighted EB captures 438. The evaluation does not show a dependable EB advantage. AADT, a roadway inventory, the 2022-2023 local data, and an assigned-state confirmation remain missing inputs rather than problems that can be inferred from the supplied files.
