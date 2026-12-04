# Independent Hiring Evaluation: Rejection-Risk Report

**Audit date:** 2026-12-04  
**Audit mode:** Read-only inspection of the original repository, plus execution in a separate clean virtual environment and temporary copy. No project files were changed before this report was produced.

## Executive assessment

The repository is reproducible and largely honest about limitations. I found no conventional temporal leakage, no duplicate accident IDs, and no accident double-counting in the generated catalog. The total-count NB2 Empirical Bayes posterior arithmetic is correct. However, the central assignment outcome is not demonstrated: the EB frequency top 50 capture only two more matched future records than raw counts, with an interval spanning losses and gains, while the severity-weighted list captures fewer severe records and lower weighted burden.

The strongest technical risks are the unvalidated class-specific dispersion used for severity EB, fitting the expected-count model on a training catalog that contains only positive-count sites, and road-stretch groups whose geometric spread exceeds the nominal 500 m unit.

## Findings by priority

### Critical

| Finding | Evidence | Hiring risk |
|---|---|---|
| The assignment's intended EB superiority is not supported by the observed holdout. | `outputs/tables/validation_metrics.json`: raw top 50 = 482 matched records; EB frequency = 484; difference +2, paired 95% site-bootstrap interval [-12, 18]. Severity-weighted EB = 438 records, including 208 Severity 3-4 records versus 231 for raw; future weighted burden 1,565 versus 1,731. `outputs/analysis_report.md` correctly avoids a superiority claim. | If the evaluator requires a demonstrated EB win, the project's central acceptance criterion is unmet. Do not select or tune rankings to force a positive result. |

### High

| Finding | Evidence | Hiring risk |
|---|---|---|
| Severity EB reuses total-count alpha for each category without fitting or validating class-specific dispersion. | `src/empirical_bayes.py:56-85` sets each class expectation to total NB2 expectation times the global class share, then applies the same `alpha_nb` separately to each class count. The total NB2 fit is in `src/expected_model.py:68-123`. Independent refits using the same 72-column covariate matrix estimated class NB2 alpha values about 1.16, 1.83, and 0.46 for classes 2, 3, and 4, compared with total alpha 0.489; class 1 has no training observations. The arithmetic in the current formula reproduces the CSV exactly, but its stochastic assumption is not supported by the fitted total model. | The severity-weighted ranking is the primary engineering shortlist, yet the class-specific prior and uncertainty are not estimated from class-specific data. |
| The expected-count model is trained on a zero-truncated, crash-selected catalog. | `src/site_grouping.py:141-175` constructs sites only from 2016-2019 crash rows. All 4,477 training-defined sites have `obs_2016_2019 >= 1`; zero sites = 0. `src/expected_model.py:68-94` fits ordinary Poisson and NB2 likelihoods on those rows. | The model's baseline and alpha are learned from positive-count locations only. This is not an all-road-site SPF; estimated counts and EB shrinkage can be selection-biased. The README discloses the missing inventory but the model does not correct for selection. |
| Road-stretch construction does not limit cross-track width or maximum extent. | `src/site_grouping.py:57-101` joins same-name records through 1.5 km DBSCAN components (`min_samples=1`), then bins only along one PCA axis. In the CO run, 144/3,529 stretch sites have a training record more than 250 m from the centroid; 4 exceed 500 m. Twelve top-50 sites exceed 250 m; 2 exceed 500 m. `SEG_02877` has a training point 952 m from its centroid. | Some candidates are broad areas or curved/parallel-road merges, not compact nominal 500 m stretches. Their centroids and rankings can be spatially misleading. |
| Holdout evaluation covers a limited and ambiguous subset. | `outputs/tables/validation_metrics.json`: 7,613/12,421 matched by radius (61.3%); 3,866/12,421 pass available street/county checks (31.1%); 4,808 are unmatched. Ranking metrics are computed on radius-matched outcomes. | The conclusion is conditional on a low-coverage matching procedure and cannot establish performance on all future network crashes. |

### Medium

| Finding | Evidence | Hiring risk |
|---|---|---|
| Site-level engineering suggestions are generic screening prompts. | `src/deliverables.py:105-120, 239`; I-25 candidates receive the same generic inspection list. The PDF and slide 9 say to field-check geometry/conflicts before design. | No AADT, crash diagrams, inventory, or site-specific conflict evidence supports selecting barriers, rumble strips, lighting, or merge treatments. The current caveat is responsible, but these should remain inspection prompts. |
| Tests do not independently verify the severity ranking model. | `tests/test_core.py` checks total EB mean/variance, but for severity only checks finite scores/ranks. | A future change can silently alter the highest-risk ranking without failing tests. |
| Severity weights lack a policy basis and the target-period result favors raw counts. | `src/config.py` defines 1/2/5/10 as a heuristic. Alternative-list overlap is reported, but holdout weighted burden is lower for severity EB than raw. | Rank stability under arbitrary weights does not validate that the weights measure safety benefit. |

### Low

| Finding | Evidence | Hiring risk |
|---|---|---|
| The all-site raw-versus-EB scatter is visually dense. | `outputs/charts/raw_vs_eb_rank_comparison.png` plots thousands of candidates. | The top-50 table and bootstrap explain the evidence more clearly; the scatter adds little at presentation scale. |
| Some supplemental material is not assignment evidence. | `outputs/rodic_alignment_note.md` and `outputs/indian_highway_design.md`. | The Rodic note is application context. The Indian design is a proposal, not a validated deployment; both should remain clearly supplemental. |
| Existing presentation was not visually rendered in this environment. | Static inspection confirms 14 slides, correct headline counts, and no objects beyond slide bounds; visual export could not be performed headlessly. | Text/layout claims appear consistent, but legibility should be checked in PowerPoint or LibreOffice before submission. |

## Verification results

- **Temporal separation:** no conventional leakage found. Training-only rows define sites and fit expected-count models; 2020-2021 records are assigned and scored afterward.
- **Record accounting:** 25,340 rows and 25,340 unique IDs after cleaning; assigned output has 25,340 unique IDs; training site counts sum to 12,919 and matched holdout counts sum to 7,613. No double-counting detected.
- **NB2 total EB math:** independently recomputed posterior means and variances; maximum errors versus saved output were approximately `7.1e-15` and `0`.
- **Severity arithmetic:** independently recomputed the code's stated score and ranks; maximum score difference was approximately `5.7e-14` and rank mismatches were `0`. The remaining issue is the model assumption, not the arithmetic.
- **Clean environment:** CPython 3.14.7 venv installed every pinned dependency. In a temporary clean-room copy, all 8 tests passed, `python run_pipeline.py --state CO` completed, and primary counts and model diagnostics reproduced exactly. All seven dashboard pages executed without app exceptions.
- **Visualizations:** the clean run produced all 13 chart PNGs; charts are data-derived and contain no placeholder statistics. The year-wise severity/coverage shifts are real and visibly large.

## Remediation status

This report records the initial audit before any fixes. Any later code changes, test results, and unresolved risks should be appended below; an item must remain unresolved until a test demonstrates its fix.

## Post-remediation results and disposition (2026-12-04)

The preceding findings and numbers are the read-only baseline from before edits. The final code and generated deliverables have since been updated and rerun. Status below reflects the latest verified results.

### Latest run and verification evidence

- In the pinned CPython 3.14.7 virtual environment, all 11 tests pass and `python run_pipeline.py --state CO` completes after the final source change.
- Current data stays at 25,340 rows (12,919 train, 12,421 holdout) and 4,590 sites. The held-out catalog matches 7,650 records (61.6%); 3,965 records pass the stricter available street/county checks (31.9% of all holdout records); 4,771 remain unmatched.
- Total NB2 converges with alpha 0.4869, AIC 18,731.7 and Pearson dispersion 1.71; Poisson AIC is 24,259.2 and dispersion 4.95.
- The updated top-50 comparison is raw 366, frequency EB 373, severity EB 355 matched future records. Severity EB captures 168 class 3-4 labels versus 159 for raw and weighted burden 1,270 versus 1,254. Paired site-bootstrap intervals are +7 records [0, 21] for frequency EB and +16 weighted burden [-378, 458] for severity EB.
- All 4,590 exported severity scores were independently recomputed from class expectations, observed class counts, and class-specific alpha. Maximum absolute score error was `5.7e-14`; a fresh sort selected the same 50 site IDs.
- AppTest executed all seven dashboard pages without exceptions after the results refresh.
- The new three-page PDF was text-checked and rendered. Every page shows maximum training radius and centroid review status; the top three include two flagged sites. All three page renders were visually inspected with no clipping or overlap.
- The refreshed 14-slide PPTX was validated against the new results, imported and rendered with Artifact Tool, and all slide renders were inspected. Four embedded chart workbooks map to generated result files. The package/layout finalizer reports zero warnings. Native PowerPoint was not launched. `outputs/presentation_validation.md` records the final checksum and sources.
- Record accounting and temporal split were rechecked in the initial audit: unique accident IDs, one assigned row per accident, training-only catalog/model construction, and holdout-only scoring. No conventional temporal leakage or accident double-counting was found.

### Finding disposition

| Initial priority | Finding | Disposition and current evidence |
|---|---|---|
| Critical | EB superiority over raw counts is not demonstrated | **Unresolved empirical acceptance risk.** The latest frequency interval includes zero, severity captures fewer total records, and the weighted-burden interval spans gains and losses. Reports and slides state this plainly. It cannot be fixed responsibly by tuning ranks to manufacture a win. |
| High | Severity EB reused total-count dispersion and class shares | **Resolved for the original methodological defect.** Separate class NB2 models now fit class-specific means and alpha: class 2=1.1123, class 3=1.8570, class 4=0.4699. Severity 1 has zero training counts and is marked unestimable. The score has a direct formula unit test and an independent all-row recalculation. Remaining caveat: marginal class models are not constrained to sum to the total SPF mean. |
| High | Training catalog contains only positive-count sites | **Unresolved; data blocker.** Diagnostics, report, and README explicitly say the model is conditional on a crash-selected positive-count catalog. A complete zero-crash roadway inventory is absent; this cannot be repaired from accident rows alone. |
| High | Road-stretch grouping can create broad or inaccurate sites | **Mitigated, not resolved.** Grouping now uses 500 m along-track by 250 m cross-track cells and has synthetic parallel-road and centroid-flag tests. In the latest run 105/3,642 stretches have a training point beyond 250 m from the centroid, maximum 429.9 m, and 0 beyond 500 m; 8 top-50 candidates remain flagged. The map and site sheets surface flags. A verified road network is still needed. |
| High | Holdout comparison covers a partial/ambiguous matched subset | **Unresolved; data/linkage blocker.** Match rate is 61.6%; only 31.9% of all holdout rows pass available street/county consistency. A route-network identifier is unavailable. Conclusions remain conditional on matched records. |
| High | Severity labels shift sharply across the temporal split, weakening pooled validation | **Unresolved data-comparability risk; year split added.** The Severity 3-4 share falls from 92.1% in 2019 to 55.2% in 2020 and 9.9% in 2021; 2021 has no class-3 labels, while 2020 has 427 class-1 labels not observed in training. `Source` is absent, so provider coverage or coding changes cannot be separated from actual outcome changes. The new `yearly_topk_outcomes` metrics and analysis-report table make the pooled result transparent, but cannot repair the missing provenance. |
| Medium | Generic countermeasure suggestions lack engineering evidence | **Still a limitation.** Site sheets label them as field-review prompts and ask for AADT, injury data, route direction, conflict patterns, and current geometry before treatment choice. The text is not a validated recommendation. |
| Medium | Severity score and tests could change without detection | **Resolved for calculation mechanics.** Tests now assert the class-level NB2 EB formula, positive excess and weights, plus site-sheet extent-flag export. The full 11-test suite passes; policy validity of the weights remains open. |
| Medium | 1/2/5/10 severity weights have no policy basis | **Unresolved assumption.** Alternative schedules and overlaps are reported; none establishes injury-cost validity. Severity remains a traffic-impact field. |
| Low | All-site scatter is dense | **Not changed.** It is data-derived but contributes little at presentation scale; the top-50 table and uncertainty figures communicate more. |
| Low | Supplemental Indian-highway proposal is not validated by project data | **Still supplemental.** It is explicitly a proposal and is not evidence of a working deployment. |
| Low | Deck was not visually rendered during baseline audit | **Resolved for visual review.** Final deck was rendered slide-by-slide and visually inspected through Artifact Tool. Native PowerPoint launch remains untested. |

The year-separated top-50 outcomes that support the new High severity-shift finding are:

| Year | Method | Matched records | Severity 3-4 labels | Weighted burden |
|---:|---|---:|---:|---:|
| 2020 | Raw count | 201 | 154 | 884 |
| 2020 | EB frequency | 204 | 155 | 893 |
| 2020 | EB severity-weighted | 193 | 162 | 898 |
| 2021 | Raw count | 165 | 5 | 370 |
| 2021 | EB frequency | 169 | 5 | 378 |
| 2021 | EB severity-weighted | 162 | 6 | 372 |

No unresolved item above is marked fixed merely because documentation changed. The zero-crash network selection, match coverage, unknown assignment state, absence of 2022-2023 rows, and mixed future result remain substantive constraints.
