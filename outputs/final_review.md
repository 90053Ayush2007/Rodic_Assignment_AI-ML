# Final Technical Review

**Review date:** 2026-12-04  
**Scope:** Source code, assignment traceability, generated tables/figures/maps, dashboard, site-sheet PDF, and refreshed presentation.

## Evaluator verdict

The repository is reproducible and careful about its limits, but it does not establish that Empirical Bayes improves future hotspot selection in a general setting. The strongest defensible conclusion is narrower: in this Colorado extract, frequency EB captures seven more matched 2020-2021 crashes than raw counts at the top 50, while the severity-weighted list captures fewer total crashes but more Severity 3-4 labels. Uncertainty includes no gain, match coverage is limited, and the road catalog contains only sites that already had training crashes.

I would accept this as a scoped, reproducible case study. I would reject any claim that it produces an exposure-adjusted network ranking, proves a reliable EB advantage, or justifies choosing a countermeasure without field data.

## Results and mathematical checks

The extract has 25,340 Colorado records, split into 12,919 training rows (2016-2019) and 12,421 holdout rows (2020-2021). The frozen training catalog has 4,590 candidates, all with positive training counts. The Poisson AIC is 24,259.2; NB2 AIC is 18,731.7 and its dispersion falls from 4.95 to 1.71. NB2 converged, but residual overdispersion remains.

The total-count EB posterior uses the Gamma-Poisson representation of NB2. For expected count \(\mu\), observed count \(y\), and dispersion \(\alpha\), the implementation computes \(\mu(1/\alpha+y)/(1/\alpha+\mu)\). It also reports conditional posterior intervals that omit coefficient and alpha uncertainty. Independent recalculation of saved total-count posterior means and variances in the initial audit matched to floating-point precision.

Severity EB now fits an independent NB2 model for each class with nonzero training data. The estimated dispersions are 1.112 for class 2, 1.857 for class 3, and 0.470 for class 4. Class 1 has no observations and is explicitly unestimable. The tested score is \(\sum_k w_k\max(EB_k-\mu_k,0)\), using assignment weights 1/2/5/10. Independent recalculation on all 4,590 exported rows found maximum absolute score error `5.7e-14` and the independently sorted top-50 IDs matched exactly. The separate class means are not constrained to sum to the total-count SPF mean; the weighted score is a heuristic marginal-class screen, not a joint severity-risk model.

| Top severity-weighted rank | Site | Training crashes | NB2 total expected | Total EB mean | Weighted score | Holdout matches | Max training radius |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `SEG_01110` — I-25 S, Denver / Adams | 106 | 5.21 | 77.52 | 447.9 | 6 | 275.7 m (review flag) |
| 2 | `SEG_00318` — E 104th Ave, Denver / Adams | 77 | 2.97 | 46.74 | 276.5 | 0 | 0 m |
| 3 | `SEG_01070` — I-25 S, Denver / Denver | 60 | 6.90 | 47.83 | 243.4 | 0 | 336.2 m (review flag) |

The future comparison is mixed. Raw top 50 capture 366 matched records, EB frequency 373, and severity-weighted EB 355. Severity EB captures 168 Severity 3-4 records versus 159 for raw; its future weighted burden is 1,270 versus 1,254. The paired site bootstrap gives +7 records for frequency EB (95% interval [0, 21]) and +16 weighted burden for severity EB (95% interval [-378, 458]). The observed point differences are small relative to uncertainty; these results do not show a dependable general EB win.

The year split exposes a comparability problem in the holdout: the Severity 3-4 share falls from 92.1% in 2019 to 55.2% in 2020 and 9.9% in 2021. There are no Severity-3 labels in 2021, while 2020 includes 427 Severity-1 labels absent from training. With no `Source` field, the change cannot be attributed. Year-specific top-50 outcomes are descriptive slices of the same holdout, not independent validation periods.

| Holdout year | Method | Matched records | Severity 3-4 labels | Weighted burden |
|---:|---|---:|---:|---:|
| 2020 | Raw count | 201 | 154 | 884 |
| 2020 | EB frequency | 204 | 155 | 893 |
| 2020 | EB severity-weighted | 193 | 162 | 898 |
| 2021 | Raw count | 165 | 5 | 370 |
| 2021 | EB frequency | 169 | 5 | 378 |
| 2021 | EB severity-weighted | 162 | 6 | 372 |

Only 7,650/12,421 holdout records (61.6%) match the training catalog by radius. The stricter street/county screen accepts 3,965 records (31.9% of the holdout). Therefore the future metrics are conditional on a partial, ambiguous match set. The source extract ends in 2021, so it cannot test 2022-2023 or a second region.

## Spatial and engineering limitations

Road stretches use street-constrained PCA cells of 500 m along-track by 250 m cross-track. This reduces mergers between parallel roads compared with the original one-axis grouping, but it is not network segmentation. Of 3,642 road-stretch candidates, 105 have a training crash more than 250 m from the centroid; the largest radius is 429.9 m. None exceed 500 m, and 8 top-50 sites are flagged. The updated site sheets show the maximum training radius and centroid-review flag; the first and third sites above are flagged.

The dataset has no AADT, complete road-asset inventory, zero-crash sites, verified geometry, injury outcome, or current crash diagrams. Candidate countermeasure text is a field-review prompt generated from coarse labels and road class. It is not supported as a site-specific treatment recommendation. Severity is a traffic-impact class, and 1/2/5/10 are assignment weights rather than an official injury-cost or EPDO scale.

## Reproduction and visual review

- In the pinned CPython 3.14.7 virtual environment, `python -m unittest discover -s tests -v` passed all 11 tests and `python run_pipeline.py --state CO` completed after the last code change.
- Tests cover direct severity score arithmetic, class-specific model fit and class-1 unestimability, cross-track splitting, centroid-radius flags, and site-sheet export of those flags.
- Independently recalculated every exported severity score and top-50 selection; maximum score error was `5.7e-14`, with identical top-50 IDs.
- All seven Streamlit AppTest sections executed without exceptions after the pipeline results were refreshed.
- The generated site-sheet PDF has three pages. Text extraction confirms the radius and review fields appear on each page and `REVIEW` appears on the two flagged candidates. All three pages were rendered and visually inspected; no clipping or overlap was found.
- The refreshed 14-slide deck was imported with Artifact Tool, its charts were confirmed to use generated data tables, and all slides were rendered and visually inspected. The package/layout finalizer reported no warnings. Native PowerPoint execution was not performed. See `outputs/presentation_validation.md` for the final file hash and chart-source mapping.
- Pipeline charts, model diagnostics, validation figures, and maps are generated from the checked-in extract and calculated outputs; they do not contain placeholder metrics. Folium basemap tiles still require internet access.

## Difficult evaluator questions

1. **Does the holdout prove EB beats raw counts?** No. It shows a small frequency point advantage with a bootstrap interval including zero; severity prioritization trades total capture for more class 3-4 labels, and its weighted-burden interval is wide.
2. **Why train on only positive-count sites?** Because the supplied data has crash records, not an eligible roadway universe. This is a selection limitation that code cannot correct without a zero-crash asset inventory.
3. **Why are the site IDs treated as roads?** They are deterministic spatial candidate clusters for this extract, not verified route assets. The centroid flags expose some broad groups, but a road network and direction identifiers are needed for operational use.
4. **What does severity mean?** The source label is traffic impact, not injury/fatality. The 1/2/5/10 schedule is an assignment heuristic; policy weights need an explicit owner and outcome basis.
5. **Why suggest barriers, rumble strips, lighting, or access treatments?** Those are inspection prompts only. No exposure, geometry, or crash diagram here can establish that one treatment is appropriate.

## Remaining submission risks

The assigned state is not named in the supplied brief, so CO remains an explicit assumption. The supplied extract stops at 2021. The project cannot satisfy a demand for a demonstrated EB win, a full network ranking, or engineering treatment selection without new data and a revised evaluation design. The rejection-risk report records each initial finding and whether it was resolved, mitigated, or remains open.
