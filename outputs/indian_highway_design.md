# Task 5: Adapt the screening method to an Indian State Highway

## Operating assumptions

The corridor is identified by highway package and direction. Crash reports carry chainage, while AADT is observed only at toll plazas. The first deployment is a screening pilot. Engineers confirm site geometry and treatment suitability before design.

## 1. Build stable sites from chainage

- Parse `12+300`, `12.3 km`, and `KM 12/3` to integer metres. Keep the original string, parsed value, direction, package, and a parse-quality flag.
- Validate chainage against the package limits and flag values outside the route. Do not silently wrap or clip invalid values.
- Create fixed mid-block segments, for example 500 m bins within each package and direction. Use the same origin and bin boundaries in every year.
- Maintain a separate junction/node inventory for intersections, toll plazas, bridges, ROBs, settlements, and major access points. Snap a report to the nearest verified node within a reviewed tolerance; otherwise keep it in the mid-block segment.
- Give each site a permanent identifier based on package, direction, and chainage range. Store the crosswalk when package limits or chainage references change.

## 2. Estimate exposure between toll plazas

Treat each toll plaza count as an anchor, after checking whether it counts both directions, all vehicle classes, and a full representative period. Interpolate exposure between adjacent plazas only as a first estimate. Split the corridor at major entries and exits using classified counts or validated traffic surveys. Carry an uncertainty range when counts are sparse.

Use vehicle-class volumes where possible. Convert mixed traffic to PCU only with documented factors, and retain two-wheeler and heavy-vehicle shares as separate SPF covariates. If a junction changes flow materially, use count stations on both sides rather than a smooth interpolation.

## 3. Model risk and severity

Use separate, homogeneous facility groups for divided highways, undivided two-lane roads, junctions, and built-up sections. Fit a Negative Binomial SPF with exposure, road width, shoulder, access density, lighting, curve grade, pavement condition, and traffic mix. Keep the model's observation period and exposure offset explicit.

Use injury outcomes from police/iRAD/eDAR records where record linkage is lawful and reliable. Apply the agency's approved severity or societal-cost weights. Do not treat a third-party traffic-disruption score as a fatality or injury category. If injury records are incomplete, publish frequency and severity rankings separately and show the missingness rate.

## 4. Validate before funding

Freeze site definitions and model features before the holdout period. Compare raw-count, frequency-EB, and severity-EB rankings on later years. Report crash capture, injury outcomes, unmatched locations, AADT uncertainty, and source coverage by year. Field-check the highest-ranked sites, then record the selected treatment and post-treatment outcomes for a future evaluation.

## 5. Deliver the engineering decision

For each shortlisted location, issue chainage limits, direction, map, crash history, exposure estimate and interval, EB expected frequency, excess score, injury breakdown, and a candidate countermeasure. A multidisciplinary field review confirms the conflict pattern, design constraints, utility needs, land access, and current MoRTH/IRC requirements before a costed drawing or tender package is prepared.

## Limits and source control

Toll counts alone cannot reveal all corridor entries and exits. Chainage errors, direction ambiguity, incomplete police reporting, and changing traffic mixes can alter site ranks. Record these data-quality flags and show them beside the score. Store source, collection date, units, and approval status for every count and injury field. Use the current contract and agency standard for detailed design; the steps above are a data and screening plan, not a substitute for that standard.
