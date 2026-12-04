# Data quality and exploratory analysis: CO

## Scope and cleaning

This run contains 25,340 CO records from 2016 through 2021. The input extract does not include 2022-2023. `Start_Time` is parsed as the source's local wall-clock time so late-night records are not shifted across calendar years. Rows with unusable IDs, start times, coordinates outside global latitude/longitude bounds, or severity outside 1-4 are excluded by the loader. Weather and roadway feature missingness does not remove a record. The loader's exact row counts are in `outputs/tables/data_quality.json`.

| Check | Result |
|---|---:|
| Exact duplicate rows before cleaning | 0 |
| Duplicate IDs before cleaning | 0 |
| Invalid global coordinates before cleaning | 0 |
| Start-time parse failures | 0 |
| Negative incident-clearance durations | 0 |
| Durations over 24 hours | 120 |
| Durations over 7 days | 4 |
| CO-labeled coordinates south of latitude 37 (retained and flagged) | 6 |
| CO-labeled coordinates north of latitude 41 (retained and flagged) | 6 |

`End_Time - Start_Time` can represent how long an incident affected traffic. Long values are flagged for review and retained because this field is not a verified crash-occurrence duration. The Colorado boundary check is a simple latitude screen, not a polygon validation. Twelve records lie outside the 37-41 degree latitude range in the supplied extract: six south of 37 degrees and six north of 41 degrees. They remain in the analysis with that limitation visible.

## Missing values before cleaning

| Column | Missing before cleaning | Missing after cleaning |
|---|---:|---:|
| `Precipitation(in)` | 8,783 | 8,783 |
| `Visibility(mi)` | 619 | 619 |
| `Weather_Condition` | 525 | 525 |
| `Temperature(F)` | 434 | 434 |
| `Sunrise_Sunset` | 22 | 22 |
| `City` | 2 | 0 |

## Annual coverage

| Year | Records | Counties | Cities |
|---:|---:|---:|---:|
| 2016 | 1,286 | 54 | 143 |
| 2017 | 2,147 | 53 | 155 |
| 2018 | 3,492 | 60 | 184 |
| 2019 | 5,994 | 61 | 211 |
| 2020 | 5,531 | 54 | 182 |
| 2021 | 6,890 | 61 | 234 |

The sharp rise in recorded volume and changes in the Severity distribution are consistent with changing data coverage or reporting. The `Source` column is absent, so this extract cannot identify which provider produced a record. Severity is a traffic-impact label, not an injury or fatality outcome.

## Generated EDA

- Annual trend: `outputs/charts/annual_accident_trend.png`
- Severity distribution by class and year: `outputs/charts/severity_distribution.png`
- Monthly and seasonal patterns: `outputs/charts/monthly_accidents_by_year.png`
- Geographic crash distribution and county concentration: `outputs/charts/geographic_accident_distribution.png`, `outputs/charts/county_concentration.png`
- Point density map: `C:/Users/9956a/OneDrive/Desktop/Rodic_assignment/outputs/maps/accident_density_map.html`
- Missingness and detailed data checks: `outputs/tables/missing_values.csv`, `outputs/tables/data_quality.json`

## Interpretation limits

The supplied extract has no traffic volume and no complete road inventory. Counts describe records in this source, not exposure-adjusted crash risk. The 2022-2023 period is absent from the local extract, so no later-year robustness claim is made.
