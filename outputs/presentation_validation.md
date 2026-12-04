# Presentation Validation

**Final file:** `presentation/Case3_Accident_Blackspots_Ayush_Singh.pptx`  
**SHA-256:** `c208368aa819b23546c4fa9f6e8c192775861683545bde0b613f7755127ab957`  
**Size:** 95,338 bytes

## Checks performed

- Confirmed 14 slides and 14 speaker-note sections.
- Imported the copied final file with Artifact Tool and rendered all 14 slides to PNG. Visually inspected each slide, including all updated result slides; no clipping or overlap was found.
- Checked that the deck includes current top-50 results (raw 366, frequency EB 373, severity EB 355), match rate (61.6%), and current catalog/model counts, with no stale baseline metrics. Slide 13 states the Severity 3-4 share shift from 92.1% (2019) to 9.9% (2021) and the absence of class-3 labels in 2021.
- Finalizer package and layout checks reported zero warnings and zero findings. Four charts have embedded workbooks.
- The finalizer receipt is saved at `outputs/presentation_finalization_receipt.json`.
- The presentation was not launched in native PowerPoint. Rendering and review used Artifact Tool.

## Chart data sources

| Slide | Chart content | Generated source |
|---:|---|---|
| 3 | Annual crash volume and Severity 3-4 share | `outputs/tables/yearly_coverage.csv` |
| 6 | Poisson and NB2 AIC | `outputs/tables/spf_diagnostics.json` |
| 8 | Top-50 future records and Severity 3-4 counts | `outputs/tables/validation_metrics.json` |
| 10 | Coordinates for severity-weighted top 50 sites | `outputs/tables/eb_ranked_sites.csv` |

