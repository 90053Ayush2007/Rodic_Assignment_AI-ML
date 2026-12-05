# Presentation Validation

**Final file:** `presentation/Case3_Accident_Blackspots_Ayush_Singh.pptx`  
**SHA-256:** `9be1c9bd20082d4e612713188a026a0103aa699025bb7a077826a966a067d427`  
**Size:** 593,090 bytes

## Checks performed

- Confirmed **12 slides** (meeting the assignment's 12–15 slide guideline).
- Preserved the redesigned Slide 1 (introduction slide) with **Ayush Singh** placed directly under **IIIT Kota**, high-contrast dark navy styling, and the **Study Snapshot** summary panel.
- Embedded 4 high-DPI Matplotlib diagnostic charts (`220 DPI`) generated directly from `outputs/tables/` (`eb_ranked_sites.csv`, `spf_diagnostics.json`, `validation_metrics.json`) matching the multi-panel diagnostic layout:
  - Slide 5: Mean-vs-Variance overdispersion curve + Poisson vs. NB2 AIC/dispersion bars.
  - Slide 6: Empirical Bayes shrinkage scatter (`Observed` vs. `EB Expected`) with severity-index colorbar.
  - Slide 9: Four-method out-of-time 2020–2021 comparison (`Raw 2019`, `Raw 2016–19`, `EB Freq`, `EB Sev-Weighted`) across total matched crashes and Severity 3–4 labels.
  - Slide 10: Annual record coverage and Severity 3–4 coding shift (`2016–2021`).
- Formatted Slides 2–12 inside bordered white/tinted cards with left color bars, bold `#0D2238` lead-ins, crisp `#1E293B` Arial text, native top-3 site summary table on Slide 8, and a dark monospace reproduction block on Slide 12.
- Exported all 12 slides natively via Microsoft PowerPoint (`POWERPNT.EXE`) to PNG and visually inspected every slide; confirmed zero clipping, overlap, or table wrapping.
- Slide 12 references the verified one-page top-3 site sheet (`output/pdf/top3_site_sheet.pdf`) and two-command quickstart.
