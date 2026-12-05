"""Create the assignment's map, one-page site sheet, and written design note."""

from html import escape
from io import BytesIO
import json
from pathlib import Path

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as ReportImage

from .config import MAPS_DIR, OUTPUT_DIR, PDF_DIR, TOP_K_SITES, AUTHOR_NAME, INSTITUTION_NAME, TABLES_DIR


def generate_top50_map(sites_eb: pd.DataFrame, state: str, top_k: int = TOP_K_SITES) -> str:
    """Map the severity-weighted EB top K alongside raw-count-only sites."""
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    top_eb = sites_eb.nsmallest(top_k, "rank_eb_sev").copy()
    top_raw = sites_eb.nsmallest(top_k, "rank_raw").copy()
    raw_only = top_raw[~top_raw["site_id"].isin(set(top_eb["site_id"]))]
    if top_eb.empty:
        raise ValueError("Cannot create a top-sites map from an empty ranking")
    m = folium.Map(location=[top_eb["lat"].median(), top_eb["lng"].median()], zoom_start=8, tiles="OpenStreetMap")

    raw_layer = folium.FeatureGroup(name=f"Raw-count-only comparison ({len(raw_only)} sites)", show=True)
    for _, row in raw_only.iterrows():
        popup = (
            f"<b>Raw count only: {escape(str(row['site_id']))}</b><br>"
            f"{escape(str(row['street']))}, {escape(str(row['city']))}<br>"
            f"Train crashes, 2016-2019: {int(row['obs_2016_2019'])}<br>"
            f"Held-out crashes, 2020-2021: {int(row['obs_2020_2021'])}"
        )
        marker = (
            folium.RegularPolygonMarker(
                [row["lat"], row["lng"]], number_of_sides=3, radius=7, rotation=0,
                color="#65758B", fill=True, fill_color="#65758B", fill_opacity=0.65,
                popup=folium.Popup(popup, max_width=300),
            )
            if row["site_type"] == "Road Stretch"
            else folium.CircleMarker(
                [row["lat"], row["lng"]], radius=6, color="#65758B", fill=True,
                fill_color="#65758B", fill_opacity=0.65, popup=folium.Popup(popup, max_width=300),
            )
        )
        marker.add_to(raw_layer)
    raw_layer.add_to(m)

    eb_layer = folium.FeatureGroup(name=f"Top-{top_k} EB severity-weighted", show=True)
    for _, row in top_eb.iterrows():
        rank = int(row["rank_eb_sev"])
        is_top3 = rank <= 3
        color = "#A51C30" if rank <= 3 else "#D95F02" if rank <= 20 else "#007F86"
        size = max(5.0, min(14.0, 5.0 + 2.0 * np.log1p(max(float(row["psi_sev_weighted"]), 0.0))))
        raw_rank = int(row["rank_raw"])
        high_conf = int(row.get("obs_2020_2021_high_confidence", 0))
        popup = (
            f"<b>EB severity-weighted rank #{rank}: {escape(str(row['site_id']))}</b><br>"
            f"{escape(str(row['site_type']))}: {escape(str(row['street']))}<br>"
            f"{escape(str(row['city']))}, {escape(str(row['county']))}<br>"
            f"Coordinates: {row['lat']:.5f}, {row['lng']:.5f}<br>"
            f"Maximum training-point radius: {row['max_site_radius_m']:.0f} m"
            f"{' (centroid-match review flag)' if row['spatial_extent_flag'] else ''}<br>"
            f"Raw-count rank: #{raw_rank} | Training crashes (2016-2019): {int(row['obs_2016_2019'])}<br>"
            f"NB2 expected: {row['expected_4yr_nb']:.2f} | EB mean: {row['eb_expected_4yr']:.2f} "
            f"(95% interval {row['eb_ci95_low_4yr']:.2f}-{row['eb_ci95_high_4yr']:.2f})<br>"
            f"Frequency PSI: {row['psi_excess_4yr']:.2f} | Severity-weighted excess: {row['psi_sev_weighted']:.2f}<br>"
            f"Train severity 1/2/3/4: {int(row['sev1_train'])}/{int(row['sev2_train'])}/{int(row['sev3_train'])}/{int(row['sev4_train'])}<br>"
            f"2020-2021 matched records: {int(row['obs_2020_2021'])}; label-consistent subset: {high_conf}<br>"
            f"Severity weights 1/2/5/10 are an assignment heuristic, not injury costs."
        )
        marker_kwargs = dict(
            color="#142B3B" if is_top3 else color,
            weight=2 if is_top3 else 1,
            fill=True, fill_color=color, fill_opacity=0.88,
            popup=folium.Popup(popup, max_width=380),
        )
        if row["site_type"] == "Road Stretch":
            folium.RegularPolygonMarker(
                [row["lat"], row["lng"]], number_of_sides=3, radius=size, rotation=0,
                **marker_kwargs,
            ).add_to(eb_layer)
        else:
            folium.CircleMarker([row["lat"], row["lng"]], radius=size, **marker_kwargs).add_to(eb_layer)
    eb_layer.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    legend_html = f"""
    <div style="position:fixed;bottom:28px;left:24px;z-index:9999;background:white;
      padding:10px 14px;border:1px solid #bcccdc;border-radius:5px;font:13px Arial;color:#243b53">
      <b>{escape(state)}: frozen 2016-2019 rankings</b><br>
      <span style="color:#A51C30">●</span> EB ranks 1-3; <span style="color:#D95F02">●</span> ranks 4-20; <span style="color:#007F86">●</span> ranks 21-{top_k}<br>
      <span style="color:#65758B">●</span> Raw-count-only sites<br>
      <span style="color:#243B53">○</span> Intersection candidate; <span style="color:#243B53">▲</span> road stretch candidate<br>
      Marker size scales with the severity-weighted excess score. Road-stretch candidates use 500 m along-track × 250 m cross-track bins. OpenStreetMap tiles require internet access.
    </div>"""
    m.get_root().html.add_child(folium.Element(legend_html))
    path = MAPS_DIR / "top50_blackspots_map.html"
    m.save(str(path))
    return str(path)


def _recommend_countermeasure(row: pd.Series) -> str:
    """Give a candidate field-review action based on recorded site context."""
    if row["site_type"] == "Intersection":
        if row.get("has_signal", 0) > 0.5:
            return "Review signal phasing, sight lines, approach speed, and pedestrian crossing time."
        if row.get("has_stop", 0) > 0.5:
            return "Review stop-control visibility, approach speed, sight distance, and conflict points."
        return "Review control type, sight distance, channelization, lighting, and crossing demand."
    if row.get("road_class", "") in {"Interstate", "Highway"}:
        return "Inspect median protection, roadside barriers, rumble strips, lighting, and merge geometry."
    return "Review access density, speed management, pedestrian space, and night visibility."


def _top3_locator_image(top3: pd.DataFrame) -> BytesIO:
    """Create a compact local-coordinate locator without clipped labels."""
    center_lat = float(top3["lat"].mean())
    center_lng = float(top3["lng"].mean())
    x_km = (top3["lng"].to_numpy(dtype=float) - center_lng) * 111.32 * np.cos(np.deg2rad(center_lat))
    y_km = (top3["lat"].to_numpy(dtype=float) - center_lat) * 111.32
    fig, ax = plt.subplots(figsize=(4.2, 2.0), dpi=200)
    colors_by_rank = ["#A51C30", "#007F86", "#D95F02"]
    x_span = max(float(x_km.max() - x_km.min()), 10.0)
    y_span = max(float(y_km.max() - y_km.min()), 10.0)
    # Place annotations cleanly inward so markers never clip titles or axis edges
    ranks_xy = [(int(r["rank_eb_sev"]), float(x_km[i]), float(y_km[i])) for i, (_, r) in enumerate(top3.iterrows())]
    sorted_by_y = sorted(ranks_xy, key=lambda t: t[2], reverse=True)
    offset_map = {}
    for pos, (rk, _, _) in enumerate(sorted_by_y):
        if pos == 0:
            offset_map[rk] = (14, -4)
        elif pos == 1:
            offset_map[rk] = (14, -12)
        else:
            offset_map[rk] = (-26, 8)
    for index, (_, row) in enumerate(top3.iterrows()):
        rk = int(row["rank_eb_sev"])
        ax.scatter(x_km[index], y_km[index], s=32, color=colors_by_rank[index], zorder=3, edgecolors="white", linewidths=0.5)
        offset = offset_map.get(rk, (10, 6))
        ax.annotate(
            f"#{rk}", (x_km[index], y_km[index]),
            xytext=offset, textcoords="offset points", fontsize=7.5, fontweight="bold",
            color=colors_by_rank[index], arrowprops={"arrowstyle": "-", "color": colors_by_rank[index], "lw": 0.7},
        )
    ax.set_title("Approximate site locator (centroids only)", fontsize=8, loc="left", color="#102A43", pad=6)
    ax.set_xlabel("East / west from site-group center (km)", fontsize=6.5, color="#486581")
    ax.set_ylabel("North / south (km)", fontsize=6.5, color="#486581")
    x_mid = 0.5 * float(x_km.min() + x_km.max())
    y_mid = 0.5 * float(y_km.min() + y_km.max())
    half_y = max(0.75 * y_span, 18.0)
    half_x = max(2.1 * half_y, 0.75 * x_span)
    ax.set_xlim(x_mid - half_x, x_mid + half_x)
    ax.set_ylim(y_mid - half_y, y_mid + half_y)
    ax.tick_params(axis="both", labelsize=6.5, colors="#486581")
    ax.grid(alpha=0.22, linewidth=0.5)
    ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_color("#BCCCDC")
        spine.set_linewidth(0.6)
    fig.tight_layout(pad=0.6)
    image_buffer = BytesIO()
    fig.savefig(image_buffer, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    image_buffer.seek(0)
    return image_buffer


def generate_top3_site_sheet_pdf(sites_eb: pd.DataFrame, state: str) -> str:
    """Create a strictly one-page site sheet covering the top three sites."""
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    path = PDF_DIR / "top3_site_sheet.pdf"
    top3 = sites_eb.nsmallest(3, "rank_eb_sev").copy()
    if len(top3) < 3:
        raise ValueError("The site sheet requires at least three candidate sites")

    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "SiteTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=15, leading=17.5, textColor=colors.HexColor("#102A43"), alignment=0, spaceAfter=2,
    )
    subtitle = ParagraphStyle(
        "SiteSubtitle", parent=styles["Normal"], fontSize=7.6, leading=10.5,
        textColor=colors.HexColor("#486581"), spaceAfter=7,
    )
    section = ParagraphStyle(
        "SiteSection", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=10, leading=12, textColor=colors.HexColor("#102A43"), spaceBefore=7, spaceAfter=4,
    )
    tbl_hdr = ParagraphStyle("TblHdr", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.2, leading=9, textColor=colors.white, alignment=1)
    tbl_cell = ParagraphStyle("TblCell", parent=styles["Normal"], fontSize=7.2, leading=9, textColor=colors.HexColor("#1F2933"), alignment=1)
    tbl_left = ParagraphStyle("TblLeft", parent=tbl_cell, alignment=0)
    card_hdr = ParagraphStyle("CardHdr", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.0, leading=10.5, textColor=colors.HexColor("#102A43"))
    card_body = ParagraphStyle("CardBody", parent=styles["Normal"], fontSize=7.7, leading=10.2, textColor=colors.HexColor("#243B53"))
    small = ParagraphStyle("SiteSmall", parent=styles["Normal"], fontSize=7.5, leading=10.0, textColor=colors.HexColor("#334E68"))

    doc = SimpleDocTemplate(
        str(path), pagesize=LETTER,
        leftMargin=0.40 * inch, rightMargin=0.40 * inch,
        topMargin=0.35 * inch, bottomMargin=0.32 * inch,
    )

    # 1. Summary comparison table across all 3 sites
    summary_rows = [[
        Paragraph("Rank", tbl_hdr),
        Paragraph("Site ID &amp; Type", tbl_hdr),
        Paragraph("Location &amp; Coordinates", tbl_hdr),
        Paragraph("Class", tbl_hdr),
        Paragraph("Obs<br/>(16–19)", tbl_hdr),
        Paragraph("NB2<br/>Exp", tbl_hdr),
        Paragraph("EB Mean<br/>(95% CI)", tbl_hdr),
        Paragraph("Freq PSI /<br/>Sev Score", tbl_hdr),
        Paragraph("Holdout<br/>(Strict)", tbl_hdr),
        Paragraph("Max Radius<br/>(Extent)", tbl_hdr),
    ]]
    for _, row in top3.iterrows():
        rank = int(row["rank_eb_sev"])
        radius_value = pd.to_numeric(pd.Series([row.get("max_site_radius_m")]), errors="coerce").iloc[0]
        radius_text = f"{radius_value:.0f} m" if np.isfinite(radius_value) else "N/A"
        extent_value = row.get("spatial_extent_flag", False)
        extent_flag = False if pd.isna(extent_value) else bool(extent_value)
        extent_label = "REVIEW" if extent_flag else "Within limit"
        high_conf = int(row.get("obs_2020_2021_high_confidence", 0))
        summary_rows.append([
            Paragraph(f"<b>#{rank}</b><br/>(Raw #{int(row['rank_raw'])})", tbl_cell),
            Paragraph(f"<b>{escape(str(row['site_id']))}</b><br/>{escape(str(row['site_type']))}", tbl_left),
            Paragraph(
                f"<b>{escape(str(row['street']))}</b> ({escape(str(row['city']))} / {escape(str(row['county']))})<br/>"
                f"{row['lat']:.5f}, {row['lng']:.5f}", tbl_left,
            ),
            Paragraph(escape(str(row.get("road_class", "N/A"))), tbl_cell),
            Paragraph(f"{int(row['obs_2016_2019']):,}", tbl_cell),
            Paragraph(f"{row['expected_4yr_nb']:.2f}", tbl_cell),
            Paragraph(f"<b>{row['eb_expected_4yr']:.2f}</b><br/>({row['eb_ci95_low_4yr']:.1f}–{row['eb_ci95_high_4yr']:.1f})", tbl_cell),
            Paragraph(f"{row['psi_excess_4yr']:.1f} / <b>{row['psi_sev_weighted']:.1f}</b>", tbl_cell),
            Paragraph(f"{int(row['obs_2020_2021']):,} ({high_conf:,})", tbl_cell),
            Paragraph(f"{radius_text}<br/><b>{extent_label}</b>", tbl_cell),
        ])

    summary_table = Table(
        summary_rows,
        colWidths=[0.50*inch, 0.90*inch, 1.82*inch, 0.62*inch, 0.50*inch, 0.48*inch, 0.88*inch, 0.72*inch, 0.58*inch, 0.70*inch],
        hAlign="LEFT",
    )
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#102A43")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7FA")]),
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#BCCCDC")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
    ]))

    story = [
        Paragraph(f"{escape(state.upper())} | One-Page Top-3 Accident Blackspot Site Screening Sheet", title),
        Paragraph(
            f"2016–2019 NB2 SPF + Empirical Bayes | Heuristic weights 1/2/5/10 | "
            f"2020–2021 holdout | Prepared by {escape(AUTHOR_NAME)}, {escape(INSTITUTION_NAME)}",
            subtitle,
        ),
        summary_table,
        Paragraph("Site-by-site evidence, recorded context & candidate field review", section),
    ]

    accent_hex = ["#A51C30", "#007F86", "#D95F02"]
    for idx, (_, row) in enumerate(top3.iterrows()):
        rank = int(row["rank_eb_sev"])
        street, city, county = (escape(str(row[c])) for c in ("street", "city", "county"))
        first = pd.to_datetime(row.get("first_accident_date"), errors="coerce")
        last = pd.to_datetime(row.get("last_accident_date"), errors="coerce")
        date_text = "Unavailable" if pd.isna(first) or pd.isna(last) else f"{first:%Y-%m-%d} to {last:%Y-%m-%d}"
        sev_train = " / ".join(f"{int(row[f'sev{s}_train'])}" for s in (1, 2, 3, 4))
        sev_test = " / ".join(f"{int(row.get(f'sev{s}_test', 0))}" for s in (1, 2, 3, 4))
        radius_value = pd.to_numeric(pd.Series([row.get("max_site_radius_m")]), errors="coerce").iloc[0]
        radius_text = f"{radius_value:.0f} m" if np.isfinite(radius_value) else "Unavailable"
        extent_value = row.get("spatial_extent_flag", False)
        extent_flag = False if pd.isna(extent_value) else bool(extent_value)
        extent_text = "REVIEW (>250 m)" if extent_flag else "Within limit"
        high_conf_count = int(row.get("obs_2020_2021_high_confidence", 0))
        future_count = int(row["obs_2020_2021"])

        header_line = Paragraph(
            f"Priority #{rank}: {escape(str(row['site_id']))} — {street} ({city}, {county}) | "
            f"Raw #{int(row['rank_raw'])}, EB Freq #{int(row['rank_eb_psi'])} | "
            f"w={row['eb_weight']:.3f}, SE={row['eb_std_error_4yr']:.2f}, Radius={radius_text} ({extent_text})",
            card_hdr,
        )
        details_line = Paragraph(
            f"<b>Window &amp; Severity (1/2/3/4):</b> {date_text}  |  Train: {sev_train}  |  "
            f"Holdout: {sev_test} (Matches: {future_count:,}, Strict: {high_conf_count:,}, Sev 3–4: {int(row['sev3_4_test']):,})<br/>"
            f"<b>Recorded Tag Shares (not verified inventory):</b> signal {float(row.get('has_signal', 0)):.2f}, "
            f"junction {float(row.get('has_junction', 0)):.2f}, crossing {float(row.get('has_crossing', 0)):.2f}, "
            f"stop {float(row.get('has_stop', 0)):.2f}, roundabout {float(row.get('has_roundabout', 0)):.2f}, railway {float(row.get('has_railway', 0)):.2f}<br/>"
            f"<b>Candidate Field Review:</b> {escape(_recommend_countermeasure(row))} "
            "Confirm route, direction, conflict pattern, AADT, injury records, and current geometry before design.",
            card_body,
        )
        card = Table([[header_line], [details_line]], colWidths=[7.70 * inch], hAlign="LEFT")
        card.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF1F6")),
            ("BACKGROUND", (0, 1), (-1, 1), colors.white),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#BCCCDC")),
            ("LINEBEFORE", (0, 0), (0, -1), 3.0, colors.HexColor(accent_hex[idx])),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.extend([card, Spacer(1, 6)])

    locator = ReportImage(_top3_locator_image(top3), width=3.30 * inch, height=1.55 * inch)
    context = Paragraph(
        "<b>Field-review sequence:</b> (1) Confirm route, carriageway direction, and segment limits (note centroid-extent flags &gt;250 m); "
        "(2) Verify AADT, police injury records, and crash diagrams; (3) Select countermeasures after physical audit.<br/><br/>"
        "<b>Screening caveats:</b> Locator shows approximate centroids only, not road alignment. The dataset lacks AADT and zero-crash road inventory. "
        "Severity is a traffic-impact label (weights 1/2/5/10 are a heuristic, not injury costs). EB 95% intervals condition on fitted SPF means and alpha. "
        f"Source: US Accidents (2016–2023), Sobhan Moosavi. Prepared by {escape(AUTHOR_NAME)}, {escape(INSTITUTION_NAME)}.",
        small,
    )
    locator_table = Table([[locator, context]], colWidths=[3.30 * inch, 4.40 * inch], hAlign="LEFT")
    locator_table.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#BCCCDC")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7FAFC")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(locator_table)

    doc.build(story)
    top3.to_csv(TABLES_DIR / "top3_site_findings.csv", index=False)
    return str(path)


def generate_indian_highway_design(state: str) -> str:
    """Write the case's Indian State Highway adaptation with operational detail."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "indian_highway_design.md"
    text = f"""# Task 5: Adapt the screening method to an Indian State Highway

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
"""
    path.write_text(text, encoding="utf-8")
    return str(path)


def generate_analysis_report(
    state: str,
    data_summary: dict,
    model_diagnostics: dict,
    metrics: dict,
    sites_eb: pd.DataFrame,
) -> str:
    """Write an evidence-led technical report from generated project outputs."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "analysis_report.md"
    display_state = "Colorado" if state.upper() == "CO" else state.upper()
    raw = metrics["raw_top50"]
    eb = metrics["eb_sev_top50"]
    freq = metrics["eb_psi_top50"]
    delta = metrics["paired_site_bootstrap_95pct_ci"]["eb_frequency_minus_raw_future_records"]
    severity_delta = metrics["paired_site_bootstrap_95pct_ci"]["eb_severity_minus_raw_weighted_burden"]
    high_conf = metrics["high_confidence_sensitivity"]
    heldout = metrics["heldout_model_metrics"]

    year_table = "\n".join(
        f"| {r['Year']} | {r['total_records']:,} | {r['severity_3_4_share_pct']:.1f}% | {r['unique_counties']} |"
        for r in metrics.get("yearly_coverage", [])
    )
    year_outcome_rows = []
    year_results = metrics.get("yearly_topk_outcomes", {})
    year_method_labels = [
        ("raw_top50", "Raw count"),
        ("eb_psi_top50", "EB frequency"),
        ("eb_sev_top50", "EB severity-weighted"),
    ]
    for year, result in year_results.items():
        for method_key, method_label in year_method_labels:
            outcome = result["top_k_outcomes"][method_key]
            year_outcome_rows.append(
                f"| {year} | {method_label} | {outcome['matched_records']:,} | "
                f"{outcome['severity_3_4_records']:,} | {outcome['weighted_burden']:,} |"
            )
    year_outcome_table = "\n".join(year_outcome_rows)
    coverage_by_year = {int(row["Year"]): row for row in metrics.get("yearly_coverage", [])}
    shift_parts = []
    if all(year in coverage_by_year for year in (2019, 2020, 2021)):
        shares = [coverage_by_year[year]["severity_3_4_share_pct"] for year in (2019, 2020, 2021)]
        shift_parts.append(
            f"Severity 3-4 accounts for {shares[0]:.1f}% of 2019 records, {shares[1]:.1f}% in 2020, "
            f"and {shares[2]:.1f}% in 2021."
        )
    severity_2021 = year_results.get("2021", {}).get("severity_counts", {})
    if int(severity_2021.get("3", 0)) == 0:
        shift_parts.append("The 2021 extract contains no class-3 labels.")
    severity_2020 = year_results.get("2020", {}).get("severity_counts", {})
    sev1_training = model_diagnostics.get("severity_models", {}).get("1", {}).get("training_count")
    if int(severity_2020.get("1", 0)) > 0 and sev1_training == 0:
        shift_parts.append(
            f"The 2020 holdout has {int(severity_2020['1']):,} class-1 labels, while class 1 has no training observations."
        )
    severity_shift_note = " ".join(shift_parts)
    top_rows = []
    for row in sites_eb.nsmallest(3, "rank_eb_sev").itertuples():
        top_rows.append(
            f"| #{row.rank_eb_sev} | {row.site_id} | {str(row.street).replace('|', '\\|')}, {row.city} | "
            f"{int(row.obs_2016_2019)} | {row.expected_4yr_nb:.1f} | {row.eb_expected_4yr:.1f} "
            f"[{row.eb_ci95_low_4yr:.1f}, {row.eb_ci95_high_4yr:.1f}] | {row.psi_sev_weighted:.1f} | "
            f"{int(row.rank_raw)} | {int(row.obs_2020_2021)} ({int(row.obs_2020_2021_high_confidence)}) |"
        )
    sensitivity_rows = "\n".join(
        f"| {r['weight_scheme']} ({r['weights']}) | {r['top_k_overlap_with_primary']}/{r['top_k']} | "
        f"{r['top_k_jaccard_with_primary']:.3f} | {r['future_records_primary_match']:,} |"
        for r in metrics.get("severity_weight_sensitivity", [])
    )
    spatial_rows = "\n".join(
        f"| {r['site_type']} | {r['parameter']}: {r['value']:.0f} m | {r['candidate_sites']:,} |"
        for r in metrics.get("spatial_threshold_sensitivity", [])
    )
    severity_rows = "\n".join(
        f"| {severity} | {item['training_count']:,} | {item['status']} | {item['alpha']:.3f} | "
        f"{item.get('expected_count_sum', 0.0):,.1f} |"
        for severity, item in model_diagnostics.get("severity_models", {}).items()
    )
    model_rows = "\n".join(
        f"| {name} | {r['mean_absolute_error']:.3f} | {r['root_mean_squared_error']:.3f} | "
        f"{r['mean_poisson_deviance']:.3f} | {r['mean_log_score_per_site']:.3f} |"
        for name, r in heldout.items()
    )
    source_records = metrics.get("source_mix_by_year", [])
    if source_records:
        totals: dict[int, int] = {}
        for row in source_records:
            totals[int(row["Year"])] = totals.get(int(row["Year"]), 0) + int(row["records"])
        source_rows = "\n".join(
            f"| {int(row['Year'])} | {str(row['Source']).replace('|', '\\|')} | {int(row['records']):,} | "
            f"{100 * int(row['records']) / totals[int(row['Year'])]:.1f}% |"
            for row in source_records
        )
        source_section = (
            "### Source categories by year\n\n| Year | Source label | Records | Share of year |\n|---:|---|---:|---:|\n"
            f"{source_rows}"
        )
    else:
        source_section = "The local extract has no usable `Source` field, so provider shifts cannot be attributed."

    text = f"""# Case Study 3: {display_state} accident blackspot screening

## Decision summary

The analysis defines {metrics['candidate_sites_defined_from_training']:,} candidate sites from 2016-2019 records, fits a negative binomial count model, and evaluates frozen rankings on 2020-2021 records. The raw-count top {metrics['top_k']} captured {raw['test_crashes_2020_2021']:,} radius-matched holdout records. EB frequency excess captured {freq['test_crashes_2020_2021']:,} and EB severity weighting captured {eb['test_crashes_2020_2021']:,}. The frequency EB difference was {delta['difference']:+.0f} records, with a paired site-bootstrap 95% interval of [{delta['lower_95']:.0f}, {delta['upper_95']:.0f}]. This one split does not establish general predictive superiority.

The primary match rate is {metrics['test_catalog_match_rate_pct']:.1f}% ({metrics['test_records_matched_to_training_catalog']:,}/{metrics['test_records_total']:,}). Only {metrics['test_high_confidence_match_rate_pct']:.1f}% ({metrics['test_records_high_confidence_match']:,}) also pass the strict county and, for road stretches, street-label consistency check. The large difference makes road-name/site matching a central result limitation.

## Data and quality

- **State:** {state.upper()}. Colorado is the documented working assumption because the assignment did not name a state.
- **Input window:** {data_summary['total_records']:,} records in {data_summary['first_year']}-{data_summary['last_year']}; the supplied state extract ends in 2021 and does not support a 2022-2023 robustness run.
- **Split:** {data_summary['train_records']:,} training records in 2016-2019 and {data_summary['test_records']:,} holdout records in 2020-2021.
- **Duplicates and coordinates:** {data_summary.get('exact_duplicate_rows', 0):,} exact duplicate rows and {data_summary.get('duplicate_ids', 0):,} duplicate IDs before cleaning; global coordinate checks are in `outputs/tables/data_quality.json`. Twelve CO-labelled coordinates fall outside the 37-41 latitude range (six south, six north) and are retained with boundary flags.
- **Long incident records:** {data_summary.get('duration_over_24h', 0):,} records have `End_Time - Start_Time` over 24 hours and {data_summary.get('duration_over_7d', 0):,} exceed seven days. These are retained because `End_Time` is an incident-clearance time, not a verified crash-occurrence duration.
- **Missing weather values:** the cleaning process does not drop records for missing weather or road features. See `outputs/tables/missing_values.csv` and `outputs/data_quality_report.md`.
- **Coverage:** annual record counts and Severity mix change sharply. The dataset's Severity field records traffic impact, not injury or fatality level. The extract lacks `Source`, so no provider-specific explanation is possible.

The source page describes the dataset as research-only under CC BY-NC-SA 4.0. Review the current [Kaggle dataset terms](https://www.kaggle.com/sobhanmoosavi/us-accidents/metadata) before redistribution or commercial use. The project credits the dataset and its cited papers in the README.

## Exploratory analysis

The pipeline writes annual, severity, monthly/seasonal, county, coordinate-distribution, and point-density outputs. See `outputs/data_quality_report.md`, `outputs/charts/annual_accident_trend.png`, `outputs/charts/severity_distribution.png`, `outputs/charts/monthly_accidents_by_year.png`, `outputs/charts/geographic_accident_distribution.png`, `outputs/charts/county_concentration.png`, and `outputs/maps/accident_density_map.html`.

## Geospatial site definitions

Training records with signal, junction, stop, crossing, roundabout, or give-way tags are grouped as intersection candidates with 50 m Haversine DBSCAN. A tagged record is a location proxy, not a surveyed intersection. Other records are grouped by normalized street label, disconnected components over 1.5 km are separated, and 500 m bins are projected along a local principal axis. Singletons are retained. IDs are deterministic for the same sorted extract but are not permanent roadway asset IDs.

| Site type | Tested parameter | Candidate sites |
|---|---:|---:|
{spatial_rows}

The test catalog is frozen from training records. Future records are assigned to the nearest same-type centroid within 75 m for intersections or 250 m for road stretches. Road stretches use 500 m principal-axis along-track bins and 250 m cross-track bands. Street and county agreement are reported separately because requiring exact street equality would reject records that may represent route aliases or imperfect labels. The primary scores retain radius-matched records for comparability; ambiguous matches are not hidden. The full match-quality counts are in `outputs/tables/validation_metrics.json`.

## Expected-count model

For site count Y_i and peer expectation mu_i, the Poisson model assumes independent counts with conditional mean and variance mu_i. NB2 allows Var(Y_i)=mu_i+alpha*mu_i^2. Both models use the four-year offset from 2016-2019. Predictors are site type, a street-name road class, county, and mapped control-feature shares. No AADT is present, so this is a model of expected recorded counts at crash-derived candidate sites, not exposure-adjusted risk. All {model_diagnostics['n_sites']:,} training sites have positive crash counts because sites are built from crashes. Ordinary Poisson/NB2 fits do not correct for zero-truncated catalog selection; no complete site inventory exists to estimate crash-free locations. The fitted means and EB scores may therefore be selection-biased and must not be read as network-wide risk.

| Model | AIC | BIC | Pearson chi-square / df |
|---|---:|---:|---:|
| Poisson | {model_diagnostics['poisson_aic']:,.1f} | {model_diagnostics['poisson_bic']:,.1f} | {model_diagnostics['poisson_pearson_dispersion']:.2f} |
| NB2 | {model_diagnostics['nb_aic']:,.1f} | {model_diagnostics['nb_bic']:,.1f} | {model_diagnostics['nb_pearson_dispersion']:.2f} |

NB2 alpha is {model_diagnostics['nb_alpha']:.4f}; the Cameron-Trivedi auxiliary overdispersion test p-value is {model_diagnostics['cameron_trivedi_pval']:.3g}. NB2 improves AIC and BIC substantially, but Pearson dispersion remains {model_diagnostics['nb_pearson_dispersion']:.2f}, indicating remaining lack of fit. The decile plot in `poisson_vs_nb_diagnostics.png` is training-only. The separate held-out metrics below use two-year predictions at the training catalog and only radius-matched outcomes.

| Model | MAE | RMSE | Mean Poisson deviance | Mean log score / site |
|---|---:|---:|---:|---:|
{model_rows}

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
{severity_rows}

Alternative linear 1/2/3/4 and moderate 1/2/4/8 schedules produce:

| Weights (classes 1/2/3/4) | Sites shared with primary top {metrics['top_k']} | Jaccard | Matched future records |
|---|---:|---:|---:|
{sensitivity_rows}

The score and frequency EB ranking remain distinct: one estimates total frequency, the other ranks weighted positive class-specific excess. See `outputs/charts/severity_weight_sensitivity.png` and `outputs/charts/top20_eb_blackspots.png`.

## Future-period comparison

The future-hotspot label for precision and recall is at least one matched incident during 2020-2021 at a training-defined site.

| Frozen 2016-2019 method | Matched future records | Severity labels 3-4 | Weighted future burden | Precision@{metrics['top_k']} | Recall@{metrics['top_k']} | Strict-label records |
|---|---:|---:|---:|---:|---:|---:|
| Raw count | {raw['test_crashes_2020_2021']:,} | {raw['test_severity_3_4_records']:,} | {raw['future_severity_weighted_burden']:.1f} | {raw['precision_at_k']:.1%} | {raw['recall_at_k']:.1%} | {high_conf['raw_top50']['test_crashes_2020_2021']:,} |
| EB frequency excess | {freq['test_crashes_2020_2021']:,} | {freq['test_severity_3_4_records']:,} | {freq['future_severity_weighted_burden']:.1f} | {freq['precision_at_k']:.1%} | {freq['recall_at_k']:.1%} | {high_conf['eb_psi_top50']['test_crashes_2020_2021']:,} |
| EB severity weighted | {eb['test_crashes_2020_2021']:,} | {eb['test_severity_3_4_records']:,} | {eb['future_severity_weighted_burden']:.1f} | {eb['precision_at_k']:.1%} | {eb['recall_at_k']:.1%} | {high_conf['eb_sev_top50']['test_crashes_2020_2021']:,} |

Top-50 overlaps are {metrics['raw_vs_eb_psi_overlap']} sites (raw vs frequency EB) and {metrics['raw_vs_eb_severity_overlap']} sites (raw vs severity EB). Severity EB captures {eb['test_severity_3_4_records'] - raw['test_severity_3_4_records']:+,} class 3-4 records and {eb['future_severity_weighted_burden'] - raw['future_severity_weighted_burden']:+.1f} weighted burden versus raw; the paired weighted-burden interval is [{severity_delta['lower_95']:.1f}, {severity_delta['upper_95']:.1f}], so the result is inconclusive. Bootstrap intervals resample the union of the fixed selected sites and therefore quantify site-level outcome variation conditional on these rankings; they do not account for re-fitting or re-ranking uncertainty. The {metrics['test_catalog_match_rate_pct']:.1f}% radius match rate and only {metrics['high_confidence_share_of_radius_matches_pct']:.1f}% strict-consistency share among matches limit conclusions.

| Year | Records | Severity 3-4 share | Counties represented |
|---:|---:|---:|---:|
{year_table}

Top-50 outcomes split by holdout year are descriptive slices, not independent replications:

| Year | Frozen method | Matched records | Severity 3-4 labels | Weighted burden |
|---:|---|---:|---:|---:|
{year_outcome_table}

{severity_shift_note} These changes could reflect provider coverage or label coding; the pooled validation does not establish stable severity performance across years.

{source_section}

## Top three screening candidates

| Rank | Site | Location | Train count | NB2 expected | EB mean (95% interval) | Severity score | Raw rank | Future matched (strict) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
{"\n".join(top_rows)}

One-page top-3 site sheet is in `output/pdf/top3_site_sheet.pdf`. These are field-review prompts; recorded feature tags do not establish a cause or prove that a suggested treatment fits the site.

## Indian State Highway extension

`outputs/indian_highway_design.md` describes a proposed chainage-based site register, direction-specific 500 m segments, toll-count exposure anchors with uncertainty, route access adjustments, injury-data use, and out-of-time validation. This is a design proposal and has not been implemented on the US records.

## Limitations and reproducibility

1. Add a complete network inventory, zero-crash sites, measured AADT, functional class, and stable asset IDs.
2. Validate candidate locations and route aliases with a road network or field inspection. The current thresholds are practical screening units, tested over the listed alternatives.
3. Use police injury outcomes and locally approved severity weights. The current field is traffic impact only.
4. Calibrate SPFs to homogeneous facility groups and validate on a second untouched period.
5. The state extract ends in 2021, so 2022-2023 checks remain unavailable.

Reproduce the checked-in run with `python -m pip install -r requirements.txt` and `python run_pipeline.py --state {state}`. Launch the dashboard with `python -m streamlit run app/app.py`. Codex assisted with implementation and review; the author is responsible for checking assumptions and interpreting results.
"""
    path.write_text(text, encoding="utf-8")
    return str(path)
