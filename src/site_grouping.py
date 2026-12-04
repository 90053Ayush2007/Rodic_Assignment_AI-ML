"""Task 1: Group accidents into Intersections and Road Stretches + spatial mapping."""

import re
from html import escape
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import BallTree
import folium
from folium.plugins import MarkerCluster

from .config import (
    INTERSECTION_EPS_M, STRETCH_BIN_M, STRETCH_CROSS_BIN_M, MAPS_DIR, TRAIN_YEARS,
    INTERSECTION_MATCH_M, STRETCH_MATCH_M,
    INTERSECTION_SENSITIVITY_M, STRETCH_BIN_SENSITIVITY_M,
    STRETCH_CROSS_BIN_SENSITIVITY_M,
)

EARTH_RADIUS_M = 6_371_000.0


def _normalize_street(name: str) -> str:
    """Normalize street name for grouping road stretches."""
    s = str(name).upper().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _latlng_to_xy_m(lat: np.ndarray, lng: np.ndarray, lat0: float, lng0: float) -> tuple[np.ndarray, np.ndarray]:
    """Local equirectangular projection in meters around (lat0, lng0)."""
    x = (lng - lng0) * (np.pi / 180.0) * EARTH_RADIUS_M * np.cos(np.deg2rad(lat0))
    y = (lat - lat0) * (np.pi / 180.0) * EARTH_RADIUS_M
    return x, y


def _cluster_intersections(df_int: pd.DataFrame, eps_m: float = INTERSECTION_EPS_M) -> pd.Series:
    """Cluster intersection-tagged crashes using Haversine DBSCAN (eps = 50 m)."""
    if df_int.empty:
        return pd.Series(dtype=str, index=df_int.index)

    coords_rad = np.deg2rad(df_int[["Start_Lat", "Start_Lng"]].to_numpy())
    eps_rad = eps_m / EARTH_RADIUS_M
    db = DBSCAN(eps=eps_rad, min_samples=2, metric="haversine").fit(coords_rad)
    labels = db.labels_.copy()

    # Assign singleton (noise) crashes unique intersection IDs so low-count sites are preserved for SPF
    next_id = int(labels.max()) + 1 if (labels >= 0).any() else 0
    site_ids = []
    for lbl in labels:
        if lbl >= 0:
            site_ids.append(f"INT_{lbl:05d}")
        else:
            site_ids.append(f"INT_{next_id:05d}")
            next_id += 1
    return pd.Series(site_ids, index=df_int.index)


def _cluster_road_stretches(
    df_seg: pd.DataFrame,
    bin_m: float = STRETCH_BIN_M,
    cross_bin_m: float = STRETCH_CROSS_BIN_M,
) -> pd.Series:
    """Group non-intersection crashes into road-aligned bounded candidate cells."""
    if df_seg.empty:
        return pd.Series(dtype=str, index=df_seg.index)
    if bin_m <= 0 or cross_bin_m <= 0:
        raise ValueError("Road-stretch along and cross-track dimensions must be positive")

    streets = df_seg["Street"].map(_normalize_street)
    site_ids = pd.Series(index=df_seg.index, dtype=object)
    seg_counter = 0

    for street_name, idx in streets.groupby(streets).groups.items():
        sub = df_seg.loc[idx]
        if len(sub) == 1:
            site_ids.loc[idx] = f"SEG_{seg_counter:05d}"
            seg_counter += 1
            continue

        coords_rad = np.deg2rad(sub[["Start_Lat", "Start_Lng"]].to_numpy())
        # Split disconnected components on the same street name (> 1.5 km gap)
        comp_labels = DBSCAN(eps=1500.0 / EARTH_RADIUS_M, min_samples=1, metric="haversine").fit_predict(coords_rad)

        for comp in np.unique(comp_labels):
            comp_idx = sub.index[comp_labels == comp]
            comp_df = sub.loc[comp_idx]
            if len(comp_df) == 1:
                site_ids.loc[comp_idx] = f"SEG_{seg_counter:05d}"
                seg_counter += 1
                continue

            lat0 = comp_df["Start_Lat"].mean()
            lng0 = comp_df["Start_Lng"].mean()
            x, y = _latlng_to_xy_m(
                comp_df["Start_Lat"].to_numpy(),
                comp_df["Start_Lng"].to_numpy(),
                lat0,
                lng0,
            )
            xy = np.column_stack([x, y])
            xy_centered = xy - xy.mean(axis=0)
            # Project onto principal corridor and cross-track axes. The second
            # band prevents distant parallel/curved roads sharing one along bin.
            _, _, vt = np.linalg.svd(xy_centered, full_matrices=False)
            proj = xy_centered @ vt[0]
            cross_proj = xy_centered @ vt[1]
            bins_along = np.floor((proj - proj.min()) / bin_m).astype(int)
            bins_cross = np.floor((cross_proj - cross_proj.min()) / cross_bin_m).astype(int)
            bin_pairs = np.column_stack([bins_along, bins_cross])

            for along_bin, cross_bin in np.unique(bin_pairs, axis=0):
                b_idx = comp_idx[(bins_along == along_bin) & (bins_cross == cross_bin)]
                site_ids.loc[b_idx] = f"SEG_{seg_counter:05d}"
                seg_counter += 1

    return site_ids


def spatial_threshold_sensitivity(crashes: pd.DataFrame) -> pd.DataFrame:
    """Count training-defined sites under reasonable alternate spatial units."""
    train = crashes.loc[crashes["Year"].isin(TRAIN_YEARS)].copy()
    is_int = (
        train["Traffic_Signal"] | train["Junction"] | train["Stop"] |
        train["Crossing"] | train["Roundabout"] | train["Give_Way"]
    )
    int_rows = train.loc[is_int]
    seg_rows = train.loc[~is_int]
    rows = []
    for threshold in INTERSECTION_SENSITIVITY_M:
        labels = _cluster_intersections(int_rows, eps_m=threshold)
        rows.append({
            "site_type": "Intersection-tagged candidate",
            "parameter": "DBSCAN radius (m)",
            "value": float(threshold),
            "candidate_sites": int(labels.nunique()),
        })
    for threshold in STRETCH_BIN_SENSITIVITY_M:
        labels = _cluster_road_stretches(
            seg_rows, bin_m=threshold, cross_bin_m=STRETCH_CROSS_BIN_M
        )
        rows.append({
            "site_type": "Road stretch candidate",
            "parameter": "principal-axis along-track bin length (m)",
            "value": float(threshold),
            "candidate_sites": int(labels.nunique()),
        })
    for threshold in STRETCH_CROSS_BIN_SENSITIVITY_M:
        labels = _cluster_road_stretches(
            seg_rows, bin_m=STRETCH_BIN_M, cross_bin_m=threshold
        )
        rows.append({
            "site_type": "Road stretch candidate",
            "parameter": "principal-axis cross-track band (m)",
            "value": float(threshold),
            "candidate_sites": int(labels.nunique()),
        })
    result = pd.DataFrame(rows)
    result["sites_per_1000_training_crashes"] = (
        result["candidate_sites"] / max(len(train), 1) * 1000.0
    )
    return result


def build_sites_and_assign(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build site definitions from 2016-2019 (train) crashes to prevent data leakage,
    then assign both 2016-2019 and 2020-2021 crashes to those sites.

    Returns:
        sites_df: One row per site with geometry, road features, and train/test counts.
        crashes_assigned: Crash dataframe with assigned `site_id` and `site_type`.
    """
    df = df.copy()
    is_int = (
        df["Traffic_Signal"]
        | df["Junction"]
        | df["Stop"]
        | df["Crossing"]
        | df["Roundabout"]
        | df["Give_Way"]
    )
    df["site_type"] = np.where(is_int, "Intersection", "Road Stretch")

    train_mask = df["Year"].isin(TRAIN_YEARS)
    test_mask = df["Year"].between(2020, 2021)

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    # 1. Cluster 2016-2019 crashes
    train_int = train_df[train_df["site_type"] == "Intersection"]
    train_seg = train_df[train_df["site_type"] == "Road Stretch"]

    train_df.loc[train_int.index, "site_id"] = _cluster_intersections(train_int)
    train_df.loc[train_seg.index, "site_id"] = _cluster_road_stretches(train_seg)

    # 2. Aggregate site catalog from 2016-2019
    site_agg = (
        train_df.groupby(["site_id", "site_type"], as_index=False)
        .agg(
            lat=("Start_Lat", "mean"),
            lng=("Start_Lng", "mean"),
            street=("Street", lambda s: s.mode().iloc[0] if not s.mode().empty else "UNKNOWN"),
            city=("City", lambda s: s.mode().iloc[0] if not s.mode().empty else "UNKNOWN"),
            county=("County", lambda s: s.mode().iloc[0] if not s.mode().empty else "UNKNOWN"),
            first_accident_date=("Start_Time", "min"),
            last_accident_date=("Start_Time", "max"),
            has_signal=("Traffic_Signal", "mean"),
            has_junction=("Junction", "mean"),
            has_crossing=("Crossing", "mean"),
            has_stop=("Stop", "mean"),
            has_roundabout=("Roundabout", "mean"),
            has_railway=("Railway", "mean"),
            has_bump=("Bump", "mean"),
            night_share=("Is_Night", "mean"),
            mean_visibility=("Visibility(mi)", "mean"),
            precip_share=("Precipitation(in)", lambda s: (s.fillna(0) > 0).mean()),
            obs_2016_2019=("ID", "count"),
            obs_2019=("Year", lambda s: (s == 2019).sum()),
            sev1_train=("Severity", lambda s: (s == 1).sum()),
            sev2_train=("Severity", lambda s: (s == 2).sum()),
            sev3_train=("Severity", lambda s: (s == 3).sum()),
            sev4_train=("Severity", lambda s: (s == 4).sum()),
            mean_sev_train=("Severity", "mean"),
        )
    )
    site_agg["mean_visibility"] = site_agg["mean_visibility"].fillna(10.0)

    # Record the physical spread of each training-defined site. A point may be
    # far from the centroid even when its PCA bin is nominally 500 x 250 m, so
    # flagged candidates remain visible for engineering geometry review.
    centroid_lookup = site_agg.set_index("site_id")[["lat", "lng"]]
    training_points = train_df[["site_id", "Start_Lat", "Start_Lng"]].join(
        centroid_lookup, on="site_id"
    )
    dy = np.deg2rad(training_points["Start_Lat"] - training_points["lat"]) * EARTH_RADIUS_M
    dx = (
        np.deg2rad(training_points["Start_Lng"] - training_points["lng"])
        * EARTH_RADIUS_M
        * np.cos(np.deg2rad(training_points["lat"]))
    )
    training_points["centroid_distance_m"] = np.hypot(dx, dy)
    extent = training_points.groupby("site_id")["centroid_distance_m"].max()
    site_agg["max_site_radius_m"] = site_agg["site_id"].map(extent).astype(float)
    # A crash-weighted centroid can sit far from the geometric center of its
    # fixed cell. Flag stretches whose training records extend beyond the same
    # 250 m tolerance used to attach future records, making matching risk visible.
    site_agg["spatial_extent_flag"] = (
        site_agg["site_type"].eq("Road Stretch")
        & site_agg["max_site_radius_m"].gt(STRETCH_MATCH_M)
    )

    # 3. Assign 2020-2021 test crashes to nearest 2016-2019 site within radius
    #    - Intersections: within 75 m of an intersection centroid
    #    - Road stretches: within half a bin of a segment centroid
    int_sites = site_agg[site_agg["site_type"] == "Intersection"].reset_index(drop=True)
    seg_sites = site_agg[site_agg["site_type"] == "Road Stretch"].reset_index(drop=True)

    test_df["site_id"] = None
    test_df["match_distance_m"] = np.nan
    test_df["match_status"] = "unmatched"
    test_df["match_reason"] = "no_training_catalog_for_site_type"

    if not int_sites.empty and (test_df["site_type"] == "Intersection").any():
        tree_int = BallTree(np.deg2rad(int_sites[["lat", "lng"]].to_numpy()), metric="haversine")
        t_int_idx = test_df.index[test_df["site_type"] == "Intersection"]
        dists, inds = tree_int.query(
            np.deg2rad(test_df.loc[t_int_idx, ["Start_Lat", "Start_Lng"]].to_numpy()), k=1
        )
        distances_m = dists[:, 0] * EARTH_RADIUS_M
        matched = distances_m <= INTERSECTION_MATCH_M
        assigned_ids = np.where(matched, int_sites["site_id"].to_numpy()[inds[:, 0]], None)
        test_df.loc[t_int_idx, "site_id"] = assigned_ids
        test_df.loc[t_int_idx, "match_distance_m"] = distances_m
        test_df.loc[t_int_idx[matched], "match_status"] = "matched_radius"
        test_df.loc[t_int_idx[~matched], "match_reason"] = "beyond_intersection_radius"
        test_df.loc[t_int_idx[matched], "match_reason"] = "within_intersection_radius"

    if not seg_sites.empty and (test_df["site_type"] == "Road Stretch").any():
        tree_seg = BallTree(np.deg2rad(seg_sites[["lat", "lng"]].to_numpy()), metric="haversine")
        t_seg_idx = test_df.index[test_df["site_type"] == "Road Stretch"]
        dists, inds = tree_seg.query(
            np.deg2rad(test_df.loc[t_seg_idx, ["Start_Lat", "Start_Lng"]].to_numpy()), k=1
        )
        distances_m = dists[:, 0] * EARTH_RADIUS_M
        matched = distances_m <= STRETCH_MATCH_M
        assigned_ids = np.where(matched, seg_sites["site_id"].to_numpy()[inds[:, 0]], None)
        test_df.loc[t_seg_idx, "site_id"] = assigned_ids
        test_df.loc[t_seg_idx, "match_distance_m"] = distances_m
        test_df.loc[t_seg_idx[matched], "match_status"] = "matched_radius"
        test_df.loc[t_seg_idx[~matched], "match_reason"] = "beyond_stretch_radius"
        test_df.loc[t_seg_idx[matched], "match_reason"] = "within_stretch_radius"

    # Preserve the original nearest-within-radius comparison and expose whether
    # the candidate also agrees with its location labels. This makes ambiguous
    # matches visible without silently throwing away records from the primary test.
    test_df["match_quality"] = "unmatched"
    test_df["match_high_confidence"] = False
    matched_mask = test_df["site_id"].notna()
    if matched_mask.any():
        site_lookup = site_agg.set_index("site_id")
        matched_sites = test_df.loc[matched_mask, "site_id"].map(site_lookup["site_type"])
        site_street = test_df.loc[matched_mask, "site_id"].map(site_lookup["street"])
        site_county = test_df.loc[matched_mask, "site_id"].map(site_lookup["county"])
        crash_street = test_df.loc[matched_mask, "Street"].map(_normalize_street)
        site_street_norm = site_street.map(_normalize_street)
        crash_county = test_df.loc[matched_mask, "County"].fillna("UNKNOWN").astype(str).str.upper().str.strip()
        site_county_norm = site_county.fillna("UNKNOWN").astype(str).str.upper().str.strip()
        county_known = (crash_county != "UNKNOWN") & (site_county_norm != "UNKNOWN")
        county_same = county_known & crash_county.eq(site_county_norm)
        street_known = (crash_street != "UNKNOWN") & (site_street_norm != "UNKNOWN")
        street_same = street_known & crash_street.eq(site_street_norm)
        road_stretch = matched_sites.eq("Road Stretch")
        high_confidence = county_same & (~road_stretch | street_same)
        quality = np.select(
            [~county_known, county_known & ~county_same,
             county_same & road_stretch & ~street_known,
             county_same & road_stretch & street_known & ~street_same],
            ["county_unknown", "county_mismatch", "street_unknown", "street_mismatch"],
            default="road_and_county_consistent",
        )
        test_df.loc[matched_mask, "match_quality"] = quality
        test_df.loc[matched_mask, "match_high_confidence"] = high_confidence.to_numpy()
        test_df.loc[matched_mask & (test_df["match_quality"] == "county_mismatch"), "match_reason"] = "county_mismatch_within_radius"
        test_df.loc[matched_mask & (test_df["match_quality"] == "street_mismatch"), "match_reason"] = "street_mismatch_within_radius"
        test_df.loc[matched_mask & (test_df["match_quality"] == "county_unknown"), "match_reason"] = "county_unknown_within_radius"
        test_df.loc[matched_mask & (test_df["match_quality"] == "street_unknown"), "match_reason"] = "street_unknown_within_radius"

    train_df["match_distance_m"] = 0.0
    train_df["match_status"] = "training_catalog_record"
    train_df["match_reason"] = "training_catalog_record"
    train_df["match_quality"] = "training_catalog_record"
    train_df["match_high_confidence"] = True

    # Count 2020-2021 crashes per site
    test_matched = test_df.dropna(subset=["site_id"])
    test_counts = (
        test_matched.groupby("site_id", as_index=False)
        .agg(
            obs_2020_2021=("ID", "count"),
            sev3_4_test=("Severity", lambda s: (s >= 3).sum()),
            sev1_test=("Severity", lambda s: (s == 1).sum()),
            sev2_test=("Severity", lambda s: (s == 2).sum()),
            sev3_test=("Severity", lambda s: (s == 3).sum()),
            sev4_test=("Severity", lambda s: (s == 4).sum()),
        )
    )
    high_confidence_counts = (
        test_df.loc[test_df["site_id"].notna() & test_df["match_high_confidence"]]
        .groupby("site_id", as_index=False)
        .agg(
            obs_2020_2021_high_confidence=("ID", "count"),
            sev3_4_test_high_confidence=("Severity", lambda s: (s >= 3).sum()),
            sev1_test_high_confidence=("Severity", lambda s: (s == 1).sum()),
            sev2_test_high_confidence=("Severity", lambda s: (s == 2).sum()),
            sev3_test_high_confidence=("Severity", lambda s: (s == 3).sum()),
            sev4_test_high_confidence=("Severity", lambda s: (s == 4).sum()),
        )
    )
    site_agg = site_agg.merge(test_counts, on="site_id", how="left")
    site_agg = site_agg.merge(high_confidence_counts, on="site_id", how="left")
    for col in [
        "obs_2020_2021", "sev3_4_test", "sev1_test", "sev2_test", "sev3_test", "sev4_test",
        "obs_2020_2021_high_confidence", "sev3_4_test_high_confidence",
        "sev1_test_high_confidence", "sev2_test_high_confidence",
        "sev3_test_high_confidence", "sev4_test_high_confidence",
    ]:
        site_agg[col] = site_agg[col].fillna(0).astype(int)

    crashes_assigned = pd.concat([train_df, test_df], ignore_index=True)
    return site_agg, crashes_assigned


def generate_all_sites_map(sites_df: pd.DataFrame, state: str) -> str:
    """Create interactive Folium map showing intersections vs road stretches (Task 1 deliverable)."""
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    if sites_df.empty:
        raise ValueError("Cannot map an empty site catalog")
    center = [sites_df["lat"].median(), sites_df["lng"].median()]
    m = folium.Map(location=center, zoom_start=8, tiles="OpenStreetMap")

    cluster = MarkerCluster(name="All Clustered Sites").add_to(m)
    for _, row in sites_df.iterrows():
        color = "#d95f02" if row["site_type"] == "Intersection" else "#1b9e77"
        popup = (
            f"<b>{escape(str(row['site_id']))}</b> ({escape(str(row['site_type']))})<br>"
            f"Street: {escape(str(row['street']))}<br>"
            f"City/County: {escape(str(row['city']))}, {escape(str(row['county']))}<br>"
            f"2016-19 Crashes: {row['obs_2016_2019']}<br>"
            f"2020-21 Crashes: {row['obs_2020_2021']}<br>"
            f"Training-point radius: {row['max_site_radius_m']:.0f} m"
            f"{' | centroid-match review flag' if row['spatial_extent_flag'] else ''}"
        )
        folium.CircleMarker(
            location=[row["lat"], row["lng"]],
            radius=max(3, min(12, np.sqrt(row["obs_2016_2019"]) * 1.4)),
            color=color,
            fill=True,
            fill_opacity=0.65,
            popup=folium.Popup(popup, max_width=280),
        ).add_to(cluster)

    legend_html = f"""
    <div style="position: fixed; bottom: 30px; left: 30px; z-index:9999; background: white;
                padding: 10px 14px; border: 1px solid #ccc; border-radius: 6px; font-size: 13px;">
      <b>{state} Sites (2016-2019)</b><br>
      <span style="color:#d95f02;">&#9679;</span> Intersection (50 m DBSCAN)<br>
      <span style="color:#1b9e77;">&#9679;</span> Road Stretch (500 m along × 250 m cross-track bins)
    </div>
    """
    folium.LayerControl(collapsed=False).add_to(m)
    m.get_root().html.add_child(folium.Element(legend_html))
    out_path = MAPS_DIR / "all_sites_map.html"
    m.save(str(out_path))
    return str(out_path)
