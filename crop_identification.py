"""
Crop identification using Sentinel-2 L2A (STAC) - same logic as app 7.
Uses field_boundaries (preferred) or village_boundaries as plot polygons.
Returns only classified fields (sugarcane/wheat), no unclassified.
"""
import os
import re
import tempfile
import logging
import calendar
import pandas as pd
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import geopandas as gpd
import rasterio
import rioxarray
import xarray as xr
from rasterio.transform import xy
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from shapely.geometry import Polygon, Point, mapping, MultiPolygon, shape
from pyproj import Transformer
from scipy.ndimage import uniform_filter
from lxml import etree
from pystac_client import Client
from sqlalchemy.orm import Session
from sqlalchemy import text

# Env settings for rasterio
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("GDAL_HTTP_MULTIPLEX", "YES")
os.environ.setdefault("GDAL_HTTP_VERSION", "2")
os.environ.setdefault("VSI_CACHE", "TRUE")

logger = logging.getLogger(__name__)

# Config
PIXEL_AREA_HA = 0.01
STAC_API = "https://earth-search.aws.element84.com/v1"
COLOR_SUGARCANE = "#006400"  # Dark green
COLOR_WHEAT = "#FFA500"     # Orange
COLOR_UNCLASSIFIED = "#808080"  # Gray


def get_field_boundaries_gdf(
    db: Session,
    district: str,
    subdistrict: Optional[str] = None,
    village: Optional[str] = None,
) -> gpd.GeoDataFrame:
    """
    Get field/plot boundaries from field_boundaries table.
    Returns gdf with id (plot_id), field_id, village_name, district, sub_dist, area_ha, geometry.
    """
    conditions = ["LOWER(TRIM(f.district)) = LOWER(TRIM(:district))"]
    params = {"district": (district or "").strip()}
    if subdistrict:
        conditions.append("(f.sub_dist IS NOT NULL AND LOWER(TRIM(f.sub_dist)) = LOWER(TRIM(:subdistrict)))")
        params["subdistrict"] = subdistrict.strip()
    if village:
        conditions.append("(f.village_name IS NOT NULL AND LOWER(TRIM(f.village_name)) = LOWER(TRIM(:village)))")
        params["village"] = village.strip()

    rows = db.execute(
        text(f"""
            SELECT f.id, f.field_id, f.village_id, f.village_name, f.district, f.sub_dist,
                   f.area_ha, ST_AsGeoJSON(f.geom)::json AS geometry
            FROM field_boundaries f
            WHERE {' AND '.join(conditions)}
            ORDER BY f.id
        """),
        params,
    ).mappings().fetchall()

    if not rows:
        return gpd.GeoDataFrame()

    geoms = []
    for r in rows:
        polys = _parse_geom(r["geometry"])
        for poly in polys:
            if poly.is_empty:
                continue
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.is_empty:
                geoms.append({
                    "plot_id": r["id"],
                    "field_id": r["field_id"],
                    "village_id": r["village_id"],
                    "village_name": r["village_name"],
                    "district": r["district"],
                    "sub_dist": r["sub_dist"],
                    "area_ha": r["area_ha"],
                    "geometry": poly,
                })
    if not geoms:
        return gpd.GeoDataFrame()
    return gpd.GeoDataFrame(geoms, geometry="geometry", crs="EPSG:4326")


def _parse_geom(g) -> Optional[list]:
    """Parse GeoJSON geometry to list of shapely Polygons. Returns [] on failure."""
    if not g or not isinstance(g, dict):
        return []
    try:
        geom = shape(g)
    except Exception:
        return []
    if geom is None or geom.is_empty:
        return []
    if not geom.is_valid:
        geom = geom.buffer(0)
    return list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]


def get_plot_boundaries_gdf(
    db: Session,
    district: str,
    subdistrict: Optional[str] = None,
    village: Optional[str] = None,
) -> gpd.GeoDataFrame:
    """
    Get plot boundaries (village_boundaries) as GeoDataFrame for the given hierarchy.
    Falls back to district/subdistrict union if no village_boundaries.
    Uses TRIM for flexible text matching; tries relaxed matching if strict fails.
    """
    def _run_query(use_sub: bool, use_village: bool):
        conditions = ["LOWER(TRIM(v.district)) = LOWER(TRIM(:district))"]
        params = {"district": (district or "").strip()}
        if use_sub and subdistrict:
            conditions.append("(v.sub_dist IS NOT NULL AND LOWER(TRIM(v.sub_dist)) = LOWER(TRIM(:subdistrict)))")
            params["subdistrict"] = subdistrict.strip()
        if use_village and village:
            conditions.append("(v.village_name IS NOT NULL AND LOWER(TRIM(v.village_name)) = LOWER(TRIM(:village)))")
            params["village"] = village.strip()
        sql = f"""
            SELECT b.id AS plot_id, v.village_name,
                   ST_AsGeoJSON(b.geom)::json AS geometry
            FROM village v
            JOIN village_boundaries b ON b.village_id = v.id
            WHERE {' AND '.join(conditions)}
        """
        return db.execute(text(sql), params).mappings().fetchall()

    # Try strict TRIM match first
    rows = []
    if district and subdistrict and village:
        rows = _run_query(True, True)
    if not rows and district and subdistrict:
        rows = _run_query(True, False)
    if not rows and district:
        rows = _run_query(False, False)

    # Fallback: ILIKE fuzzy match (handles "Aundha" vs "Aundha (N)" etc.)
    if not rows and district:
        try:
            sql = """
                SELECT b.id AS plot_id, v.village_name, ST_AsGeoJSON(b.geom)::json AS geometry
                FROM village v
                JOIN village_boundaries b ON b.village_id = v.id
                WHERE LOWER(TRIM(COALESCE(v.district,''))) = LOWER(TRIM(:district))
            """
            params = {"district": (district or "").strip()}
            if subdistrict:
                sql += " AND (v.sub_dist IS NULL OR TRIM(COALESCE(v.sub_dist,'')) ILIKE '%' || TRIM(:subdistrict) || '%')"
                params["subdistrict"] = (subdistrict or "").strip()
            if village:
                sql += " AND (v.village_name IS NULL OR TRIM(COALESCE(v.village_name,'')) ILIKE '%' || TRIM(:village) || '%')"
                params["village"] = (village or "").strip()
            rows = db.execute(text(sql), params).mappings().fetchall()
        except Exception:
            pass

    if rows:
        geoms = []
        for r in rows:
            polys = _parse_geom(r["geometry"])
            for poly in polys:
                if poly.is_empty:
                    continue
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if not poly.is_empty:
                    geoms.append({"plot_id": r["plot_id"], "village_name": r["village_name"], "geometry": poly})
        if geoms:
            return gpd.GeoDataFrame(geoms, geometry="geometry", crs="EPSG:4326")

    # Fallback: single polygon from district/subdistrict/village union or districts
    row = None
    if district:
        for use_sub, use_village in [(True, True), (True, False), (False, False)]:
            if use_village and not village:
                continue
            if use_sub and not subdistrict:
                continue
            conditions = ["LOWER(TRIM(v.district)) = LOWER(TRIM(:district))"]
            params = {"district": (district or "").strip()}
            if use_sub and subdistrict:
                conditions.append("(v.sub_dist IS NOT NULL AND LOWER(TRIM(v.sub_dist)) = LOWER(TRIM(:subdistrict)))")
                params["subdistrict"] = subdistrict.strip()
            if use_village and village:
                conditions.append("(v.village_name IS NOT NULL AND LOWER(TRIM(v.village_name)) = LOWER(TRIM(:village)))")
                params["village"] = village.strip()
            row = db.execute(
                text(f"""
                    SELECT ST_AsGeoJSON(ST_Union(b.geom))::json AS geometry
                    FROM village v
                    JOIN village_boundaries b ON b.village_id = v.id
                    WHERE {' AND '.join(conditions)}
                """),
                params,
            ).mappings().first()
            if row and row["geometry"]:
                break
        if (not row or not row["geometry"]) and district:
            row = db.execute(
                text("""
                    SELECT ST_AsGeoJSON(d.geom)::json AS geometry
                    FROM districts d
                    WHERE LOWER(TRIM(d.district_name)) = LOWER(TRIM(:district))
                    LIMIT 1
                """),
                {"district": (district or "").strip()},
            ).mappings().first()

    if not row or not row["geometry"]:
        return gpd.GeoDataFrame()

    g = row["geometry"]
    if not g or not isinstance(g, dict):
        return gpd.GeoDataFrame()
    try:
        geom = shape(g)
    except Exception:
        return gpd.GeoDataFrame()
    if geom is None or geom.is_empty:
        return gpd.GeoDataFrame()
    if not geom.is_valid:
        geom = geom.buffer(0)
    polygons = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
    geoms = []
    for i, poly in enumerate(polygons):
        if poly.is_empty:
            continue
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_empty:
            geoms.append({"plot_id": i, "village_name": None, "geometry": poly})
    if not geoms:
        return gpd.GeoDataFrame()
    return gpd.GeoDataFrame(geoms, geometry="geometry", crs="EPSG:4326")


def fetch_band_optimized(items, band: str, gdf: gpd.GeoDataFrame, target_shape=None):
    """Fetch and clip a band from STAC items."""
    if not items:
        return None, None, None
    stac_band = "swir16" if band == "swir" else ("swir22" if band == "swir2" else ("rededge1" if band == "edge" else band))
    url = None
    for it in items:
        if stac_band in it.assets:
            url = it.assets[stac_band].href
            break
    if not url:
        return None, None, None

    with rasterio.Env(CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        with rasterio.open(url) as src:
            gdf_proj = gdf.to_crs(src.crs)
            minx, miny, maxx, maxy = gdf_proj.total_bounds
            window = from_bounds(minx, miny, maxx, maxy, src.transform)
            out_shape = target_shape if target_shape else (int(window.height), int(window.width))
            data = src.read(1, window=window, out_shape=out_shape, resampling=Resampling.bilinear, boundless=True).astype(float)
            data = np.maximum(np.nan_to_num(data), 0.001)
            if np.max(data) > 10:
                data /= 10000.0
            transform = src.window_transform(window)
            if target_shape:
                scale_x = window.width / target_shape[1]
                scale_y = window.height / target_shape[0]
                transform = transform * transform.scale(scale_x, scale_y)
            da = xr.DataArray(data[np.newaxis, ...], dims=("band", "y", "x"))
            da.rio.write_crs(src.crs, inplace=True)
            da.rio.write_transform(transform, inplace=True)
            clipped = da.rio.clip(gdf.geometry.apply(mapping), gdf.crs, drop=True)
            final_data = clipped.values[0]
            if target_shape and final_data.shape != target_shape:
                h, w = target_shape
                curr_h, curr_w = final_data.shape
                temp = np.zeros(target_shape)
                copy_h, copy_w = min(h, curr_h), min(w, curr_w)
                temp[:copy_h, :copy_w] = final_data[:copy_h, :copy_w]
                final_data = temp
            return final_data, clipped.rio.transform(), clipped.rio.crs


def get_indices(client, gdf: gpd.GeoDataFrame, start_date: str, end_date: str):
    """Fetch Sentinel-2 indices (NDVI, NDWI, NDRE, NDTI, NDBI) for AOI."""
    logger.info("Searching STAC items for %s to %s", start_date, end_date)
    search = client.search(
        collections=["sentinel-2-l2a"],
        bbox=gdf.total_bounds,
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": 20}},
        sortby=[{"field": "properties.eo:cloud_cover", "direction": "asc"}],
        limit=1,
    )
    items = list(search.items())
    if not items:
        logger.warning("No satellite data found for %s window", start_date)
        return None

    ref_data, ref_transform, ref_crs = fetch_band_optimized(items, "nir", gdf)
    if ref_data is None:
        return None
    t_shape = ref_data.shape
    bands = ["blue", "red", "swir", "swir2", "edge", "green"]
    val = {"nir": ref_data}
    for b in bands:
        data, _, _ = fetch_band_optimized(items, b, gdf, target_shape=t_shape)
        val[b] = data if data is not None else np.zeros(t_shape)

    res = {
        "ndvi": (val["nir"] - val["red"]) / (val["nir"] + val["red"] + 1e-7),
        "ndwi": (val["green"] - val["nir"]) / (val["green"] + val["nir"] + 1e-7),
        "ndre": (val["nir"] - val["edge"]) / (val["nir"] + val["edge"] + 1e-7),
        "ndti": (val["swir"] - val["swir2"]) / (val["swir"] + val["swir2"] + 1e-7),
        "ndbi": (val["swir"] - val["nir"]) / (val["swir"] + val["nir"] + 1e-7),
        "red": val["red"],
        "nir": val["nir"],
    }
    return (res, ref_transform, ref_crs)


def fuzzy_score(v, l, h):
    with np.errstate(divide="ignore", invalid="ignore"):
        score = (v - l) / (h - l)
    return np.clip(score, 0.0, 1.0)


def run_detection(
    gdf: gpd.GeoDataFrame,
    all_window_results: Dict,
    crop_type: str,
) -> Tuple[float, List[Dict]]:
    """Run sugarcane or wheat detection, return (area_ha, list of {Longitude, Latitude, Type})."""
    if all_window_results.get("peak") is None:
        return 0.0, []

    idx_peak, transform, crs = all_window_results["peak"]

    if crop_type == "sugarcane":
        not_urban = (idx_peak["ndbi"] < -0.10) & (idx_peak["red"] < 0.12)
        mask = (
            not_urban
            & (idx_peak["ndvi"] > 0.50)
            & (idx_peak["ndvi"] < 0.95)
            & (idx_peak["ndre"] >= 0.30)
            & (idx_peak["ndwi"] < -0.45)
        )
    elif crop_type == "wheat":
        idx_pre = all_window_results.get("pre")
        idx_harvest = all_window_results.get("harvest")
        idx_summer = all_window_results.get("summer")
        if not idx_pre or not idx_harvest:
            return 0.0, []

        harvest_drop = idx_peak["ndvi"] - idx_harvest[0]["ndvi"]
        growth_jump = idx_peak["ndvi"] - idx_pre[0]["ndvi"]
        summer_ratio = (idx_summer[0]["ndvi"] / (idx_peak["ndvi"] + 1e-7)) if idx_summer else np.ones_like(idx_peak["ndvi"])

        s_green = fuzzy_score(idx_peak["ndvi"], 0.55, 0.85)
        s_struct = fuzzy_score(idx_peak["ndre"], 0.25, 0.45)
        s_slope = fuzzy_score(growth_jump, 0.20, 0.40)
        s_harvest = fuzzy_score(harvest_drop, 0.20, 0.50)
        conf = s_green * 0.3 + s_struct * 0.2 + s_slope * 0.2 + s_harvest * 0.3

        mask = (conf > 0.60) & (idx_peak["ndvi"] > 0.45) & (summer_ratio < 0.40)
        mask = mask & (idx_peak["ndwi"] < -0.2) & (idx_peak["ndre"] < 0.55)
    else:
        return 0.0, []

    mask = uniform_filter(mask.astype(float), size=3) > 0.5
    rows, cols = np.where(mask)
    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    detected_coords = []
    for r, c in zip(rows, cols):
        lon, lat = transformer.transform(*(transform * (c, r)))
        detected_coords.append({"Longitude": float(lon), "Latitude": float(lat), "Type": crop_type})
    return len(detected_coords) * PIXEL_AREA_HA, detected_coords


def _assign_plot_colors(
    gdf: gpd.GeoDataFrame,
    s_coords: List[Dict],
    w_coords: List[Dict],
) -> gpd.GeoDataFrame:
    """Assign sugarcane/wheat/unclassified color per plot based on pixel counts."""
    s_pts = [Point(c["Longitude"], c["Latitude"]) for c in s_coords]
    w_pts = [Point(c["Longitude"], c["Latitude"]) for c in w_coords]
    s_gdf = gpd.GeoDataFrame(geometry=s_pts, crs="EPSG:4326") if s_pts else gpd.GeoDataFrame()
    w_gdf = gpd.GeoDataFrame(geometry=w_pts, crs="EPSG:4326") if w_pts else gpd.GeoDataFrame()
    s_sindex = s_gdf.sindex if not s_gdf.empty else None
    w_sindex = w_gdf.sindex if not w_gdf.empty else None

    colors = []
    for idx, row in gdf.iterrows():
        p_geom = row.geometry
        gdf_metric = gpd.GeoDataFrame(geometry=[p_geom], crs="EPSG:4326").to_crs(epsg=3857)
        ha = float(gdf_metric.geometry.area.iloc[0] / 10000)

        s_count = len(list(s_sindex.intersection(p_geom.bounds))) if s_sindex else 0
        w_count = len(list(w_sindex.intersection(p_geom.bounds))) if w_sindex else 0

        threshold = 5 if ha < 0.1 else 8
        if s_count > w_count and s_count >= threshold:
            colors.append("sugarcane")
        elif w_count >= s_count and w_count >= threshold:
            colors.append("wheat")
        else:
            colors.append("unclassified")

    gdf = gdf.copy()
    gdf["crop_color"] = colors
    return gdf


def _build_geojson(gdf: gpd.GeoDataFrame) -> Dict:
    """Build colored GeoJSON FeatureCollection (all plots)."""
    color_map = {"sugarcane": COLOR_SUGARCANE, "wheat": COLOR_WHEAT, "unclassified": COLOR_UNCLASSIFIED}
    features = []
    for idx, row in gdf.iterrows():
        color = color_map.get(row["crop_color"], COLOR_UNCLASSIFIED)
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        geom_dict = geom.__geo_interface__
        features.append({"type": "Feature", "geometry": geom_dict, "properties": {"crop": row["crop_color"], "color": color}})
    return {"type": "FeatureCollection", "features": features}


def _build_geojson_for_crop(gdf: gpd.GeoDataFrame, crop_name: str) -> Dict:
    """Build GeoJSON FeatureCollection with only fields classified as given crop (excludes unclassified)."""
    color_map = {"sugarcane": COLOR_SUGARCANE, "wheat": COLOR_WHEAT}
    color = color_map.get(crop_name, COLOR_UNCLASSIFIED)
    features = []
    for idx, row in gdf.iterrows():
        if row["crop_color"] != crop_name:
            continue
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        geom_dict = geom.__geo_interface__
        props = {
            "crop_type": crop_name,
            "color": color,
            "field_id": int(row.get("field_id", row.get("plot_id", idx))),
            "plot_id": int(row.get("plot_id", idx)),
        }
        if "village_name" in row and row["village_name"] is not None:
            props["village_name"] = row["village_name"]
        if "area_ha" in row and row["area_ha"] is not None:
            props["area_ha"] = round(float(row["area_ha"]), 4)
        features.append({"type": "Feature", "geometry": geom_dict, "properties": props})
    return {"type": "FeatureCollection", "features": features}


def _build_kml_for_crop(gdf: gpd.GeoDataFrame, crop_name: str) -> str:
    """Build KML with only fields classified as given crop (excludes unclassified)."""
    color_map = {"sugarcane": COLOR_SUGARCANE, "wheat": COLOR_WHEAT}
    hex_color = color_map.get(crop_name, COLOR_UNCLASSIFIED)
    kml_ns = "{http://www.opengis.net/kml/2.2}"
    doc = etree.Element(f"{kml_ns}Document")
    etree.SubElement(doc, f"{kml_ns}name").text = f"Crop Identification - {crop_name}"
    style = etree.SubElement(doc, f"{kml_ns}Style", id="crop_style")
    poly = etree.SubElement(style, f"{kml_ns}PolyStyle")
    etree.SubElement(poly, f"{kml_ns}color").text = _hex_to_kml_color(hex_color, 180)
    etree.SubElement(poly, f"{kml_ns}colorMode").text = "normal"
    etree.SubElement(poly, f"{kml_ns}fill").text = "1"
    etree.SubElement(poly, f"{kml_ns}outline").text = "1"
    line = etree.SubElement(style, f"{kml_ns}LineStyle")
    etree.SubElement(line, f"{kml_ns}color").text = "ff000000"
    etree.SubElement(line, f"{kml_ns}width").text = "1"

    for idx, row in gdf.iterrows():
        if row["crop_color"] != crop_name:
            continue
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        polygons = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
        for poly in polygons:
            if poly.is_empty:
                continue
            placemark = etree.SubElement(doc, f"{kml_ns}Placemark")
            fid = row.get("field_id", row.get("plot_id", idx))
            pid = row.get("plot_id", idx)
            etree.SubElement(placemark, f"{kml_ns}name").text = f"field_id={fid} plot_id={pid}"
            etree.SubElement(placemark, f"{kml_ns}styleUrl").text = "#crop_style"
            poly_el = etree.SubElement(placemark, f"{kml_ns}Polygon")
            ob = etree.SubElement(poly_el, f"{kml_ns}outerBoundaryIs")
            linear = etree.SubElement(ob, f"{kml_ns}LinearRing")
            coords = [f"{x},{y},0" for x, y in poly.exterior.coords]
            etree.SubElement(linear, f"{kml_ns}coordinates").text = " ".join(coords)

    root = etree.Element(f"{kml_ns}kml", nsmap={None: "http://www.opengis.net/kml/2.2"})
    root.append(doc)
    return etree.tostring(root, pretty_print=True, xml_declaration=True, encoding="utf-8").decode("utf-8")


def _hex_to_kml_color(hex_color: str, opacity: int = 255) -> str:
    """Convert #RRGGBB to KML AABBGGRR (1-char hex)."""
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 6:
        r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    else:
        r, g, b = 128, 128, 128
    return f"{opacity:02x}{b:02x}{g:02x}{r:02x}"


def _build_combined_kml(gdf: gpd.GeoDataFrame) -> str:
    """
    Build combined KML like app 7 / combined_afd306.kml: sugarcane_green + wheat_red styles,
    one Placemark per classified field. Only classified fields, no unclassified.
    """
    kml_ns = "{http://www.opengis.net/kml/2.2}"
    doc = etree.Element(f"{kml_ns}Document")
    etree.SubElement(doc, f"{kml_ns}name").text = "Crop Classification - Classified Fields"
    # Styles matching app 7
    for sid, hex_color in [("sugarcane_green", COLOR_SUGARCANE), ("wheat_red", COLOR_WHEAT)]:
        style = etree.SubElement(doc, f"{kml_ns}Style", id=sid)
        poly = etree.SubElement(style, f"{kml_ns}PolyStyle")
        etree.SubElement(poly, f"{kml_ns}color").text = _hex_to_kml_color(hex_color, 127)
        etree.SubElement(poly, f"{kml_ns}colorMode").text = "normal"
        etree.SubElement(poly, f"{kml_ns}fill").text = "1"
        etree.SubElement(poly, f"{kml_ns}outline").text = "0"
    style_map = {"sugarcane": "#sugarcane_green", "wheat": "#wheat_red"}
    for idx, row in gdf.iterrows():
        if row["crop_color"] not in ("sugarcane", "wheat"):
            continue
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        polygons = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
        for poly in polygons:
            if poly.is_empty:
                continue
            placemark = etree.SubElement(doc, f"{kml_ns}Placemark")
            fid = row.get("field_id", row.get("plot_id", idx))
            pid = row.get("plot_id", idx)
            etree.SubElement(placemark, f"{kml_ns}name").text = f"field_id={fid} plot_id={pid} {row['crop_color']}"
            etree.SubElement(placemark, f"{kml_ns}styleUrl").text = style_map[row["crop_color"]]
            poly_el = etree.SubElement(placemark, f"{kml_ns}Polygon")
            ob = etree.SubElement(poly_el, f"{kml_ns}outerBoundaryIs")
            linear = etree.SubElement(ob, f"{kml_ns}LinearRing")
            coords = [f"{x},{y},0" for x, y in poly.exterior.coords]
            etree.SubElement(linear, f"{kml_ns}coordinates").text = " ".join(coords)
    root = etree.Element(f"{kml_ns}kml", nsmap={None: "http://www.opengis.net/kml/2.2"})
    root.append(doc)
    return etree.tostring(root, pretty_print=True, xml_declaration=True, encoding="utf-8").decode("utf-8")


def _build_kml(gdf: gpd.GeoDataFrame) -> str:
    """Build KML with colored polygons. Sugarcane=#006400, Wheat=#FFA500."""
    kml_ns = "{http://www.opengis.net/kml/2.2}"
    doc = etree.Element(f"{kml_ns}Document")
    etree.SubElement(doc, f"{kml_ns}name").text = "Crop Identification"

    def add_style(sid: str, hex_color: str):
        style = etree.SubElement(doc, f"{kml_ns}Style", id=sid)
        poly = etree.SubElement(style, f"{kml_ns}PolyStyle")
        etree.SubElement(poly, f"{kml_ns}color").text = _hex_to_kml_color(hex_color, 180)
        etree.SubElement(poly, f"{kml_ns}colorMode").text = "normal"
        etree.SubElement(poly, f"{kml_ns}fill").text = "1"
        etree.SubElement(poly, f"{kml_ns}outline").text = "1"
        line = etree.SubElement(style, f"{kml_ns}LineStyle")
        etree.SubElement(line, f"{kml_ns}color").text = "ff000000"
        etree.SubElement(line, f"{kml_ns}width").text = "1"

    add_style("sugarcane_style", COLOR_SUGARCANE)
    add_style("wheat_style", COLOR_WHEAT)
    add_style("unclassified_style", COLOR_UNCLASSIFIED)

    for idx, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        polygons = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
        for poly in polygons:
            if poly.is_empty:
                continue
            placemark = etree.SubElement(doc, f"{kml_ns}Placemark")
            color = row["crop_color"]
            style_map = {"sugarcane": "#sugarcane_style", "wheat": "#wheat_style", "unclassified": "#unclassified_style"}
            etree.SubElement(placemark, f"{kml_ns}styleUrl").text = style_map.get(color, "#unclassified_style")
            poly_el = etree.SubElement(placemark, f"{kml_ns}Polygon")
            ob = etree.SubElement(poly_el, f"{kml_ns}outerBoundaryIs")
            linear = etree.SubElement(ob, f"{kml_ns}LinearRing")
            coords = [f"{x},{y},0" for x, y in poly.exterior.coords]
            etree.SubElement(linear, f"{kml_ns}coordinates").text = " ".join(coords)

    root = etree.Element(f"{kml_ns}kml", nsmap={None: "http://www.opengis.net/kml/2.2"})
    root.append(doc)
    return etree.tostring(root, pretty_print=True, xml_declaration=True, encoding="utf-8").decode("utf-8")


def run_crop_identification(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    crop_type: Optional[str],
    year_month: str,
) -> Dict[str, Any]:
    """
    Run crop identification for the given location.
    crop_type: 'sugarcane' | 'wheat' | None (all crops)
    Returns: {
        area_ha_plotwise, area_ha_pixelwise,  # single crop when crop_type set
        sugarcane: {...}, wheat: {...},       # when crop_type is None
        colored_map_geojson, colored_map_kml,
        error (if any)
    }
    """
    # Parse year_month (YYYY-MM) to date range
    year, month = int(year_month[:4]), int(year_month[5:7])
    end_date = datetime(year, month, calendar.monthrange(year, month)[1])
    start_date = end_date - timedelta(days=14)
    peak_end = end_date.strftime("%Y-%m-%d")
    peak_start = start_date.strftime("%Y-%m-%d")

    # Prefer field_boundaries (fields within village), fallback to village_boundaries
    gdf = get_field_boundaries_gdf(db, district, subdistrict, village)
    if gdf.empty:
        gdf = get_plot_boundaries_gdf(db, district, subdistrict, village)
        if not gdf.empty and "field_id" not in gdf.columns:
            gdf["field_id"] = gdf["plot_id"]
    if gdf.empty:
        return {
            "area_ha_plotwise": 0.0,
            "area_ha_pixelwise": 0.0,
            "colored_map_geojson": None,
            "colored_map_kml": None,
            "error": "No field or plot boundaries found",
        }

    client = Client.open(STAC_API)
    windows = {
        "peak": (peak_start, peak_end),
        "pre": (f"{year - 1}-11-15", f"{year - 1}-12-31"),
        "harvest": (f"{year}-03-15", f"{year}-04-15"),
        "summer": (f"{year}-05-01", f"{year}-06-15"),
    }

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {name: executor.submit(get_indices, client, gdf, start, end) for name, (start, end) in windows.items()}
        all_window_results = {name: fut.result() for name, fut in futures.items()}

    s_area, s_coords = run_detection(gdf, all_window_results, "sugarcane")
    w_area, w_coords = run_detection(gdf, all_window_results, "wheat")

    gdf_colored = _assign_plot_colors(gdf, s_coords, w_coords)

    # area_ha_plotwise for requested crop only
    plotwise_sugarcane = 0.0
    plotwise_wheat = 0.0
    for idx, row in gdf_colored.iterrows():
        gdf_metric = gpd.GeoDataFrame(geometry=[row.geometry], crs="EPSG:4326").to_crs(epsg=3857)
        ha = float(gdf_metric.geometry.area.iloc[0] / 10000)
        if row["crop_color"] == "sugarcane":
            plotwise_sugarcane += ha
        elif row["crop_color"] == "wheat":
            plotwise_wheat += ha

    def _classified_fields_list(gdf_colored: gpd.GeoDataFrame, ct: str) -> List[Dict]:
        """List of classified fields only: {field_id, plot_id, crop_type, area_ha}."""
        out = []
        for idx, row in gdf_colored.iterrows():
            if row["crop_color"] != ct:
                continue
            gdf_metric = gpd.GeoDataFrame(geometry=[row.geometry], crs="EPSG:4326").to_crs(epsg=3857)
            ha = float(gdf_metric.geometry.area.iloc[0] / 10000)
            out.append({
                "field_id": int(row.get("field_id", row.get("plot_id", idx))),
                "plot_id": int(row.get("plot_id", idx)),
                "crop_type": ct,
                "area_ha": round(ha, 4),
            })
        return out

    total_classified_area_ha = round(plotwise_sugarcane + plotwise_wheat, 4)
    combined_kml = _build_combined_kml(gdf_colored)

    if crop_type is None or crop_type == "all":
        s_fields = _classified_fields_list(gdf_colored, "sugarcane")
        w_fields = _classified_fields_list(gdf_colored, "wheat")
        return {
            "sugarcane": {
                "field_boundaries": _build_geojson_for_crop(gdf_colored, "sugarcane"),
                "field_boundaries_kml": _build_kml_for_crop(gdf_colored, "sugarcane"),
                "field_boundaries_count": len(s_fields),
                "fields": s_fields,
                "total_area_ha": round(plotwise_sugarcane, 4),
                "area_ha_pixelwise": round(s_area, 4),
            },
            "wheat": {
                "field_boundaries": _build_geojson_for_crop(gdf_colored, "wheat"),
                "field_boundaries_kml": _build_kml_for_crop(gdf_colored, "wheat"),
                "field_boundaries_count": len(w_fields),
                "fields": w_fields,
                "total_area_ha": round(plotwise_wheat, 4),
                "area_ha_pixelwise": round(w_area, 4),
            },
            "combined_classified_kml": combined_kml,
            "total_classified_area_ha": total_classified_area_ha,
        }
    area_plotwise = plotwise_sugarcane if crop_type == "sugarcane" else plotwise_wheat
    area_pixelwise = s_area if crop_type == "sugarcane" else w_area
    fields_list = _classified_fields_list(gdf_colored, crop_type)
    return {
        "field_boundaries": _build_geojson_for_crop(gdf_colored, crop_type),
        "field_boundaries_kml": _build_kml_for_crop(gdf_colored, crop_type),
        "field_boundaries_count": len(fields_list),
        "fields": fields_list,
        "total_area_ha": round(area_plotwise, 4),
        "area_ha_pixelwise": round(area_pixelwise, 4),
        "combined_classified_kml": combined_kml,
        "total_classified_area_ha": total_classified_area_ha,
    }


def run_crop_identification_pipeline(
    db: Session,
    district: str,
    subdistrict: str,
    village: str,
    year_month: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Pipeline: fetch field boundaries -> run satellite analysis -> write classified
    pixels to temp Excel/CSV -> classify fields (app 7 logic) -> delete temp file
    -> return result.

    Uses app 7 logic: if >= threshold pixels in a field, classify as that crop.
    Temporary Excel is auto-deleted after classified fields are obtained.
    """
    # Use current month if not provided
    if not year_month:
        now = datetime.utcnow()
        year_month = now.strftime("%Y-%m")

    year, month = int(year_month[:4]), int(year_month[5:7])
    end_date = datetime(year, month, calendar.monthrange(year, month)[1])
    start_date = end_date - timedelta(days=14)
    peak_end = end_date.strftime("%Y-%m-%d")
    peak_start = start_date.strftime("%Y-%m-%d")

    # Fetch field boundaries (prefer field_boundaries, fallback to village_boundaries)
    gdf = get_field_boundaries_gdf(db, district, subdistrict, village)
    if gdf.empty:
        gdf = get_plot_boundaries_gdf(db, district, subdistrict, village)
        if not gdf.empty and "field_id" not in gdf.columns:
            gdf["field_id"] = gdf["plot_id"]
    if gdf.empty:
        return {
            "error": "No field or plot boundaries found for the given district, subdistrict, and village",
        }

    client = Client.open(STAC_API)
    windows = {
        "peak": (peak_start, peak_end),
        "pre": (f"{year - 1}-11-15", f"{year - 1}-12-31"),
        "harvest": (f"{year}-03-15", f"{year}-04-15"),
        "summer": (f"{year}-05-01", f"{year}-06-15"),
    }

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            name: executor.submit(get_indices, client, gdf, start, end)
            for name, (start, end) in windows.items()
        }
        all_window_results = {name: fut.result() for name, fut in futures.items()}

    s_area, s_coords = run_detection(gdf, all_window_results, "sugarcane")
    w_area, w_coords = run_detection(gdf, all_window_results, "wheat")

    # Write classified pixels to temporary Excel (CSV - opens in Excel)
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".csv", prefix="classified_pixels_")
    try:
        df_pixels = pd.DataFrame(s_coords + w_coords)
        df_pixels.to_csv(tmp_path, index=False)
    except Exception:
        os.close(tmp_fd)
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    os.close(tmp_fd)

    try:
        # Classify fields (app 7 logic: threshold pixels per field)
        gdf_colored = _assign_plot_colors(gdf, s_coords, w_coords)

        def _classified_fields_list(ct: str) -> List[Dict]:
            out = []
            for idx, row in gdf_colored.iterrows():
                if row["crop_color"] != ct:
                    continue
                geom = row.geometry
                gdf_metric = gpd.GeoDataFrame(
                    geometry=[geom], crs="EPSG:4326"
                ).to_crs(epsg=3857)
                ha = float(gdf_metric.geometry.area.iloc[0] / 10000)
                field_boundary = geom.__geo_interface__ if geom is not None and not geom.is_empty else None
                out.append({
                    "field_id": int(row.get("field_id", row.get("plot_id", idx))),
                    "plot_id": int(row.get("plot_id", idx)),
                    "identified_crop_type": ct,
                    "field_area_ha": round(ha, 4),
                    "field_boundary": field_boundary,
                })
            return out

        s_fields = _classified_fields_list("sugarcane")
        w_fields = _classified_fields_list("wheat")
        total_sugarcane_ha = sum(f["field_area_ha"] for f in s_fields)
        total_wheat_ha = sum(f["field_area_ha"] for f in w_fields)

        village_name = (
            gdf["village_name"].iloc[0]
            if "village_name" in gdf.columns and len(gdf) > 0
            else village
        )

        result = {
            "village_name": village_name,
            "district": district.strip(),
            "subdistrict": subdistrict.strip(),
            "date": end_date.strftime("%Y-%m-%d"),
            "year_month": year_month,
            "sugarcane": {
                "total_area_ha": round(total_sugarcane_ha, 4),
                "area_ha_pixelwise": round(s_area, 4),
                "classified_field_ids": [f["field_id"] for f in s_fields],
                "fields": s_fields,
            },
            "wheat": {
                "total_area_ha": round(total_wheat_ha, 4),
                "area_ha_pixelwise": round(w_area, 4),
                "classified_field_ids": [f["field_id"] for f in w_fields],
                "fields": w_fields,
            },
            "total_classified_area_ha": round(total_sugarcane_ha + total_wheat_ha, 4),
        }
        return result
    finally:
        # Always delete temporary Excel (classified pixels) after processing
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass
