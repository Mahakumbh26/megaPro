"""
KML-based crop prediction (Sugarcane & Wheat) - implements app 7 logic.
Upload KML with polygons → run Sentinel-2 satellite analysis → return areas, CSV, styled KML.
"""
import os
import re
import uuid
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import geopandas as gpd
from lxml import etree
from pystac_client import Client
from shapely.geometry import Polygon, Point, mapping

from crop_identification import (
    fetch_band_optimized,
    get_indices,
    run_detection,
    PIXEL_AREA_HA,
    STAC_API,
)

# Env settings for rasterio (same as crop_identification)
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("GDAL_HTTP_MULTIPLEX", "YES")
os.environ.setdefault("GDAL_HTTP_VERSION", "2")
os.environ.setdefault("VSI_CACHE", "TRUE")

DOWNLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Downloads")
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

logger = logging.getLogger(__name__)

# Latest results for /download_coordinates and /download_kml
latest_results: Dict[str, Any] = {"coords": [], "timestamp": None, "processed_kml": None}


def extract_coords(txt: str) -> Optional[List[Tuple[float, float]]]:
    """Extract coordinate pairs from KML coordinates text."""
    if not txt or not txt.strip():
        return None
    nums = list(
        map(float, re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?", txt))
    )
    if len(nums) < 4:
        return None
    commas = txt.count(",")
    step = 3 if commas >= (len(nums) * 0.6) else 2
    pts = []
    for i in range(0, len(nums) - (step - 1), step):
        pts.append((nums[i], nums[i + 1]))
    if not pts:
        return None
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    return pts if len(pts) >= 4 else None


def parse_kml(path: str) -> List[Polygon]:
    """Parse KML file and extract polygon geometries."""
    logger.info("Parsing KML: %s", path)
    geoms = []
    parser = etree.XMLParser(recover=True, remove_blank_text=True)
    tree = etree.parse(path, parser=parser)
    coords_elements = tree.xpath("//*[local-name()='coordinates']")
    for c in coords_elements:
        raw_text = "".join(c.itertext()).strip()
        if not raw_text:
            continue
        shell = extract_coords(raw_text)
        if shell:
            poly = Polygon(shell)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.is_empty:
                geoms.append(poly)
    logger.info("Extracted %d valid geometries from KML", len(geoms))
    return geoms


def process_combined_analysis(kml_path: str, date: str) -> Dict[str, Any]:
    """
    Run sugarcane and wheat detection on KML polygons.
    Returns: {sugarcane: {area, coords}, wheat: {area, coords}, csv_name}
    """
    geoms = parse_kml(kml_path)
    if not geoms:
        raise RuntimeError("Invalid KML: no valid geometries found")

    gdf = gpd.GeoDataFrame(geometry=geoms, crs="EPSG:4326")
    client = Client.open(STAC_API)
    target_dt = datetime.strptime(date, "%Y-%m-%d")
    year = target_dt.year

    windows = {
        "peak": (
            (target_dt - timedelta(days=30)).strftime("%Y-%m-%d"),
            date,
        ),
        "pre": (f"{year - 1}-11-15", f"{year - 1}-12-31"),
        "harvest": (f"{year}-03-15", f"{year}-04-15"),
        "summer": (f"{year}-05-01", f"{year}-06-15"),
    }

    logger.info("Executing satellite data retrieval for both crops...")
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            name: executor.submit(get_indices, client, gdf, start, end)
            for name, (start, end) in windows.items()
        }
        all_window_results = {name: fut.result() for name, fut in futures.items()}

    s_area, s_coords = run_detection(gdf, all_window_results, "sugarcane")
    w_area, w_coords = run_detection(gdf, all_window_results, "wheat")

    csv_name = f"combined_analysis_{uuid.uuid4().hex[:6]}.csv"
    df = pd.DataFrame(s_coords + w_coords)
    df.to_csv(os.path.join(DOWNLOAD_DIR, csv_name), index=False)

    return {
        "sugarcane": {"area": s_area, "coords": s_coords},
        "wheat": {"area": w_area, "coords": w_coords},
        "csv_name": csv_name,
    }


def create_styled_kml(
    kml_content: bytes,
    res: Dict[str, Any],
) -> Tuple[str, float, float, float]:
    """
    Modify input KML with sugarcane/wheat/unclassified styles per placemark.
    Returns: (output_filename, sugarcane_poly_area, wheat_poly_area, total_poly_area)
    """
    parser = etree.XMLParser(remove_blank_text=True)
    tree = etree.fromstring(kml_content, parser)
    kml_uri = tree.nsmap.get(None, "http://www.opengis.net/kml/2.2")
    ns, kml_ns = {"k": kml_uri}, f"{{{kml_uri}}}"

    doc = (
        tree.xpath("//k:Document", namespaces=ns)[0]
        if tree.xpath("//k:Document", namespaces=ns)
        else tree
    )

    def create_style(style_id: str, color_hex: str):
        style = etree.Element(f"{kml_ns}Style", id=style_id)
        poly = etree.SubElement(style, f"{kml_ns}PolyStyle")
        etree.SubElement(poly, f"{kml_ns}color").text = color_hex
        etree.SubElement(poly, f"{kml_ns}colorMode").text = "normal"
        etree.SubElement(poly, f"{kml_ns}fill").text = "1"
        etree.SubElement(poly, f"{kml_ns}outline").text = "1"
        line = etree.SubElement(style, f"{kml_ns}LineStyle")
        etree.SubElement(line, f"{kml_ns}color").text = "ff000000"
        etree.SubElement(line, f"{kml_ns}width").text = "1"
        return style

    doc.insert(0, create_style("sugarcane_green", "7f00ff00"))
    doc.insert(0, create_style("wheat_red", "7f0000ff"))
    doc.insert(0, create_style("field_opaque", "33ffffff"))

    s_gdf = gpd.GeoDataFrame(
        geometry=[Point(c["Longitude"], c["Latitude"]) for c in res["sugarcane"]["coords"]],
        crs="EPSG:4326",
    )
    w_gdf = gpd.GeoDataFrame(
        geometry=[Point(c["Longitude"], c["Latitude"]) for c in res["wheat"]["coords"]],
        crs="EPSG:4326",
    )

    s_sindex = s_gdf.sindex if not s_gdf.empty else None
    w_sindex = w_gdf.sindex if not w_gdf.empty else None

    sugarcane_poly_area = wheat_poly_area = total_poly_area = 0.0
    placemarks = tree.xpath("//k:Placemark", namespaces=ns)

    for placemark in placemarks:
        coords_node = placemark.xpath(".//k:coordinates", namespaces=ns)
        if not coords_node:
            continue
        pts = extract_coords("".join(coords_node[0].itertext()).strip())
        if not pts:
            continue

        p_geom = Polygon(pts)
        if not p_geom.is_valid:
            p_geom = p_geom.buffer(0)
        poly_gdf_metric = gpd.GeoDataFrame(
            geometry=[p_geom], crs="EPSG:4326"
        ).to_crs(epsg=3857)
        ha = poly_gdf_metric.geometry.area.iloc[0] / 10000

        s_count = (
            len(list(s_sindex.intersection(p_geom.bounds)))
            if s_sindex
            else 0
        )
        w_count = (
            len(list(w_sindex.intersection(p_geom.bounds)))
            if w_sindex
            else 0
        )

        for old_style in placemark.xpath("k:styleUrl", namespaces=ns):
            placemark.remove(old_style)

        style_url_node = etree.SubElement(placemark, f"{kml_ns}styleUrl")
        threshold = 5 if ha < 0.1 else 8

        if s_count > w_count and s_count >= threshold:
            style_url_node.text = "#sugarcane_green"
            sugarcane_poly_area += ha
            total_poly_area += ha
        elif w_count >= s_count and w_count >= threshold:
            style_url_node.text = "#wheat_red"
            wheat_poly_area += ha
            total_poly_area += ha
        else:
            style_url_node.text = "#field_opaque"

    out_name = f"combined_{uuid.uuid4().hex[:6]}.kml"
    out_path = os.path.join(DOWNLOAD_DIR, out_name)
    with open(out_path, "wb") as f:
        f.write(
            etree.tostring(
                tree, pretty_print=True, xml_declaration=True, encoding="utf-8"
            )
        )

    return out_name, sugarcane_poly_area, wheat_poly_area, total_poly_area
