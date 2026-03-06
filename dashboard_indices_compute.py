"""
Compute remote sensing indices over AOI using Google Earth Engine.
Returns mean value per period for storage in dashboard.
"""
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

import ee


def _filter_date_end(end: date) -> date:
    """GEE filterDate uses exclusive end; use end+1 to include the end date."""
    return end + timedelta(days=1)


def compute_optical_indices(img: ee.Image, geometry: ee.Geometry, scale: int = 20) -> Dict[str, Optional[float]]:
    """
    Compute optical indices from Sentinel-2 compatible image (bands B2-B12, B8A).
    Returns dict of index_name -> mean value over geometry.
    """
    B2 = img.select("B2")  # Blue
    B3 = img.select("B3")  # Green
    B4 = img.select("B4")  # Red
    B5 = img.select("B5")  # Red Edge 1
    B8 = img.select("B8")  # NIR
    B8A = img.select("B8A")  # Red Edge 4
    B11 = img.select("B11")  # SWIR1
    B12 = img.select("B12")  # SWIR2
    eps = 1e-6

    indices = {}
    band_list = []

    def _add(name: str, expr: ee.Image):
        band_list.append(expr.rename(name))

    # NDVI
    _add("ndvi", B8.subtract(B4).divide(B8.add(B4).add(eps)))
    # EVI
    _add("evi", B8.subtract(B4).multiply(2.5).divide(B8.add(B4.multiply(6)).subtract(B2.multiply(7.5)).add(1).add(eps)))
    # EVI2
    _add("evi2", B8.subtract(B4).multiply(2.5).divide(B8.add(B4).add(1).add(eps)))
    # GNDVI
    _add("gndvi", B8.subtract(B3).divide(B8.add(B3).add(eps)))
    # NDRE
    _add("ndre", B8.subtract(B5).divide(B8.add(B5).add(eps)))
    # NDWI McFeeters
    _add("ndwi_mcfeeters", B3.subtract(B8).divide(B3.add(B8).add(eps)))
    # NDWI Gao
    _add("ndwi_gao", B8.subtract(B11).divide(B8.add(B11).add(eps)))
    # NDMI
    _add("ndmi", B8.subtract(B11).divide(B8.add(B11).add(eps)))
    # RVI optical
    _add("rvi_optical", B8.divide(B4.add(eps)))
    # NDBI
    _add("ndbi", B11.subtract(B8).divide(B11.add(B8).add(eps)))
    # BSI
    _add("bsi", B11.add(B4).subtract(B8.add(B2)).divide(B11.add(B4).add(B8).add(B2).add(eps)))
    # SAVI (L=0.5)
    _add("savi", B8.subtract(B4).divide(B8.add(B4).add(0.5)).multiply(1.5))
    # OSAVI
    _add("osavi", B8.subtract(B4).divide(B8.add(B4).add(0.16)))

    combined = ee.Image.cat(band_list)
    stats = combined.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=geometry,
        scale=scale,
        bestEffort=True,
        maxPixels=1e13,
    )
    info = stats.getInfo() or {}
    result = {}
    for name in ["ndvi", "evi", "evi2", "gndvi", "ndre", "ndwi_mcfeeters", "ndwi_gao", "ndmi",
                 "rvi_optical", "ndbi", "bsi", "savi", "osavi"]:
        val = info.get(name)
        result[name] = float(val) if val is not None else None
    return result


def compute_sar_indices(img: ee.Image, geometry: ee.Geometry, scale: int = 20) -> Dict[str, Optional[float]]:
    """Compute SAR indices from Sentinel-1 (VV, VH)."""
    VV = img.select("VV")
    VH = img.select("VH")
    eps = 1e-6

    rvi = VH.multiply(4).divide(VV.add(VH).add(eps))
    vhvv = VH.divide(VV.add(eps))

    combined = ee.Image.cat([rvi.rename("rvi_radar"), vhvv.rename("vh_vv_ratio")])
    stats = combined.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=geometry,
        scale=scale,
        bestEffort=True,
        maxPixels=1e13,
    )
    info = stats.getInfo() or {}
    return {
        "rvi_radar": float(info["rvi_radar"]) if info.get("rvi_radar") is not None else None,
        "vh_vv_ratio": float(info["vh_vv_ratio"]) if info.get("vh_vv_ratio") is not None else None,
    }


def compute_lst(img: ee.Image, geometry: ee.Geometry, scale: int = 100) -> Optional[float]:
    """Compute mean LST (Land Surface Temperature) in °C from LST image."""
    try:
        bands = img.bandNames().getInfo()
        lst_band = img.select("LST_C") if "LST_C" in bands else img.select(0)
        name = lst_band.bandNames().getInfo()[0]
        stats = lst_band.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=geometry,
            scale=scale,
            bestEffort=True,
            maxPixels=1e13,
        )
        info = stats.getInfo() or {}
        val = info.get(name)
        return float(val) if val is not None else None
    except Exception:
        return None


def fetch_s2_composite(geometry: ee.Geometry, start: date, end: date) -> Optional[ee.Image]:
    """Fetch Sentinel-2 median composite for date range."""
    start_str = start.isoformat()
    end_str = _filter_date_end(end).isoformat()
    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(geometry)
        .filterDate(start_str, end_str)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
    )
    n = col.size().getInfo()
    if n == 0:
        return None
    return col.median().clip(geometry)


def fetch_s1_composite(geometry: ee.Geometry, start: date, end: date) -> Optional[ee.Image]:
    """Fetch Sentinel-1 median composite for date range."""
    start_str = start.isoformat()
    end_str = _filter_date_end(end).isoformat()
    col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geometry)
        .filterDate(start_str, end_str)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .select(["VV", "VH"])
    )
    n = col.size().getInfo()
    if n == 0:
        return None
    return col.median().clip(geometry)


def fetch_landsat_lst(geometry: ee.Geometry, start: date, end: date) -> Optional[ee.Image]:
    """Fetch Landsat 8/9 LST for date range."""
    start_str = start.isoformat()
    end_str = _filter_date_end(end).isoformat()
    col = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
        .filterBounds(geometry)
        .filterDate(start_str, end_str)
    )
    n = col.size().getInfo()
    if n == 0:
        return None
    # Landsat C02 T1_L2 has ST_B10 - need to convert to LST. For simplicity use NASA USGS LST if available
    # USGS uses different collection. Use ECOSTRESS or MODIS LST as fallback
    try:
        modis = (
            ee.ImageCollection("MODIS/061/MOD11A2")
            .filterBounds(geometry)
            .filterDate(start_str, _filter_date_end(end).isoformat())
        )
        if modis.size().getInfo() > 0:
            img = modis.select("LST_Day_1km").median()
            # MODIS LST is 0.02 * DN - 273.15 for Kelvin to C
            lst = img.multiply(0.02).subtract(273.15).rename("LST_C")
            return lst.clip(geometry)
    except Exception:
        pass
    return None
