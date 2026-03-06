"""
Shared geometry and location helpers.
Reduces duplication across analysis and weather endpoints.
"""
from typing import Optional, Dict, Any, Tuple
from cachetools import TTLCache

from fastapi import HTTPException

# Centroid cache for weather endpoints (24h TTL)
CENTROID_CACHE = TTLCache(maxsize=500, ttl=86400)
from sqlalchemy.orm import Session
from sqlalchemy import text

# Lazy import ee to avoid load at module level (EE may not be initialized)
def _get_ee():
    import ee
    return ee


def get_geometry_for_analysis(
    db: Session,
    district: str,
    subdistrict: Optional[str] = None,
    village: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolve geometry from district/subdistrict/village.
    Returns: {row, geometry (ee.Geometry), plot_name, extra_list or None}
    Raises HTTPException on invalid combo or not found.
    """
    if not district:
        raise HTTPException(400, "District is required")

    if district and not subdistrict and not village:
        row = db.execute(
            text("""
                SELECT d.district_name,
                       ST_AsGeoJSON(d.geom)::json AS geometry
                FROM districts d
                WHERE LOWER(d.district_name) = LOWER(:district)
                LIMIT 1
            """),
            {"district": district},
        ).mappings().first()
        if not row:
            raise HTTPException(404, "District not found")
        subs = db.execute(
            text("""
                SELECT DISTINCT sub_dist FROM village
                WHERE LOWER(district) = LOWER(:district) ORDER BY sub_dist
            """),
            {"district": district},
        ).fetchall()
        extra_list = {"subdistricts": [s[0] for s in subs if s[0]]} if subs else None
        plot_name = row["district_name"]

    elif district and subdistrict and not village:
        row = db.execute(
            text("""
                SELECT v.sub_dist,
                       ST_AsGeoJSON(ST_Union(b.geom))::json AS geometry
                FROM village v
                JOIN village_boundaries b ON b.village_id = v.id
                WHERE LOWER(v.district) = LOWER(:district)
                  AND LOWER(v.sub_dist) = LOWER(:subdistrict)
                GROUP BY v.sub_dist
            """),
            {"district": district, "subdistrict": subdistrict},
        ).mappings().first()
        if not row:
            raise HTTPException(404, "Subdistrict not found")
        villages = db.execute(
            text("""
                SELECT village_name FROM village
                WHERE LOWER(district) = LOWER(:district)
                  AND LOWER(sub_dist) = LOWER(:subdistrict)
                ORDER BY village_name
            """),
            {"district": district, "subdistrict": subdistrict},
        ).fetchall()
        extra_list = {"villages": [v[0] for v in villages if v[0]]} if villages else None
        plot_name = row["sub_dist"]

    elif district and subdistrict and village:
        row = db.execute(
            text("""
                SELECT v.village_name,
                       ST_AsGeoJSON(b.geom)::json AS geometry
                FROM village v
                JOIN village_boundaries b ON b.village_id = v.id
                WHERE LOWER(v.district) = LOWER(:district)
                  AND LOWER(v.sub_dist) = LOWER(:subdistrict)
                  AND LOWER(v.village_name) = LOWER(:village)
                LIMIT 1
            """),
            {"district": district, "subdistrict": subdistrict, "village": village},
        ).mappings().first()
        if not row:
            raise HTTPException(404, "Village not found")
        extra_list = None
        plot_name = row["village_name"]

    else:
        raise HTTPException(400, "Invalid input combination (need district, or district+subdistrict, or district+subdistrict+village)")

    ee = _get_ee()
    geometry = ee.Geometry(row["geometry"])
    return {"row": row, "geometry": geometry, "plot_name": plot_name, "extra_list": extra_list}


def get_centroid_for_location(
    db: Session,
    district: str,
    subdistrict: Optional[str] = None,
    village: Optional[str] = None,
) -> Tuple[Dict[str, Any], str]:
    """
    Resolve centroid (lat, lon, name) for weather/external API calls.
    Returns: (row dict with lat, lon, name), level ("district"|"subdistrict"|"village")
    """
    if not district:
        raise HTTPException(400, "District is required")

    cache_key = f"{district.lower()}_{(subdistrict or '').lower()}_{(village or '').lower()}"
    if cache_key in CENTROID_CACHE:
        return CENTROID_CACHE[cache_key]

    if district and not subdistrict and not village:
        row = db.execute(
            text("""
                SELECT ST_Y(ST_Centroid(d.geom)) AS lat,
                       ST_X(ST_Centroid(d.geom)) AS lon,
                       d.district_name AS name
                FROM districts d
                WHERE LOWER(d.district_name) = LOWER(:district)
                LIMIT 1
            """),
            {"district": district},
        ).mappings().first()
        level = "district"

    elif district and subdistrict and not village:
        row = db.execute(
            text("""
                SELECT ST_Y(ST_Centroid(ST_Union(b.geom))) AS lat,
                       ST_X(ST_Centroid(ST_Union(b.geom))) AS lon,
                       :subdistrict AS name
                FROM village v
                JOIN village_boundaries b ON b.village_id = v.id
                WHERE LOWER(v.district) = LOWER(:district)
                  AND LOWER(v.sub_dist) = LOWER(:subdistrict)
                GROUP BY v.sub_dist
            """),
            {"district": district, "subdistrict": subdistrict},
        ).mappings().first()
        level = "subdistrict"

    elif district and subdistrict and village:
        row = db.execute(
            text("""
                SELECT ST_Y(ST_Centroid(b.geom)) AS lat,
                       ST_X(ST_Centroid(b.geom)) AS lon,
                       v.village_name AS name
                FROM village v
                JOIN village_boundaries b ON b.village_id = v.id
                WHERE LOWER(v.district) = LOWER(:district)
                  AND LOWER(v.sub_dist) = LOWER(:subdistrict)
                  AND LOWER(v.village_name) = LOWER(:village)
                LIMIT 1
            """),
            {"district": district, "subdistrict": subdistrict, "village": village},
        ).mappings().first()
        level = "village"

    else:
        raise HTTPException(400, "Invalid input combination")

    if not row:
        raise HTTPException(404, "Boundary not found")
    result = (row, level)
    CENTROID_CACHE[cache_key] = result
    return result
