"""
Predict-area: App 7 crop detection logic using field_boundaries from PostgreSQL.
NO KML - geometries fetched from DB. Cache in cropdata table.
"""
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any

import geopandas as gpd
from shapely.geometry import shape, Point
from sqlalchemy.orm import Session
from sqlalchemy import text

from crop_identification import (
    get_field_boundaries_gdf,
    fetch_band_optimized,
    get_indices,
    run_detection,
    _assign_plot_colors,
    PIXEL_AREA_HA,
    STAC_API,
)
from pystac_client import Client
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

COLOR_SUGARCANE = "#00FF00"
COLOR_WHEAT = "#FFA500"

_CROPDATA_TABLE_CREATED = False


def _ensure_cropdata_table(db: Session) -> None:
    """Create cropdata table if it does not exist."""
    global _CROPDATA_TABLE_CREATED
    if _CROPDATA_TABLE_CREATED:
        return
    try:
        db.execute(text("""
            CREATE TABLE IF NOT EXISTS cropdata (
                id BIGSERIAL PRIMARY KEY,
                district TEXT NOT NULL,
                subdistrict TEXT,
                village TEXT,
                month DATE NOT NULL,
                sugarcane_area_ha FLOAT,
                wheat_area_ha FLOAT,
                sugarcane_fields JSONB,
                wheat_fields JSONB,
                created_at TIMESTAMP DEFAULT NOW(),
                CONSTRAINT cropdata_unique_lookup UNIQUE (district, subdistrict, village, month)
            )
        """))
        db.commit()
        _CROPDATA_TABLE_CREATED = True
        try:
            db.execute(text("""
                CREATE INDEX IF NOT EXISTS idx_field_boundaries_geom
                ON field_boundaries USING GIST (geom)
            """))
            db.commit()
        except Exception:
            db.rollback()
    except Exception as e:
        db.rollback()
        logger.warning("Could not create cropdata table (may already exist): %s", e)


def _get_field_boundaries_filtered(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
) -> gpd.GeoDataFrame:
    """
    Fetch field boundaries from field_boundaries table.
    Filter by district (required), subdistrict (optional), village (optional).
    """
    return get_field_boundaries_gdf(db, district, subdistrict, village)


def get_identified_field_ids_from_result(
    result: Dict[str, Any],
    crop_name: Optional[str] = None,
) -> List[int]:
    """
    Extract field_id values from a /predict-area result (minimal or full).
    If crop_name is None, returns IDs from all crops; else only from that crop (e.g. 'sugarcane', 'wheat').
    """
    crops = (crop_name.lower(),) if crop_name and str(crop_name).strip() else ("sugarcane", "wheat")
    field_ids: List[int] = []
    for crop in crops:
        if crop not in ("sugarcane", "wheat"):
            continue
        boundaries = (result.get(crop) or {}).get("identified_field_boundaries") or {}
        for key, val in boundaries.items():
            if not isinstance(val, dict):
                continue
            fid = val.get("field_id")
            if fid is None and key.startswith("field_"):
                try:
                    fid = int(key.replace("field_", ""))
                except (ValueError, TypeError):
                    continue
            if fid is not None:
                field_ids.append(int(fid))
    return list(dict.fromkeys(field_ids))  # preserve order, dedupe


def get_plot_boundaries_by_ids(
    db: Session,
    field_ids: Optional[List[int]] = None,
    plot_ids: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Fetch boundaries from field_boundaries for given field_id and/or plot_id (id) list.
    Single indexed query — use after /predict-area?minimal=true to get only identified plot boundaries.
    Returns list of { plot_id, field_id, field_area_ha, boundaries (GeoJSON) }.
    """
    if not field_ids and not plot_ids:
        return []
    conditions = []
    params: Dict[str, Any] = {}
    if field_ids:
        conditions.append("f.field_id = ANY(:field_ids)")
        params["field_ids"] = list(field_ids)
    if plot_ids:
        conditions.append("f.id = ANY(:plot_ids)")
        params["plot_ids"] = list(plot_ids)
    where = " OR ".join(conditions)
    rows = db.execute(
        text(f"""
            SELECT f.id AS plot_id, f.field_id, f.area_ha, ST_AsGeoJSON(f.geom)::json AS geometry
            FROM field_boundaries f
            WHERE {where}
        """),
        params,
    ).mappings().fetchall()
    return [
        {
            "plot_id": int(r["plot_id"]),
            "field_id": int(r["field_id"]),
            "field_area_ha": round(float(r["area_ha"]), 4) if r["area_ha"] is not None else None,
            "boundaries": r["geometry"],
        }
        for r in rows
    ]


def _run_app7_detection(
    gdf: gpd.GeoDataFrame,
    date_str: str,
) -> Tuple[List[Dict], List[Dict], float, float]:
    """
    Run app 7 satellite + detection logic. No modifications to detection math.
    Returns (s_coords, w_coords, s_area, w_area).
    """
    client = Client.open(STAC_API)
    target_dt = datetime.strptime(date_str, "%Y-%m-%d")
    year = target_dt.year
    windows = {
        "peak": ((target_dt - timedelta(days=30)).strftime("%Y-%m-%d"), date_str),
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
    return s_coords, w_coords, s_area, w_area


def _build_field_boundaries_response(
    gdf_colored: gpd.GeoDataFrame,
    crop_type: str,
) -> List[Dict[str, Any]]:
    """Build identified field boundaries for a crop type."""
    color = COLOR_SUGARCANE if crop_type == "sugarcane" else COLOR_WHEAT
    fields = []
    for idx, row in gdf_colored.iterrows():
        if row["crop_color"] != crop_type:
            continue
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        gdf_metric = gpd.GeoDataFrame(geometry=[geom], crs="EPSG:4326").to_crs(epsg=3857)
        ha = float(gdf_metric.geometry.area.iloc[0] / 10000)
        field_id = int(row.get("field_id", row.get("plot_id", idx)))
        boundaries = geom.__geo_interface__ if geom else None
        fields.append({
            "field_id": field_id,
            "boundaries": boundaries,
            "field_area_ha": round(ha, 4),
        })
    return fields


def _build_response(
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    month: str,
    gdf_colored: gpd.GeoDataFrame,
    s_coords: List[Dict],
    w_coords: List[Dict],
    s_area: float,
    w_area: float,
    minimal: bool = False,
) -> Dict[str, Any]:
    """Build response. minimal=True excludes geometries for Swagger-friendly small payloads."""
    s_fields = _build_field_boundaries_response(gdf_colored, "sugarcane")
    w_fields = _build_field_boundaries_response(gdf_colored, "wheat")

    sugarcane_area_ha = sum(f["field_area_ha"] for f in s_fields)
    wheat_area_ha = sum(f["field_area_ha"] for f in w_fields)

    if minimal:
        s_boundaries = {f"field_{f['field_id']}": {"field_id": f["field_id"], "field_area_ha": f["field_area_ha"]} for f in s_fields}
        w_boundaries = {f"field_{f['field_id']}": {"field_id": f["field_id"], "field_area_ha": f["field_area_ha"]} for f in w_fields}
        geojson = {"type": "FeatureCollection", "features": [], "note": "Use minimal=false for full geometries"}
    else:
        s_boundaries = {f"field_{f['field_id']}": {"boundaries": f["boundaries"], "field_area_ha": f["field_area_ha"]} for f in s_fields}
        w_boundaries = {f"field_{f['field_id']}": {"boundaries": f["boundaries"], "field_area_ha": f["field_area_ha"]} for f in w_fields}
        features = []
        for f in s_fields:
            if f.get("boundaries"):
                features.append({
                    "type": "Feature",
                    "geometry": f["boundaries"],
                    "properties": {"field_id": f["field_id"], "crop": "sugarcane", "color": COLOR_SUGARCANE, "field_area_ha": f["field_area_ha"]},
                })
        for f in w_fields:
            if f.get("boundaries"):
                features.append({
                    "type": "Feature",
                    "geometry": f["boundaries"],
                    "properties": {"field_id": f["field_id"], "crop": "wheat", "color": COLOR_WHEAT, "field_area_ha": f["field_area_ha"]},
                })
        geojson = {"type": "FeatureCollection", "features": features}

    # Include only crop types that have identified fields; omit empty/unclassified
    result = {
        "district": district.strip(),
        "subdistrict": (subdistrict or "").strip(),
        "village": (village or "").strip(),
        "month": month,
        "field_boundaries_geojson": geojson,
    }
    if s_fields:
        result["sugarcane"] = {
            "crop_name": "sugarcane",
            "crop_area_ha": round(sugarcane_area_ha, 4),
            "color": COLOR_SUGARCANE,
            "identified_field_boundaries": s_boundaries,
        }
    if w_fields:
        result["wheat"] = {
            "crop_name": "wheat",
            "crop_area_ha": round(wheat_area_ha, 4),
            "color": COLOR_WHEAT,
            "identified_field_boundaries": w_boundaries,
        }
    return result


def _normalize_cache_key(district: str, subdistrict: Optional[str], village: Optional[str]):
    """Normalize to canonical form for cache lookup/save consistency."""
    d = (district or "").strip()
    s = (subdistrict or "").strip()
    v = (village or "").strip()
    return d, s, v


def get_cached_result(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    month_date,
) -> Optional[Dict]:
    """Check cropdata cache. Return stored result if exists."""
    d_norm, s_norm, v_norm = _normalize_cache_key(district, subdistrict, village)
    row = db.execute(
        text("""
            SELECT district, subdistrict, village, month,
                   sugarcane_area_ha, wheat_area_ha,
                   sugarcane_fields, wheat_fields
            FROM cropdata
            WHERE LOWER(TRIM(district)) = LOWER(TRIM(:district))
              AND LOWER(TRIM(COALESCE(subdistrict, ''))) = LOWER(TRIM(:subdistrict))
              AND LOWER(TRIM(COALESCE(village, ''))) = LOWER(TRIM(:village))
              AND month = :month
            LIMIT 1
        """),
        {
            "district": d_norm,
            "subdistrict": s_norm or "",
            "village": v_norm or "",
            "month": month_date,
        },
    ).mappings().first()

    if not row:
        logger.debug(
            "Cache MISS: district=%r subdistrict=%r village=%r month=%s",
            d_norm, s_norm, v_norm, month_date,
        )
        return None
    logger.info(
        "Cache HIT: district=%r subdistrict=%r village=%r month=%s",
        d_norm, s_norm, v_norm, month_date,
    )

    s_sub = row["subdistrict"] or ""
    v_sub = row["village"] or ""
    month_str = row["month"].strftime("%Y-%m") if hasattr(row["month"], "strftime") else str(row["month"])[:7]

    s_fields_raw = row["sugarcane_fields"] or {}
    w_fields_raw = row["wheat_fields"] or {}
    s_fields = s_fields_raw if isinstance(s_fields_raw, dict) else {}
    w_fields = w_fields_raw if isinstance(w_fields_raw, dict) else {}

    # Rebuild GeoJSON FeatureCollection from stored fields
    features = []
    for key, val in s_fields.items():
        if isinstance(val, dict) and val.get("boundaries"):
            fid = val.get("field_id")
            if fid is None and key.startswith("field_"):
                try:
                    fid = int(key.replace("field_", ""))
                except (ValueError, TypeError):
                    fid = key
            features.append({
                "type": "Feature",
                "geometry": val["boundaries"],
                "properties": {"field_id": fid, "crop": "sugarcane", "color": COLOR_SUGARCANE, "field_area_ha": val.get("field_area_ha", 0)},
            })
    for key, val in w_fields.items():
        if isinstance(val, dict) and val.get("boundaries"):
            fid = val.get("field_id")
            if fid is None and key.startswith("field_"):
                try:
                    fid = int(key.replace("field_", ""))
                except (ValueError, TypeError):
                    fid = key
            features.append({
                "type": "Feature",
                "geometry": val["boundaries"],
                "properties": {"field_id": fid, "crop": "wheat", "color": COLOR_WHEAT, "field_area_ha": val.get("field_area_ha", 0)},
            })

    # Include only crop types that have identified fields
    cached = {
        "district": row["district"],
        "subdistrict": s_sub,
        "village": v_sub,
        "month": month_str,
        "field_boundaries_geojson": {"type": "FeatureCollection", "features": features},
    }
    if s_fields:
        cached["sugarcane"] = {
            "crop_name": "sugarcane",
            "crop_area_ha": round(float(row["sugarcane_area_ha"] or 0), 4),
            "color": COLOR_SUGARCANE,
            "identified_field_boundaries": s_fields,
        }
    if w_fields:
        cached["wheat"] = {
            "crop_name": "wheat",
            "crop_area_ha": round(float(row["wheat_area_ha"] or 0), 4),
            "color": COLOR_WHEAT,
            "identified_field_boundaries": w_fields,
        }
    return cached


def _json_serializer(obj):
    """Convert numpy/types to native Python for JSON serialization."""
    import numpy as np
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_to_cache(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    month_date,
    result: Dict,
):
    """Upsert result into cropdata table. Store '' for null subdistrict/village."""
    import json
    s = result.get("sugarcane", {})
    w = result.get("wheat", {})
    d_norm, s_norm, v_norm = _normalize_cache_key(district, subdistrict, village)
    sub_val = s_norm if s_norm else ""
    vil_val = v_norm if v_norm else ""
    try:
        s_fields = s.get("identified_field_boundaries", {}) or {}
        w_fields = w.get("identified_field_boundaries", {}) or {}
        s_json = json.dumps(s_fields, default=_json_serializer)
        w_json = json.dumps(w_fields, default=_json_serializer)
    except (TypeError, ValueError) as e:
        logger.warning("JSON serialization failed for cache save: %s", e)
        return
    db.execute(
        text("""
            INSERT INTO cropdata (district, subdistrict, village, month,
                                 sugarcane_area_ha, wheat_area_ha,
                                 sugarcane_fields, wheat_fields)
            VALUES (:district, :subdistrict, :village, :month,
                    :sugarcane_area_ha, :wheat_area_ha,
                    CAST(:sugarcane_fields AS jsonb), CAST(:wheat_fields AS jsonb))
            ON CONFLICT (district, subdistrict, village, month)
            DO UPDATE SET
                sugarcane_area_ha = EXCLUDED.sugarcane_area_ha,
                wheat_area_ha = EXCLUDED.wheat_area_ha,
                sugarcane_fields = EXCLUDED.sugarcane_fields,
                wheat_fields = EXCLUDED.wheat_fields,
                created_at = NOW()
        """),
        {
            "district": d_norm,
            "subdistrict": sub_val,
            "village": vil_val,
            "month": month_date,
            "sugarcane_area_ha": float(s.get("crop_area_ha", 0) or 0),
            "wheat_area_ha": float(w.get("crop_area_ha", 0) or 0),
            "sugarcane_fields": s_json,
            "wheat_fields": w_json,
        },
    )
    db.commit()
    logger.info(
        "Cache SAVED: district=%r subdistrict=%r village=%r month=%s",
        d_norm, sub_val, vil_val, month_date,
    )


def _strip_geometries_for_minimal(full_result: Dict) -> Dict:
    """Return a lightweight copy without boundary geometries (for Swagger/fast display)."""
    import copy
    out = copy.deepcopy(full_result)
    for crop in ("sugarcane", "wheat"):
        if crop in out and "identified_field_boundaries" in out[crop]:
            stripped = {}
            for k, v in out[crop]["identified_field_boundaries"].items():
                if isinstance(v, dict):
                    fid = v.get("field_id")
                    if fid is None and k.startswith("field_"):
                        try:
                            fid = int(k.replace("field_", ""))
                        except (ValueError, TypeError):
                            fid = k
                    stripped[k] = {"field_id": fid, "field_area_ha": v.get("field_area_ha")}
                else:
                    stripped[k] = v
            out[crop] = {**out[crop], "identified_field_boundaries": stripped}
    out["field_boundaries_geojson"] = {"type": "FeatureCollection", "features": [], "note": "Use minimal=false for full geometries"}
    return out


def run_predict_area(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    month: Optional[str],
    minimal: bool = False,
) -> Dict[str, Any]:
    """
    Main entry: Check cache, else fetch fields, run app 7 detection, cache, return.
    month format: YYYY-MM (defaults to current month if not provided)
    """
    if not district or not district.strip():
        raise ValueError("district is required")

    if not month:
        month = datetime.utcnow().strftime("%Y-%m")

    # Convert month to date (first of month)
    try:
        parts = month.strip().split("-")
        if len(parts) != 2:
            raise ValueError("month must be YYYY-MM")
        year, mon = int(parts[0]), int(parts[1])
        if mon < 1 or mon > 12:
            raise ValueError("month must be 01-12")
        month_date = datetime(year, mon, 1).date()
    except (ValueError, IndexError) as e:
        raise ValueError(f"Invalid month format: {month}. Use YYYY-MM") from e

    date_str = month_date.strftime("%Y-%m-%d")

    # 0. Ensure cropdata table exists
    _ensure_cropdata_table(db)

    # 1. Check cache
    cached = get_cached_result(db, district, subdistrict, village, month_date)
    if cached is not None:
        return _strip_geometries_for_minimal(cached) if minimal else cached

    # 2. Fetch field boundaries from DB
    gdf = _get_field_boundaries_filtered(db, district, subdistrict, village)
    if gdf.empty:
        raise ValueError(
            f"No field boundaries found for district={district}, subdistrict={subdistrict or 'any'}, village={village or 'any'}"
        )

    # 3. Run app 7 detection (same logic, no changes)
    s_coords, w_coords, s_area, w_area = _run_app7_detection(gdf, date_str)

    # 4. Classify each field (threshold 5 or 8)
    gdf_colored = _assign_plot_colors(gdf, s_coords, w_coords)

    # 5. Build response (always full for cache, then optionally strip for response)
    result = _build_response(
        district, subdistrict, village, month,
        gdf_colored, s_coords, w_coords, s_area, w_area,
        minimal=False,
    )

    # 6. Save to cache (full result)
    try:
        save_to_cache(db, district, subdistrict, village, month_date, result)
    except Exception as e:
        logger.warning("Failed to save to cropdata cache: %s", e, exc_info=True)
        try:
            db.rollback()
        except Exception:
            pass

    return _strip_geometries_for_minimal(result) if minimal else result
