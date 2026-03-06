# =========================
# Standard Library
# =========================
from contextlib import asynccontextmanager
from datetime import datetime, date, timedelta
from typing import Any, Dict, List, Optional, Tuple
from io import BytesIO
from pathlib import Path
import os
import math
import json
import zipfile
import tempfile
import asyncio
import calendar
import random
from zoneinfo import ZoneInfo
# =========================
# Third-Party Libraries
# =========================
import ee
import uvicorn
import glob
import xarray as xr
import httpx
import requests
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
from PIL import Image
from cachetools import TTLCache
from shapely.geometry import shape,Point
from sklearn.cluster import KMeans
from matplotlib.colors import Normalize
from dotenv import load_dotenv

# =========================
# FastAPI
# =========================
from fastapi import (
    FastAPI,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Body,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse
)

# =========================
# Prometheus Metrics
# =========================
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
import time

# =========================
# SQLAlchemy
# =========================
from sqlalchemy.orm import Session
from sqlalchemy import text

# =========================
# Application Imports
# =========================
from db import get_db, engine
from models import (
    Village,
    VillageBoundary,
    Base,
    ApiResponsePestDetection,
    ApiResponseGrowth,
    ApiResponseWaterUptake,
    ApiResponseSoilMoisture,
    ApiResponseCanopyHeight,
    ApiResponseWeatherDaily,
    ApiResponseWeatherWind,
)
from pydantic import BaseModel
from api_response_storage import (
    save_pest_detection,
    save_growth,
    save_water_uptake,
    save_soil_moisture,
    save_canopy_height,
    save_weather_daily,
    save_weather_wind,
    save_predict_area,
    get_stored_predict_area,
    get_stored_predict_area_boundaries,
    save_predict_area_boundaries,
    get_latest_stored_pest_detection,
    get_latest_stored_growth,
    get_latest_stored_water_uptake,
    get_latest_stored_soil_moisture,
    get_latest_stored_canopy_height,
)
from geometry_helpers import get_geometry_for_analysis, get_centroid_for_location, CENTROID_CACHE
from index_timeseries_service import (
    get_period_dates,
    store_index_timeseries,
    get_all_stored_indices,
    ensure_index_timeseries_table,
    FREQUENCY_CONFIG,
)
from dashboard_indices_compute import (
    compute_optical_indices,
    compute_sar_indices,
    compute_lst,
    fetch_s2_composite,
    fetch_s1_composite,
    fetch_landsat_lst,
)
from predict_area import (
    run_predict_area,
    get_plot_boundaries_by_ids,
    get_identified_field_ids_from_result,
)


manual_geometry: dict | None = Body(
    None,
    description="Optional GeoJSON Polygon. Send only if user draws."
)

# -----------------------------
# CONFIG
# -----------------------------
BASE_DIR = Path(__file__).parent

# REMOVED: palus_villages_farms.geojson loading (154MB file caused slow startup).
# /PalusVillages and /farms/{village_name} now use database.

EE_INITIALIZED = False

def check_ee_initialized():
    """Check if Earth Engine is initialized, raise HTTPException if not."""
    if not EE_INITIALIZED:
        raise HTTPException(
            status_code=503,
            detail="Earth Engine is not initialized. Please configure Google Earth Engine authentication. See GEE_AUTHENTICATION_SETUP.md"
        )

# ============================================
# EARTH ENGINE INIT
# ============================================
try:
    import base64
    import json
    import tempfile
    
    # Check if service account credentials are provided (for Railway/production)
    service_account_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    gee_credentials_json = os.getenv("GOOGLE_APPLICATION_CREDENTIALS_JSON")  # Base64 encoded
    gee_project = os.getenv("GEE_PROJECT_ID", "vast-torus-479210-u3")
    
    credentials_loaded = False
    
    # Option 1: Base64 encoded JSON from environment variable (Railway)
    if gee_credentials_json:
        try:
            # Decode base64 to JSON string
            json_str = base64.b64decode(gee_credentials_json).decode('utf-8')
            creds_data = json.loads(json_str)
            
            # Use key_data parameter (JSON string) instead of key_file
            credentials = ee.ServiceAccountCredentials(
                email=creds_data.get('client_email'),
                key_data=json_str
            )
            ee.Initialize(credentials, project=gee_project)
            print("Earth Engine initialized with service account (from base64 env var)")
            credentials_loaded = True
        except Exception as b64_error:
            print(f"Failed to load credentials from base64: {str(b64_error)[:100]}")
    
    # Option 2: File path (if base64 didn't work)
    if not credentials_loaded and service_account_path and os.path.exists(service_account_path):
        try:
            credentials = ee.ServiceAccountCredentials(
                email=None,  # Will be read from JSON file
                key_file=service_account_path
            )
            ee.Initialize(credentials, project=gee_project)
            print("Earth Engine initialized with service account (from file path)")
            credentials_loaded = True
        except Exception as file_error:
            print(f"Failed to load credentials from file: {str(file_error)[:100]}")
    
    # Option 3: Default authentication (local development)
    if not credentials_loaded:
        try:
            ee.Initialize(project=gee_project)
            print("Earth Engine initialized with default credentials")
            credentials_loaded = True
        except Exception as auth_error:
            # If default auth fails, try to authenticate
            print(f"Earth Engine default auth failed: {str(auth_error)[:100]}")
            print("Attempting authentication...")
            try:
                ee.Authenticate()
                ee.Initialize(project=gee_project)
                print("Earth Engine authenticated and initialized")
                credentials_loaded = True
            except Exception as e:
                print(f"Earth Engine initialization warning: {str(e)[:100]}")
                print("Some Earth Engine features may not work")
    
    # Update EE_INITIALIZED status after initialization attempt
    if credentials_loaded:
        try:
            # Quick check if EE is actually working
            ee.Number(1).getInfo()
            EE_INITIALIZED = True
            print("Earth Engine is initialized and ready")
        except Exception:
            EE_INITIALIZED = False
            print("Earth Engine initialization completed but verification failed")
    else:
        EE_INITIALIZED = False
        print("Earth Engine is NOT initialized - endpoints using EE will fail")
                
except Exception as e:
    print(f"Earth Engine initialization warning: {str(e)[:100]}")
    print("Some Earth Engine features may not work")
    EE_INITIALIZED = False

# ============================================
# LIFESPAN (startup / shutdown for non-sleeping Railway)
# ============================================
_APP_START_TIME: Optional[datetime] = None

# Keep-alive interval: 5 minutes (under Railway's ~10 min inactivity threshold)
_KEEP_ALIVE_INTERVAL_SEC = 300


def _db_ping():
    """Blocking DB ping - run in thread to avoid blocking event loop."""
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))


async def _keep_alive_loop():
    """Background task: DB ping every 5 min to prevent Railway Serverless sleep."""
    while True:
        await asyncio.sleep(_KEEP_ALIVE_INTERVAL_SEC)
        try:
            await asyncio.to_thread(_db_ping)
            print("Railway keep-alive: DB ping OK")
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"Railway keep-alive: DB ping failed: {e}")


@asynccontextmanager
async def lifespan(app):
    """Warm DB pool on startup; run keep-alive to prevent Railway Serverless sleep."""
    global _APP_START_TIME
    _APP_START_TIME = datetime.utcnow()
    # Pre-warm DB connection pool
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("Railway: DB pool warmed at startup")
    except Exception as e:
        print(f"Railway: DB warm failed (will retry on first request): {e}")

    # Start background keep-alive (prevents container sleep on Railway)
    keep_alive_task = asyncio.create_task(_keep_alive_loop())

    try:
        yield
    finally:
        keep_alive_task.cancel()
        try:
            await keep_alive_task
        except asyncio.CancelledError:
            pass
        engine.dispose()


# ============================================
# PROMETHEUS METRICS SETUP
# ============================================
# Request metrics
http_requests_total = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"]
)

http_request_duration_seconds = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency",
    ["method", "endpoint"]
)

# Application metrics
active_requests = Gauge(
    "active_requests",
    "Number of active requests"
)

db_connections_active = Gauge(
    "db_connections_active",
    "Active database connections"
)

ee_requests_total = Counter(
    "ee_requests_total",
    "Total Earth Engine API requests",
    ["endpoint"]
)

cache_hits_total = Counter(
    "cache_hits_total",
    "Total cache hits",
    ["cache_type"]
)

cache_misses_total = Counter(
    "cache_misses_total",
    "Total cache misses",
    ["cache_type"]
)

# ============================================
# APP SETUP
# ============================================
app = FastAPI(title="Village Boundary & Analysis API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus middleware
@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    """Track request metrics for Prometheus"""
    # Skip metrics endpoint itself
    if request.url.path == "/metrics":
        return await call_next(request)
    
    active_requests.inc()
    start_time = time.time()
    
    try:
        response = await call_next(request)
        duration = time.time() - start_time
        
        # Record metrics
        http_requests_total.labels(
            method=request.method,
            endpoint=request.url.path,
            status=response.status_code
        ).inc()
        
        http_request_duration_seconds.labels(
            method=request.method,
            endpoint=request.url.path
        ).observe(duration)
        
        return response
    except Exception as e:
        duration = time.time() - start_time
        http_requests_total.labels(
            method=request.method,
            endpoint=request.url.path,
            status=500
        ).inc()
        raise
    finally:
        active_requests.dec()

# Cache for boundaries (24h TTL - boundaries rarely change)
BOUNDARY_CACHE = TTLCache(maxsize=150, ttl=86400)


@app.get("/")
def root():
    """Root redirect to API docs."""
    return RedirectResponse(url="/docs", status_code=302)


@app.get("/metrics")
def metrics():
    """Prometheus metrics endpoint - Railway compatible"""
    # Update DB connection gauge
    try:
        pool = engine.pool
        db_connections_active.set(pool.checkedout())
    except:
        pass
    
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ============================================
# DATE HELPER
# ============================================
def default_start_date(end_date: str = None):
    """Return start_date = end_date - 14 days (exactly 15 days inclusive: last 15 days of period)."""
    d = datetime.strptime(end_date, "%Y-%m-%d").date() if end_date else date.today()
    return (d - timedelta(days=14)).strftime("%Y-%m-%d")

# ============================================
# DATABASE FETCH HELPERS
# ============================================

def get_district_data(db: Session, district: str, simplify: float = 0.002):
    # Prefer districts.geom (single row, fast) over ST_Union of all village boundaries
    row = db.execute(
        text("""
            SELECT ST_AsGeoJSON(ST_Simplify(d.geom, :tol))::json AS geom
            FROM districts d
            WHERE LOWER(d.district_name) = LOWER(:district)
            LIMIT 1
        """),
        {"district": district, "tol": simplify},
    ).mappings().first()
    if row and row["geom"]:
        geom = row["geom"]
    else:
        # Fallback: ST_Union from village boundaries (slower)
        geom_sql = text("""
            SELECT ST_AsGeoJSON(ST_Simplify(ST_Union(b.geom), :tol))::json AS geom
            FROM village v
            JOIN village_boundaries b ON b.village_id = v.id
            WHERE LOWER(v.district) = LOWER(:district)
        """)
        geom = db.execute(geom_sql, {"district": district, "tol": simplify}).scalar()
        if not geom:
            raise HTTPException(404, "District not found")

    subs = db.execute(text("""
        SELECT DISTINCT sub_dist
        FROM village
        WHERE LOWER(district) = LOWER(:district)
        ORDER BY sub_dist
    """), {"district": district}).scalars().all()

    return {
        "district": district,
        "geometry": geom,
        "subdistricts": subs
    }


def get_subdistrict_villages(db: Session, district: str, subdistrict: str, simplify: float = 0.002):
    rows = db.execute(text("""
        SELECT
            v.village_name,
            ST_AsGeoJSON(ST_Simplify(b.geom, :tol))::json AS geometry
        FROM village v
        JOIN village_boundaries b ON b.village_id = v.id
        WHERE
            LOWER(v.district) = LOWER(:district)
            AND LOWER(v.sub_dist) = LOWER(:subdistrict)
        ORDER BY v.village_name
    """), {
        "district": district,
        "subdistrict": subdistrict,
        "tol": simplify,
    }).mappings().all()

    if not rows:
        raise HTTPException(404, "No villages found")

    return list(rows)


def get_single_village(db: Session, district: str, subdistrict: str, village: str, simplify: float = 0.002):
    row = db.execute(text("""
        SELECT
            v.village_name,
            ST_AsGeoJSON(ST_Simplify(b.geom, :tol))::json AS geometry
        FROM village v
        JOIN village_boundaries b ON b.village_id = v.id
        WHERE
            LOWER(v.district) = LOWER(:district)
            AND LOWER(v.sub_dist) = LOWER(:subdistrict)
            AND LOWER(v.village_name) = LOWER(:village)
        LIMIT 1
    """), {
        "district": district,
        "subdistrict": subdistrict,
        "village": village,
        "tol": simplify,
    }).mappings().first()

    if not row:
        raise HTTPException(404, "Village not found")

    return row

def filter_s1(collection, start, end, aoi):
    return (
        collection.filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
        .sort("system:time_start")
    )

def addIndices(image):
    vv = image.select("VV")
    vh = image.select("VH")
    ratio = vv.divide(vh.add(1e-6)).rename("VV_VH_ratio")
    swi = vv.subtract(vh).divide(vv.add(vh).add(1e-6)).rename("SWI")
    rvi = vh.multiply(4).divide(vv.add(vh).add(1e-6)).rename("RVI")
    return image.addBands([ratio, swi, rvi])


def safe_median(collection):
    size = collection.size()
    return ee.Image(ee.Algorithms.If(size.gt(0), collection.median(), ee.Image(0)))
# ============================================
# CORE FETCH ENDPOINT
# ============================================
@app.get("/fetch-boundaries")
def fetch_boundaries(
    district: str = Query(...),
    subdistrict: Optional[str] = None,
    village: Optional[str] = None,
    simplify: float = Query(0.002, ge=0.0005, le=0.01, description="Geometry simplification tolerance (higher=faster, less precise)"),
    db: Session = Depends(get_db)
):
    cache_key = f"fetch_{district.lower()}_{(subdistrict or '').lower()}_{(village or '').lower()}_{simplify}"
    if cache_key in BOUNDARY_CACHE:
        cache_hits_total.labels(cache_type="boundary").inc()
        return BOUNDARY_CACHE[cache_key]
    cache_misses_total.labels(cache_type="boundary").inc()
    if district and not subdistrict:
        out = get_district_data(db, district, simplify=simplify)
    elif district and subdistrict and not village:
        out = {
            "district": district,
            "subdistrict": subdistrict,
            "villages": get_subdistrict_villages(db, district, subdistrict, simplify=simplify)
        }
    elif district and subdistrict and village:
        out = get_single_village(db, district, subdistrict, village, simplify=simplify)
    else:
        raise HTTPException(400, "Invalid parameters")
    BOUNDARY_CACHE[cache_key] = out
    return out

# ============================================
# LIST ENDPOINTS (UI HELPERS)
# ============================================
# Lightweight endpoints (names only, no geometry) - fast for dropdowns
@app.get("/districts/list")
def list_district_names(db: Session = Depends(get_db)):
    """Return district names only. Use /districts for geometry (slower)."""
    rows = db.execute(text("SELECT district_name FROM districts ORDER BY district_name")).fetchall()
    return {"districts": [r[0] for r in rows]}


@app.get("/subdistricts/list")
def list_subdistrict_names(
    district: str = Query(...),
    db: Session = Depends(get_db),
):
    """Return subdistrict names only. Use /subdistricts for geometry (slower)."""
    rows = db.execute(
        text("""
            SELECT DISTINCT sub_dist FROM village
            WHERE LOWER(district) = LOWER(:district) AND sub_dist IS NOT NULL AND sub_dist != ''
            ORDER BY sub_dist
        """),
        {"district": district},
    ).fetchall()
    return {"district": district, "subdistricts": [r[0] for r in rows]}


@app.get("/villages/list")
def list_village_names(
    subdistrict: str = Query(...),
    db: Session = Depends(get_db),
):
    """Return village names only. Use /villages for geometry (slower)."""
    rows = db.execute(
        text("""
            SELECT village_name FROM village
            WHERE LOWER(sub_dist) = LOWER(:subdistrict)
            ORDER BY village_name
        """),
        {"subdistrict": subdistrict},
    ).fetchall()
    return {"subdistrict": subdistrict, "villages": [r[0] for r in rows]}


@app.get("/districts")
def list_districts(db: Session = Depends(get_db)):
    cache_key = "districts"
    if cache_key in BOUNDARY_CACHE:
        cache_hits_total.labels(cache_type="boundary").inc()
        return BOUNDARY_CACHE[cache_key]
    cache_misses_total.labels(cache_type="boundary").inc()
    # ST_Simplify reduces coordinate count for faster transfer (~0.002 deg ~200m)
    rows = db.execute(text("""
        SELECT
            d.district_name,
            ST_AsGeoJSON(ST_Simplify(d.geom, 0.002))::json AS geometry
        FROM districts d
        ORDER BY d.district_name
    """)).mappings().all()
    result = {
        "districts": [
            {"district": r["district_name"], "geometry": r["geometry"]}
            for r in rows
        ]
    }
    BOUNDARY_CACHE[cache_key] = result
    return result
@app.get("/subdistricts")
def list_subdistricts(
    district: str = Query(...),
    db: Session = Depends(get_db)
):
    cache_key = f"subdistricts_{district.lower()}"
    if cache_key in BOUNDARY_CACHE:
        cache_hits_total.labels(cache_type="boundary").inc()
        return BOUNDARY_CACHE[cache_key]
    cache_misses_total.labels(cache_type="boundary").inc()
    # ST_Union merges village boundaries into subdistrict outlines (same as get_geometry_for_analysis).
    # Fallback: repair invalid geometries with MakeValid/Buffer/SnapToGrid if raw ST_Union fails.
    try:
        rows = db.execute(text("""
            SELECT v.sub_dist,
                   ST_AsGeoJSON(ST_Simplify(ST_Union(b.geom), 0.002))::json AS geometry
            FROM village v
            JOIN village_boundaries b ON b.village_id = v.id
            WHERE LOWER(v.district) = LOWER(:district)
            GROUP BY v.sub_dist
            ORDER BY v.sub_dist
        """), {"district": district}).mappings().all()
    except Exception:
        db.rollback()
        # Fallback: repair invalid geoms before union to avoid TopologyException (e.g. Nashik)
        rows = db.execute(text("""
            SELECT v.sub_dist,
                   ST_AsGeoJSON(ST_Simplify(ST_Union(
                       ST_Simplify(ST_MakeValid(ST_Buffer(ST_SnapToGrid(b.geom, 0.00001), 0)), 0.003)
                   ), 0.002))::json AS geometry
            FROM village v
            JOIN village_boundaries b ON b.village_id = v.id
            WHERE LOWER(v.district) = LOWER(:district)
            GROUP BY v.sub_dist
            ORDER BY v.sub_dist
        """), {"district": district}).mappings().all()
    result = {
        "district": district,
        "subdistricts": [
            {"subdistrict": r["sub_dist"], "geometry": r["geometry"]}
            for r in rows if r["sub_dist"]
        ],
    }
    BOUNDARY_CACHE[cache_key] = result
    return result

@app.get("/villages")
def list_villages(
    subdistrict: str = Query(...),
    db: Session = Depends(get_db)
):
    cache_key = f"villages_{subdistrict.lower()}"
    if cache_key in BOUNDARY_CACHE:
        cache_hits_total.labels(cache_type="boundary").inc()
        return BOUNDARY_CACHE[cache_key]
    cache_misses_total.labels(cache_type="boundary").inc()
    rows = db.execute(text("""
        SELECT
            v.village_name,
            GeometryType(b.geom) AS geom_type,
            ST_AsGeoJSON(ST_Simplify(b.geom, 0.002))::json -> 'coordinates' AS coordinates
        FROM village v
        JOIN village_boundaries b ON b.village_id = v.id
        WHERE LOWER(v.sub_dist) = LOWER(:subdistrict)
        ORDER BY v.village_name
    """), {"subdistrict": subdistrict}).mappings().all()

    result = {
        "subdistrict": subdistrict,
        "villages": [
            {
                "village": r["village_name"],
                "geom_type": r["geom_type"].replace("ST_", ""),
                "coordinates": r["coordinates"],
            }
            for r in rows
        ]
    }
    BOUNDARY_CACHE[cache_key] = result
    return result

# ============================================
# EE HELPER
# ============================================
def ee_geometry_from_geojson(geojson):
    return ee.Geometry(geojson)
@app.get("/locations")
def get_districts_and_subdistricts(
    district: Optional[str] = Query(None, description="Optional district name"),
    db: Session = Depends(get_db),
):
    cache_key = f"locations_{(district or '').lower()}"
    if cache_key in BOUNDARY_CACHE:
        cache_hits_total.labels(cache_type="boundary").inc()
        return BOUNDARY_CACHE[cache_key]
    cache_misses_total.labels(cache_type="boundary").inc()
    try:
        # --------------------------------------------------
        # CASE 1: All districts with their subdistricts
        # --------------------------------------------------
        if not district:
            rows = db.execute(
                text("""
                    SELECT
                        v.district AS district_name,
                        ARRAY_AGG(DISTINCT v.sub_dist ORDER BY v.sub_dist) AS subdistricts
                    FROM village v
                    GROUP BY v.district
                    ORDER BY v.district
                """)
            ).mappings().all()

            result = {
                "count": len(rows),
                "data": [
                    {
                        "district": row["district_name"],
                        "subdistricts": row["subdistricts"]
                    }
                    for row in rows
                ]
            }
            BOUNDARY_CACHE[cache_key] = result
            return result

        # --------------------------------------------------
        # CASE 2: Single district → its subdistricts
        # --------------------------------------------------
        rows = db.execute(
            text("""
                SELECT DISTINCT sub_dist
                FROM village
                WHERE LOWER(district) = LOWER(:district)
                ORDER BY sub_dist
            """),
            {"district": district},
        ).mappings().all()

        if not rows:
            raise HTTPException(status_code=404, detail="District not found")

        result = {
            "district": district,
            "subdistricts": [row["sub_dist"] for row in rows]
        }
        BOUNDARY_CACHE[cache_key] = result
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch districts/subdistricts: {e}"
        )


# ============================================
# FIELD BOUNDARIES
# ============================================


@app.get("/field-boundaries/hierarchy")
def list_field_boundaries_hierarchy(db: Session = Depends(get_db)):
    """
    List districts → subdistricts → villages that have field boundaries in the database.
    Returns hierarchical structure of locations where field_boundaries exist.
    """
    cache_key = "field_hierarchy"
    if cache_key in BOUNDARY_CACHE:
        cache_hits_total.labels(cache_type="field_boundary").inc()
        return BOUNDARY_CACHE[cache_key]
    cache_misses_total.labels(cache_type="field_boundary").inc()
    try:
        rows = db.execute(
            text("""
                SELECT DISTINCT
                    TRIM(f.district) AS district,
                    TRIM(COALESCE(f.sub_dist, '')) AS sub_dist,
                    TRIM(f.village_name) AS village_name
                FROM field_boundaries f
                WHERE f.district IS NOT NULL AND TRIM(f.district) != ''
                  AND f.village_name IS NOT NULL AND TRIM(f.village_name) != ''
                ORDER BY district, sub_dist, village_name
            """)
        ).mappings().all()

        # Build hierarchy: district -> {subdistricts: [subdistrict -> [villages]]}
        hierarchy: Dict[str, Dict[str, List[str]]] = {}
        for r in rows:
            dist = r["district"] or ""
            sub = r["sub_dist"] or ""
            village = r["village_name"] or ""
            if not dist or not village:
                continue
            if dist not in hierarchy:
                hierarchy[dist] = {}
            if sub not in hierarchy[dist]:
                hierarchy[dist][sub] = []
            if village not in hierarchy[dist][sub]:
                hierarchy[dist][sub].append(village)

        data = [
            {
                "district": dist,
                "subdistricts": [
                    {"subdistrict": sub, "villages": sorted(villages)}
                    for sub, villages in sorted(sub_map.items())
                ],
            }
            for dist, sub_map in sorted(hierarchy.items())
        ]
        result = {"count": len(data), "data": data}
        BOUNDARY_CACHE[cache_key] = result
        return result
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch field boundaries hierarchy: {str(e)}",
        )


@app.get("/field-boundaries")
def get_field_boundaries(
    district: str = Query(..., description="District name"),
    subdistrict: str = Query(..., description="Subdistrict name"),
    village: str = Query(..., description="Village name"),
    db: Session = Depends(get_db),
):
    """
    Get all field boundaries for the given district, subdistrict, and village.
    Returns field geometries as GeoJSON from the field_boundaries table.
    """
    cache_key = f"fields_{district.lower()}_{subdistrict.lower()}_{village.lower()}"
    if cache_key in BOUNDARY_CACHE:
        cache_hits_total.labels(cache_type="field_boundary").inc()
        return BOUNDARY_CACHE[cache_key]
    cache_misses_total.labels(cache_type="field_boundary").inc()
    try:
        rows = db.execute(
            text("""
                SELECT
                    f.id,
                    f.field_id,
                    f.village_id,
                    f.village_name,
                    f.sub_dist,
                    f.district,
                    f.state,
                    f.area_ha,
                    f.created_at,
                    ST_AsGeoJSON(f.geom)::json AS geometry
                FROM field_boundaries f
                WHERE LOWER(TRIM(f.district)) = LOWER(TRIM(:district))
                  AND (f.sub_dist IS NULL OR LOWER(TRIM(f.sub_dist)) = LOWER(TRIM(:subdistrict)))
                  AND LOWER(TRIM(f.village_name)) = LOWER(TRIM(:village))
                ORDER BY f.id
            """),
            {
                "district": district.strip(),
                "subdistrict": subdistrict.strip(),
                "village": village.strip(),
            },
        ).mappings().all()

        if not rows:
            raise HTTPException(
                status_code=404,
                detail=f"No field boundaries found for district={district}, subdistrict={subdistrict}, village={village}",
            )

        fields = [
            {
                "id": r["id"],
                "field_id": r["field_id"],
                "village_id": r["village_id"],
                "village_name": r["village_name"],
                "sub_dist": r["sub_dist"],
                "district": r["district"],
                "state": r["state"],
                "area_ha": float(r["area_ha"]) if r["area_ha"] is not None else None,
                "geometry": r["geometry"],
                "created_at": r["created_at"].isoformat() if r["created_at"] else None,
            }
            for r in rows
        ]

        result = {
            "district": district.strip(),
            "subdistrict": subdistrict.strip(),
            "village": village.strip(),
            "count": len(fields),
            "fields": fields,
        }
        BOUNDARY_CACHE[cache_key] = result
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch field boundaries: {str(e)}",
        )


@app.get("/field-boundaries/by-location")
def get_field_boundaries_by_location(
    district: str = Query(..., description="District name"),
    subdistrict: Optional[str] = Query(None, description="Subdistrict name (optional). If omitted, returns fields for all subdistricts in the district."),
    village: Optional[str] = Query(None, description="Village name (optional). If omitted, returns fields for all villages in the district/subdistrict."),
    limit: int = Query(2000, ge=1, le=10000, description="Max plots to return (lower=faster)"),
    simplify: float = Query(0.002, ge=0.0005, le=0.01, description="Geometry simplification (higher=faster)"),
    db: Session = Depends(get_db),
):
    """
    Get field boundaries from the database for the given location.
    Use ?limit=500&simplify=0.005 for faster response when many plots.
    """
    cache_key = f"fields_loc_{district.lower()}_{(subdistrict or '').lower()}_{(village or '').lower()}_{limit}_{simplify}"
    if cache_key in BOUNDARY_CACHE:
        cache_hits_total.labels(cache_type="field_boundary").inc()
        return BOUNDARY_CACHE[cache_key]
    cache_misses_total.labels(cache_type="field_boundary").inc()
    try:
        conditions = ["LOWER(TRIM(f.district)) = LOWER(TRIM(:district))"]
        params: Dict[str, Any] = {"district": district.strip(), "limit": limit, "tol": simplify}
        if subdistrict and str(subdistrict).strip():
            conditions.append("(f.sub_dist IS NOT NULL AND LOWER(TRIM(f.sub_dist)) = LOWER(TRIM(:subdistrict)))")
            params["subdistrict"] = subdistrict.strip()
        if village and str(village).strip():
            conditions.append("(f.village_name IS NOT NULL AND LOWER(TRIM(f.village_name)) = LOWER(TRIM(:village)))")
            params["village"] = village.strip()

        rows = db.execute(
            text(f"""
                SELECT
                    f.id,
                    f.field_id,
                    f.village_id,
                    f.village_name,
                    f.sub_dist,
                    f.district,
                    f.state,
                    f.area_ha,
                    f.created_at,
                    ST_AsGeoJSON(ST_Simplify(f.geom, :tol))::json AS boundaries
                FROM field_boundaries f
                WHERE {' AND '.join(conditions)}
                ORDER BY f.id
                LIMIT :limit
            """),
            params,
        ).mappings().all()

        fields = []
        for r in rows:
            fields.append({
                "id": r["id"],
                "field_id": r["field_id"],
                "village_id": r["village_id"],
                "village_name": r["village_name"],
                "sub_dist": r["sub_dist"],
                "district": r["district"],
                "state": r["state"],
                "area_ha": float(r["area_ha"]) if r["area_ha"] is not None else None,
                "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                "boundaries": r["boundaries"],
            })

        result = {
            "district": district.strip(),
            "subdistrict": (subdistrict or "").strip(),
            "village": (village or "").strip(),
            "total_field_count": len(fields),
            "fields": fields,
        }
        BOUNDARY_CACHE[cache_key] = result
        return result
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch field boundaries: {str(e)}",
        )


# ============================================
# PREDICT AREA (App 7 logic, field_boundaries from DB)
# ============================================


def _filter_result_by_crop(result: dict, crop_name: Optional[str]) -> dict:
    """If crop_name is set (e.g. sugarcane/wheat), return result with only that crop; else return as is."""
    if not result or not crop_name or not str(crop_name).strip():
        return result
    crop = str(crop_name).strip().lower()
    if crop not in ("sugarcane", "wheat"):
        return result
    out = {k: v for k, v in result.items() if k in ("district", "subdistrict", "village", "month", "field_boundaries_geojson")}
    if crop in result:
        out[crop] = result[crop]
    return out


@app.post("/predict-area")
def predict_area(
    district: str = Query(..., description="District name"),
    subdistrict: Optional[str] = Query(None, description="Subdistrict name (optional)"),
    village: Optional[str] = Query(None, description="Village name (optional)"),
    month: Optional[str] = Query(None, description="Month in YYYY-MM format (e.g. 2024-05). Defaults to current month."),
    crop_name: Optional[str] = Query(None, description="Optional. If provided (e.g. sugarcane, wheat), return only that crop's data. If omitted, return all crops."),
    db: Session = Depends(get_db),
):
    """
    Crop detection using app 7 satellite logic. Returns summary only: district, subdistrict, village,
    month, and crop-wise data (sugarcane/wheat) with identified field IDs and area — no boundary
    coordinates. Use POST /predict-area/field-boundaries with same params to get boundary coordinates.
    Optional crop_name: return only that crop's data; if omitted, return all available crops.
    Results cached in cropdata.
    """
    try:
        ee_requests_total.labels(endpoint="predict_area").inc()
        if not month:
            month = datetime.utcnow().strftime("%Y-%m")
        _ensure_predict_area_response_table(db)
        result = run_predict_area(db, district, subdistrict, village, month, minimal=True)
        try:
            save_predict_area(db, district, subdistrict, village, month, result)
        except Exception:
            pass  # do not fail the response if storage fails
        return _filter_result_by_crop(result, crop_name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Predict area failed: {str(e)}")


def _build_field_boundaries_response(
    district: str,
    subdistrict: str,
    village: str,
    month: str,
    boundaries_list: list,
    result: Optional[dict],
) -> dict:
    """Build the JSON response for field-boundaries endpoint."""
    r = result or {}
    return {
        "district": r.get("district", district),
        "subdistrict": r.get("subdistrict", subdistrict or ""),
        "village": r.get("village", village or ""),
        "month": r.get("month", month),
        "count": len(boundaries_list),
        "plots": boundaries_list,
        "field_boundaries_geojson": {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": p.get("boundaries"),
                    "properties": {"plot_id": p["plot_id"], "field_id": p["field_id"], "field_area_ha": p["field_area_ha"]},
                }
                for p in boundaries_list if p.get("boundaries")
            ],
        },
    }


def _ensure_predict_area_response_table(db: Session) -> None:
    """Create api_response_predict_area table if it does not exist (so save_predict_area does not fail)."""
    try:
        db.execute(text("""
            CREATE TABLE IF NOT EXISTS api_response_predict_area (
                id BIGSERIAL PRIMARY KEY,
                district TEXT NOT NULL,
                subdistrict TEXT,
                village TEXT,
                year_month TEXT NOT NULL,
                request_params JSONB,
                response_data JSONB NOT NULL,
                created_at TIMESTAMP DEFAULT NOW()
            )
        """))
        db.commit()
    except Exception:
        db.rollback()


def _ensure_predict_area_boundaries_table(db: Session) -> None:
    """Create api_response_predict_area_boundaries table if it does not exist (avoids crash when table missing)."""
    try:
        db.execute(text("""
            CREATE TABLE IF NOT EXISTS api_response_predict_area_boundaries (
                id BIGSERIAL PRIMARY KEY,
                district TEXT NOT NULL,
                subdistrict TEXT,
                village TEXT,
                year_month TEXT NOT NULL,
                crop_name TEXT,
                response_data JSONB NOT NULL,
                created_at TIMESTAMP DEFAULT NOW()
            )
        """))
        db.commit()
    except Exception:
        db.rollback()


@app.post("/predict-area/field-boundaries")
def predict_area_field_boundaries(
    district: str = Query(..., description="District name (same as predict-area)"),
    subdistrict: Optional[str] = Query(None, description="Subdistrict name (optional)"),
    village: Optional[str] = Query(None, description="Village name (optional)"),
    month: Optional[str] = Query(None, description="Month YYYY-MM (optional, default current month)"),
    crop_name: Optional[str] = Query(None, description="Optional. If provided (e.g. sugarcane, wheat), return boundaries only for that crop. If omitted, return all crops."),
    db: Session = Depends(get_db),
):
    """
    Returns field boundary coordinates for plots identified by predict-area. Response is cached in DB:
    same params return instantly. Optional crop_name filters by that crop only.
    """
    try:
        if not month:
            month = datetime.utcnow().strftime("%Y-%m")
        year_month = month[:7] if month else datetime.utcnow().strftime("%Y-%m")

        _ensure_predict_area_boundaries_table(db)

        # 1) Return cached boundaries if available (fast path)
        cached = None
        try:
            cached = get_stored_predict_area_boundaries(db, district, subdistrict, village, year_month, crop_name)
        except Exception:
            pass
        if cached is not None:
            return cached

        # 2) Try stored predict-area response to avoid running detection
        result = None
        try:
            result = get_stored_predict_area(db, district, subdistrict, village, year_month)
        except Exception:
            pass
        if result is None:
            result = run_predict_area(db, district, subdistrict, village, month, minimal=True)

        field_ids = get_identified_field_ids_from_result(result or {}, crop_name=crop_name)
        if not field_ids:
            response = {
                "district": (result or {}).get("district", district),
                "subdistrict": (result or {}).get("subdistrict", ""),
                "village": (result or {}).get("village", ""),
                "month": (result or {}).get("month", month),
                "count": 0,
                "plots": [],
                "field_boundaries_geojson": {"type": "FeatureCollection", "features": []},
            }
            try:
                save_predict_area_boundaries(db, district, subdistrict, village, year_month, crop_name, response)
            except Exception:
                pass
            return response

        boundaries_list = get_plot_boundaries_by_ids(db, field_ids=field_ids, plot_ids=None)
        response = _build_field_boundaries_response(
            district, subdistrict or "", village or "", month, boundaries_list, result
        )
        try:
            save_predict_area_boundaries(db, district, subdistrict, village, year_month, crop_name, response)
        except Exception:
            pass
        return response
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Field boundaries failed: {str(e)}")


# ============================================
# PEST DETECTION (SINGLE VILLAGE)
# ============================================
@app.post("/pest-detection")
async def pest_detection(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    end_date: str = Query(
        default_factory=lambda: (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    ),
    start_date: str = Depends(default_start_date),
    db: Session = Depends(get_db),
):
    try:
        ee_requests_total.labels(endpoint="pest_detection").inc()
        # ==================================================
        # GEOMETRY SELECTION
        # ==================================================
        extra_list = None
        geometry = None
        response_geometry = None
        plot_name = None

        
        # ---------- DISTRICT ONLY ----------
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
                raise HTTPException(404, "District boundary not found")

            subs = db.execute(
                text("""
                    SELECT DISTINCT sub_dist
                    FROM village
                    WHERE LOWER(district) = LOWER(:district)
                    ORDER BY sub_dist
                """),
                {"district": district},
            ).fetchall()

            plot_name = row["district_name"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]
            extra_list = {"subdistricts": [s[0] for s in subs if s[0]]}

        # ---------- DISTRICT + SUBDISTRICT ----------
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
                raise HTTPException(404, "Subdistrict boundary not found")

            villages = db.execute(
                text("""
                    SELECT village_name
                    FROM village
                    WHERE LOWER(district) = LOWER(:district)
                      AND LOWER(sub_dist) = LOWER(:subdistrict)
                    ORDER BY village_name
                """),
                {"district": district, "subdistrict": subdistrict},
            ).fetchall()

            plot_name = row["sub_dist"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]
            extra_list = {"villages": [v[0] for v in villages if v[0]]}

        # ---------- DISTRICT + SUBDISTRICT + VILLAGE ----------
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
                raise HTTPException(404, "Village boundary not found")

            plot_name = row["village_name"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

        else:
            raise HTTPException(400, "Invalid input combination")

        # ==================================================
        # DATE WINDOWS
        # ==================================================
        analysis_end = ee.Date(end_date)
        analysis_start = analysis_end.advance(-15, "day")

        baseline_year = analysis_end.get("year").subtract(1)
        baseline_start = ee.Date.fromYMD(baseline_year, 6, 1)
        baseline_end = ee.Date.fromYMD(baseline_year, 10, 30)

        # ==================================================
        # SENTINEL-1 BASE COLLECTION
        # ==================================================
        s1 = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(geometry)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .select(["VV", "VH"])
        )

        if s1.size().getInfo() == 0:
            raise HTTPException(404, "No Sentinel-1 IW images found")

        s1_median = s1.median().clip(geometry)
        vv = s1_median.select("VV")
        vh = s1_median.select("VH")

        ratio = vv.divide(vh.add(1e-6))
        sar_mean = vv.addBands(vh).addBands(ratio).reduce(ee.Reducer.mean())

        def normalize01(img):
            stats = img.reduceRegion(
                reducer=ee.Reducer.minMax(),
                geometry=geometry,
                scale=10,
                bestEffort=True,
            )
            band = img.bandNames().get(0)
            return img.unitScale(
                ee.Number(stats.get(ee.String(band).cat("_min"))),
                ee.Number(stats.get(ee.String(band).cat("_max"))),
            ).clamp(0, 1)

        sar_norm = normalize01(sar_mean)
        water_norm = normalize01(vh.multiply(-1))
        avg = sar_norm.add(water_norm).multiply(0.5)

        low = avg.reduceRegion(
            ee.Reducer.percentile([2]), geometry, 10, bestEffort=True
        ).values().get(0)

        high = avg.reduceRegion(
            ee.Reducer.percentile([98]), geometry, 10, bestEffort=True
        ).values().get(0)

        chewing_mask = avg.unitScale(low, high).clamp(0, 1).lte(0.01)

        # ==================================================
        # FUNGI (DELTA VV/VH)
        # ==================================================
        def s1_comp(start, end):
            return (
                ee.ImageCollection("COPERNICUS/S1_GRD")
                .filterBounds(geometry)
                .filterDate(start, end)
                .filter(ee.Filter.eq("instrumentMode", "IW"))
                .select(["VV", "VH"])
                .median()
                .clip(geometry)
            )

        baseline = s1_comp(baseline_start, baseline_end)
        analysis = s1_comp(analysis_start, analysis_end)

        delta_ratio = (
            analysis.select("VV").divide(analysis.select("VH"))
            .subtract(baseline.select("VV").divide(baseline.select("VH")))
        )

        fungi_mask = delta_ratio.gte(0.45)

        # ==================================================
        # PLACEHOLDER MASKS
        # ==================================================
        sucking_mask = avg.gte(1)
        wilt_mask = avg.gte(1)
        soilborne_mask = avg.lte(-1)

        # ==================================================
        # COMBINED CLASS
        # ==================================================
        combined = (
            ee.Image(0)
            .where(chewing_mask, 1)
            .where(fungi_mask, 2)
            .where(sucking_mask, 3)
            .where(wilt_mask, 4)
            .where(soilborne_mask, 5)
            .clip(geometry)
        )

        tile_url = combined.visualize(
            min=0,
            max=5,
            palette=[
                "#FF0000",  # healthy
                "#FFFFFF",  # chewing
                "#00DD88",  # fungi
                "#2600FF",  # sucking
                "#D60BFF",  # wilt
                "#FFE608",  # soilborne
            ],
        ).getMapId()["tile_fetcher"].url_format

        # ==================================================
        # PIXEL COUNTS
        # ==================================================
        ones = ee.Image.constant(1)

        def count(mask):
            return int(
                ones.updateMask(mask)
                .reduceRegion(
                    ee.Reducer.count(),
                    geometry,
                    10,
                    bestEffort=True,
                )
                .get("constant")
                .getInfo() or 0
            )

        chewing = count(chewing_mask)
        fungi = count(fungi_mask)
        sucking = count(sucking_mask)
        wilt = count(wilt_mask)
        soilborne = count(soilborne_mask)

        total = int(
            ones.reduceRegion(
                ee.Reducer.count(),
                geometry,
                10,
                bestEffort=True,
            ).get("constant").getInfo()
        )

        healthy = total - (chewing + fungi + sucking + wilt + soilborne)

        def pct(v):
            return round((v / total) * 100, 2) if total else 0

        response = {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "geometry": response_geometry,
                "properties": {
                    "plot_id": plot_name,
                    "tile_url": tile_url,
                    "data_source": "Sentinel-1 Pest Detection",
                    "last_updated": datetime.now().isoformat(),
                },
            }],
            "pixel_summary": {
                "total_pixel_count": total,
                "healthy_pixel_count": healthy,
                "healthy_pixel_percentage": pct(healthy),
                "chewing_pixel_count": chewing,
                "chewing_pixel_percentage": pct(chewing),
                "fungi_pixel_count": fungi,
                "fungi_pixel_percentage": pct(fungi),
                "sucking_pixel_count": sucking,
                "sucking_pixel_percentage": pct(sucking),
                "wilt_pixel_count": wilt,
                "wilt_pixel_percentage": pct(wilt),
                "soilborne_pixel_count": soilborne,
                "soilborne_pixel_percentage": pct(soilborne),
                "baseline_start": baseline_start.format("YYYY-MM-dd").getInfo(),
                "baseline_end": baseline_end.format("YYYY-MM-dd").getInfo(),
                "analysis_start": analysis_start.format("YYYY-MM-dd").getInfo(),
                "analysis_end": analysis_end.format("YYYY-MM-dd").getInfo(),
            },
        }

        if extra_list:
            response.update(extra_list)

        return response

    except Exception as e:
        raise HTTPException(500, f"Pest detection failed: {e}")

@app.post("/pest-detectionclasswise")
async def pest_detection(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    end_date: str = Query(
        default_factory=lambda: (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    ),
    start_date: str = Depends(default_start_date),
    db: Session = Depends(get_db),
):
    try:
        # ================= 1) GEOMETRY =================
        ctx = get_geometry_for_analysis(db, district, subdistrict, village)
        row, geometry, plot_name = ctx["row"], ctx["geometry"], ctx["plot_name"]

        # ================= 2) DATES =================
        analysis_end = ee.Date.parse("YYYY-MM-dd", end_date)
        analysis_start = analysis_end.advance(-15, "day")
        baseline_year = analysis_end.get("year").subtract(1)
        baseline_start = ee.Date.fromYMD(baseline_year, 6, 1)
        baseline_end = ee.Date.fromYMD(baseline_year, 10, 30)

        # ================= 3) CHEWING (FAW) =================
        EPS = 1e-6

        def add_leaf_eating_caterpillar(img):
            vv = ee.Image(10).pow(img.select("VV").divide(10)).add(EPS)
            vh = ee.Image(10).pow(img.select("VH").divide(10)).add(EPS)
            return img.addBands([
                vv.rename("VV_lin"),
                vh.rename("VH_lin"),
                vh.multiply(4).divide(vv.add(vh)).rename("RVI"),
                vh.divide(vv).rename("VH_VV"),
            ])

        def load_s1(start, end):
            return (
                ee.ImageCollection("COPERNICUS/S1_GRD")
                .filterBounds(geometry)
                .filterDate(start, end)
                .filter(ee.Filter.eq("instrumentMode", "IW"))
                .select(["VV", "VH"])
                .map(add_leaf_eating_caterpillar)
            )

        base = load_s1(baseline_start, baseline_end).median().clip(geometry)
        det = load_s1(analysis_start, analysis_end).median().clip(geometry)

        cropland = (
            ee.ImageCollection("ESA/WorldCover/v100")
            .first()
            .select("Map")
            .eq(40)
            .clip(geometry)
        )

        chewing_mask = (
            base.select("VH_lin").subtract(det.select("VH_lin")).gt(0.05)
            .And(base.select("RVI").subtract(det.select("RVI")).gt(0.06))
            .And(base.select("VH_VV").subtract(det.select("VH_VV")).gt(0.10))
            .And(cropland)
        )

        # ================= 4) FUNGI =================
        def db2lin(img):
            return ee.Image(10).pow(img.divide(10)).add(EPS)

        vv_lin = db2lin(det.select("VV"))
        vh_lin = db2lin(det.select("VH"))
        vhvv = vh_lin.divide(vv_lin)
        rvi = vh_lin.multiply(4).divide(vv_lin.add(vh_lin))

        base_vv = db2lin(base.select("VV"))
        base_vh = db2lin(base.select("VH"))
        base_rvi = base_vh.multiply(4).divide(base_vv.add(base_vh))
        base_vhvv = base_vh.divide(base_vv)

        delta_vh = vh_lin.subtract(base_vh)
        delta_rvi = rvi.subtract(base_rvi)
        delta_ratio = vhvv.subtract(base_vhvv)

        rust_mask = rvi.lt(0.35).And(vhvv.lt(0.25)).And(delta_vh.lt(-0.04))
        redrot_mask = delta_ratio.gte(0.45)
        mildew_mask = (
            delta_rvi.lt(-0.65)
            .And(delta_ratio.lt(-0.35))
            .And(delta_vh.lt(0))
        )

        vv_n = vv_lin.unitScale(0.02, 0.25).clamp(0, 1)
        vhvv_n = vhvv.unitScale(0.3, 1.2).clamp(0, 1)
        sss = vv_n.expression("(1 - vv + r)/2", {"vv": vv_n, "r": vhvv_n})
        oss = vhvv_n.expression("(r + (1 - vv))/2", {"vv": vv_n, "r": vhvv_n})
        ari = sss.multiply(0.35).add(oss.multiply(0.20))

        aflatoxin_mask = ari.gte(0.35)
        fungi_mask = rust_mask.Or(redrot_mask).Or(mildew_mask).Or(aflatoxin_mask)

        # ================= 5) SUCKING =================
        EPS2 = 1e-9
        k_rvi, k_vhvv, k_vh = 2.0, 2.5, 1.9

        def dbToLinear(img):
            return ee.Image(10).pow(img.divide(10))

        worldcover = ee.Image("ESA/WorldCover/v200/2021").select("Map").clip(geometry)
        lc_mask = worldcover.neq(10).And(worldcover.neq(50)).And(worldcover.neq(80))

        def s1CollectionForRange(start, end):
            return (
                ee.ImageCollection("COPERNICUS/S1_GRD")
                .filterBounds(geometry)
                .filterDate(start, end)
                .filter(ee.Filter.eq("instrumentMode", "IW"))
                .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
                .select(["VV", "VH"])
            )

        s1_cur_col = s1CollectionForRange(analysis_start, analysis_end)
        s1_base_col = s1CollectionForRange(baseline_start, baseline_end)

        def toLinearDerived(img):
            vv_lin = dbToLinear(img.select("VV")).rename("VV_lin")
            vh_lin = dbToLinear(img.select("VH")).rename("VH_lin")
            vhvv = vh_lin.divide(vv_lin.add(EPS2)).rename("VH_VV")
            rvi = vh_lin.multiply(4).divide(vv_lin.add(vh_lin).add(EPS2)).rename("RVI")
            return ee.Image.cat([vv_lin, vh_lin, vhvv, rvi]).updateMask(lc_mask)

        s1_cur_lin_col = s1_cur_col.map(toLinearDerived)
        s1_base_lin_col = s1_base_col.map(toLinearDerived)

        s1_cur_med = s1_cur_lin_col.median().clip(geometry).updateMask(lc_mask)
        s1_base_med = s1_base_lin_col.median().clip(geometry).updateMask(lc_mask)

        vv_cur_lin = s1_cur_med.select("VV_lin")
        vh_cur_lin = s1_cur_med.select("VH_lin")
        vhvv_cur = s1_cur_med.select("VH_VV")
        rvi_cur = s1_cur_med.select("RVI")

        vv_base_lin = s1_base_med.select("VV_lin")
        vh_base_lin = s1_base_med.select("VH_lin")
        vhvv_base = s1_base_med.select("VH_VV")
        rvi_base = s1_base_med.select("RVI")

        raw_std = s1_base_lin_col.reduce(ee.Reducer.stdDev()).updateMask(lc_mask)

        rvi_std = raw_std.select("RVI_stdDev").max(1e-6)
        vhvv_std = raw_std.select("VH_VV_stdDev").max(1e-6)
        vh_std = raw_std.select("VH_lin_stdDev").max(1e-6)

        rvi_change = rvi_base.subtract(rvi_cur)
        vhvv_change = vhvv_cur.subtract(vhvv_base)
        vh_change = vh_base_lin.subtract(vh_cur_lin)

        rvi_z = rvi_change.divide(rvi_std)
        vhvv_z = vhvv_change.divide(vhvv_std)
        vh_z = vh_change.divide(vh_std)

        thrips_mask = (
            rvi_z.gt(k_rvi)
            .add(vhvv_z.gt(k_vhvv))
            .add(vh_z.gt(k_vh))
            .gte(2)
        )

        thrips_mask = (
            thrips_mask.focal_mean(1, "square", "pixels")
            .gt(0.45)
            .updateMask(lc_mask)
        )

        vv_norm = vv_cur_lin.unitScale(0.001, 0.25)

        canopy_stress = (
            rvi_base.subtract(rvi_cur).gt(0.20)
            .And(vhvv_base.subtract(vhvv_cur).gt(0.30))
            .And(vh_cur_lin.subtract(vh_base_lin).lt(-0.010))
        )

        mealybug_mask = canopy_stress.And(vv_norm.gt(0.12))
        sucking_mask = thrips_mask.Or(mealybug_mask)

        # ================= 6) SOILBORNE =================
        vv_norm_s = vv_lin.unitScale(0.001, 0.3)
        rvi_drop = base_rvi.subtract(rvi)
        vhvv_drop = base_vhvv.subtract(vhvv)
        vh_drop = vh_lin.subtract(base_vh)

        veg_stress = (
            rvi_drop.gt(0.30)
            .And(vhvv_drop.gt(0.2))
            .And(vh_drop.lt(-0.01))
        )

        water_stress = vv_norm_s.lt(0.10)
        soilborne_mask = veg_stress.And(water_stress)

        # ================= 7) WILT =================
        wilt_mask = ee.Image(0)

        # ================= 8) TILE =================
        def make_tile(mask, color):
            return (
                mask.selfMask()
                .visualize(min=0, max=1, palette=[color])
                .getMapId()["tile_fetcher"]
                .url_format
            )
        combined = (
            ee.Image(0)               # 0 = healthy
            .where(chewing_mask, 1)   # 1 = chewing
            .where(fungi_mask, 2)     # 2 = fungi
            .where(sucking_mask, 3)  # 3 = sucking
            .where(wilt_mask, 4)     # 4 = wilt
            .where(soilborne_mask, 5)# 5 = soilborne
            .clip(geometry)
        )

        combined_tile = combined.visualize(
            min=0,
            max=5,
            palette=[
                "#FFFFFF",  # 0 healthy
                "#FF0000",  # 1 chewing
                "#00DD88",  # 2 fungi
                "#2600FF",  # 3 sucking
                "#D60BFF",  # 4 wilt
                "#FFE608",  # 5 soilborne
            ],
        ).getMapId()["tile_fetcher"].url_format
        chewing_tile = make_tile(chewing_mask, "#FF0000")
        fungi_tile = make_tile(fungi_mask, "#00DD88")
        sucking_tile = make_tile(sucking_mask, "#2600FF")
        soilborne_tile = make_tile(soilborne_mask, "#FFE608")
        wilt_tile = make_tile(wilt_mask, "#D60BFF")

        redrot_tile = make_tile(redrot_mask, "#00DD88")
        rust_tile = make_tile(rust_mask, "#00DD88")
        downy_tile = make_tile(mildew_mask, "#00DD88")
        aflatoxin_tile = make_tile(aflatoxin_mask, "#00DD88")

        thrips_tile = make_tile(thrips_mask, "#2600FF")
        mealybug_tile = make_tile(mealybug_mask, "#2600FF")

        grub_tile = make_tile(soilborne_mask, "#FFE608")
        # ================= COMBINED TILE =================
      
        # ================= 9) AREA =================
        pixel_area = ee.Image.pixelArea()

        def area_ha(mask):
            return (
                ee.Number(
                    pixel_area.updateMask(mask)
                    .reduceRegion(ee.Reducer.sum(), geometry, 10, bestEffort=True)
                    .values()
                    .get(0)
                ).divide(10000)
            )

        chewing_ha = area_ha(chewing_mask).getInfo()
        fungi_ha = area_ha(fungi_mask).getInfo()
        sucking_ha = area_ha(sucking_mask).getInfo()
        soilborne_ha = area_ha(soilborne_mask).getInfo()
        wilt_ha = area_ha(wilt_mask).getInfo()
        total_ha = area_ha(ee.Image.constant(1)).getInfo()

        redrot_ha = area_ha(redrot_mask).getInfo()
        rust_ha = area_ha(rust_mask).getInfo()
        downy_ha = area_ha(mildew_mask).getInfo()
        aflatoxin_ha = area_ha(aflatoxin_mask).getInfo()

        thrips_ha = area_ha(thrips_mask).getInfo()
        mealy_ha = area_ha(mealybug_mask).getInfo()

        grub_ha = area_ha(soilborne_mask).getInfo()

        healthy_ha = max(
            total_ha
            - (chewing_ha + fungi_ha + sucking_ha + wilt_ha + soilborne_ha),
            0,
        )

        def pct(v):
            return round((v / total_ha) * 100, 2) if total_ha else 0

        def pct_f(v):
            return round((v / fungi_ha) * 100, 2) if fungi_ha else 0

        def pct_s(v):
            return round((v / sucking_ha) * 100, 2) if sucking_ha else 0

        # ================= 10) RESPONSE =================
        response = {
            "plot": plot_name,
            "total_area_ha": round(total_ha, 2),
            "tile_url": combined_tile,
            "hierarchy": {
                "healthy": {
                    "total_area_ha": round(healthy_ha, 2),
                    "percentage": pct(healthy_ha),
                    "children": {},
                },
                "chewing": {
                    "tile_url": chewing_tile,
                    "total_area_ha": round(chewing_ha, 2),
                    "percentage": pct(chewing_ha),
                    "children": {
                        "leaf_eating_caterpillar": {
                            "tile_url": chewing_tile,
                            "area_ha": round(chewing_ha, 2),
                            "pct_of_parent": 100 if chewing_ha else 0,
                        }
                    },
                },
                "fungi": {
                    "tile_url": fungi_tile,
                    "total_area_ha": round(fungi_ha, 2),
                    "percentage": pct(fungi_ha),
                    "children": {
                        "red_rot": {
                            "tile_url": redrot_tile,
                            "area_ha": round(redrot_ha, 2),
                            "pct_of_parent": pct_f(redrot_ha),
                        },
                        "rust": {
                            "tile_url": rust_tile,
                            "area_ha": round(rust_ha, 2),
                            "pct_of_parent": pct_f(rust_ha),
                        },
                        "downy_mildew": {
                            "tile_url": downy_tile,
                            "area_ha": round(downy_ha, 2),
                            "pct_of_parent": pct_f(downy_ha),
                        },
                        "aflatoxin": {
                            "tile_url": aflatoxin_tile,
                            "area_ha": round(aflatoxin_ha, 2),
                            "pct_of_parent": pct_f(aflatoxin_ha),
                        },
                    },
                },
                "sucking": {
                    "tile_url": sucking_tile,
                    "total_area_ha": round(sucking_ha, 2),
                    "percentage": pct(sucking_ha),
                    "children": {
                        "thrips": {
                            "tile_url": thrips_tile,
                            "area_ha": round(thrips_ha, 2),
                            "pct_of_parent": pct_s(thrips_ha),
                        },
                        "mealybug": {
                            "tile_url": mealybug_tile,
                            "area_ha": round(mealy_ha, 2),
                            "pct_of_parent": pct_s(mealy_ha),
                        },
                    },
                },
                "wilt": {
                    "tile_url": wilt_tile,
                    "total_area_ha": round(wilt_ha, 2),
                    "percentage": pct(wilt_ha),
                    "children": {
                        "unknown_wilt": {
                            "tile_url": wilt_tile,
                            "area_ha": round(wilt_ha, 2),
                            "pct_of_parent": 100 if wilt_ha else 0,
                        }
                    },
                },
                "soilborne": {
                    "tile_url": soilborne_tile,
                    "total_area_ha": round(soilborne_ha, 2),
                    "percentage": pct(soilborne_ha),
                    "children": {
                        "grub": {
                            "tile_url": grub_tile,
                            "area_ha": round(grub_ha, 2),
                            "pct_of_parent": 100 if soilborne_ha else 0,
                        }
                    },
                },
            },
        }
        save_pest_detection(db, district, subdistrict, village, start_date, end_date, response)
        return response

    except Exception as e:
        raise HTTPException(500, f"Pest detection failed: {e}")

       
       


@app.post("/analyze_Growth1")
async def analyze_growth(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    end_date: str = Query(
        default_factory=lambda: (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    ),
    start_date: str = Depends(default_start_date),
    db: Session = Depends(get_db),
):

    # ==================================================
    # GEOMETRY SELECTION (UNCHANGED)
    # ==================================================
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
            raise HTTPException(404, "District boundary not found")

        subs = db.execute(
            text("""
                SELECT DISTINCT sub_dist
                FROM village
                WHERE LOWER(district) = LOWER(:district)
                ORDER BY sub_dist
            """),
            {"district": district},
        ).fetchall()

        plot_name = row["district_name"]
        geometry = ee.Geometry(row["geometry"])
        extra_list = {"subdistricts": [s[0] for s in subs if s[0]]}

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
            raise HTTPException(404, "Subdistrict boundary not found")

        villages = db.execute(
            text("""
                SELECT village_name
                FROM village
                WHERE LOWER(district) = LOWER(:district)
                  AND LOWER(sub_dist) = LOWER(:subdistrict)
                ORDER BY village_name
            """),
            {"district": district, "subdistrict": subdistrict},
        ).fetchall()

        plot_name = row["sub_dist"]
        geometry = ee.Geometry(row["geometry"])
        extra_list = {"villages": [v[0] for v in villages if v[0]]}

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
            raise HTTPException(404, "Village boundary not found")

        plot_name = row["village_name"]
        geometry = ee.Geometry(row["geometry"])
        extra_list = None
    else:
        raise HTTPException(400, "Invalid input combination")

    # ==================================================
    # ANALYSIS
    # ==================================================
    try:
        area_hectares = geometry.area().divide(10000).getInfo()

        analysis_start = ee.Date(start_date)
        analysis_end = ee.Date(end_date)

        # ---------- Sentinel-2 ----------
        s2_collection = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(geometry)
            .filterDate(analysis_start, analysis_end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
            .map(lambda img: img.clip(geometry))
        )

        s2_size = s2_collection.size().getInfo()
        s2_latest_date = None

        if s2_size > 0:
            s2_latest_date = ee.Date(
                s2_collection.sort("system:time_start", False)
                .first()
                .get("system:time_start")
            )

        # ---------- Sentinel-1 ----------
        s1_collection = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(geometry)
            .filterDate(analysis_start, analysis_end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .select(["VH"])
            .map(lambda img: img.clip(geometry))
        )

        s1_size = s1_collection.size().getInfo()
        s1_latest_date = None

        if s1_size > 0:
            s1_latest_date = ee.Date(
                s1_collection.sort("system:time_start", False)
                .first()
                .get("system:time_start")
            )

        if s1_size == 0 and s2_size == 0:
            raise HTTPException(404, "No Sentinel-1 or Sentinel-2 images available")

        # ==================================================
        # SENSOR SELECTION (UNCHANGED LOGIC)
        # ==================================================
        if s2_latest_date and (not s1_latest_date or s2_latest_date.millis().getInfo() >= s1_latest_date.millis().getInfo()):
            data_source = "Sentinel-2 NDVI"
            latest_image_date = s2_latest_date.format("YYYY-MM-dd").getInfo()

            s2_composite = s2_collection.median().clip(geometry)
            ndvi = s2_composite.normalizedDifference(["B8", "B4"]).rename("NDVI")

            weak_mask = ndvi.lt(0.2)
            stress_mask = ndvi.gte(0.2).And(ndvi.lt(0.35))
            moderate_mask = ndvi.gte(0.35).And(ndvi.lt(0.5))
            healthy_mask = ndvi.gte(0.5)

        else:
            data_source = "Sentinel-1 VH"
            latest_image_date = s1_latest_date.format("YYYY-MM-dd").getInfo()

            vh = s1_collection.median().clip(geometry)

            weak_mask = vh.gte(-11)
            stress_mask = vh.lt(-11).And(vh.gt(-13))
            moderate_mask = vh.lte(-13).And(vh.gt(-15))
            healthy_mask = vh.lte(-15)

        # ==================================================
        # CLASSIFICATION (UNCHANGED)
        # ==================================================
        combined_class = (
            ee.Image(0)
            .where(weak_mask, 1)
            .where(stress_mask, 2)
            .where(moderate_mask, 3)
            .where(healthy_mask, 4)
            .updateMask(
                weak_mask.Or(stress_mask).Or(moderate_mask).Or(healthy_mask)
            )
            .clip(geometry)
        )

        combined_smooth = combined_class.focal_mean(radius=10, units="meters")

        vis_params = {
            "min": 1,
            "max": 4,
            "palette": ["#bc1e29", "#58cf54", "#28ae31", "#056c3e"],
        }

        tile_url = combined_smooth.visualize(**vis_params).getMapId()["tile_fetcher"].url_format

        # ==================================================
        # PIXEL SUMMARY (UNCHANGED)
        # ==================================================
        count_img = ee.Image.constant(1)

        total_pixel_count = int(
            count_img.reduceRegion(
                ee.Reducer.count(), geometry, 10, bestEffort=True
            ).get("constant").getInfo()
        )

        def pixel_count(mask):
            return int(
                count_img.updateMask(mask)
                .reduceRegion(ee.Reducer.count(), geometry, 10, bestEffort=True)
                .get("constant")
                .getInfo() or 0
            )

        healthy_count = pixel_count(healthy_mask)
        moderate_count = pixel_count(moderate_mask)
        weak_count = pixel_count(weak_mask)
        stress_count = pixel_count(stress_mask)

        # ==================================================
        # RESPONSE (UNCHANGED)
        # ==================================================
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": row["geometry"]["coordinates"],
            },
            "properties": {
                "plot_id": plot_name,
                "area_acres": round(area_hectares * 2.471, 2),
                "start_date": start_date,
                "end_date": end_date,
                "tile_url": tile_url,
                "data_source": data_source,
                "last_updated": datetime.now().isoformat(),
            },
        }

        response = {
            "type": "FeatureCollection",
            "features": [feature],
            "pixel_summary": {
                "total_pixel_count": total_pixel_count,
                "healthy_pixel_count": healthy_count,
                "healthy_pixel_percentage": (healthy_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "moderate_pixel_count": moderate_count,
                "moderate_pixel_percentage": (moderate_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "weak_pixel_count": weak_count,
                "weak_pixel_percentage": (weak_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "stress_pixel_count": stress_count,
                "stress_pixel_percentage": (stress_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "analysis_start_date": analysis_start.format("YYYY-MM-dd").getInfo(),
                "analysis_end_date": analysis_end.format("YYYY-MM-dd").getInfo(),
                "latest_image_date": latest_image_date,
                "area_hectares": round(area_hectares, 2),
            },
        }

        if extra_list:
            response.update(extra_list)

        return response

    except Exception as e:
        raise HTTPException(500, f"Growth analysis failed: {e}")

    
@app.post("/analyze_Growthclasswise")
async def analyze_growth(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    end_date: str | None = Query(None),
    start_date: str = Depends(default_start_date),
    db: Session = Depends(get_db),
):

    if not end_date:
        end_date = (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")

    # ==================================================
    # GEOMETRY SELECTION
    # ==================================================
    ctx = get_geometry_for_analysis(db, district, subdistrict, village)
    row, geometry, plot_name, extra_list = ctx["row"], ctx["geometry"], ctx["plot_name"], ctx["extra_list"]

    try:
        area_hectares = geometry.area().divide(10000).getInfo()

        analysis_start = ee.Date(start_date)
        analysis_end = ee.Date(end_date)

        # ---------- Sentinel-2 ----------
        s2_collection = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(geometry)
            .filterDate(analysis_start, analysis_end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
            .map(lambda img: img.clip(geometry))
        )

        s2_size = s2_collection.size().getInfo()
        s2_latest_date = None

        if s2_size > 0:
            s2_latest_date = ee.Date(
                s2_collection.sort("system:time_start", False)
                .first()
                .get("system:time_start")
            )

        # ---------- Sentinel-1 ----------
        s1_collection = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(geometry)
            .filterDate(analysis_start, analysis_end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .select(["VH"])
            .map(lambda img: img.clip(geometry))
        )

        s1_size = s1_collection.size().getInfo()
        s1_latest_date = None

        if s1_size > 0:
            s1_latest_date = ee.Date(
                s1_collection.sort("system:time_start", False)
                .first()
                .get("system:time_start")
            )

        if s1_size == 0 and s2_size == 0:
            raise HTTPException(404, "No Sentinel-1 or Sentinel-2 images available")

        # ==================================================
        # SENSOR SELECTION
        # ==================================================
        if s2_latest_date and (
            not s1_latest_date
            or s2_latest_date.millis().getInfo()
            >= s1_latest_date.millis().getInfo()
        ):
            data_source = "Sentinel-2 NDVI"
            latest_image_date = s2_latest_date.format("YYYY-MM-dd").getInfo()

            s2_composite = s2_collection.median().clip(geometry)
            ndvi = s2_composite.normalizedDifference(["B8", "B4"]).rename("NDVI")

            weak_mask = ndvi.lt(0.2)
            stress_mask = ndvi.gte(0.2).And(ndvi.lt(0.35))
            moderate_mask = ndvi.gte(0.35).And(ndvi.lt(0.5))
            healthy_mask = ndvi.gte(0.5)

        else:
            data_source = "Sentinel-1 VH"
            latest_image_date = s1_latest_date.format("YYYY-MM-dd").getInfo()

            vh = s1_collection.median().clip(geometry)

            weak_mask = vh.gte(-11)
            stress_mask = vh.lt(-11).And(vh.gt(-13))
            moderate_mask = vh.lte(-13).And(vh.gt(-15))
            healthy_mask = vh.lte(-15)

        # ==================================================
        # CLASSIFICATION
        # ==================================================
        combined_class = (
            ee.Image(0)
            .where(weak_mask, 1)
            .where(stress_mask, 2)
            .where(moderate_mask, 3)
            .where(healthy_mask, 4)
            .updateMask(
                weak_mask.Or(stress_mask).Or(moderate_mask).Or(healthy_mask)
            )
            .clip(geometry)
        )

        combined_smooth = combined_class.focal_mean(radius=10, units="meters")

        vis_params = {
            "min": 1,
            "max": 4,
            "palette": ["#bc1e29", "#58cf54", "#28ae31", "#056c3e"],
        }

        tile_url = combined_smooth.visualize(**vis_params).getMapId()["tile_fetcher"].url_format

        # ==================================================
        # PIXEL SUMMARY
        # ==================================================
        count_img = ee.Image.constant(1)

        total_pixel_count = int(
            count_img.reduceRegion(
                ee.Reducer.count(), geometry, 10, bestEffort=True
            ).get("constant").getInfo()
        )

        def pixel_count(mask):
            return int(
                count_img.updateMask(mask)
                .reduceRegion(ee.Reducer.count(), geometry, 10, bestEffort=True)
                .get("constant")
                .getInfo() or 0
            )

        healthy_count = pixel_count(healthy_mask)
        moderate_count = pixel_count(moderate_mask)
        weak_count = pixel_count(weak_mask)
        stress_count = pixel_count(stress_mask)

        # ==================================================
        # CLASSWISE TILES (ONLY ADDITION)
        # ==================================================
        def class_tile(mask, color):
            img = ee.Image(1).updateMask(mask).clip(geometry)
            return img.visualize(min=0, max=1, palette=[color]).getMapId()["tile_fetcher"].url_format

        weak_tile = class_tile(weak_mask, "#bc1e29")
        stress_tile = class_tile(stress_mask, "#58cf54")
        moderate_tile = class_tile(moderate_mask, "#28ae31")
        healthy_tile = class_tile(healthy_mask, "#056c3e")

        # ==================================================
        # CLASSWISE RESPONSE (UNCHANGED CALCS)
        # ==================================================
        classwise = [
            {
                "class_id": 1,
                "class_name": "Weak",
                "color": "#bc1e29",
                "percentage": (weak_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "area_hectares": round((weak_count / total_pixel_count) * area_hectares, 2) if total_pixel_count else 0,
                "tile_url": weak_tile,
            },
            {
                "class_id": 2,
                "class_name": "Stress",
                "color": "#58cf54",
                "percentage": (stress_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "area_hectares": round((stress_count / total_pixel_count) * area_hectares, 2) if total_pixel_count else 0,
                "tile_url": stress_tile,
            },
            {
                "class_id": 3,
                "class_name": "Moderate",
                "color": "#28ae31",
                "percentage": (moderate_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "area_hectares": round((moderate_count / total_pixel_count) * area_hectares, 2) if total_pixel_count else 0,
                "tile_url": moderate_tile,
            },
            {
                "class_id": 4,
                "class_name": "Healthy",
                "color": "#00351d",
                "percentage": (healthy_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "area_hectares": round((healthy_count / total_pixel_count) * area_hectares, 2) if total_pixel_count else 0,
                "tile_url": healthy_tile,
            },
        ]

        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": row["geometry"]["coordinates"],
            },
            "properties": {
                "plot_id": plot_name,
                "area_acres": round(area_hectares * 2.471, 2),
                "start_date": start_date,
                "end_date": end_date,
                "tile_url": tile_url,
                "data_source": data_source,
                "last_updated": datetime.now().isoformat(),
            },
        }

        response = {
            "type": "FeatureCollection",
            "features": [feature],
            "pixel_summary": {
                "total_pixel_count": total_pixel_count,
                "healthy_pixel_count": healthy_count,
                "healthy_pixel_percentage": (healthy_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "moderate_pixel_count": moderate_count,
                "moderate_pixel_percentage": (moderate_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "weak_pixel_count": weak_count,
                "weak_pixel_percentage": (weak_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "stress_pixel_count": stress_count,
                "stress_pixel_percentage": (stress_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "analysis_start_date": analysis_start.format("YYYY-MM-dd").getInfo(),
                "analysis_end_date": analysis_end.format("YYYY-MM-dd").getInfo(),
                "latest_image_date": latest_image_date,
                "area_hectares": round(area_hectares, 2),
            },
            "classwise": classwise,
        }

        if extra_list:
            response.update(extra_list)

        save_growth(db, district, subdistrict, village, end_date, start_date, response)
        return response

    except Exception as e:
        raise HTTPException(500, f"Growth analysis failed: {e}")
@app.post("/growth-trend-monthly")
async def growth_trend_monthly(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    end_date: str = Query(
        default_factory=lambda: date.today().strftime("%Y-%m-%d")
    ),
    db: Session = Depends(get_db),
):
    # ==================================================
    # 1️⃣ GEOMETRY SELECTION (same logic as your main API)
    # ==================================================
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
            raise HTTPException(404, "District boundary not found")

        plot_name = row["district_name"]
        geometry = ee.Geometry(row["geometry"])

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
            raise HTTPException(404, "Subdistrict boundary not found")

        plot_name = row["sub_dist"]
        geometry = ee.Geometry(row["geometry"])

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
            raise HTTPException(404, "Village boundary not found")

        plot_name = row["village_name"]
        geometry = ee.Geometry(row["geometry"])

    else:
        raise HTTPException(400, "Invalid input combination")

    # ==================================================
    # 2️⃣ DATE RANGE (LAST 10 MONTHS)
    # ==================================================
    analysis_end = ee.Date(end_date)
    analysis_start = analysis_end.advance(-10, "month")

    # ==================================================
    # 3️⃣ SENTINEL-2 COLLECTION
    # ==================================================
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(geometry)
        .filterDate(analysis_start, analysis_end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
    )

    pixel_area = ee.Image.pixelArea().rename("area")

    def class_areas(ndvi_img):
        classes = {
            "weak": ndvi_img.lt(0.2),
            "stress": ndvi_img.gte(0.2).And(ndvi_img.lt(0.35)),
            "moderate": ndvi_img.gte(0.35).And(ndvi_img.lt(0.5)),
            "healthy": ndvi_img.gte(0.5),
        }

        def area_ha(mask):
            val = (
                pixel_area.updateMask(mask)
                .reduceRegion(
                    ee.Reducer.sum(),
                    geometry,
                    scale=10,
                    bestEffort=True,
                )
                .get("area")
            )
            return ee.Number(val).divide(10000)

        return {
            "healthy": area_ha(classes["healthy"]),
            "moderate": area_ha(classes["moderate"]),
            "weak": area_ha(classes["weak"]),
            "stress": area_ha(classes["stress"]),
        }

    # ==================================================
    # 4️⃣ MONTHLY COMPUTATION
    # ==================================================
    monthly_values = []

    for i in range(10):
        month_start = analysis_start.advance(i, "month")
        month_end = month_start.advance(1, "month")

        monthly_ic = s2.filterDate(month_start, month_end)

        if monthly_ic.size().getInfo() == 0:
            continue

        composite = monthly_ic.median().clip(geometry)
        ndvi = composite.normalizedDifference(["B8", "B4"])

        areas = class_areas(ndvi)

        monthly_values.append({
            "month": month_start.format("YYYY-MM").getInfo(),
            "healthy_area_ha": round(areas["healthy"].getInfo(), 2),
            "moderate_area_ha": round(areas["moderate"].getInfo(), 2),
            "weak_area_ha": round(areas["weak"].getInfo(), 2),
            "stress_area_ha": round(areas["stress"].getInfo(), 2),
        })

    # ==================================================
    # 5️⃣ GROWTH SLOPE (% CHANGE)
    # ==================================================
    def percent_change(curr, prev):
        if prev == 0 or prev is None:
            return None
        return round(((curr - prev) / prev) * 100, 2)

    growth_slope = []

    for i in range(1, len(monthly_values)):
        prev = monthly_values[i - 1]
        curr = monthly_values[i]

        growth_slope.append({
            "month": curr["month"],
            "healthy_slope_pct": percent_change(
                curr["healthy_area_ha"], prev["healthy_area_ha"]
            ),
            "moderate_slope_pct": percent_change(
                curr["moderate_area_ha"], prev["moderate_area_ha"]
            ),
            "weak_slope_pct": percent_change(
                curr["weak_area_ha"], prev["weak_area_ha"]
            ),
            "stress_slope_pct": percent_change(
                curr["stress_area_ha"], prev["stress_area_ha"]
            ),
        })

    # ==================================================
    # 6️⃣ RESPONSE
    # ==================================================
    return {
        "plot_id": plot_name,
        "unit": "hectares",
        "trend_period_months": 10,
        "monthly_values": monthly_values,
        "growth_slope_percent": growth_slope,
    }


@app.post("/wateruptake")
async def analyze_water_uptake(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    end_date: str = Query(
        default_factory=lambda: (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    ),
    start_date: str = Depends(default_start_date),
    db: Session = Depends(get_db),
):
    # Check Earth Engine initialization first
    if not EE_INITIALIZED:
        raise HTTPException(
            status_code=503,
            detail="Earth Engine is not initialized. Please configure Google Earth Engine authentication. See GEE_AUTHENTICATION_SETUP.md"
        )

    # ==================================================
    # GEOMETRY SELECTION (UNCHANGED)
    # ==================================================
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
            raise HTTPException(404, "District boundary not found")

        subs = db.execute(
            text("""
                SELECT DISTINCT sub_dist
                FROM village
                WHERE LOWER(district) = LOWER(:district)
                ORDER BY sub_dist
            """),
            {"district": district},
        ).fetchall()

        plot_name = row["district_name"]
        geometry = ee.Geometry(row["geometry"])
        extra_list = {"subdistricts": [s[0] for s in subs if s[0]]}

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
            raise HTTPException(404, "Subdistrict boundary not found")

        villages = db.execute(
            text("""
                SELECT village_name
                FROM village
                WHERE LOWER(district) = LOWER(:district)
                  AND LOWER(sub_dist) = LOWER(:subdistrict)
                ORDER BY village_name
            """),
            {"district": district, "subdistrict": subdistrict},
        ).fetchall()

        plot_name = row["sub_dist"]
        geometry = ee.Geometry(row["geometry"])
        extra_list = {"villages": [v[0] for v in villages if v[0]]}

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
            raise HTTPException(404, "Village boundary not found")

        plot_name = row["village_name"]
        geometry = ee.Geometry(row["geometry"])
        extra_list = None
    else:
        raise HTTPException(400, "Invalid input combination")

    # ==================================================
    # WATER UPTAKE ANALYSIS (FIXED INTERNALLY)
    # ==================================================
    check_ee_initialized()  # Check EE before using it
    try:
        analysis_start = ee.Date(start_date)
        analysis_end = ee.Date(end_date)

        # ---------- Sentinel-2 NDMI ----------
        s2_collection = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(geometry)
            .filterDate(analysis_start, analysis_end)
            .map(lambda img: img.clip(geometry))
            .map(lambda img: img.addBands(
                img.normalizedDifference(["B8A", "B11"]).rename("NDMI")
            ))
            .select(["NDMI"])
        )

        s2_size = s2_collection.size().getInfo()
        s2_latest_date = None
        if s2_size > 0:
            s2_latest_date = ee.Date(
                s2_collection.sort("system:time_start", False)
                .first()
                .get("system:time_start")
            )

        # ---------- Sentinel-1 VH ----------
        s1_collection = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(geometry)
            .filterDate(analysis_start, analysis_end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .select(["VH"])
            .map(lambda img: img.clip(geometry))
        )

        s1_size = s1_collection.size().getInfo()
        s1_latest_date = None

        if s1_size >= 2:
            s1_sorted = s1_collection.sort("system:time_start", False)
            latest_img = ee.Image(s1_sorted.first())
            prev_img = ee.Image(s1_sorted.toList(2).get(1))
            s1_latest_date = ee.Date(latest_img.get("system:time_start"))

        if s1_size == 0 and s2_size == 0:
            raise HTTPException(404, "No Sentinel data available")

        # ==================================================
        # SENSOR SELECTION (UNCHANGED)
        # ==================================================
        if s2_latest_date and (not s1_latest_date or s2_latest_date.millis().getInfo() >= s1_latest_date.millis().getInfo()):
            # ---------- Sentinel-2 ----------
            ndmi = s2_collection.median().clip(geometry)

            deficient = ndmi.lt(-0.21)
            less = ndmi.gte(-0.21).And(ndmi.lt(-0.031))
            adequat = ndmi.gte(-0.031).And(ndmi.lt(0.142))
            excellent = ndmi.gte(0.14).And(ndmi.lt(0.22))
            excess = ndmi.gte(0.22)

        else:
            # ---------- Sentinel-1 ----------
            delta_vh = latest_img.subtract(prev_img).rename("deltaVH").clip(geometry)

            excess = delta_vh.gte(6)
            excellent = delta_vh.gte(4.0).And(delta_vh.lt(6))
            adequat = delta_vh.gt(-0.1).And(delta_vh.lt(4))
            less = delta_vh.gte(-3.13).And(delta_vh.lte(-0.1))
            deficient = delta_vh.lt(-3.13)

        # ==================================================
        # CLASSIFICATION (MASK FIX APPLIED)
        # ==================================================
        combined_class = (
            ee.Image(0)
            .where(deficient, 1)
            .where(less, 2)
            .where(adequat, 3)
            .where(excellent, 4)
            .where(excess, 5)
            .updateMask(
                deficient.Or(less).Or(adequat).Or(excellent).Or(excess)
            )
            .clip(geometry)
        )

        smoothed_class = combined_class.focal_mean(radius=7, units="meters")

        vis_params = {
            "min": 1,
            "max": 5,
            "palette": [
                "#EBFF34",
                "#CC8213AF",
                "#1348E88E",
                "#2E199ABD",
                "#0602178F",
            ],
        }

        tile_url = smoothed_class.visualize(**vis_params).getMapId()["tile_fetcher"].url_format

        # ==================================================
        # PIXEL SUMMARY (UNCHANGED)
        # ==================================================
        count_image = ee.Image.constant(1)

        def get_pixel_count(mask):
            return int(
                count_image.updateMask(mask)
                .reduceRegion(ee.Reducer.count(), geometry, 10, bestEffort=True)
                .get("constant")
                .getInfo() or 0
            )

        deficient_count = get_pixel_count(combined_class.eq(1))
        less_count = get_pixel_count(combined_class.eq(2))
        adequat_count = get_pixel_count(combined_class.eq(3))
        excellent_count = get_pixel_count(combined_class.eq(4))
        excess_count = get_pixel_count(combined_class.eq(5))
        total_pixel_count = get_pixel_count(count_image)

        # ==================================================
        # RESPONSE (UNCHANGED)
        # ==================================================
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": row["geometry"]["coordinates"],
            },
            "properties": {
                "plot_id": plot_name,
                "start_date": start_date,
                "end_date": end_date,
                "tile_url": tile_url,
                "last_updated": datetime.now().isoformat(),
            },
        }

        response = {
            "type": "FeatureCollection",
            "features": [feature],
            "pixel_summary": {
                "total_pixel_count": total_pixel_count,
                "deficient_pixel_count": deficient_count,
                "deficient_pixel_percentage": (deficient_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "less_pixel_count": less_count,
                "less_pixel_percentage": (less_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "adequat_pixel_count": adequat_count,
                "adequat_pixel_percentage": (adequat_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "excellent_pixel_count": excellent_count,
                "excellent_pixel_percentage": (excellent_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "excess_pixel_count": excess_count,
                "excess_pixel_percentage": (excess_count / total_pixel_count) * 100 if total_pixel_count else 0,
                "analysis_start_date": start_date,
                "analysis_end_date": end_date,
            },
        }

        if extra_list:
            response.update(extra_list)

        return response

    except Exception as e:
        raise HTTPException(500, f"Water uptake analysis failed: {e}")
    
    
@app.post("/wateruptakeclasswise")
async def analyze_water_uptake(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    end_date: str = Query(
        default_factory=lambda: (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    ),
    start_date: str = Depends(default_start_date),
    force_fresh: bool = Query(False, description="Bypass cache and recompute"),
    db: Session = Depends(get_db),
):
    if not force_fresh:
        cached = get_latest_stored_water_uptake(db, district, subdistrict, village)
        if cached:
            return {**cached, "from_cache": True}

    if not EE_INITIALIZED:
        raise HTTPException(503, "Earth Engine not initialized")

    # ==================================================
    # GEOMETRY
    # ==================================================
    ctx = get_geometry_for_analysis(db, district, subdistrict, village)
    row = ctx["row"]
    geometry = ctx["geometry"]
    plot_name = ctx["plot_name"]
    extra_list = ctx["extra_list"]

    try:
        analysis_start = ee.Date(start_date)
        analysis_end = ee.Date(end_date)

        # ==================================================
        # SENTINEL-2 NDMI
        # ==================================================
        s2 = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(geometry)
            .filterDate(analysis_start, analysis_end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
            .map(lambda i: i.clip(geometry))
            .map(lambda i: i.addBands(
                i.normalizedDifference(["B8A", "B11"]).rename("NDMI")
            ))
            .select("NDMI")
        )

        s2_latest = None
        if s2.size().getInfo() > 0:
            s2_latest = ee.Date(
                s2.sort("system:time_start", False)
                .first()
                .get("system:time_start")
            )

        # ==================================================
        # SENTINEL-1 VH
        # ==================================================
        s1 = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(geometry)
            .filterDate(analysis_start, analysis_end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .select("VH")
            .map(lambda i: i.clip(geometry))
        )

        s1_latest = None
        latest_img = None
        prev_img = None

        if s1.size().getInfo() >= 2:
            s1s = s1.sort("system:time_start", False)
            latest_img = ee.Image(s1s.first())
            prev_img = ee.Image(s1s.toList(2).get(1))
            s1_latest = ee.Date(latest_img.get("system:time_start"))

        if s1.size().getInfo() == 0 and s2.size().getInfo() == 0:
            raise HTTPException(404, "No Sentinel data")

        # ==================================================
        # SENSOR SELECTION (5-CLASS LOGIC)
        # ==================================================
        if s2_latest and (
            not s1_latest or
            s2_latest.millis().getInfo() >= s1_latest.millis().getInfo()
        ):
            ndmi = s2.median().clip(geometry)

            deficient = ndmi.lt(-0.21)
            less = ndmi.gte(-0.21).And(ndmi.lt(-0.031))
            adequat = ndmi.gte(-0.031).And(ndmi.lt(0.142))
            excellent = ndmi.gte(0.142).And(ndmi.lt(0.22))
            excess = ndmi.gte(0.22)

        else:
            delta_vh = latest_img.subtract(prev_img).rename("deltaVH").clip(geometry)

            excess = delta_vh.gte(6)
            excellent = delta_vh.gte(4.0).And(delta_vh.lt(6))
            adequat = delta_vh.gt(-0.1).And(delta_vh.lt(4))
            less = delta_vh.gte(-3.13).And(delta_vh.lte(-0.1))
            deficient = delta_vh.lt(-3.13)

        # ==================================================
        # CLASSIFICATION (5 CLASSES)
        # ==================================================
        combined = (
            ee.Image(0)
            .where(deficient, 1)
            .where(less, 2)
            .where(adequat, 3)
            .where(excellent, 4)
            .where(excess, 5)
            .clip(geometry)
        )
        # Fill NoData with Adequat (3) for complete tile coverage; pixel counts use original
        combined_for_tile = combined.unmask(3)
        smoothed = combined_for_tile.focal_mean(radius=10, units="meters")

        # ==================================================
        # TILES
        # ==================================================
        palette = [
            "#EBFF34",   # Deficient
            "#CC8213AF", # Less
            "#1348E88E", # Adequat
            "#2E199ABD", # Excellent
            "#0602178F", # Excess
        ]

        combined_tile = smoothed.visualize(
            min=1,
            max=5,
            palette=palette
        ).getMapId()["tile_fetcher"].url_format

        def class_tile(cid):
            return smoothed.updateMask(smoothed.eq(cid)).visualize(
                min=cid,
                max=cid,
                palette=[palette[cid - 1]]
            ).getMapId()["tile_fetcher"].url_format

        # ==================================================
        # PIXEL COUNTS
        # ==================================================
        count_img = ee.Image.constant(1)

        def pc(mask):
            return int(
                count_img.updateMask(mask)
                .reduceRegion(
                    ee.Reducer.count(),
                    geometry,
                    10,
                    bestEffort=True
                )
                .get("constant")
                .getInfo() or 0
            )

        d = pc(combined.eq(1))
        l = pc(combined.eq(2))
        a = pc(combined.eq(3))
        e = pc(combined.eq(4))
        x = pc(combined.eq(5))
        total = pc(count_img)

        area_ha = geometry.area().divide(10000).getInfo()

        pixel_summary = {
            "total_pixel_count": total,
            "deficient_pixel_count": d,
            "deficient_pixel_percentage": (d / total) * 100 if total else 0,
            "less_pixel_count": l,
            "less_pixel_percentage": (l / total) * 100 if total else 0,
            "adequat_pixel_count": a,
            "adequat_pixel_percentage": (a / total) * 100 if total else 0,
            "excellent_pixel_count": e,
            "excellent_pixel_percentage": (e / total) * 100 if total else 0,
            "excess_pixel_count": x,
            "excess_pixel_percentage": (x / total) * 100 if total else 0,
            "analysis_start_date": start_date,
            "analysis_end_date": end_date,
            "area_hectares": area_ha,
        }

        classwise = [
            {
                "class_id": 1,
                "class_name": "Deficient",
                "color": palette[0],
                "percentage": (d / total) * 100 if total else 0,
                "area_hectares": round((d / total) * area_ha, 2) if total else 0,
                "tile_url": class_tile(1),
            },
            {
                "class_id": 2,
                "class_name": "Less",
                "color": palette[1],
                "percentage": (l / total) * 100 if total else 0,
                "area_hectares": round((l / total) * area_ha, 2) if total else 0,
                "tile_url": class_tile(2),
            },
            {
                "class_id": 3,
                "class_name": "Adequat",
                "color": palette[2],
                "percentage": (a / total) * 100 if total else 0,
                "area_hectares": round((a / total) * area_ha, 2) if total else 0,
                "tile_url": class_tile(3),
            },
            {
                "class_id": 4,
                "class_name": "Excellent",
                "color": palette[3],
                "percentage": (e / total) * 100 if total else 0,
                "area_hectares": round((e / total) * area_ha, 2) if total else 0,
                "tile_url": class_tile(4),
            },
            {
                "class_id": 5,
                "class_name": "Excess",
                "color": palette[4],
                "percentage": (x / total) * 100 if total else 0,
                "area_hectares": round((x / total) * area_ha, 2) if total else 0,
                "tile_url": class_tile(5),
            },
        ]

        response = {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": row["geometry"]["coordinates"]
                },
                "properties": {
                    "plot_id": plot_name,
                    "start_date": start_date,
                    "end_date": end_date,
                    "tile_url": combined_tile,
                    "last_updated": datetime.now().isoformat()
                }
            }],
            "pixel_summary": pixel_summary,
            "classwise": classwise
        }

        save_water_uptake(
            db, district, subdistrict, village,
            start_date, end_date, response
        )

        return response

    except Exception as e:
        raise HTTPException(500, f"Water uptake analysis failed: {e}")


@app.post("/SoilMoisture")
async def analyze_soil_moisture(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    end_date: str = Query(
        default_factory=lambda: (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    ),
    start_date: str = Depends(default_start_date),
    db: Session = Depends(get_db),
):
    # Check Earth Engine initialization first
    if not EE_INITIALIZED:
        raise HTTPException(
            status_code=503,
            detail="Earth Engine is not initialized. Please configure Google Earth Engine authentication. See GEE_AUTHENTICATION_SETUP.md"
        )

    # ==================================================
    # GEOMETRY SELECTION (MATCHES GROWTH)
    # ==================================================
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
            raise HTTPException(404, "District boundary not found")

        subs = db.execute(
            text("""
                SELECT DISTINCT sub_dist
                FROM village
                WHERE LOWER(district) = LOWER(:district)
                ORDER BY sub_dist
            """),
            {"district": district},
        ).fetchall()

        plot_name = row["district_name"]
        geometry = ee.Geometry(row["geometry"])
        extra_list = {"subdistricts": [s[0] for s in subs if s[0]]}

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
            raise HTTPException(404, "Subdistrict boundary not found")

        villages = db.execute(
            text("""
                SELECT village_name
                FROM village
                WHERE LOWER(district) = LOWER(:district)
                  AND LOWER(sub_dist) = LOWER(:subdistrict)
                ORDER BY village_name
            """),
            {"district": district, "subdistrict": subdistrict},
        ).fetchall()

        plot_name = row["sub_dist"]
        geometry = ee.Geometry(row["geometry"])
        extra_list = {"villages": [v[0] for v in villages if v[0]]}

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
            raise HTTPException(404, "Village boundary not found")

        plot_name = row["village_name"]
        geometry = ee.Geometry(row["geometry"])
        extra_list = None
    else:
        raise HTTPException(400, "Invalid input combination")

    # ==================================================
    # SOIL MOISTURE ANALYSIS (UNCHANGED)
    # ==================================================
    try:
        # ---------- Sentinel-1 ----------
        s1_collection = (
            filter_s1(
                ee.ImageCollection("COPERNICUS/S1_GRD"),
                start_date,
                end_date,
                geometry,
            ).map(addIndices)
        )

        s1_size = s1_collection.size().getInfo()
        s1_latest_date = None

        if s1_size > 0:
            s1_sorted = s1_collection.sort("system:time_start", False)
            s1_latest_img = ee.Image(s1_sorted.first())
            s1_latest_date = ee.Date(
                s1_latest_img.get("system:time_start")
            ).format("YYYY-MM-dd").getInfo()

        # ---------- Sentinel-2 ----------
        s2_collection = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(geometry)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
            .map(lambda img: img.clip(geometry))
        )

        s2_size = s2_collection.size().getInfo()
        s2_latest_date = None

        if s2_size > 0:
            s2_sorted = s2_collection.sort("system:time_start", False)
            s2_latest_img = ee.Image(s2_sorted.first())
            s2_latest_date = ee.Date(
                s2_latest_img.get("system:time_start")
            ).format("YYYY-MM-dd").getInfo()

        if s1_size == 0 and s2_size == 0:
            raise HTTPException(404, "No satellite images available")

        # ---------- SENSOR SELECTION ----------
        if s2_latest_date and (not s1_latest_date or s2_latest_date >= s1_latest_date):
            sensor_used = "Sentinel-2"
            latest_date = s2_latest_date

            s2_composite = s2_collection.median().clip(geometry)
            ndwi = s2_composite.normalizedDifference(["B3", "B8"]).rename("NDWI")

            classified = (
                ndwi.where(ndwi.lte(-0.4), 1)
                .where(ndwi.gt(-0.4).And(ndwi.lte(-0.3)), 2)
                .where(ndwi.gt(-0.3).And(ndwi.lte(0)), 3)
                .where(ndwi.gt(0).And(ndwi.lte(0.2)), 4)
                .where(ndwi.gt(0.2), 5)
            ).clip(geometry)

            image_count = s2_size
        else:
            sensor_used = "Sentinel-1"
            latest_date = s1_latest_date

            vv = safe_median(s1_collection.select(["VV"])).clip(geometry)

            classified = (
                vv.where(vv.gt(-6), 5)
                .where(vv.gt(-8).And(vv.lte(-6)), 4)
                .where(vv.gt(-10).And(vv.lte(-8)), 3)
                .where(vv.gt(-12).And(vv.lte(-10)), 2)
                .where(vv.lte(-12), 1)
            ).clip(geometry)

            image_count = s1_size

        # ---------- VISUAL ----------
        palette = ["#2FC0D3", "#4365D4", "#473CDF", "#2116BF", "#000475"]
        combined_smooth = classified.focal_mean(
        radius=10,
        units="meters"
        )

        visual = combined_smooth.visualize(min=1, max=5, palette=palette)
        tile_url = visual.getMapId()["tile_fetcher"].url_format

        # ---------- PIXEL SUMMARY ----------
        count_img = ee.Image.constant(1)
        total_pixel_count = int(
            count_img.reduceRegion(
                ee.Reducer.count(), geometry, 10, bestEffort=True
            ).get("constant").getInfo()
        )

        labels = {
            1: "less",
            2: "adequate",
            3: "excellent",
            4: "excess",
            5: "shallow_water",
        }

        pixel_summary = {
            "total_pixel_count": total_pixel_count,
            "analysis_start_date": start_date,
            "analysis_end_date": end_date,
            "latest_image_date": latest_date,
            "sensor_used": sensor_used,
        }

        for cid, label in labels.items():
            cnt = int(
                count_img.updateMask(classified.eq(cid))
                .reduceRegion(ee.Reducer.count(), geometry, 10, bestEffort=True)
                .get("constant")
                .getInfo() or 0
            )

            pixel_summary[f"{label}_pixel_count"] = cnt
            pixel_summary[f"{label}_pixel_percentage"] = (
                round((cnt / total_pixel_count) * 100, 2) if total_pixel_count else 0
            )

        # ==================================================
        # RESPONSE (MATCHES GROWTH)
        # ==================================================
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": row["geometry"]["coordinates"],
            },
            "properties": {
                "plot_id": plot_name,
                "start_date": start_date,
                "end_date": end_date,
                "tile_url": tile_url,
                "data_source": f"{sensor_used} Soil Moisture",
                "last_updated": datetime.now().isoformat(),
            },
        }

        response = {
            "type": "FeatureCollection",
            "features": [feature],
            "pixel_summary": pixel_summary,
        }

        if extra_list:
            response.update(extra_list)

        return response

    except Exception as e:
        raise HTTPException(500, f"Soil moisture analysis failed: {e}")
    


@app.post("/SoilMoistureclasswise")
async def analyze_soil_moisture(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    end_date: str = Query(
        default_factory=lambda: (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    ),
    start_date: str = Depends(default_start_date),
    db: Session = Depends(get_db),
):

    if not EE_INITIALIZED:
        raise HTTPException(
            status_code=503,
            detail="Earth Engine is not initialized. Please configure Google Earth Engine authentication."
        )

    # ==================================================
    # GEOMETRY SELECTION
    # ==================================================
    ctx = get_geometry_for_analysis(db, district, subdistrict, village)
    row, geometry, plot_name, extra_list = ctx["row"], ctx["geometry"], ctx["plot_name"], ctx["extra_list"]

    try:
        # ==================================================
        # SOIL MOISTURE ANALYSIS
        # ==================================================
        s1_collection = (
            filter_s1(
                ee.ImageCollection("COPERNICUS/S1_GRD"),
                start_date,
                end_date,
                geometry,
            ).map(addIndices)
        )

        s1_size = s1_collection.size().getInfo()
        s1_latest_date = None
        if s1_size > 0:
            s1_sorted = s1_collection.sort("system:time_start", False)
            s1_latest_img = ee.Image(s1_sorted.first())
            s1_latest_date = ee.Date(
                s1_latest_img.get("system:time_start")
            ).format("YYYY-MM-dd").getInfo()

        s2_collection = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(geometry)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
            .map(lambda img: img.clip(geometry))
        )

        s2_size = s2_collection.size().getInfo()
        s2_latest_date = None
        if s2_size > 0:
            s2_sorted = s2_collection.sort("system:time_start", False)
            s2_latest_img = ee.Image(s2_sorted.first())
            s2_latest_date = ee.Date(
                s2_latest_img.get("system:time_start")
            ).format("YYYY-MM-dd").getInfo()

        if s1_size == 0 and s2_size == 0:
            raise HTTPException(404, "No satellite images available")

        if s2_latest_date and (not s1_latest_date or s2_latest_date >= s1_latest_date):
            sensor_used = "Sentinel-2"
            latest_date = s2_latest_date

            s2_composite = s2_collection.median().clip(geometry)
            ndwi = s2_composite.normalizedDifference(["B3", "B8"]).rename("NDWI")

            classified = (
                ndwi.where(ndwi.lte(-0.4), 1)
                .where(ndwi.gt(-0.4).And(ndwi.lte(-0.3)), 2)
                .where(ndwi.gt(-0.3).And(ndwi.lte(0)), 3)
                .where(ndwi.gt(0).And(ndwi.lte(0.2)), 4)
                .where(ndwi.gt(0.2), 5)
            ).clip(geometry)

            image_count = s2_size
        else:
            sensor_used = "Sentinel-1"
            latest_date = s1_latest_date

            vv = safe_median(s1_collection.select(["VV"])).clip(geometry)

            classified = (
                vv.where(vv.gt(-6), 5)
                .where(vv.gt(-8).And(vv.lte(-6)), 4)
                .where(vv.gt(-10).And(vv.lte(-8)), 3)
                .where(vv.gt(-12).And(vv.lte(-10)), 2)
                .where(vv.lte(-12), 1)
            ).clip(geometry)

            image_count = s1_size

        palette = ["#2FC0D3", "#4365D4", "#473CDF", "#2116BF", "#000475"]

        combined_smooth = classified.focal_mean(radius=10, units="meters")

        # ---------- COMBINED TILE ----------
        combined_tile_url = combined_smooth.visualize(
            min=1, max=5, palette=palette
        ).getMapId()["tile_fetcher"].url_format

        # ---------- CLASS TILE FUNCTION ----------
        colors = {
            1: "#2FC0D3",
            2: "#4365D4",
            3: "#473CDF",
            4: "#2116BF",
            5: "#000475",
        }

        def class_tile(class_id: int):
            mask = combined_smooth.eq(class_id)
            img = combined_smooth.updateMask(mask)
            return img.visualize(
                min=class_id,
                max=class_id,
                palette=[colors[class_id]],
                opacity=1.0,
            ).getMapId()["tile_fetcher"].url_format

        # ---------- PIXEL SUMMARY ----------
        count_img = ee.Image.constant(1)
        total_pixel_count = int(
            count_img.reduceRegion(
                ee.Reducer.count(), geometry, 10, bestEffort=True
            ).get("constant").getInfo()
        )

        labels = {
            1: "less",
            2: "adequate",
            3: "excellent",
            4: "excess",
            5: "shallow_water",
        }

        pixel_summary = {
            "total_pixel_count": total_pixel_count,
            "analysis_start_date": start_date,
            "analysis_end_date": end_date,
            "latest_image_date": latest_date,
            "sensor_used": sensor_used,
        }

        class_counts = {}
        for cid, label in labels.items():
            cnt = int(
                count_img.updateMask(classified.eq(cid))
                .reduceRegion(ee.Reducer.count(), geometry, 10, bestEffort=True)
                .get("constant")
                .getInfo() or 0
            )
            class_counts[cid] = cnt
            pixel_summary[f"{label}_pixel_count"] = cnt
            pixel_summary[f"{label}_pixel_percentage"] = (
                round((cnt / total_pixel_count) * 100, 2) if total_pixel_count else 0
            )

        area_hectares = geometry.area().divide(10000).getInfo()

        classwise = []
        for cid, label in labels.items():
            cnt = class_counts[cid]
            classwise.append({
                "class_id": cid,
                "class_name": label,
                "color": colors[cid],
                "percentage": (cnt / total_pixel_count) * 100 if total_pixel_count else 0,
                "area_hectares": round((cnt / total_pixel_count) * area_hectares, 2) if total_pixel_count else 0,
                "tile_url": class_tile(cid),  # 👈 class-only tile
            })

        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": row["geometry"]["coordinates"],
            },
            "properties": {
                "plot_id": plot_name,
                "start_date": start_date,
                "end_date": end_date,
                "tile_url": combined_tile_url,  # 👈 combined
                "data_source": f"{sensor_used} Soil Moisture",
                "last_updated": datetime.now().isoformat(),
            },
        }

        response = {
            "type": "FeatureCollection",
            "features": [feature],
            "pixel_summary": pixel_summary,
            "classwise": classwise,
        }

        if extra_list:
            response.update(extra_list)

        save_soil_moisture(db, district, subdistrict, village, start_date, end_date, response)
        return response

    except Exception as e:
        raise HTTPException(500, f"Soil moisture analysis failed: {e}")


# @app.post("/WaterDetectionsentinel1")
# async def detect_water(
#     district: str = Query(...),
#     subdistrict: str | None = Query(None),
#     village: str | None = Query(None),
#     end_date: str = Query(
#         default_factory=lambda: (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
#     ),
#     start_date: str = Depends(default_start_date),
#     db: Session = Depends(get_db),
# ):
#     try:
#         # ==================================================
#         # GEOMETRY SELECTION
#         # ==================================================
#         if district and not subdistrict and not village:
#             row = db.execute(
#                 text("""
#                     SELECT d.district_name,
#                            ST_AsGeoJSON(d.geom)::json AS geometry
#                     FROM districts d
#                     WHERE LOWER(d.district_name) = LOWER(:district)
#                     LIMIT 1
#                 """),
#                 {"district": district},
#             ).mappings().first()

#             if not row:
#                 raise HTTPException(404, "District boundary not found")

#             plot_name = row["district_name"]
#             geometry = ee.Geometry(row["geometry"])

#         elif district and subdistrict and not village:
#             row = db.execute(
#                 text("""
#                     SELECT v.sub_dist,
#                            ST_AsGeoJSON(ST_Union(b.geom))::json AS geometry
#                     FROM village v
#                     JOIN village_boundaries b ON b.village_id = v.id
#                     WHERE LOWER(v.district) = LOWER(:district)
#                       AND LOWER(v.sub_dist) = LOWER(:subdistrict)
#                     GROUP BY v.sub_dist
#                 """),
#                 {"district": district, "subdistrict": subdistrict},
#             ).mappings().first()

#             if not row:
#                 raise HTTPException(404, "Subdistrict boundary not found")

#             plot_name = row["sub_dist"]
#             geometry = ee.Geometry(row["geometry"])

#         elif district and subdistrict and village:
#             row = db.execute(
#                 text("""
#                     SELECT v.village_name,
#                            ST_AsGeoJSON(b.geom)::json AS geometry
#                     FROM village v
#                     JOIN village_boundaries b ON b.village_id = v.id
#                     WHERE LOWER(v.district) = LOWER(:district)
#                       AND LOWER(v.sub_dist) = LOWER(:subdistrict)
#                       AND LOWER(v.village_name) = LOWER(:village)
#                     LIMIT 1
#                 """),
#                 {
#                     "district": district,
#                     "subdistrict": subdistrict,
#                     "village": village,
#                 },
#             ).mappings().first()

#             if not row:
#                 raise HTTPException(404, "Village boundary not found")

#             plot_name = row["village_name"]
#             geometry = ee.Geometry(row["geometry"])

#         else:
#             raise HTTPException(400, "Invalid input combination")

#         # ==================================================
#         # Sentinel-1 VH Collection
#         # ==================================================
#         collection = (
#             ee.ImageCollection("COPERNICUS/S1_GRD")
#             .filterBounds(geometry)
#             .filterDate(start_date, end_date)
#             .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
#             .filter(ee.Filter.eq("instrumentMode", "IW"))
#             .filter(
#                 ee.Filter.Or(
#                     ee.Filter.eq("orbitProperties_pass", "ASCENDING"),
#                     ee.Filter.eq("orbitProperties_pass", "DESCENDING"),
#                 )
#             )
#         )

#         size = collection.size().getInfo()
#         if size == 0:
#             raise HTTPException(404, "No Sentinel-1 VH images found")

#         sorted_col = collection.sort("system:time_start", False)
#         latest = ee.Image(sorted_col.first())
#         latest_date = (
#             ee.Date(latest.get("system:time_start"))
#             .format("YYYY-MM-dd")
#             .getInfo()
#         )

#         vh = collection.select("VH").mosaic().clip(geometry)

#         # ==================================================
#         # Refined Lee filtering
#         # ==================================================
#         vh_filtered = toDB(RefinedLee(toNatural(vh)))

#         # ==================================================
#         # Water mask: VH < -20 dB
#         # ==================================================
#         water_mask = vh_filtered.lt(-25)

#         # ==================================================
#         # Visualization
#         # ==================================================
#         vis = {"min": -25, "max": 0, "palette": ["0000ff"]}
#         visual = water_mask.selfMask().visualize(**vis).clip(geometry)
#         tile_url = visual.getMapId()["tile_fetcher"].url_format

#         # ==================================================
#         # Pixel counting
#         # ==================================================
#         scale = 10
#         ones = ee.Image.constant(1)

#         total_pixels = (
#             ones.reduceRegion(ee.Reducer.count(), geometry, scale, bestEffort=True)
#             .get("constant")
#             .getInfo()
#         )

#         water_pixels = (
#             ones.updateMask(water_mask)
#             .reduceRegion(ee.Reducer.count(), geometry, scale, bestEffort=True)
#             .get("constant")
#             .getInfo()
#             or 0
#         )

#         # ==================================================
#         # GeoJSON Feature
#         # ==================================================
#         feature = {
#             "type": "Feature",
#             "geometry": {
#                 "type": "Polygon",
#                 "coordinates": row["geometry"]["coordinates"],
#             },
#             "properties": {
#                 "plot_name": plot_name,
#                 "start_date": start_date,
#                 "end_date": end_date,
#                 "latest_image_date": latest_date,
#                 "image_count": size,
#                 "tile_url": tile_url,
#                 "last_updated": datetime.now().isoformat(),
#             },
#         }

#         return {
#             "type": "FeatureCollection",
#             "features": [feature],
#             "pixel_summary": {
#                 "total_pixel_count": total_pixels,
#                 "water_pixel_count": water_pixels,
#                 "water_pixel_percentage": (
#                     round((water_pixels / total_pixels) * 100, 2)
#                     if total_pixels
#                     else 0
#                 ),
#             },
#         }

#     except Exception as e:
#         raise HTTPException(
#             status_code=500,
#             detail=f"Water detection failed: {str(e)}",
#         )
    
@app.post("/ndvi-sugarcane-detection12")
async def ndvi_sugarcane_detection(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    start_date: str = Query(...),
    end_date: str = Query(...),
    ndvi_threshold: float = Query(0.72),
    db: Session = Depends(get_db),
):
    try:
        # ==================================================
        # 1) GEOMETRY SELECTION
        # ==================================================
        geometry = None
        response_geometry = None
        plot_name = None

        if district and not subdistrict and not village:
            row = db.execute(
                text("""
                    SELECT district_name,
                           ST_AsGeoJSON(geom)::json AS geometry
                    FROM districts
                    WHERE LOWER(district_name) = LOWER(:district)
                    LIMIT 1
                """),
                {"district": district},
            ).mappings().first()
            if not row:
                raise HTTPException(404, "District not found")

            plot_name = row["district_name"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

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

            plot_name = row["sub_dist"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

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

            plot_name = row["village_name"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

        else:
            raise HTTPException(400, "Invalid input combination")

        # ==================================================
        # 2) NDVI COLLECTIONS
        # ==================================================
        def landsat_ndvi(collection_id):
            return (
                ee.ImageCollection(collection_id)
                .filterDate(start_date, end_date)
                .filterBounds(geometry)
                .map(lambda img: (
                    img.select("SR.*")
                    .multiply(ee.Number(img.get("REFLECTANCE_MULT_BAND_3")))
                    .add(ee.Number(img.get("REFLECTANCE_ADD_BAND_2")))
                    .normalizedDifference(["SR_B5", "SR_B4"])
                    .rename("ndvi")
                    .clip(geometry)
                    .copyProperties(img, ["system:time_start"])
                ))
            )

        landsat8 = landsat_ndvi("LANDSAT/LC08/C02/T1_L2")
        landsat9 = landsat_ndvi("LANDSAT/LC09/C02/T1_L2")

        sentinel2 = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterDate(start_date, end_date)
            .filterBounds(geometry)
            .map(lambda img: (
                img.select("B.*")
                .multiply(0.0001)
                .normalizedDifference(["B8", "B4"])
                .rename("ndvi")
                .clip(geometry)
                .copyProperties(img, ["system:time_start"])
            ))
        )

        ndvi_collection = landsat8.merge(landsat9).merge(sentinel2)

        # ==================================================
        # 3) MONTHLY NDVI
        # ==================================================
        start = ee.Date(start_date)
        end = ee.Date(end_date)

        month_count = end.difference(start, "month").add(1)
        month_starts = ee.List.sequence(0, month_count.subtract(1)).map(
            lambda m: start.advance(m, "month")
        )

        def monthly_composite(date):
            date = ee.Date(date)
            col = ndvi_collection.filterDate(date, date.advance(1, "month"))

            img = ee.Image(
                ee.Algorithms.If(
                    col.size().gt(0),
                    col.median(),
                    ee.Image.constant(0).rename("ndvi").updateMask(ee.Image(0))
                )
            ).clip(geometry)

            return img.set("system:time_start", date.millis())

        monthly_ndvi = ee.ImageCollection(month_starts.map(monthly_composite))

        # ==================================================
        # 4) NDVI AREA (SUGARCANE ONLY, NON-CANOPY)
        # ==================================================
        def area_calc(img):
            canopy = (
                ee.ImageCollection(
                    "projects/meta-forest-monitoring-okw37/assets/CanopyHeight"
                )
                .mosaic()
                .gt(2)
                .clip(geometry)
            )

            mask = img.gte(ndvi_threshold).And(canopy.Not())

            area = (
                ee.Image.pixelArea()
                .divide(10000)
                .updateMask(mask)
                .reduceRegion(
                    reducer=ee.Reducer.sum(),
                    geometry=geometry,
                    scale=30,
                    maxPixels=1e13
                )
                .get("area")
            )

            return ee.Feature(None, {
                "month": ee.Date(img.get("system:time_start")).format("YYYY-MM"),
                "area_ha": area
            })

        ndvi_area_fc = ee.FeatureCollection(monthly_ndvi.map(area_calc))

        # ==================================================
        # 5) FINAL TILE IMAGE (CANOPY REMOVED)
        # ==================================================
        mean_ndvi = monthly_ndvi.mean()

        canopy = (
            ee.ImageCollection(
                "projects/meta-forest-monitoring-okw37/assets/CanopyHeight"
            )
            .mosaic()
            .rename("height")
            .clip(geometry)
        )

        non_canopy = canopy.lte(2)

        sugarcane_mask = (
            mean_ndvi.gte(ndvi_threshold)
            .And(non_canopy)
            .selfMask()
        )

        moderate_ndvi_mask = (
            mean_ndvi.gte(0.30)
            .And(mean_ndvi.lte(0.34))
            .And(non_canopy)
            .selfMask()
        )

        black_bg = ee.Image.constant(0).clip(geometry).visualize(
            palette=["000000"]
        )

        sugarcane_vis = sugarcane_mask.visualize(
            palette=["00FF00"]
        )

        moderate_ndvi_vis = moderate_ndvi_mask.visualize(
            palette=["0000FF"]
        )

        boundary = (
            ee.Image()
            .byte()
            .paint(
                ee.FeatureCollection([ee.Feature(geometry)]),
                1,
                2
            )
            .visualize(palette=["FFFFFF"])
        )

        final_viz = (
            black_bg
            .blend(moderate_ndvi_vis)
            .blend(sugarcane_vis)
            .blend(boundary)
        )

        tile_url = final_viz.getMapId()["tile_fetcher"].url_format

        # ==================================================
        # 6) EXPORT
        # ==================================================
        export_name = f"{plot_name}_{start_date}_{end_date}"

        task = ee.batch.Export.image.toDrive(
            image=final_viz,
            description=export_name,
            folder="sugarcane_ndvi_exports",
            fileNamePrefix=export_name,
            region=geometry,
            scale=30,
            maxPixels=1e13,
            fileFormat="GEO_TIFF"
        )
        task.start()

        # ==================================================
        # 7) RESPONSE
        # ==================================================
        return {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "geometry": response_geometry,
                "properties": {
                    "plot_id": plot_name,
                    "tile_url": tile_url,
                    "data_source": "Landsat 8/9 + Sentinel-2 NDVI (Canopy removed)",
                    "canopy_rule": "height > 2 m excluded",
                    "ndvi_threshold": ndvi_threshold,
                    "last_updated": datetime.now().isoformat()
                }
            }],
            "ndvi_area_summary": ndvi_area_fc.getInfo()
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"NDVI detection failed: {e}")

@app.post("/ndvi-sugarcane-detection1")
async def ndvi_sugarcane_detection(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    start_date: str = Query(...),
    end_date: str = Query(...),
    ndvi_threshold: float = Query(0.72),
    db: Session = Depends(get_db),
):
    try:
        # ==================================================
        # 1) GEOMETRY SELECTION
        # ==================================================
        geometry = None
        response_geometry = None
        plot_name = None

        if district and not subdistrict and not village:
            row = db.execute(
                text("""
                    SELECT district_name,
                           ST_AsGeoJSON(geom)::json AS geometry
                    FROM districts
                    WHERE LOWER(district_name) = LOWER(:district)
                    LIMIT 1
                """),
                {"district": district},
            ).mappings().first()
            if not row:
                raise HTTPException(404, "District not found")

            plot_name = row["district_name"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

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

            plot_name = row["sub_dist"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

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

            plot_name = row["village_name"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

        else:
            raise HTTPException(400, "Invalid input combination")

        # ==================================================
        # 2) NDVI COLLECTIONS
        # ==================================================
        def landsat_ndvi(collection_id):
            return (
                ee.ImageCollection(collection_id)
                .filterDate(start_date, end_date)
                .filterBounds(geometry)
                .map(lambda img: (
                    img.select("SR.*")
                    .multiply(ee.Number(img.get("REFLECTANCE_MULT_BAND_3")))
                    .add(ee.Number(img.get("REFLECTANCE_ADD_BAND_2")))
                    .normalizedDifference(["SR_B5", "SR_B4"])
                    .rename("ndvi")
                    .clip(geometry)
                    .copyProperties(img, ["system:time_start"])
                ))
            )

        landsat8 = landsat_ndvi("LANDSAT/LC08/C02/T1_L2")
        landsat9 = landsat_ndvi("LANDSAT/LC09/C02/T1_L2")

        sentinel2 = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterDate(start_date, end_date)
            .filterBounds(geometry)
            .map(lambda img: (
                img.select("B.*")
                .multiply(0.0001)
                .normalizedDifference(["B8", "B4"])
                .rename("ndvi")
                .clip(geometry)
                .copyProperties(img, ["system:time_start"])
            ))
        )

        ndvi_collection = landsat8.merge(landsat9).merge(sentinel2)

        # ==================================================
        # 3) MONTHLY NDVI
        # ==================================================
        start = ee.Date(start_date)
        end = ee.Date(end_date)

        month_count = end.difference(start, "month").add(1)
        month_starts = ee.List.sequence(0, month_count.subtract(1)).map(
            lambda m: start.advance(m, "month")
        )

        def monthly_composite(date):
            date = ee.Date(date)
            col = ndvi_collection.filterDate(date, date.advance(1, "month"))

            img = ee.Image(
                ee.Algorithms.If(
                    col.size().gt(0),
                    col.median(),
                    ee.Image.constant(0).rename("ndvi").updateMask(ee.Image(0))
                )
            ).clip(geometry)

            return img.set("system:time_start", date.millis())

        monthly_ndvi = ee.ImageCollection(month_starts.map(monthly_composite))

        # ==================================================
        # 4) NDVI AREA CALCULATION (SUGARCANE ONLY)
        # ==================================================
        def area_calc(img):
            mask = img.gte(ndvi_threshold)
            area = (
                ee.Image.pixelArea()
                .divide(10000)
                .updateMask(mask)
                .reduceRegion(
                    reducer=ee.Reducer.sum(),
                    geometry=geometry,
                    scale=30,
                    maxPixels=1e13
                )
                .get("area")
            )

            return ee.Feature(None, {
                "month": ee.Date(img.get("system:time_start")).format("YYYY-MM"),
                "area_ha": area
            })

        ndvi_area_fc = ee.FeatureCollection(monthly_ndvi.map(area_calc))

        # ==================================================
        # 5) FINAL TILE IMAGE (VISUAL)
        # ==================================================
        mean_ndvi = monthly_ndvi.mean()

        # High NDVI (Sugarcane)
        sugarcane_mask = mean_ndvi.gte(ndvi_threshold).selfMask()

        # NDVI 0.30–0.34 (Blue)
        moderate_ndvi_mask = (
            mean_ndvi.gte(0.30)
            .And(mean_ndvi.lte(0.34))
            .selfMask()
        )

        black_bg = ee.Image.constant(0).clip(geometry).visualize(
            min=0,
            max=1,
            palette=["000000"]
        )

        sugarcane_vis = sugarcane_mask.visualize(
            palette=["00FF00"]  # Green
        )

        moderate_ndvi_vis = moderate_ndvi_mask.visualize(
            palette=["0000FF"]  # Blue
        )

        boundary = (
            ee.Image()
            .byte()
            .paint(
                featureCollection=ee.FeatureCollection([ee.Feature(geometry)]),
                color=1,
                width=2
            )
            .visualize(palette=["FFFFFF"])
        )

        final_viz = (
            black_bg
            .blend(moderate_ndvi_vis)
            .blend(sugarcane_vis)
            .blend(boundary)
        )

        tile_url = final_viz.getMapId()["tile_fetcher"].url_format

        # ==================================================
        # 6) EXPORT GEO-TIFF TO GOOGLE DRIVE
        # ==================================================
        export_name = f"{plot_name}_{start_date}_{end_date}"

        task = ee.batch.Export.image.toDrive(
            image=final_viz,
            description=export_name,
            folder="sugarcane_ndvi_exports",
            fileNamePrefix=export_name,
            region=geometry,
            scale=30,
            maxPixels=1e13,
            fileFormat="GEO_TIFF"
        )

        task.start()

        # ==================================================
        # 7) RESPONSE
        # ==================================================
        return {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "geometry": response_geometry,
                "properties": {
                    "plot_id": plot_name,
                    "tile_url": tile_url,
                    "data_source": "Landsat 8/9 + Sentinel-2 NDVI",
                    "start_date": start_date,
                    "end_date": end_date,
                    "ndvi_threshold": ndvi_threshold,
                    "ndvi_classes": {
                        "sugarcane": f">= {ndvi_threshold} (green)",
                        "moderate_vegetation": "0.30–0.34 (blue)"
                    },
                    "drive_export": {
                        "status": "STARTED",
                        "folder": "sugarcane_ndvi_exports",
                        "file_prefix": export_name,
                        "file_format": "GEO_TIFF",
                        "ee_account_note": "Exported to the same Google Drive account used for Earth Engine initialization"
                    },
                    "last_updated": datetime.now().isoformat(),
                }
            }],
            "ndvi_area_summary": ndvi_area_fc.getInfo()
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"NDVI detection failed: {e}")

@app.post("/NDWIDetection")
async def detect_ndwi(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    end_date: str = Query(
        default_factory=lambda: (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    ),
    start_date: str = Depends(default_start_date),
    db: Session = Depends(get_db),
):
    try:
        # ==================================================
        # GEOMETRY SELECTION
        # ==================================================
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
                return {"type": "FeatureCollection", "features": [], "area_summary": {"total_area_hectare": 0, "water_area_hectare": 0, "water_area_percentage": 0}, "message": "District boundary not found. Check district name."}

            plot_name = row["district_name"]
            geometry = ee.Geometry(row["geometry"])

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
                return {"type": "FeatureCollection", "features": [], "area_summary": {"total_area_hectare": 0, "water_area_hectare": 0, "water_area_percentage": 0}, "message": "Subdistrict boundary not found. Check district and subdistrict names."}

            plot_name = row["sub_dist"]
            geometry = ee.Geometry(row["geometry"])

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
                {
                    "district": district,
                    "subdistrict": subdistrict,
                    "village": village,
                },
            ).mappings().first()

            if not row:
                return {"type": "FeatureCollection", "features": [], "area_summary": {"total_area_hectare": 0, "water_area_hectare": 0, "water_area_percentage": 0}, "message": "Village boundary not found. Check district, subdistrict and village names."}

            plot_name = row["village_name"]
            geometry = ee.Geometry(row["geometry"])

        else:
            raise HTTPException(400, "Invalid input combination")

        # ==================================================
        # SENTINEL-2 COLLECTION
        # ==================================================
        collection = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(geometry)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", 20))
        )

        image_count = collection.size().getInfo()
        if image_count == 0:
            return {
                "type": "FeatureCollection",
                "features": [],
                "area_summary": {
                    "total_area_hectare": 0,
                    "water_area_hectare": 0,
                    "water_area_percentage": 0,
                },
                "message": "No Sentinel-2 images found for this location and date range. Try a different date or reduce cloud filter.",
            }

        latest = ee.Image(collection.sort("system:time_start", False).first())
        latest_date = (
            ee.Date(latest.get("system:time_start"))
            .format("YYYY-MM-dd")
            .getInfo()
        )

        image = collection.median().clip(geometry)

        # ==================================================
        # NDWI COMPUTATION
        # ==================================================
        ndwi = image.normalizedDifference(["B3", "B8"]).rename("NDWI")

        # Water threshold
        water_mask = ndwi.gt(0.15)

        # ==================================================
        # VISUALIZATION
        # ==================================================
        visual = (
            water_mask.selfMask()
            .visualize(min=0, max=1, palette=["0000ff"])
            .clip(geometry)
        )
        tile_url = visual.getMapId()["tile_fetcher"].url_format

        # ==================================================
        # AREA CALCULATION (HECTARES)
        # ==================================================
        pixel_area_ha = ee.Image.pixelArea().divide(10000)

        total_area_ha = (
            pixel_area_ha.reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=geometry,
                scale=10,
                bestEffort=True,
            )
            .get("area")
            .getInfo()
        )

        water_area_ha = (
            pixel_area_ha.updateMask(water_mask)
            .reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=geometry,
                scale=10,
                bestEffort=True,
            )
            .get("area")
            .getInfo()
            or 0
        )

        water_area_percentage = (
            round((water_area_ha / total_area_ha) * 100, 2)
            if total_area_ha
            else 0
        )

        # ==================================================
        # GEOJSON FEATURE
        # ==================================================
        feature = {
            "type": "Feature",
            "geometry": row["geometry"],
            "properties": {
                "plot_name": plot_name,
                "start_date": start_date,
                "end_date": end_date,
                "latest_image_date": latest_date,
                "image_count": image_count,
                "tile_url": tile_url,
                "last_updated": datetime.utcnow().isoformat(),
            },
        }

        return {
            "type": "FeatureCollection",
            "features": [feature],
            "area_summary": {
                "total_area_hectare": round(total_area_ha, 2),
                "water_area_hectare": round(water_area_ha, 2),
                "water_area_percentage": water_area_percentage,
            },
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"NDWI detection failed: {str(e)}",
        )

@app.post("/CanopyHeightAgeStructure")
async def canopy_height_age_structure(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    db: Session = Depends(get_db),
):
    try:
        # ==================================================
        # GEOMETRY SELECTION
        # ==================================================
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
                raise HTTPException(404, "District boundary not found")
            plot_name = row["district_name"]
            geometry = ee.Geometry(row["geometry"])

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
                raise HTTPException(404, "Subdistrict boundary not found")
            plot_name = row["sub_dist"]
            geometry = ee.Geometry(row["geometry"])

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
                {
                    "district": district,
                    "subdistrict": subdistrict,
                    "village": village,
                },
            ).mappings().first()
            if not row:
                raise HTTPException(404, "Village boundary not found")
            plot_name = row["village_name"]
            geometry = ee.Geometry(row["geometry"])

        else:
            raise HTTPException(400, "Invalid input combination")

        # ==================================================
        # Load Canopy Height
        # ==================================================
        canopy = (
            ee.ImageCollection(
                "projects/meta-forest-monitoring-okw37/assets/CanopyHeight"
            )
            .mosaic()
            .rename("height")
            .clip(geometry)
        )

        forest = canopy.updateMask(canopy.gt(2))  # ignore shrubs/grass

        # ==================================================
        # Height statistics
        # ==================================================
        scale = 100
        stats = forest.reduceRegion(
            reducer=ee.Reducer.mean()
            .combine(ee.Reducer.min(), "", True)
            .combine(ee.Reducer.max(), "", True)
            .combine(ee.Reducer.percentile([99]), "", True),
            geometry=geometry,
            scale=scale,
            bestEffort=True,
            maxPixels=1e13,
        )

        mean_h = stats.get("height_mean").getInfo()
        min_h = stats.get("height_min").getInfo()
        max_h = stats.get("height_max").getInfo()
        p99_h = stats.get("height_p99").getInfo()

        # ==================================================
        # Age-class masks (height → age proxy)
        # ==================================================
        age_classes = {
            "young": canopy.gt(2).And(canopy.lte(6)),
            "mid_age": canopy.gt(6).And(canopy.lte(12)),
            "mature": canopy.gt(12).And(canopy.lte(20)),
            "old_age": canopy.gt(20),
        }

        pixel_area = ee.Image.pixelArea()
        forest_mask = canopy.gt(2)

        total_area = (
            pixel_area.updateMask(forest_mask)
            .reduceRegion(
                ee.Reducer.sum(),
                geometry,
                scale=10,
                bestEffort=True,
                maxPixels=1e13,
            )
            .get("area")
        )

        total_area_val = ee.Number(total_area)

        age_percentages = {}
        for label, mask in age_classes.items():
            area = (
                pixel_area.updateMask(mask)
                .reduceRegion(
                    ee.Reducer.sum(),
                    geometry,
                    scale=10,
                    bestEffort=True,
                    maxPixels=1e13,
                )
                .get("area")
            )
            pct = ee.Number(area).divide(total_area_val).multiply(100)
            age_percentages[label] = pct.getInfo()

        # ==================================================
        # Visualization (Green → Yellow → Orange → Red)
        # ==================================================
        vis = {
            "min": 2,
            "max": 30,
            "palette": [
                "#00FF00",  # Green  - low canopy
                "#FFFF00",  # Yellow - mid canopy
                "#FFA500",  # Orange - tall canopy
                "#FF0000",  # Red    - very tall canopy
            ],
        }

        visual = forest.visualize(**vis).clip(geometry)
        tile_url = visual.getMapId()["tile_fetcher"].url_format

        # ==================================================
        # GeoJSON Feature
        # ==================================================
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": row["geometry"]["coordinates"],
            },
            "properties": {
                "plot_name": plot_name,
                "tile_url": tile_url,
                "last_updated": datetime.now().isoformat(),
            },
        }

        # ==================================================
        # Final Response
        # ==================================================
        return {
            "type": "FeatureCollection",
            "features": [feature],
            "canopy_summary": {
                "mean_height_m": mean_h,
                "min_height_m": min_h,
                "max_height_m": max_h,
                "p99_height_m": p99_h,
                "age_structure_percentages": {
                    "mid_age_percentage": round(age_percentages["mid_age"], 2),
                    "mature_percentage": round(age_percentages["mature"], 2),
                    "old_age_percentage": round(age_percentages["old_age"], 2),
                },
            },
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Canopy height age-structure analysis failed: {str(e)}",
        )
@app.post("/CanopyHeightAgeStructureclasswise")
async def canopy_height_age_structure(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    force_fresh: bool = Query(False, description="Bypass cache and recompute"),
    db: Session = Depends(get_db),
):
    if not force_fresh:
        cached = get_latest_stored_canopy_height(db, district, subdistrict, village)
        if cached:
            return {**cached, "from_cache": True}
    try:
        # ==================================================
        # GEOMETRY SELECTION
        # ==================================================
        ctx = get_geometry_for_analysis(db, district, subdistrict, village)
        row, geometry, plot_name = ctx["row"], ctx["geometry"], ctx["plot_name"]

        # ==================================================
        # CANOPY HEIGHT IMAGE
        # ==================================================
        canopy = (
            ee.ImageCollection(
                "projects/meta-forest-monitoring-okw37/assets/CanopyHeight"
            )
            .mosaic()
            .rename("height")
            .clip(geometry)
        )

        # ==================================================
        # HEIGHT STATISTICS
        # ==================================================
        forest = canopy.updateMask(canopy.gt(2))

        stats = forest.reduceRegion(
            reducer=ee.Reducer.mean()
            .combine(ee.Reducer.min(), "", True)
            .combine(ee.Reducer.max(), "", True)
            .combine(ee.Reducer.percentile([99]), "", True),
            geometry=geometry,
            scale=100,
            bestEffort=True,
            maxPixels=1e13,
        )

        # ==================================================
        # AGE CLASSES (HEIGHT PROXY)
        # ==================================================
        age_classes = {
            "young": {
                "mask": canopy.gt(2).And(canopy.lte(6)),
                "color": "#00FF00",
            },
            "mid_age": {
                "mask": canopy.gt(6).And(canopy.lte(12)),
                "color": "#FFFF00",
            },
            "mature": {
                "mask": canopy.gt(12).And(canopy.lte(20)),
                "color": "#FFA500",
            },
            "old_age": {
                "mask": canopy.gt(20),
                "color": "#FF0000",
            },
        }

        pixel_area = ee.Image.pixelArea()
        class_results = {}

        for cls, cfg in age_classes.items():
            masked = canopy.updateMask(cfg["mask"])

            # ---- AREA (ha)
            area_m2 = (
                pixel_area.updateMask(cfg["mask"])
                .reduceRegion(
                    reducer=ee.Reducer.sum(),
                    geometry=geometry,
                    scale=10,
                    bestEffort=True,
                    maxPixels=1e13,
                )
                .get("area")
            )

            area_ha = ee.Number(area_m2).divide(10000).getInfo()

            # ---- CLASS-ONLY TILE
            vis = {
                "min": 0,
                "max": 30,
                "palette": [cfg["color"]],
            }

            tile = masked.visualize(**vis).clip(geometry)
            tile_url = tile.getMapId()["tile_fetcher"].url_format

            class_results[cls] = {
                "tile_url": tile_url,
                "area_hectares": round(area_ha, 2),
            }

        # ==================================================
        # FINAL RESPONSE
        # ==================================================
        response = {
            "plot_name": plot_name,
            "geometry": row["geometry"],
            "canopy_summary": {
                "mean_height_m": stats.get("height_mean").getInfo(),
                "min_height_m": stats.get("height_min").getInfo(),
                "max_height_m": stats.get("height_max").getInfo(),
                "p99_height_m": stats.get("height_p99").getInfo(),
            },
            "age_classes": class_results,
            "last_updated": datetime.now().isoformat(),
        }
        save_canopy_height(db, district, subdistrict, village, response)
        return response

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Canopy height age-structure analysis failed: {str(e)}",
        )

@app.post("/boundary-to-shapefile")
async def boundary_to_shapefile(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    db: Session = Depends(get_db),
):
    try:
        # ==================================================
        # DETERMINE OUTPUT NAME (PRIORITY-BASED)
        # ==================================================
        raw_name = village or subdistrict or district
        output_name = (
            raw_name
            .strip()
            .lower()
            .replace(" ", "_")
        )

        # ==================================================
        # GEOMETRY SELECTION FROM DATABASE
        # ==================================================
        if district and not subdistrict and not village:
            row = db.execute(
                text("""
                    SELECT d.district_name AS name,
                           ST_AsGeoJSON(d.geom)::json AS geometry
                    FROM districts d
                    WHERE LOWER(d.district_name) = LOWER(:district)
                    LIMIT 1
                """),
                {"district": district},
            ).mappings().first()

        elif district and subdistrict and not village:
            row = db.execute(
                text("""
                    SELECT v.sub_dist AS name,
                           ST_AsGeoJSON(ST_Union(b.geom))::json AS geometry
                    FROM village v
                    JOIN village_boundaries b ON b.village_id = v.id
                    WHERE LOWER(v.district) = LOWER(:district)
                      AND LOWER(v.sub_dist) = LOWER(:subdistrict)
                    GROUP BY v.sub_dist
                """),
                {"district": district, "subdistrict": subdistrict},
            ).mappings().first()

        elif district and subdistrict and village:
            row = db.execute(
                text("""
                    SELECT v.village_name AS name,
                           ST_AsGeoJSON(b.geom)::json AS geometry
                    FROM village v
                    JOIN village_boundaries b ON b.village_id = v.id
                    WHERE LOWER(v.district) = LOWER(:district)
                      AND LOWER(v.sub_dist) = LOWER(:subdistrict)
                      AND LOWER(v.village_name) = LOWER(:village)
                    LIMIT 1
                """),
                {
                    "district": district,
                    "subdistrict": subdistrict,
                    "village": village,
                },
            ).mappings().first()

        else:
            raise HTTPException(400, "Invalid input combination")

        if not row:
            raise HTTPException(404, "Boundary not found")

        # ==================================================
        # BUILD GEODATAFRAME
        # ==================================================
        geom = shape(row["geometry"])

        gdf = gpd.GeoDataFrame(
            [{
                "name": row["name"],
                "district": district,
                "subdistrict": subdistrict,
                "village": village,
                "created_at": datetime.utcnow().isoformat(),
            }],
            geometry=[geom],
            crs="EPSG:4326",
        )

        # ==================================================
        # WRITE SHAPEFILE (WINDOWS SAFE)
        # ==================================================
        tmp_dir = tempfile.mkdtemp()

        shp_path = os.path.join(tmp_dir, f"{output_name}.shp")
        gdf.to_file(shp_path, driver="ESRI Shapefile")

        zip_tmp = tempfile.NamedTemporaryFile(
            suffix=".zip",
            delete=False,
        )
        zip_path = zip_tmp.name
        zip_tmp.close()

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
            for ext in [".shp", ".shx", ".dbf", ".prj", ".cpg"]:
                f = shp_path.replace(".shp", ext)
                if os.path.exists(f):
                    zipf.write(f, arcname=os.path.basename(f))

        return FileResponse(
            zip_path,
            media_type="application/zip",
            filename=f"{output_name}_boundary.zip",
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Shapefile generation failed: {str(e)}",
        )
@app.post("/boundary-to-kml")
async def boundary_to_kml(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    db: Session = Depends(get_db),
):
    try:
        # ==================================================
        # DETERMINE OUTPUT NAME (PRIORITY-BASED)
        # village > subdistrict > district
        # ==================================================
        raw_name = village or subdistrict or district
        output_name = (
            raw_name
            .strip()
            .lower()
            .replace(" ", "_")
        )

        # ==================================================
        # GEOMETRY SELECTION FROM DATABASE
        # ==================================================
        if district and not subdistrict and not village:
            row = db.execute(
                text("""
                    SELECT d.district_name AS name,
                           ST_AsGeoJSON(d.geom)::json AS geometry
                    FROM districts d
                    WHERE LOWER(d.district_name) = LOWER(:district)
                    LIMIT 1
                """),
                {"district": district},
            ).mappings().first()

        elif district and subdistrict and not village:
            row = db.execute(
                text("""
                    SELECT v.sub_dist AS name,
                           ST_AsGeoJSON(ST_Union(b.geom))::json AS geometry
                    FROM village v
                    JOIN village_boundaries b ON b.village_id = v.id
                    WHERE LOWER(v.district) = LOWER(:district)
                      AND LOWER(v.sub_dist) = LOWER(:subdistrict)
                    GROUP BY v.sub_dist
                """),
                {"district": district, "subdistrict": subdistrict},
            ).mappings().first()

        elif district and subdistrict and village:
            row = db.execute(
                text("""
                    SELECT v.village_name AS name,
                           ST_AsGeoJSON(b.geom)::json AS geometry
                    FROM village v
                    JOIN village_boundaries b ON b.village_id = v.id
                    WHERE LOWER(v.district) = LOWER(:district)
                      AND LOWER(v.sub_dist) = LOWER(:subdistrict)
                      AND LOWER(v.village_name) = LOWER(:village)
                    LIMIT 1
                """),
                {
                    "district": district,
                    "subdistrict": subdistrict,
                    "village": village,
                },
            ).mappings().first()

        else:
            raise HTTPException(400, "Invalid input combination")

        if not row:
            raise HTTPException(404, "Boundary not found")

        # ==================================================
        # BUILD GEODATAFRAME
        # ==================================================
        geom = shape(row["geometry"])

        gdf = gpd.GeoDataFrame(
            [{
                "name": row["name"],
                "district": district,
                "subdistrict": subdistrict,
                "village": village,
                "created_at": datetime.utcnow().isoformat(),
            }],
            geometry=[geom],
            crs="EPSG:4326",
        )

        # ==================================================
        # WRITE KML (WINDOWS SAFE)
        # ==================================================
        tmp_kml = tempfile.NamedTemporaryFile(
            suffix=".kml",
            delete=False,
        )
        kml_path = tmp_kml.name
        tmp_kml.close()

        gdf.to_file(kml_path, driver="KML")

        return FileResponse(
            kml_path,
            media_type="application/vnd.google-earth.kml+xml",
            filename=f"{output_name}.kml",
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"KML generation failed: {str(e)}",
        )


@app.post("/ndvi-sugarcane-detection")
async def ndvi_sugarcane_detection(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    month: int | None = Query(None, ge=1, le=12),
    db: Session = Depends(get_db),
):
    try:
        # ==================================================
        # 1) GEOMETRY SELECTION
        # ==================================================
        geometry = None
        plot_name = None

        if district and not subdistrict and not village:
            row = db.execute(
                text("""
                    SELECT district_name,
                           ST_AsGeoJSON(geom)::json AS geometry
                    FROM districts
                    WHERE LOWER(district_name) = LOWER(:district)
                    LIMIT 1
                """),
                {"district": district},
            ).mappings().first()
            if not row:
                raise HTTPException(404, "District not found")

            plot_name = row["district_name"]
            geometry = ee.Geometry(row["geometry"])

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

            plot_name = row["sub_dist"]
            geometry = ee.Geometry(row["geometry"])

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

            plot_name = row["village_name"]
            geometry = ee.Geometry(row["geometry"])

        else:
            raise HTTPException(400, "Invalid input combination")

        # ==================================================
        # 2) MONTH + YEAR RESOLUTION (FIXED)
        # ==================================================
        now = datetime.utcnow()
        resolved_month = month if month is not None else now.month
        resolved_year = now.year - 1 if resolved_month > now.month else now.year

        start_date = datetime(resolved_year, resolved_month, 1)
        end_date = datetime(
            resolved_year + (resolved_month == 12),
            1 if resolved_month == 12 else resolved_month + 1,
            1
        )

        # ==================================================
        # 3) NDVI THRESHOLDS (UNCHANGED)
        # ==================================================
        ndvi_ranges = {
            10: (0.63, 0.65),
            11: (0.63, 0.67),
            12: (0.63, 0.69),
            1:  (0.63, 0.71),
        }
        ndvi_min, ndvi_max = ndvi_ranges.get(resolved_month, (0.60, 0.63))

        # ==================================================
        # 4) CANOPY HEIGHT (TREE REMOVAL)
        # ==================================================
        canopy = (
            ee.ImageCollection(
                "projects/meta-forest-monitoring-okw37/assets/CanopyHeight"
            )
            .mosaic()
            .rename("height")
            .clip(geometry)
        )

        # Trees ≥ 8 m → removed completely
        non_tree_mask = canopy.lt(8)

        # ==================================================
        # 5) NDVI COLLECTIONS
        # ==================================================
        def landsat_ndvi(collection_id):
            return (
                ee.ImageCollection(collection_id)
                .filterDate(start_date.isoformat(), end_date.isoformat())
                .filterBounds(geometry)
                .map(lambda img: (
                    img.select(["SR_B5", "SR_B4"])
                    .multiply(0.0000275)
                    .add(-0.2)
                    .normalizedDifference(["SR_B5", "SR_B4"])
                    .rename("ndvi")
                    .clip(geometry)
                ))
            )

        landsat8 = landsat_ndvi("LANDSAT/LC08/C02/T1_L2")
        landsat9 = landsat_ndvi("LANDSAT/LC09/C02/T1_L2")

        def mask_s2_clouds(img):
            scl = img.select("SCL")
            return img.updateMask(
                scl.neq(3)
                .And(scl.neq(8))
                .And(scl.neq(9))
                .And(scl.neq(10))
            )

        sentinel2 = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterDate(start_date.isoformat(), end_date.isoformat())
            .filterBounds(geometry)
            .map(mask_s2_clouds)
            .map(lambda img: (
                img.select(["B8", "B4"])
                .multiply(0.0001)
                .normalizedDifference(["B8", "B4"])
                .rename("ndvi")
                .clip(geometry)
            ))
        )

        ndvi_collection = landsat8.merge(landsat9).merge(sentinel2)

        # ==================================================
        # 6) MONTHLY NDVI
        # ==================================================
        monthly_ndvi = ee.Image(
            ee.Algorithms.If(
                ndvi_collection.size().gt(0),
                ndvi_collection.median(),
                ee.Image.constant(0).rename("ndvi").updateMask(ee.Image(0))
            )
        )

        # ==================================================
        # 7) FINAL NDVI MASK (NDVI + NON-TREE)
        # ==================================================
        ndvi_mask = (
            monthly_ndvi.gte(ndvi_min)
            .And(monthly_ndvi.lte(ndvi_max))
            .And(non_tree_mask)
        )

        # ==================================================
        # 8) AREA CALCULATION (TREES EXCLUDED)
        # ==================================================
        area_ha = (
            ee.Image.pixelArea()
            .divide(10000)
            .rename("area")
            .updateMask(ndvi_mask)
            .reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=geometry,
                scale=30,
                maxPixels=1e13
            )
            .get("area")
        )

        # ==================================================
        # 9) VISUALIZATION (BLACK + GREEN, TREES REMOVED)
        # ==================================================
        non_tree_only = non_tree_mask.selfMask()

        black_bg = (
            ee.Image.constant(0)
            .updateMask(non_tree_only)
            .visualize(palette=["000000"])
        )

        green_cane = (
            ndvi_mask
            .selfMask()
            .visualize(palette=["00FF00"])
        )

        final_viz = black_bg.blend(green_cane)
        tile_url = final_viz.getMapId()["tile_fetcher"].url_format

        # ==================================================
        # 10) RESPONSE (NO EXPORT)
        # ==================================================
        return {
            "plot_id": plot_name,
            "year": resolved_year,
            "month": calendar.month_name[resolved_month],
            "ndvi_range": [ndvi_min, ndvi_max],
            "tree_canopy_excluded_m": 8,
            "area_ha": area_ha.getInfo(),
            "tile_url": tile_url,
            "last_updated": datetime.utcnow().isoformat()
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"NDVI sugarcane detection failed: {str(e)}"
        )



@app.post("/land-surface-temperature")
async def land_surface_temperature(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    start_date: str = Query(...),
    end_date: str = Query(...),
    db: Session = Depends(get_db),
):
    try:
        # ==================================================
        # 1) GEOMETRY SELECTION (UNCHANGED)
        # ==================================================
        geometry = None
        response_geometry = None
        plot_name = None

        if district and not subdistrict and not village:
            row = db.execute(
                text("""
                    SELECT district_name,
                           ST_AsGeoJSON(geom)::json AS geometry
                    FROM districts
                    WHERE LOWER(district_name) = LOWER(:district)
                    LIMIT 1
                """),
                {"district": district},
            ).mappings().first()
            if not row:
                raise HTTPException(404, "District not found")

            plot_name = row["district_name"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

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

            plot_name = row["sub_dist"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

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

            plot_name = row["village_name"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

        else:
            raise HTTPException(400, "Invalid input combination")

        # ==================================================
        # 2) LANDSAT LST COLLECTION (L8 + L9)
        # ==================================================
        def landsat_lst(collection_id):
            return (
                ee.ImageCollection(collection_id)
                .filterDate(start_date, end_date)
                .filterBounds(geometry)
                .filter(ee.Filter.lt("CLOUD_COVER", 10))
                .select("ST_B10")
                .map(lambda img: (
                    img.multiply(0.00341802)
                       .add(149.0)
                       .subtract(273.15)
                       .rename("LST_C")
                       .clip(geometry)
                       .copyProperties(img, ["system:time_start"])
                ))
            )

        lst_collection = (
            landsat_lst("LANDSAT/LC08/C02/T1_L2")
            .merge(landsat_lst("LANDSAT/LC09/C02/T1_L2"))
        )

        # ==================================================
        # 3) LAST 12 MONTHS COMPOSITES
        # ==================================================
        end = ee.Date(end_date)
        start = end.advance(-11, "month")

        months = ee.List.sequence(0, 11).map(
            lambda m: start.advance(m, "month")
        )

        def monthly_lst(date):
            date = ee.Date(date)
            col = lst_collection.filterDate(date, date.advance(1, "month"))

            img = ee.Image(
                ee.Algorithms.If(
                    col.size().gt(0),
                    col.mean(),
                    ee.Image.constant(0).rename("LST_C").updateMask(ee.Image(0))
                )
            )

            mean_val = img.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=geometry,
                scale=30,
                maxPixels=1e13
            ).get("LST_C")

            return ee.Feature(None, {
                "month": date.format("YYYY-MM"),
                "mean_lst_c": mean_val
            })

        lst_timeseries_fc = ee.FeatureCollection(months.map(monthly_lst))

        # ==================================================
        # 4) TILE VISUALIZATION (MEAN OF 12 MONTHS)
        # ==================================================
        lst_mean = lst_collection.mean().clip(geometry)

        lst_vis = {
            "min": 20,
            "max": 45,
            "palette": ["0000FF", "00FFFF", "00FF00", "FFFF00", "FFA500", "FF0000"]
        }

        lst_viz = lst_mean.visualize(**lst_vis)

        boundary = (
            ee.Image()
            .byte()
            .paint(
                featureCollection=ee.FeatureCollection([ee.Feature(geometry)]),
                color=1,
                width=2
            )
            .visualize(palette=["FFFFFF"])
        )

        final_viz = lst_viz.blend(boundary)
        tile_url = final_viz.getMapId()["tile_fetcher"].url_format

        # ==================================================
        # 5) RESPONSE
        # ==================================================
        return {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "geometry": response_geometry,
                "properties": {
                    "plot_id": plot_name,
                    "tile_url": tile_url,
                    "data_source": "Landsat 8/9 C2 L2 – LST",
                    "start_date": start_date,
                    "end_date": end_date,
                    "last_updated": datetime.now().isoformat(),
                }
            }],
            "lst_monthly_timeseries": lst_timeseries_fc.getInfo()
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"LST processing failed: {e}")
    
@app.post("/land-surface-temperatureclasswisearea")
async def land_surface_temperature(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    start_date: str = Query(...),
    end_date: str = Query(...),
    db: Session = Depends(get_db),
):
    try:
        from datetime import datetime
        import ee
        from sqlalchemy import text
        from fastapi import HTTPException

        # ==================================================
        # 1) GEOMETRY
        # ==================================================
        geometry = None
        response_geometry = None
        plot_name = None

        if district and not subdistrict and not village:
            row = db.execute(
                text("""
                    SELECT district_name,
                           ST_AsGeoJSON(geom)::json AS geometry
                    FROM districts
                    WHERE LOWER(district_name) = LOWER(:district)
                    LIMIT 1
                """),
                {"district": district},
            ).mappings().first()
            if not row:
                raise HTTPException(404, "District not found")
            plot_name = row["district_name"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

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
            plot_name = row["sub_dist"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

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
            plot_name = row["village_name"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]
        else:
            raise HTTPException(400, "Invalid input combination")

        # ==================================================
        # 2) LANDSAT LST
        # ==================================================
        def landsat_lst(cid):
            return (
                ee.ImageCollection(cid)
                .filterDate(start_date, end_date)
                .filterBounds(geometry)
                .filter(ee.Filter.lt("CLOUD_COVER", 10))
                .select("ST_B10")
                .map(lambda img:
                    img.multiply(0.00341802)
                       .add(149.0)
                       .subtract(273.15)
                       .rename("LST_C")
                       .clip(geometry)
                       .copyProperties(img, ["system:time_start"])
                )
            )

        lst_collection = (
            landsat_lst("LANDSAT/LC08/C02/T1_L2")
            .merge(landsat_lst("LANDSAT/LC09/C02/T1_L2"))
        )

        lst_mean = lst_collection.mean().clip(geometry)

        # ==================================================
        # 3) CLASSIFY
        # ==================================================
        lst_classes = (
            lst_mean.expression(
                "b < 25 ? 1 : b < 30 ? 2 : b < 35 ? 3 : b < 40 ? 4 : 5",
                {"b": lst_mean}
            )
            .toInt()
            .rename("lst_class")
        )

        # ==================================================
        # 4) AREA STATS
        # ==================================================
        area_image = ee.Image.pixelArea().addBands(lst_classes)

        area_stats = area_image.reduceRegion(
            reducer=ee.Reducer.sum().group(1, "lst_class"),
            geometry=geometry,
            scale=30,
            maxPixels=1e13
        )

        groups = ee.List(area_stats.get("groups"))

        def to_feature(g):
            g = ee.Dictionary(g)
            return ee.Feature(None, {
                "class_id": ee.Number(g.get("lst_class")).int(),
                "area_hectare": ee.Number(g.get("sum")).divide(10000)
            })

        classwise = ee.FeatureCollection(groups.map(to_feature)).getInfo()

        # add labels
        labels = {
            1: "< 25 °C",
            2: "25–30 °C",
            3: "30–35 °C",
            4: "35–40 °C",
            5: "> 40 °C",
        }

        for f in classwise["features"]:
            cid = f["properties"]["class_id"]
            f["properties"]["class_label"] = labels[cid]

        # ==================================================
        # 5) TILES
        # ==================================================
        class_palette = ["0000FF", "00FF00", "FFFF00", "FFA500", "FF0000"]

        # continuous
        lst_viz = lst_mean.visualize(
            min=20, max=45,
            palette=["0000FF", "00FFFF", "00FF00", "FFFF00", "FFA500", "FF0000"]
        )

        # combined classes
        class_viz = lst_classes.visualize(min=1, max=5, palette=class_palette)

        # per class (SOLID)
        class_tiles = {}
        for cid in [1, 2, 3, 4, 5]:
            mask = lst_classes.eq(cid)
            solid = ee.Image(1).updateMask(mask)
            viz = solid.visualize(min=0, max=1, palette=[class_palette[cid-1]])
            class_tiles[cid] = viz

        # boundary
        boundary = (
            ee.Image()
            .byte()
            .paint(ee.FeatureCollection([ee.Feature(geometry)]), 1, 2)
            .visualize(palette=["FFFFFF"])
        )

        lst_tile_url = lst_viz.blend(boundary).getMapId()["tile_fetcher"].url_format
        combined_class_tile_url = class_viz.blend(boundary).getMapId()["tile_fetcher"].url_format

        class_tile_urls = {
            labels[k]: v.blend(boundary).getMapId()["tile_fetcher"].url_format
            for k, v in class_tiles.items()
        }

        # ==================================================
        # 6) RESPONSE
        # ==================================================
        return {
            "plot_id": plot_name,
            "geometry": response_geometry,
            "lst_tile_url": lst_tile_url,
            "lst_class_combined_tile": combined_class_tile_url,
            "lst_class_tiles": class_tile_urls,
            "lst_classwise_area_hectare": classwise,
            "start_date": start_date,
            "end_date": end_date,
            "last_updated": datetime.now().isoformat(),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"LST processing failed: {e}")


@app.post("/methane-concentration")
async def methane_concentration(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    start_date: str = Query(...),
    end_date: str = Query(...),
    db: Session = Depends(get_db),
):
    try:
        # ==================================================
        # 1) GEOMETRY SELECTION
        # ==================================================
        geometry = None
        response_geometry = None
        plot_name = None

        if district and not subdistrict and not village:
            row = db.execute(
                text("""
                    SELECT district_name,
                           ST_AsGeoJSON(geom)::json AS geometry
                    FROM districts
                    WHERE LOWER(district_name) = LOWER(:district)
                    LIMIT 1
                """),
                {"district": district},
            ).mappings().first()
            if not row:
                raise HTTPException(404, "District not found")

            plot_name = row["district_name"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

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

            plot_name = row["sub_dist"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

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

            plot_name = row["village_name"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

        else:
            raise HTTPException(400, "Invalid input combination")

        # ==================================================
        # 2) SENTINEL-5P CH4 COLLECTION (FIXED)
        # ==================================================
        ch4_collection = (
            ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_CH4")
            .select("CH4_column_volume_mixing_ratio_dry_air")
            .filterBounds(geometry)
            .filterDate(start_date, end_date)
            .map(lambda img: (
                img.rename("CH4")
                   .clip(geometry)
                   .copyProperties(img, ["system:time_start"])
            ))
        )

        # ==================================================
        # 3) LAST 12 MONTHS TIME SERIES
        # ==================================================
        end = ee.Date(end_date)
        start = end.advance(-11, "month")

        months = ee.List.sequence(0, 11).map(
            lambda m: start.advance(m, "month")
        )

        def monthly_ch4(date):
            date = ee.Date(date)
            col = ch4_collection.filterDate(date, date.advance(1, "month"))

            img = ee.Image(
                ee.Algorithms.If(
                    col.size().gt(0),
                    col.mean(),
                    ee.Image.constant(0).rename("CH4").updateMask(ee.Image(0))
                )
            )

            mean_val = img.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=geometry,
                scale=10000,
                maxPixels=1e13
            ).get("CH4")

            return ee.Feature(None, {
                "month": date.format("YYYY-MM"),
                "mean_ch4_ppb": mean_val
            })

        ch4_timeseries_fc = ee.FeatureCollection(months.map(monthly_ch4))

        # ==================================================
        # 4) TILE VISUALIZATION
        # ==================================================
        ch4_mean = ch4_collection.mean().clip(geometry)

        ch4_vis = {
            "min": 1750,
            "max": 1900,
            "palette": [
                "000000", "0000FF", "800080",
                "00FFFF", "00FF00", "FFFF00", "FF0000"
            ]
        }

        ch4_viz = ch4_mean.visualize(**ch4_vis)

        boundary = (
            ee.Image()
            .byte()
            .paint(
                featureCollection=ee.FeatureCollection([ee.Feature(geometry)]),
                color=1,
                width=2
            )
            .visualize(palette=["FFFFFF"])
        )

        final_viz = ch4_viz.blend(boundary)
        tile_url = final_viz.getMapId()["tile_fetcher"].url_format

        # ==================================================
        # 5) RESPONSE
        # ==================================================
        return {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "geometry": response_geometry,
                "properties": {
                    "plot_id": plot_name,
                    "tile_url": tile_url,
                    "data_source": "Sentinel-5P OFFL L3 CH₄",
                    "unit": "ppb",
                    "start_date": start_date,
                    "end_date": end_date,
                    "last_updated": datetime.now().isoformat(),
                }
            }],
            "ch4_monthly_timeseries": ch4_timeseries_fc.getInfo()
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Methane processing failed: {e}")

# -------------------------------
# Caches (reduced sizes to avoid OOM in Docker; free-tier containers sleep, cache resets anyway)
# -------------------------------
current_cache = TTLCache(maxsize=500, ttl=3600)

et_cache = TTLCache(maxsize=300, ttl=3600)

# -------------------------------
# API CONFIG
# -------------------------------
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
# Longer timeout for Railway (cold start + first outbound request can be slow)
WEATHER_HTTP_TIMEOUT = 45.0

API_KEY = os.getenv("WEATHERAPI_KEY", "69a7059d01e243e4b7293109261201")  # Prefer env for production
WEATHERAPI_URL = "https://api.weatherapi.com/v1/current.json"

# ============================================================
# CURRENT WEATHER (WEATHERAPI.COM)
# ============================================================
@app.get("/current-weather")
async def get_curr_weather(
    request: Request,
    lat: float = Query(None, description="Latitude"),
    lon: float = Query(None, description="Longitude"),
    city: str = Query(None, description="City name (optional if lat/lon given)")
):
    # Build query
    if lat is not None and lon is not None:
        q = f"{lat},{lon}"
    elif city:
        q = city
    else:
        raise HTTPException(400, "Provide either city or lat/lon")

    # Current local hour (12:46 → 12)
    now = datetime.now()
    current_hour = now.hour

    cache_key = f"{q}_{now.date()}_{current_hour}"
    if cache_key in current_cache:
        return current_cache[cache_key]

    params = {
        "key": API_KEY,
        "q": q,
        "aqi": "yes"
    }

    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.get(WEATHERAPI_URL, params=params)
        r.raise_for_status()
        data = r.json()

    current = data["current"]

    response = {
        "location": data["location"]["name"],
        "region": data["location"]["region"],
        "country": data["location"]["country"],
        "date": now.date().isoformat(),
        "hour": current_hour,

        # Current hour snapshot
        "temperature_c": current["temp_c"],
        "humidity": current["humidity"],
        "wind_kph": current["wind_kph"],
        "precip_mm": current["precip_mm"],
        "condition": current["condition"]["text"]
    }

    current_cache[cache_key] = response
    return response


# ============================================================
# ET LOGIC (OPEN-METEO)
# ============================================================
async def fetch_current_hour_et(lat: float, lon: float):
    """Fetch ET for current hour only (12:46 → 12)"""
    now = datetime.utcnow()
    hour = now.hour
    today = now.strftime("%Y-%m-%d")

    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "et0_fao_evapotranspiration",
        "start_date": today,
        "end_date": today,
        "timezone": "auto"
    }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(OPEN_METEO_URL, params=params)
            resp.raise_for_status()
            data = resp.json()

        times = data["hourly"]["time"]
        values = data["hourly"]["et0_fao_evapotranspiration"]

        for t, v in zip(times, values):
            if int(t.split("T")[1].split(":")[0]) == hour:
                return round(v, 2) if v is not None else None

        return None

    except Exception as e:
        print(f"Error fetching current hour ET: {e}")
        return None


# ============================================================
# ET ENDPOINT
# ============================================================
@app.get("/compute-et")
async def compute_et(
    lat: float = Query(..., description="Latitude"),
    lon: float = Query(..., description="Longitude")
):
    today = date.today().strftime("%Y-%m-%d")
    hour = datetime.now().hour

    cache_key = f"et_{lat}_{lon}_{today}_{hour}"
    if cache_key in et_cache:
        return et_cache[cache_key]

    et_value = await fetch_current_hour_et(lat, lon)

    if et_value is None:
        raise HTTPException(
            status_code=500,
            detail="Failed to fetch current hour ET from Open-Meteo"
        )

    response = {
        "date": today,
        "hour": hour,
        "latitude": lat,
        "longitude": lon,
        "ET_current_hour_mm": et_value
    }

    et_cache[cache_key] = response
    return JSONResponse(response)




@app.get("/PalusVillages")
def list_villages(db: Session = Depends(get_db)):
    """List village names from database (replaces GeoJSON file)."""
    rows = db.execute(text("SELECT DISTINCT village_name FROM village WHERE village_name IS NOT NULL ORDER BY village_name")).scalars().all()
    villages = [r for r in rows if r]
    return {"count": len(villages), "villages": villages}
 
# -----------------------------
# GET FARMS BY VILLAGE (from field_boundaries)
# -----------------------------
@app.get("/farms/{village_name}")
def get_farms_by_village(village_name: str, db: Session = Depends(get_db)):
    """Return farm boundaries for village from database."""
    rows = db.execute(
        text("""
            SELECT f.id, f.field_id, f.village_name, f.area_ha,
                   ST_AsGeoJSON(ST_Simplify(f.geom, 0.002))::json AS geometry
            FROM field_boundaries f
            WHERE LOWER(TRIM(f.village_name)) = LOWER(TRIM(:village_name))
        """),
        {"village_name": village_name},
    ).mappings().all()
    if not rows:
        raise HTTPException(404, detail=f"No farms found for village: {village_name}")
    features = [
        {"type": "Feature", "properties": {"id": r["id"], "field_id": r["field_id"], "village_name": r["village_name"], "area_ha": float(r["area_ha"]) if r["area_ha"] else None}, "geometry": r["geometry"]}
        for r in rows
    ]
    return {"type": "FeatureCollection", "features": features}





@app.post("/land-surface-temperature2")
async def land_surface_temperature(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    start_date: str = Query(...),
    end_date: str = Query(...),
    db: Session = Depends(get_db),
):
    try:
        # ==================================================
        # 1) GEOMETRY SELECTION
        # ==================================================
        geometry = None
        response_geometry = None
        plot_name = None

        if district and not subdistrict and not village:
            row = db.execute(
                text("""
                    SELECT district_name,
                           ST_AsGeoJSON(geom)::json AS geometry
                    FROM districts
                    WHERE LOWER(district_name) = LOWER(:district)
                    LIMIT 1
                """),
                {"district": district},
            ).mappings().first()

            if not row:
                raise HTTPException(404, "District not found")

            plot_name = row["district_name"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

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

            plot_name = row["sub_dist"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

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

            plot_name = row["village_name"]
            geometry = ee.Geometry(row["geometry"])
            response_geometry = row["geometry"]

        else:
            raise HTTPException(400, "Invalid input combination")

        # ==================================================
        # 2) LANDSAT 8 + 9 LST COLLECTION
        # ==================================================
        def landsat_lst(collection_id):
            return (
                ee.ImageCollection(collection_id)
                .filterDate(start_date, end_date)
                .filterBounds(geometry)
                .filter(ee.Filter.lt("CLOUD_COVER", 10))
                .select("ST_B10")
                .map(lambda img:
                    img.multiply(0.00341802)
                       .add(149.0)
                       .subtract(273.15)
                       .rename("LST_C")
                       .clip(geometry)
                       .copyProperties(img, ["system:time_start"])
                )
            )

        lst_collection = (
            landsat_lst("LANDSAT/LC08/C02/T1_L2")
            .merge(landsat_lst("LANDSAT/LC09/C02/T1_L2"))
        )

        # ==================================================
        # 3) 20-DAY ROLLING WINDOW TIME SERIES (LAST 120 DAYS)
        # ==================================================
        end = ee.Date(end_date)
        window_days = 20
        num_windows = 6

        windows = ee.List.sequence(0, num_windows - 1).map(
            lambda i: end.advance(
                ee.Number(i).multiply(-window_days), "day"
            )
        )

        def window_lst(start_date):
            start_date = ee.Date(start_date)
            end_window = start_date.advance(window_days, "day")

            col = lst_collection.filterDate(start_date, end_window)

            img = ee.Image(
                ee.Algorithms.If(
                    col.size().gt(0),
                    col.mean(),
                    ee.Image.constant(0)
                        .rename("LST_C")
                        .updateMask(ee.Image(0))
                )
            )

            mean_val = img.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=geometry,
                scale=30,
                maxPixels=1e13
            ).get("LST_C")

            return ee.Feature(None, {
                "window_start": start_date.format("YYYY-MM-dd"),
                "window_end": end_window.format("YYYY-MM-dd"),
                "mean_lst_c": mean_val
            })

        lst_timeseries_fc = ee.FeatureCollection(windows.map(window_lst))

        # ==================================================
        # 4) TILE VISUALIZATION
        # ==================================================
        lst_mean = lst_collection.mean().clip(geometry)

        lst_vis = {
            "min": 20,
            "max": 45,
            "palette": [
                "0000FF",
                "00FFFF",
                "00FF00",
                "FFFF00",
                "FFA500",
                "FF0000"
            ]
        }

        lst_viz = lst_mean.visualize(**lst_vis)

        boundary = (
            ee.Image()
            .byte()
            .paint(
                featureCollection=ee.FeatureCollection([ee.Feature(geometry)]),
                color=1,
                width=2
            )
            .visualize(palette=["FFFFFF"])
        )

        final_viz = lst_viz.blend(boundary)
        tile_url = final_viz.getMapId()["tile_fetcher"].url_format

        # ==================================================
        # 5) RESPONSE
        # ==================================================
        return {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": response_geometry,
                    "properties": {
                        "plot_id": plot_name,
                        "tile_url": tile_url,
                        "data_source": "Landsat 8/9 C2 L2 – LST",
                        "start_date": start_date,
                        "end_date": end_date,
                        "last_updated": datetime.now().isoformat()
                    }
                }
            ],
            "lst_timeseries_20day": lst_timeseries_fc.getInfo(),
            "lst_color_scale": {
                "unit": "°C",
                "min": lst_vis["min"],
                "max": lst_vis["max"],
                "palette": lst_vis["palette"],
                "labels": [
                    "Very Cool",
                    "Cool",
                    "Moderate",
                    "Warm",
                    "Hot",
                    "Very Hot"
                ]
            }
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"LST processing failed: {e}")

# ==================================================
# GLOBAL CONSTANTS & CACHES
# ==================================================
 
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
 
cache = TTLCache(maxsize=300, ttl=3600)
TILE_CACHE = TTLCache(maxsize=500, ttl=3600)
 
WEATHER_CACHE = {
    "villages": {},
    "region_polygon": None,
    "spatial_points": [],
    "bounds": None,
    # "last_update_hour": None
    "last_weather_update": None
}
 
refresh_lock = asyncio.Lock() 
semaphore = asyncio.Semaphore(5)


# ==================================================
# GEOMETRY HELPERS
# ==================================================
 
def parse_geojson_polygon(geojson: dict) -> List[Tuple[float, float]]:
    coords = geojson["coordinates"][0]
    return [(lat, lon) for lon, lat in coords]
 
def get_polygon_center(polygon):
    lat = sum(p[0] for p in polygon) / len(polygon)
    lon = sum(p[1] for p in polygon) / len(polygon)
    return lat, lon
 
def get_polygon_bounds(polygon):
    lats = [p[0] for p in polygon]
    lons = [p[1] for p in polygon]
    return {
        "min_lat": min(lats),
        "max_lat": max(lats),
        "min_lon": min(lons),
        "max_lon": max(lons),
    }
 
def point_in_polygon(lat, lon, polygon):
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > lon) != (yj > lon)) and \
           (lat < (xj - xi) * (lon - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside
 
# ==================================================
# WEATHER FETCHING
# ==================================================
 
async def get_weather_for_location(lat, lon):
    # hour_key = datetime.now().strftime("%Y%m%d%H")
    # key = f"{round(lat,4)}_{round(lon,4)}_{hour_key}"
 
    # if key in cache:
    #     return cache[key]

    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    current_time = now.strftime("%Y-%m-%dT%H:00")

    cache_key = f"weather_{round(lat,4)}_{round(lon,4)}_{current_time}"
    if cache_key in cache:
        return cache[cache_key]


    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
        "timezone": "Asia/Kolkata"
    }
 
    # async with httpx.AsyncClient(timeout=15) as client:
    #     r = await client.get(OPEN_METEO_URL, params=params)
    #     data = r.json()
    # i = 0
    # weather = {
    #     "temperature": data["hourly"]["temperature_2m"][i],
    #     "humidity": data["hourly"]["relative_humidity_2m"][i],
    #     "rainfall": data["hourly"]["precipitation"][i],
    #     "wind": data["hourly"]["wind_speed_10m"][i],
    # }
    # cache[key] = weather
    # return weather
 
    async with semaphore:
        for attempt in range(3):
            try:
                async with httpx.AsyncClient(timeout=WEATHER_HTTP_TIMEOUT) as client:
                    r = await client.get(OPEN_METEO_URL, params=params)
                    r.raise_for_status()
                    data = r.json()
                    break
            except Exception as e:
                if attempt == 2:
                    print("❌ Failed:", lat, lon, str(e))
                    last_key_prefix = f"weather_{round(lat,4)}_{round(lon,4)}_"
                    for key in reversed(list(cache.keys())):
                        if key.startswith(last_key_prefix):
                            return cache[key]
 
                    raise HTTPException(503, "Open-Meteo unavailable for this location")

                await asyncio.sleep(1) 

    hourly = data.get("hourly", {})
    times = hourly.get("time", [])

    # Find exact current hour if exists if not fallback to last available hour
    i = 0
    for idx, t in enumerate(times):
        if t <= current_time:
            i = idx

    weather_data = {
        "hourly": {
            "temperature_2m": hourly.get("temperature_2m", [0])[i],
            "relative_humidity_2m": hourly.get("relative_humidity_2m", [0])[i],
            "precipitation": hourly.get("precipitation", [0])[i],
            "wind_speed_10m": hourly.get("wind_speed_10m", [0])[i],
            "time": times[i] if times else current_time
        },
        "latitude": lat,
        "longitude": lon
    }

    cache[cache_key] = weather_data
    return weather_data

# ==================================================
# SPATIAL POINTS
# ==================================================
 
# def generate_spatial_points_from_village(name, weather, polygon, n=8):
#     points = []
#     bounds = get_polygon_bounds(polygon)
 
#     for _ in range(n):
#         lat = random.uniform(bounds["min_lat"], bounds["max_lat"])
#         lon = random.uniform(bounds["min_lon"], bounds["max_lon"])
#         if point_in_polygon(lat, lon, polygon):
#             points.append({
#                 "lat": lat,
#                 "lon": lon,
#                 **weather
#             })
#     return points

def generate_spatial_points_from_village(village_name: str, weather_data: Dict, 
                                        polygon: List[Tuple[float, float]], 
                                        points_per_village: int = 8) -> List[Dict]:
    """
    Generate multiple spatial points from a village polygon for smooth blending.
    """
    points = []
    bounds = get_polygon_bounds(polygon)
    
    if not bounds:
        return points
 
    h = weather_data.get("hourly", {})

    for _ in range(points_per_village):
        lat = random.uniform(bounds["min_lat"], bounds["max_lat"])
        lon = random.uniform(bounds["min_lon"], bounds["max_lon"])
        
        if point_in_polygon(lat, lon, polygon):
            points.append({
                "lat": lat,
                "lon": lon,
                "temperature": h.get("temperature_2m"),
                "humidity": h.get("relative_humidity_2m"),
                "rainfall": h.get("precipitation"),
                "wind": h.get("wind_speed_10m"),

                "village": village_name
            })
    
    return points

# ==================================================
# TILE UTILITIES
# ==================================================
 
def pixel_to_latlon(px, py, z, x, y):
    n = 2 ** z
    lon = (x * 256 + px) / (256 * n) * 360 - 180
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y * 256 + py) / (256 * n)))))
    return lat, lon
 
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = math.radians(lat2-lat1)
    dlon = math.radians(lon2-lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlon/2)**2
    return 2*R*math.asin(math.sqrt(a))
 
def interpolate(lat, lon, points, key):
    total, weight = 0, 0
    for p in points:
        d = max(haversine(lat, lon, p["lat"], p["lon"]), 0.001)
        w = 1/(d*d)
        total += w * p[key]
        weight += w
    return total/weight if weight else None
 

# new added
async def refresh_spatial_points():
    async with refresh_lock: 

        current_hour = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%dT%H:00")

        # Skip API calls if already updated this hour
        if WEATHER_CACHE.get("last_weather_update") == current_hour:
            return  

        print("🌍 Updating weather from Open-Meteo...")

        WEATHER_CACHE["last_weather_update"] = current_hour
        WEATHER_CACHE["spatial_points"] = []

        tasks = []
        village_names = list(WEATHER_CACHE["villages"].keys())

        for name in village_names:
            center = WEATHER_CACHE["villages"][name]["center"]
            tasks.append(get_weather_for_location(center[0], center[1]))

        results = await asyncio.gather(*tasks)

        for name, weather_data in zip(village_names, results):
            WEATHER_CACHE["villages"][name]["weather"] = weather_data
            WEATHER_CACHE["spatial_points"].extend(
                generate_spatial_points_from_village(
                    name, weather_data, WEATHER_CACHE["villages"][name]["polygon"]
                )
            )


@app.get("/weather/hourly")
async def get_hourly_weather(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    db: Session = Depends(get_db),
):
    # Determine the centroid of the requested area
    if district and not subdistrict and not village:
        row = db.execute(
            text("""
                SELECT ST_Y(ST_Centroid(d.geom)) AS lat,
                       ST_X(ST_Centroid(d.geom)) AS lon
                FROM districts d
                WHERE LOWER(d.district_name) = LOWER(:district)
                LIMIT 1
            """), {"district": district}
        ).mappings().first()
        level = "district"
 
    elif district and subdistrict and not village:
        row = db.execute(
            text("""
                SELECT ST_Y(ST_Centroid(ST_Union(b.geom))) AS lat,
                       ST_X(ST_Centroid(ST_Union(b.geom))) AS lon
                FROM village v
                JOIN village_boundaries b ON b.village_id = v.id
                WHERE LOWER(v.district) = LOWER(:district)
                  AND LOWER(v.sub_dist) = LOWER(:subdistrict)
                GROUP BY v.sub_dist
            """), {"district": district, "subdistrict": subdistrict}
        ).mappings().first()
        level = "subdistrict"
 
    elif district and subdistrict and village:
        row = db.execute(
            text("""
                SELECT ST_Y(ST_Centroid(b.geom)) AS lat,
                       ST_X(ST_Centroid(b.geom)) AS lon
                FROM village v
                JOIN village_boundaries b ON b.village_id = v.id
                WHERE LOWER(v.district) = LOWER(:district)
                  AND LOWER(v.sub_dist) = LOWER(:subdistrict)
                  AND LOWER(v.village_name) = LOWER(:village)
                LIMIT 1
            """), {"district": district, "subdistrict": subdistrict, "village": village}
        ).mappings().first()
        level = "village"
 
    else:
        raise HTTPException(400, "Invalid input combination")
 
    if not row:
        raise HTTPException(404, "Boundary not found")
 
    # Fetch full hourly forecast from Open-Meteo
    params = {
        "latitude": row["lat"],
        "longitude": row["lon"],
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
        "timezone": "auto"
    }
    try:
        async with httpx.AsyncClient(timeout=WEATHER_HTTP_TIMEOUT) as client:
            resp = await client.get(OPEN_METEO_URL, params=params)
            resp.raise_for_status()
            data = resp.json()
    except (httpx.ConnectTimeout, httpx.TimeoutException, httpx.RequestError) as e:
        print(f"Weather hourly API error: {e}")
        raise HTTPException(
            status_code=503,
            detail="Weather service temporarily unavailable. Please retry in a moment (e.g. after container wake-up)."
        )

    # Transform into a convenient list of hourly weather entries
    hourly_data = []
    for i, time_str in enumerate(data["hourly"]["time"]):
        hourly_data.append({
            "time": time_str,
            "temperature": data["hourly"]["temperature_2m"][i],
            "humidity": data["hourly"]["relative_humidity_2m"][i],
            "rainfall": data["hourly"]["precipitation"][i],
            "wind": data["hourly"]["wind_speed_10m"][i],
        })

    return {
        "level": level,
        "name": row.get("name", None),
        "latitude": row["lat"],
        "longitude": row["lon"],
        "hourly": hourly_data
    }

@app.get("/weather/daily")
async def get_daily_weather(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    db: Session = Depends(get_db),
):
    row, level = get_centroid_for_location(db, district, subdistrict, village)

    # Open-Meteo daily request
    params = {
        "latitude": row["lat"],
        "longitude": row["lon"],
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
        "timezone": "auto",
    }
    try:
        async with httpx.AsyncClient(timeout=WEATHER_HTTP_TIMEOUT) as client:
            resp = await client.get(OPEN_METEO_URL, params=params)
            resp.raise_for_status()
            data = resp.json()
    except (httpx.ConnectTimeout, httpx.TimeoutException, httpx.RequestError) as e:
        print(f"Weather daily API error: {e}")
        stored = _query_stored_responses(ApiResponseWeatherDaily, db, district, subdistrict, village, None, 1)
        if stored and stored[0].get("response_data"):
            return {**stored[0]["response_data"], "from_cache": True}
        raise HTTPException(
            status_code=503,
            detail="Weather service temporarily unavailable. Please retry in a moment (e.g. after container wake-up)."
        )

    # Transform daily response
    daily_data = []
    for i, date_str in enumerate(data["daily"]["time"]):
        daily_data.append({
            "date": date_str,
            "temp_max": data["daily"]["temperature_2m_max"][i],
            "temp_min": data["daily"]["temperature_2m_min"][i],
            "rainfall": data["daily"]["precipitation_sum"][i],
            "wind_max": data["daily"]["wind_speed_10m_max"][i],
        })

    response = {
        "level": level,
        "name": row["name"],
        "latitude": row["lat"],
        "longitude": row["lon"],
        "daily": daily_data,
    }
    save_weather_daily(db, district, subdistrict, village, response)
    return response

@app.get("/weather/wind")
async def get_wind_data(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    db: Session = Depends(get_db),
):
    def wind_from_to(deg: float) -> dict:
        return {"from_deg": deg, "to_deg": (deg + 180) % 360}

    row, level = get_centroid_for_location(db, district, subdistrict, village)

    # Open-Meteo request
    params = {
        "latitude": row["lat"],
        "longitude": row["lon"],
        "hourly": "wind_speed_10m,wind_direction_10m",
        "timezone": "auto",
    }
    try:
        async with httpx.AsyncClient(timeout=WEATHER_HTTP_TIMEOUT) as client:
            resp = await client.get(OPEN_METEO_URL, params=params)
            resp.raise_for_status()
            data = resp.json()
    except (httpx.ConnectTimeout, httpx.TimeoutException, httpx.RequestError) as e:
        print(f"Weather wind API error: {e}")
        stored = _query_stored_responses(ApiResponseWeatherWind, db, district, subdistrict, village, None, 1)
        if stored and stored[0].get("response_data"):
            return {**stored[0]["response_data"], "from_cache": True}
        raise HTTPException(
            status_code=503,
            detail="Weather service temporarily unavailable. Please retry in a moment (e.g. after container wake-up)."
        )

    # Transform response
    wind_data = []
    times = data["hourly"]["time"]
    speeds = data["hourly"]["wind_speed_10m"]
    dirs = data["hourly"]["wind_direction_10m"]

    for i in range(len(times)):
        wd = dirs[i]
        conv = wind_from_to(wd)

        wind_data.append({
            "time": times[i],
            "wind_speed": speeds[i],
            "wind_from_deg": conv["from_deg"],
            "wind_to_deg": conv["to_deg"],
        })

    response = {
        "level": level,
        "name": row["name"],
        "latitude": row["lat"],
        "longitude": row["lon"],
        "wind": wind_data,
    }
    save_weather_wind(db, district, subdistrict, village, response)
    return response


# ==================================================
# TILE ENDPOINT (UNCHANGED BEHAVIOR)
# ==================================================

 
@app.get("/weather/forecast")
async def get_weather_forecast(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    db: Session = Depends(get_db),
):
    # ==================================================
    # DETERMINE LEVEL + GEOMETRY (UNCHANGED LOGIC)
    # ==================================================
    if district and not subdistrict and not village:
        row = db.execute(
            text("""
                SELECT d.district_name AS name,
                       ST_Y(ST_Centroid(d.geom)) AS lat,
                       ST_X(ST_Centroid(d.geom)) AS lon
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
                SELECT v.sub_dist AS name,
                       ST_Y(ST_Centroid(ST_Union(b.geom))) AS lat,
                       ST_X(ST_Centroid(ST_Union(b.geom))) AS lon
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
                SELECT v.village_name AS name,
                       ST_Y(ST_Centroid(b.geom)) AS lat,
                       ST_X(ST_Centroid(b.geom)) AS lon
                FROM village v
                JOIN village_boundaries b ON b.village_id = v.id
                WHERE LOWER(v.district) = LOWER(:district)
                  AND LOWER(v.sub_dist) = LOWER(:subdistrict)
                  AND LOWER(v.village_name) = LOWER(:village)
                LIMIT 1
            """),
            {
                "district": district,
                "subdistrict": subdistrict,
                "village": village,
            },
        ).mappings().first()
 
        level = "village"
 
    else:
        raise HTTPException(400, "Invalid input combination")
 
    if not row:
        raise HTTPException(404, "Boundary not found")
 
    # ==================================================
    # FETCH WEATHER (CURRENT / FORECAST READY)
    # ==================================================
    weather = await get_weather_for_location(row["lat"], row["lon"])
 
    # ==================================================
    # RESPONSE (SINGLE LEVEL ONLY)
    # ==================================================
    return {
        "level": level,
        "name": row["name"],
        "location": {
            "latitude": row["lat"],
            "longitude": row["lon"],
        },
        "weather": weather,
    }
@app.get("/weather/forecast1")
async def get_weather_forecast(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    db: Session = Depends(get_db),
):
    # ==================================================
    # DETERMINE LEVEL + POLYGON (UNCHANGED LOGIC)
    # ==================================================
    if district and not subdistrict and not village:
        row = db.execute(
            text("""
                SELECT d.district_name AS name,
                       ST_AsGeoJSON(d.geom)::json AS geometry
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
                SELECT v.sub_dist AS name,
                       ST_AsGeoJSON(ST_Union(b.geom))::json AS geometry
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
                SELECT v.village_name AS name,
                       ST_AsGeoJSON(b.geom)::json AS geometry
                FROM village v
                JOIN village_boundaries b ON b.village_id = v.id
                WHERE LOWER(v.district) = LOWER(:district)
                  AND LOWER(v.sub_dist) = LOWER(:subdistrict)
                  AND LOWER(v.village_name) = LOWER(:village)
                LIMIT 1
            """),
            {
                "district": district,
                "subdistrict": subdistrict,
                "village": village,
            },
        ).mappings().first()
        level = "village"
 
    else:
        raise HTTPException(400, "Invalid input combination")
 
    if not row:
        raise HTTPException(404, "Boundary not found")
 
    # ==================================================
    # PREPARE POLYGON
    # ==================================================
    polygon = parse_geojson_polygon(row["geometry"])
    WEATHER_CACHE["region_polygon"] = polygon
    WEATHER_CACHE["bounds"] = get_polygon_bounds(polygon)
 
    # ==================================================
    # GENERATE 50–70 RANDOM POINTS INSIDE POLYGON
    # ==================================================
    num_points = random.randint(50, 70)
    bounds = WEATHER_CACHE["bounds"]
    points = []
 
    while len(points) < num_points:
        lat = random.uniform(bounds["min_lat"], bounds["max_lat"])
        lon = random.uniform(bounds["min_lon"], bounds["max_lon"])
 
        if not point_in_polygon(lat, lon, polygon):
            continue
 
        weather = await get_weather_for_location(lat, lon)
 
        # points.append({
        #     "lat": lat,
        #     "lon": lon,
        #     "temperature": weather["temperature"],
        #     "humidity": weather["humidity"],
        #     "rainfall": weather["rainfall"],
        #     "wind": weather["wind"],
        # })
 
        h = weather.get("hourly", {})
        points.append({
            "lat": lat,
            "lon": lon,    
            "temperature": h.get("temperature_2m"),
            "humidity": h.get("relative_humidity_2m"),
            "rainfall": h.get("precipitation"),
            "wind": h.get("wind_speed_10m"),
        })

    # ==================================================
    # STORE FOR TILE RENDERING
    # ==================================================
    WEATHER_CACHE["spatial_points"] = points
    # WEATHER_CACHE["last_update_hour"] = datetime.now().strftime("%Y%m%d%H")
    WEATHER_CACHE["last_weather_update"] = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%dT%H:00")
 
    # ==================================================
    # RESPONSE
    # ==================================================
    return {
        "level": level,
        "name": row["name"],
        "points_count": len(points),
        "points": points,
        "tile": {
            "temperature": "/weather/tiles/{z}/{x}/{y}.png?type=temperature",
            "humidity": "/weather/tiles/{z}/{x}/{y}.png?type=humidity",
            "rainfall": "/weather/tiles/{z}/{x}/{y}.png?type=rainfall",
            "wind": "/weather/tiles/{z}/{x}/{y}.png?type=wind",
        }
    }


# ==================================================
# STORED API RESPONSES (for comparison & historical)
# ==================================================

# Backfill: past 14 months, last 15 days per month, one entry per month
BACKFILL_MONTHS = 14
BACKFILL_DAYS_PER_MONTH = 15


def _get_backfill_months():
    """Yield (year, month, end_date_str, start_date_str). Current month: end_date=today. Past: end_date=last day."""
    today = date.today()
    for i in range(BACKFILL_MONTHS):
        m = today.month - i
        y = today.year
        while m <= 0:
            m += 12
            y -= 1
        d = date(y, m, 1)
        if i == 0:
            end_date = today
        else:
            _, last = calendar.monthrange(y, m)
            end_date = date(y, m, last)
        start_date = end_date - timedelta(days=BACKFILL_DAYS_PER_MONTH - 1)
        yield y, m, end_date.strftime("%Y-%m-%d"), start_date.strftime("%Y-%m-%d")


async def _run_backfill_all_locations(asgi_app):
    """Run backfill for all (district, subdistrict, village) in DB. Calls endpoints in-process (no HTTP/redirects)."""
    from db import SessionLocal
    from httpx import ASGITransport

    db = SessionLocal()
    try:
        rows = db.execute(text("""
            SELECT DISTINCT district, sub_dist, village_name
            FROM village
            WHERE sub_dist IS NOT NULL AND sub_dist != ''
            ORDER BY district, sub_dist, village_name
        """)).fetchall()
        total = len(rows)
        transport = ASGITransport(app=asgi_app)
        for i, (district, subdistrict, village) in enumerate(rows, 1):
            vil = village if village and str(village).strip() else None
            print(f"[backfill-all] {i}/{total}: {district} / {subdistrict} / {vil or '-'}")
            await _run_backfill_inprocess(transport, district, subdistrict, vil)
    finally:
        db.close()
    print(f"[backfill-all] Completed all {total} locations")


async def _run_backfill_inprocess(transport, district: str, subdistrict: Optional[str], village: Optional[str]):
    """Background: call all 7 endpoints in-process (avoids HTTP 301->405). Past 14 months."""
    post_endpoints = [
        "/pest-detectionclasswise",
        "/analyze_Growthclasswise",
        "/wateruptakeclasswise",
        "/SoilMoistureclasswise",
    ]
    months = list(_get_backfill_months())
    ok, fail = 0, 0
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=120) as client:
        for year, month, end_date, start_date in months:
            params = {"district": district, "subdistrict": subdistrict, "village": village, "end_date": end_date, "start_date": start_date}
            params = {k: v for k, v in params.items() if v is not None}
            for path in post_endpoints:
                try:
                    r = await client.post(path, params=params)
                    if r.status_code == 200:
                        ok += 1
                    else:
                        fail += 1
                        if fail <= 3:
                            try:
                                detail = r.json().get("detail", r.text[:80])
                            except Exception:
                                detail = r.text[:80] if r.text else ""
                            print(f"[backfill] {path} {r.status_code} {detail}")
                except Exception as e:
                    fail += 1
                    print(f"[backfill] {path} error: {e}")
    params = {"district": district, "subdistrict": subdistrict, "village": village}
    params = {k: v for k, v in params.items() if v is not None}
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=120) as client:
        try:
            r = await client.post("/CanopyHeightAgeStructureclasswise", params=params)
            if r.status_code == 200:
                ok += 1
            else:
                fail += 1
                print(f"[backfill] CanopyHeight {r.status_code}")
        except Exception as e:
            fail += 1
            print(f"[backfill] CanopyHeight error: {e}")
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=30) as client:
        for path in ["/weather/daily", "/weather/wind"]:
            try:
                r = await client.get(path, params=params)
                if r.status_code == 200:
                    ok += 1
                else:
                    fail += 1
            except Exception as e:
                fail += 1
                print(f"[backfill] {path} error: {e}")
    print(f"[backfill] Done: {ok} OK, {fail} failed for {district}/{subdistrict}/{village}")


@app.post("/backfill-stored-data")
async def backfill_stored_data(
    request: Request,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """
    Trigger backfill: store past 14 months of data for ALL districts/subdistricts in the database.
    No input required. Runs in background; returns 202 Accepted immediately.
    - Current month: end_date = today; past months: end_date = last day of month
    - Last 15 days per month for analysis; keeps one latest entry per month (replaces existing)
    """
    rows = db.execute(text("""
        SELECT DISTINCT district, sub_dist, village_name
        FROM village
        WHERE sub_dist IS NOT NULL AND sub_dist != ''
        ORDER BY district, sub_dist, village_name
    """)).fetchall()
    count = len(rows)
    if count == 0:
        return JSONResponse(status_code=400, content={"error": "No district/subdistrict/village combinations found in database"})
    # Call endpoints in-process (no HTTP, no 301/405 redirect issues)
    background_tasks.add_task(_run_backfill_all_locations, app)
    months = list(_get_backfill_months())
    return JSONResponse(
        status_code=202,
        content={
            "status": "accepted",
            "message": f"Backfill started for all {count} locations (district/subdistrict/village)",
            "locations_count": count,
            "months_per_location": len(months),
            "date_range": f"{months[-1][3]}..{months[0][2]}" if months else None,
        },
    )


@app.get("/backfill-stored-data/locations")
def list_backfill_stored_locations(db: Session = Depends(get_db)):
    """
    Return all distinct (district, subdistrict) names for which backfill data is stored.
    Queries all stored response tables (pest, growth, water, soil, canopy, weather).
    """
    rows = db.execute(text("""
        SELECT DISTINCT district, subdistrict
        FROM (
            SELECT district, subdistrict FROM api_response_pest_detection
            UNION
            SELECT district, subdistrict FROM api_response_growth
            UNION
            SELECT district, subdistrict FROM api_response_water_uptake
            UNION
            SELECT district, subdistrict FROM api_response_soil_moisture
            UNION
            SELECT district, subdistrict FROM api_response_canopy_height
            UNION
            SELECT district, subdistrict FROM api_response_weather_daily
            UNION
            SELECT district, subdistrict FROM api_response_weather_wind
        ) t
        WHERE district IS NOT NULL
        ORDER BY district, subdistrict
    """)).fetchall()
    return {
        "count": len(rows),
        "locations": [{"district": r[0], "subdistrict": r[1]} for r in rows],
    }


def _query_stored_responses(model, db: Session, district: str, subdistrict: Optional[str], village: Optional[str], year_month: Optional[str], limit: int = 50):
    """Query stored responses by location and month. Returns at most one record per year_month (latest), chronological for charts."""
    q = db.query(model).filter(model.district.ilike(district))
    if subdistrict:
        q = q.filter(model.subdistrict.ilike(subdistrict))
    if village:
        q = q.filter(model.village.ilike(village))
    if year_month:
        q = q.filter(model.year_month == year_month)
    rows = q.order_by(model.year_month.asc(), model.created_at.desc()).limit(limit * 2).all()  # fetch extra for dedup

    # Keep only single record per year_month (latest by created_at)
    seen = set()
    deduped = []
    for r in rows:
        if r.year_month not in seen:
            seen.add(r.year_month)
            deduped.append(r)
        if len(deduped) >= limit:
            break

    return [{"id": r.id, "district": r.district, "subdistrict": r.subdistrict, "village": r.village, "year_month": r.year_month, "created_at": r.created_at.isoformat() if r.created_at else None, "response_data": r.response_data, "request_params": r.request_params} for r in deduped]


@app.get("/api-stored/pest-detection")
def get_stored_pest_detection(
    district: str = Query(...),
    subdistrict: Optional[str] = None,
    village: Optional[str] = None,
    year_month: Optional[str] = Query(None, description="YYYY-MM format for monthly comparison"),
    limit: int = Query(50, le=200),
    db: Session = Depends(get_db),
):
    """Retrieve stored pest detection responses for comparison."""
    return _query_stored_responses(ApiResponsePestDetection, db, district, subdistrict, village, year_month, limit)


@app.get("/api-stored/growth")
def get_stored_growth(
    district: str = Query(...),
    subdistrict: Optional[str] = None,
    village: Optional[str] = None,
    year_month: Optional[str] = Query(None, description="YYYY-MM format"),
    limit: int = Query(50, le=200),
    db: Session = Depends(get_db),
):
    """Retrieve stored growth analysis responses for comparison."""
    return _query_stored_responses(ApiResponseGrowth, db, district, subdistrict, village, year_month, limit)


@app.get("/api-stored/water-uptake")
def get_stored_water_uptake(
    district: str = Query(...),
    subdistrict: Optional[str] = None,
    village: Optional[str] = None,
    year_month: Optional[str] = Query(None, description="YYYY-MM format"),
    limit: int = Query(50, le=200),
    db: Session = Depends(get_db),
):
    """Retrieve stored water uptake responses for comparison."""
    return _query_stored_responses(ApiResponseWaterUptake, db, district, subdistrict, village, year_month, limit)


@app.get("/api-stored/soil-moisture")
def get_stored_soil_moisture(
    district: str = Query(...),
    subdistrict: Optional[str] = None,
    village: Optional[str] = None,
    year_month: Optional[str] = Query(None, description="YYYY-MM format"),
    limit: int = Query(50, le=200),
    db: Session = Depends(get_db),
):
    """Retrieve stored soil moisture responses for comparison."""
    return _query_stored_responses(ApiResponseSoilMoisture, db, district, subdistrict, village, year_month, limit)


@app.get("/api-stored/canopy-height")
def get_stored_canopy_height(
    district: str = Query(...),
    subdistrict: Optional[str] = None,
    village: Optional[str] = None,
    year_month: Optional[str] = Query(None, description="YYYY-MM format"),
    limit: int = Query(50, le=200),
    db: Session = Depends(get_db),
):
    """Retrieve stored canopy height responses for comparison."""
    return _query_stored_responses(ApiResponseCanopyHeight, db, district, subdistrict, village, year_month, limit)


@app.get("/api-stored/weather-daily")
def get_stored_weather_daily(
    district: str = Query(...),
    subdistrict: Optional[str] = None,
    village: Optional[str] = None,
    year_month: Optional[str] = Query(None, description="YYYY-MM format"),
    limit: int = Query(50, le=200),
    db: Session = Depends(get_db),
):
    """Retrieve stored daily weather responses for comparison."""
    return _query_stored_responses(ApiResponseWeatherDaily, db, district, subdistrict, village, year_month, limit)


@app.get("/api-stored/weather-wind")
def get_stored_weather_wind(
    district: str = Query(...),
    subdistrict: Optional[str] = None,
    village: Optional[str] = None,
    year_month: Optional[str] = Query(None, description="YYYY-MM format"),
    limit: int = Query(50, le=200),
    db: Session = Depends(get_db),
):
    """Retrieve stored wind weather responses for comparison."""
    return _query_stored_responses(ApiResponseWeatherWind, db, district, subdistrict, village, year_month, limit)


# ==================================================
# DASHBOARD INDICES (trend visualization)
# ==================================================

@app.post("/dashboard-indices/store")
async def dashboard_indices_store(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    frequency: str = Query(..., description="weekly | monthly | yearly"),
    years: Optional[int] = Query(None, description="Store last N years (monthly). e.g. 5 = 60 months. If set, overrides frequency range."),
    db: Session = Depends(get_db),
):
    """
    Compute and store remote sensing indices for dashboard.
    Frequency: weekly (52w), monthly (12mo), yearly (5yr x 12mo).
    Use years=5 to store complete last 5 years of monthly data (60 months).
    """
    if frequency not in FREQUENCY_CONFIG:
        raise HTTPException(400, f"frequency must be one of: {list(FREQUENCY_CONFIG.keys())}")
    if years is not None and (years < 1 or years > 10):
        raise HTTPException(400, "years must be between 1 and 10")
    try:
        ensure_index_timeseries_table(db)
    except Exception as e:
        raise HTTPException(500, f"Failed to ensure table: {e}")
    check_ee_initialized()
    ctx = get_geometry_for_analysis(db, district, subdistrict, village)
    geometry = ctx["geometry"]
    use_years = years and years > 0
    periods = get_period_dates(frequency, date.today(), years_override=years if use_years else None)
    store_freq = "monthly" if use_years else frequency
    stored = 0
    errors = []
    for period_start, period_end in periods:
        try:
            s2 = fetch_s2_composite(geometry, period_start, period_end)
            if s2:
                optical = compute_optical_indices(s2, geometry)
                for idx_name, val in optical.items():
                    if val is not None and not (isinstance(val, float) and (val != val)):
                        store_index_timeseries(db, district, subdistrict, village, idx_name, period_start, store_freq, float(val))
                        stored += 1
            s1 = fetch_s1_composite(geometry, period_start, period_end)
            if s1:
                sar = compute_sar_indices(s1, geometry)
                for idx_name, val in sar.items():
                    if val is not None and not (isinstance(val, float) and (val != val)):
                        store_index_timeseries(db, district, subdistrict, village, idx_name, period_start, store_freq, float(val))
                        stored += 1
            lst_img = fetch_landsat_lst(geometry, period_start, period_end)
            if lst_img is not None:
                lst_val = compute_lst(lst_img, geometry)
                if lst_val is not None and not (isinstance(lst_val, float) and (lst_val != lst_val)):
                    store_index_timeseries(db, district, subdistrict, village, "lst", period_start, store_freq, float(lst_val))
                    stored += 1
        except Exception as e:
            errors.append(f"{period_start}: {str(e)[:80]}")
    return {"status": "ok", "stored": stored, "periods": len(periods), "errors": errors[:10]}


async def _run_dashboard_indices_bulk_store(asgi_app, frequency: str = "monthly", years: int = 1):
    """Run dashboard-indices/store for all (district, subdistrict, village) in DB. Calls endpoint in-process."""
    from db import SessionLocal
    from httpx import ASGITransport

    db = SessionLocal()
    try:
        rows = db.execute(text("""
            SELECT DISTINCT district, sub_dist, village_name
            FROM village
            WHERE sub_dist IS NOT NULL AND sub_dist != ''
            ORDER BY district, sub_dist, village_name
        """)).fetchall()
        total = len(rows)
        transport = ASGITransport(app=asgi_app)
        ok, fail = 0, 0
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=300) as client:
            for i, (district, subdistrict, village) in enumerate(rows, 1):
                vil = village if village and str(village).strip() else None
                print(f"[dashboard-indices-bulk] {i}/{total}: {district} / {subdistrict} / {vil or '-'}")
                params = {"district": district, "subdistrict": subdistrict, "village": vil, "frequency": frequency, "years": years}
                params = {k: v for k, v in params.items() if v is not None}
                try:
                    r = await client.post("/dashboard-indices/store", params=params)
                    if r.status_code == 200:
                        ok += 1
                    else:
                        fail += 1
                        if fail <= 5:
                            detail = ""
                            try:
                                detail = r.json().get("detail", r.text[:100])
                            except Exception:
                                detail = (r.text or "")[:100]
                            print(f"[dashboard-indices-bulk] {r.status_code} {detail}")
                except Exception as e:
                    fail += 1
                    print(f"[dashboard-indices-bulk] error: {e}")
    finally:
        db.close()
    print(f"[dashboard-indices-bulk] Done: {ok} OK, {fail} failed of {total} locations")


@app.post("/dashboard-indices/bulk-store")
async def dashboard_indices_bulk_store(
    background_tasks: BackgroundTasks,
    frequency: str = Query("monthly", description="weekly | monthly | yearly"),
    years: int = Query(1, ge=1, le=10, description="Store last N years of monthly data (e.g. 5 = 60 months)"),
    db: Session = Depends(get_db),
):
    """
    Store dashboard indices for ALL districts/subdistricts/villages in the database in a single click.
    Runs in background; returns 202 Accepted immediately.
    Uses same logic as POST /dashboard-indices/store for each location.
    """
    if frequency not in FREQUENCY_CONFIG:
        raise HTTPException(400, f"frequency must be one of: {list(FREQUENCY_CONFIG.keys())}")
    rows = db.execute(text("""
        SELECT DISTINCT district, sub_dist, village_name
        FROM village
        WHERE sub_dist IS NOT NULL AND sub_dist != ''
        ORDER BY district, sub_dist, village_name
    """)).fetchall()
    count = len(rows)
    if count == 0:
        raise HTTPException(400, "No district/subdistrict/village combinations found in database")
    background_tasks.add_task(_run_dashboard_indices_bulk_store, app, frequency, years)
    return JSONResponse(
        status_code=202,
        content={
            "status": "accepted",
            "message": f"Bulk store started for all {count} locations (district/subdistrict/village)",
            "locations_count": count,
            "frequency": frequency,
            "years": years,
        },
    )


@app.get("/dashboard-indices")
def dashboard_indices_get(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    frequency: Optional[str] = Query(None, description="Filter by frequency: weekly | monthly | yearly"),
    crop: Optional[str] = Query(None, description="sugarcane | wheat – filter to crop season months only"),
    index_names: Optional[str] = Query(None, description="Comma-separated index names, e.g. ndvi,evi"),
    db: Session = Depends(get_db),
):
    """
    Get all stored dashboard index values for AOI.
    Optional: frequency, crop, index_names filters.
    Response: [{index_name, period_date, frequency, value, created_at}, ...]
    """
    if frequency and frequency not in FREQUENCY_CONFIG:
        raise HTTPException(400, f"frequency must be one of: {list(FREQUENCY_CONFIG.keys())}")
    if crop and crop.strip().lower() not in ("sugarcane", "wheat"):
        raise HTTPException(400, "crop must be sugarcane or wheat")
    indices = [x.strip() for x in index_names.split(",")] if index_names else None
    return get_all_stored_indices(db, district, subdistrict, village, frequency, crop, indices)


# ==================================================
# WATER WELL DETECTION (KML → tiles → YOLO → lat/lon)
# ==================================================

# Config (env: GOOGLE_MAPS_API_KEY for tile download)
_WATERWELL_MODEL_PATH = Path(__file__).parent / "water_well_model.pt"


def _get_waterwell_api_key() -> str:
    """Load .env from project root then return GOOGLE_MAPS_API_KEY."""
    load_dotenv(dotenv_path=Path(__file__).parent / ".env")
    return os.getenv("GOOGLE_MAPS_API_KEY", "").strip()
_WATERWELL_ZOOM = 19
_WATERWELL_IMG_SIZE = 640
_WATERWELL_OVERLAP = 0.25
_WATERWELL_CONF_THRESH = 0.55
_WATERWELL_DEDUP_DIST_M = 5.0
_WATERWELL_SCALE = 2
_WATERWELL_MODEL = None
_WATERWELL_DEVICE = None


def _get_waterwell_model():
    """Lazy-load YOLO model for water well detection."""
    global _WATERWELL_MODEL, _WATERWELL_DEVICE
    if _WATERWELL_MODEL is not None:
        return _WATERWELL_MODEL, _WATERWELL_DEVICE
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as e:
        raise HTTPException(
            status_code=503,
            detail="Water well detection requires ultralytics and torch. Install: pip install ultralytics torch",
        ) from e
    if not _WATERWELL_MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Model file not found: {_WATERWELL_MODEL_PATH}. Place water_well_model.pt in project root.",
        )
    try:
        _WATERWELL_MODEL = YOLO(str(_WATERWELL_MODEL_PATH))
        _WATERWELL_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    except (AttributeError, Exception) as e:
        err = str(e).lower()
        if "_utils" in err or "torch" in err:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Water well detection requires Python 3.10, 3.11 or 3.12. "
                    "PyTorch/ultralytics do not support Python 3.14 yet. "
                    "Use a venv with Python 3.11 or 3.12 and run: pip install ultralytics torch"
                ),
            ) from e
        raise HTTPException(status_code=503, detail=f"Failed to load YOLO model: {e}") from e
    return _WATERWELL_MODEL, _WATERWELL_DEVICE


def _haversine_m(lat1, lon1, lat2, lon2):
    """Distance in meters between two lat/lon points."""
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def _deduplicate_wells(wells, dedup_dist_m):
    """Keep one well per cluster within dedup_dist_m, preferring higher confidence."""
    unique = []
    for w in sorted(wells, key=lambda x: -x["confidence"]):
        if not any(
            _haversine_m(w["latitude"], w["longitude"], u["latitude"], u["longitude"]) < dedup_dist_m
            for u in unique
        ):
            unique.append(w)
    return unique


@app.post("/water-well-detect")
async def water_well_detect(
    district: str = Query(..., description="District name"),
    subdistrict: Optional[str] = Query(None, description="Subdistrict name"),
    village: Optional[str] = Query(None, description="Village name"),
    start_date: Optional[date] = Query(None, description="Start date (default: end_date - 30 days)"),
    end_date: Optional[date] = Query(None, description="End date (default: today)"),
    google_maps_api_key: Optional[str] = Query(None, description="Google Maps API key (optional; else use GOOGLE_MAPS_API_KEY in .env)"),
    db: Session = Depends(get_db),
):
    """
    Detect water wells for the given location (district / subdistrict / village).
    Uses boundary geometry from DB, satellite tiles (Google Static Maps) + YOLO model.
    start_date and end_date are optional: end_date defaults to today, start_date to end_date - 30 days.
    Pass google_maps_api_key in the request, or set GOOGLE_MAPS_API_KEY in .env.
    Returns total count and list of { latitude, longitude, confidence } per well.
    """
    end_date = end_date or date.today()
    start_date = start_date or (end_date - timedelta(days=30))

    try:
        from waterwell import run_tile_generation
    except ImportError as e:
        raise HTTPException(
            status_code=503,
            detail="Water well tile generation requires waterwell module (geopandas, requests).",
        ) from e

    model, device = _get_waterwell_model()
    api_key = (google_maps_api_key or _get_waterwell_api_key() or "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail=(
                "Google Maps API key required for satellite tiles. "
                "Pass it as query param: ?google_maps_api_key=YOUR_KEY "
                "Or set GOOGLE_MAPS_API_KEY in a .env file in the project root and restart."
            ),
        )

    ctx = get_geometry_for_analysis(db, district, subdistrict, village)
    row = ctx["row"]
    geom = shape(row["geometry"])

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            boundary_path = os.path.join(temp_dir, "boundary.geojson")
            gpd.GeoDataFrame(geometry=[geom], crs="EPSG:4326").to_file(boundary_path, driver="GeoJSON")

            tile_dir = os.path.join(temp_dir, "tiles")
            os.makedirs(tile_dir, exist_ok=True)

            points, mpp, _ = run_tile_generation(
                boundary_path,
                tile_dir,
                api_key,
                _WATERWELL_ZOOM,
                _WATERWELL_IMG_SIZE,
                _WATERWELL_OVERLAP,
            )

            detections = []
            tile_paths = sorted(
                Path(tile_dir).glob("tile_*.png"),
                key=lambda p: int(p.stem.split("_")[1]),
            )

            for tile_path in tile_paths:
                idx = int(tile_path.stem.split("_")[1])
                if idx >= len(points):
                    continue

                results = model.predict(
                    source=str(tile_path),
                    conf=_WATERWELL_CONF_THRESH,
                    verbose=False,
                    device=device,
                )

                for result in results:
                    for box in result.boxes:
                        cx_n = float(box.xywhn[0][0])
                        cy_n = float(box.xywhn[0][1])
                        conf = float(box.conf[0])
                        lat_c, lon_c = points[idx]

                        eff_mpp = mpp / _WATERWELL_SCALE
                        img_px = _WATERWELL_IMG_SIZE * _WATERWELL_SCALE
                        dx_px = (cx_n - 0.5) * img_px
                        dy_px = (cy_n - 0.5) * img_px
                        dx_m = dx_px * eff_mpp
                        dy_m = -dy_px * eff_mpp
                        d_lat = dy_m / 111320.0
                        d_lon = dx_m / (111320.0 * math.cos(math.radians(lat_c)))
                        lat = lat_c + d_lat
                        lon = lon_c + d_lon

                        detections.append({"latitude": lat, "longitude": lon, "confidence": conf})

            unique_wells = _deduplicate_wells(detections, _WATERWELL_DEDUP_DIST_M)

            return {
                "district": district,
                "subdistrict": subdistrict,
                "village": village,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "total_wells_detected": len(unique_wells),
                "wells": unique_wells,
            }
    except HTTPException:
        raise
    except Exception as e:
        print("[water-well-detect] ERROR:", e)
        raise HTTPException(status_code=500, detail=str(e))


# ==================================================
# STATUS
# ==================================================
 
@app.get("/weather/status")
async def status():
    return {
        "villages": len(WEATHER_CACHE["villages"]),
        "points": len(WEATHER_CACHE["spatial_points"]),
        "bounds": WEATHER_CACHE["bounds"]
    }
 
@app.get("/health")
async def health(warm: bool = Query(False, description="If true, warms DB pool so next request is faster")):
    """
    Health check for Railway. Use ?warm=1 in cron (every 4 min) to keep container from sleeping on free tier.
    For non-sleeping (Hobby/Pro): disable Serverless in Service Settings.
    """
    out = {"status": "ok", "railway_ready": True}
    if _APP_START_TIME:
        out["uptime_seconds"] = (datetime.utcnow() - _APP_START_TIME).total_seconds()
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        out["db"] = "warmed" if warm else "ok"
    except Exception as e:
        out["db"] = "error"
        out["db_error"] = str(e)[:80]
        out["railway_ready"] = False
    out["ee"] = "ok" if EE_INITIALIZED else "not_initialized"
    return out


@app.post("/refresh")
@app.get("/refresh")
async def refresh_all():
    """
    Refresh everything for smooth operation:
    - Clear all in-memory caches (boundaries, weather, tiles, ET, current weather)
    - Reset weather region cache
    - Dispose DB connection pool (next request gets fresh connections)
    """
    try:
        # 1. Clear boundary and centroid caches
        BOUNDARY_CACHE.clear()
        CENTROID_CACHE.clear()

        # 2. Clear weather-related caches
        current_cache.clear()
        et_cache.clear()
        cache.clear()
        TILE_CACHE.clear()

        # 3. Reset WEATHER_CACHE to initial state
        WEATHER_CACHE["villages"] = {}
        WEATHER_CACHE["region_polygon"] = None
        WEATHER_CACHE["spatial_points"] = []
        WEATHER_CACHE["bounds"] = None
        WEATHER_CACHE["last_weather_update"] = None

        # 4. Dispose DB connection pool (releases stale connections; next request creates fresh ones)
        engine.dispose()

        return {
            "status": "ok",
            "message": "All caches cleared and DB connections refreshed for smooth operation.",
            "cleared": [
                "BOUNDARY_CACHE",
                "CENTROID_CACHE",
                "current_cache",
                "et_cache",
                "cache",
                "TILE_CACHE",
                "WEATHER_CACHE",
                "db_connection_pool",
            ],
        }
    except Exception as e:
        raise HTTPException(500, detail=f"Refresh failed: {str(e)}")


@app.post("/refresh-complete")
@app.get("/refresh-complete")
async def refresh_complete_project():
    """
    Single-hit complete project refresh. Clears all caches and resets connections.
    Alias for /refresh - use either endpoint.
    """
    return await refresh_all()


@app.post("/clear-cache")
@app.get("/clear-cache")
async def clear_cache():
    """
    Clear all in-memory caches (boundaries, centroids, weather, tiles, ET).
    Alias for /refresh.
    """
    return await refresh_all()


INSAT_DATA_DIR = "data/insat_amv"


# --------------------------------------------------
# Utility: Wind components
# --------------------------------------------------
# ==================================================
# CONFIG
# ==================================================
BASE_DIR = Path(__file__).resolve().parent
INSAT_DATA_DIR = BASE_DIR / "data" / "insat_amv"

# ==================================================
# WIND UTILS
# ==================================================
def wind_uv(speed, direction_deg):
    # INSAT / meteorological convention (wind FROM direction)
    rad = math.radians(direction_deg)
    u = -speed * math.sin(rad)
    v = -speed * math.cos(rad)
    return u, v


# ==================================================
# ENDPOINT
# ==================================================
@app.post("/wind-hourly-insat")
async def wind_hourly_insat(
    district: str = Query(...),
    subdistrict: str | None = Query(None),
    village: str | None = Query(None),
    end_date: str = Query(
        default_factory=lambda: (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    ),
    start_date: str = Query(...),
    db: Session = Depends(get_db),
):
    # ==================================================
    # 1️⃣ GEOMETRY SELECTION (UNCHANGED LOGIC)
    # ==================================================
    geometry = None
    response_geometry = None
    plot_name = None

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
            raise HTTPException(404, "District boundary not found")

        plot_name = row["district_name"]
        geometry = shape(row["geometry"])
        response_geometry = row["geometry"]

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
            raise HTTPException(404, "Subdistrict boundary not found")

        plot_name = row["sub_dist"]
        geometry = shape(row["geometry"])
        response_geometry = row["geometry"]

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
            raise HTTPException(404, "Village boundary not found")

        plot_name = row["village_name"]
        geometry = shape(row["geometry"])
        response_geometry = row["geometry"]

    else:
        raise HTTPException(400, "Invalid input combination")

    # ==================================================
    # 2️⃣ DATE PARSING
    # ==================================================
    try:
        start_dt = datetime.fromisoformat(start_date)
        end_dt = datetime.fromisoformat(end_date)
    except Exception:
        raise HTTPException(400, "Invalid date format (YYYY-MM-DD expected)")

    # ==================================================
    # 3️⃣ INSAT FILE DISCOVERY (FIXED)
    # ==================================================
    files = (
        list(INSAT_DATA_DIR.glob("*.nc")) +
        list(INSAT_DATA_DIR.glob("*.h5")) +
        list(INSAT_DATA_DIR.glob("*.hdf")) +
        list(INSAT_DATA_DIR.glob("*.nc4"))
    )

    if not files:
        raise HTTPException(
            500,
            f"No INSAT AMV files found in {INSAT_DATA_DIR}"
        )

    # ==================================================
    # 4️⃣ INSAT PROCESSING
    # ==================================================
    minx, miny, maxx, maxy = geometry.bounds

    features = []
    speeds = []

    for file in sorted(files):
        try:
            ds = xr.open_dataset(file)

            # ---- REQUIRED VARIABLES CHECK
            for var in ["latitude", "longitude", "wind_speed", "wind_direction", "time"]:
                if var not in ds.variables:
                    raise HTTPException(
                        500,
                        f"Missing variable '{var}' in {file.name}"
                    )

            lats = ds["latitude"].values
            lons = ds["longitude"].values
            speed_arr = ds["wind_speed"].values
            dir_arr = ds["wind_direction"].values
            times = ds["time"].values

            for lat, lon, spd, d, t in zip(lats, lons, speed_arr, dir_arr, times):
                obs_time = datetime.fromisoformat(str(t))

                if obs_time < start_dt or obs_time > end_dt:
                    continue

                # 🔥 FAST BBOX FILTER
                if not (minx <= lon <= maxx and miny <= lat <= maxy):
                    continue

                point = Point(lon, lat)
                if not geometry.contains(point):
                    continue

                u, v = wind_uv(float(spd), float(d))
                speeds.append(float(spd))

                features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [float(lon), float(lat)]
                    },
                    "properties": {
                        "time": obs_time.isoformat(),
                        "wind_speed_mps": round(float(spd), 2),
                        "wind_direction_deg": round(float(d), 1),
                        "u": round(u, 2),
                        "v": round(v, 2)
                    }
                })

        finally:
            ds.close()

    if not features:
        raise HTTPException(404, "No INSAT wind data for given boundary and time")

    # ==================================================
    # 5️⃣ RESPONSE
    # ==================================================
    return {
        "type": "FeatureCollection",
        "geometry": response_geometry,
        "plot_id": plot_name,
        "features": features,
        "summary": {
            "mean_wind_speed_mps": round(sum(speeds) / len(speeds), 2),
            "max_wind_speed_mps": round(max(speeds), 2),
            "observation_count": len(speeds)
        },
        "data_source": "INSAT-3D / INSAT-3DS AMV",
        "temporal_resolution": "30–60 minutes",
        "last_updated": datetime.utcnow().isoformat()
    }




# ============================================
# MAIN
# ============================================
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=7005, reload=True)

