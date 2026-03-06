# MegaProject – Village Boundary & Analysis API

A FastAPI-based web service for managing and querying village boundaries in India. Supports KML uploads, geospatial queries, Google Earth Engine analysis, and deployment on Railway.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Quick Start](#2-quick-start)
3. [Railway Deployment](#3-railway-deployment)
4. [Railway Always-On (Non-Sleeping)](#4-railway-always-on-non-sleeping)
5. [Railway Sleep & Timeouts](#5-railway-sleep--timeouts)
6. [Database Setup](#6-database-setup)
7. [Database Schema](#7-database-schema)
8. [Google Earth Engine (GEE)](#8-google-earth-engine-gee)
9. [GeoJSON File](#9-geojson-file)
10. [Performance & Caching](#10-performance--caching)
11. [API Endpoints](#11-api-endpoints)
12. [Contributing & Support](#12-contributing--support)

---

## 1. Project Overview

### Features

- **KML Upload**: Upload KML files to import village and district boundaries
- **Geospatial Queries**: Retrieve districts, sub-districts, and villages with geometries
- **FastAPI Framework**: High-performance asynchronous APIs
- **PostgreSQL + PostGIS**: Geospatial database support
- **GeoJSON Output**: API responses include GeoJSON for mapping libraries
- **Google Earth Engine**: Pest detection, growth, water uptake, soil moisture, canopy height, weather

### Prerequisites

- Python 3.8+
- PostgreSQL with PostGIS extension
- pip (Python package installer)

### Installation

```bash
git clone <repository-url>
cd MegaProject
pip install -r requirements.txt
```

### Run Locally

```bash
uvicorn main:app --host 0.0.0.0 --port 7005 --reload
```

API: `http://localhost:7005` | Docs: `http://localhost:7005/docs`

---

## 2. Quick Start

### Railway Database (5 minutes)

1. Go to [railway.app](https://railway.app) → **New Project** → **Empty Project**
2. **+ New** → **Database** → Select **PostGIS** (not regular PostgreSQL)
3. Copy `DATABASE_URL` from Variables tab
4. Create `.env` in project root:
   ```env
   DATABASE_URL=postgres://user:password@host.railway.app:port/railway
   ```
5. Initialize: `python init_db.py`
6. Run: `uvicorn main:app --reload`

### Railway API Deployment (5 steps)

1. Push to GitHub
2. Railway → **+ New** → **GitHub Repo** → select repo
3. Variables → Add `DATABASE_URL` (from PostGIS service)
4. Wait 2–5 min for deploy
5. Access: `https://your-app.up.railway.app/docs`

---

## 3. Railway Deployment

### Prepare Repository

```bash
git init
git add .
git commit -m "Ready for deployment"
git remote add origin <github-repo-url>
git push -u origin main
```

### Add Service

1. Railway Dashboard → your project
2. **+ New** → **GitHub Repo** → connect and select repo
3. Uses Dockerfile (or Procfile/railway.json)
4. Start command: `python -m uvicorn main:app --host 0.0.0.0 --port $PORT`

### Environment Variables

| Variable | Required | Source |
|----------|----------|--------|
| `DATABASE_URL` | Yes | Copy from PostGIS service |
| `GOOGLE_APPLICATION_CREDENTIALS_JSON` | Yes | Base64-encoded GEE service account (see GEE section) |
| `GEE_PROJECT_ID` | No | Defaults to `vast-torus-479210-u3` |
| `PORT` | Auto | Railway provides |

### Connection String

- Railway: `postgres://user:pass@host:port/db`
- SQLAlchemy: `postgresql+psycopg2://...` (db.py converts automatically)

### Testing Deployment

```bash
curl https://your-app.up.railway.app/health
curl https://your-app.up.railway.app/Alldistricts
```

---

## 4. Railway Always-On (Non-Sleeping)

### Disable Serverless

1. Railway Dashboard → your service
2. **Settings** → search **"Serverless"**
3. Toggle **OFF** "Enable Serverless"

### App Behavior

| Feature | Purpose |
|---------|---------|
| Lifespan startup | Warms DB pool on boot |
| `/health` | Returns `railway_ready`, `db`, `ee`, `uptime_seconds` |
| `/health?warm=1` | Warms DB pool (for cron on free tier) |
| `/refresh` | Clears caches and resets DB pool |

### Health Response

```json
{
  "status": "ok",
  "railway_ready": true,
  "uptime_seconds": 3600,
  "db": "ok",
  "ee": "ok"
}
```

### Free Tier (with Sleep)

If Serverless cannot be disabled:

- Cron `GET /health?warm=1` every **4 minutes** (e.g. [cron-job.org](https://cron-job.org))
- First request after wake may be slow

---

## 5. Railway Sleep & Timeouts

### ConnectTimeout Causes

- **Hobby**: Usually Open-Meteo or network latency
- **Free tier**: Cold start + first outbound request

### App Mitigations

- Weather timeout: 45 seconds
- 503 + cached fallback on weather failure
- Retries (up to 3) for forecast calls
- Reduced cache sizes for Docker

### Cache / Docker

- In-memory cache is lost on sleep
- Smaller caches: `current_cache` 500, `TILE_CACHE` 500, etc.
- Call `/clear-cache` or `/refresh` on repeated errors

### Summary

| Issue | Mitigation | Your Options |
|-------|------------|--------------|
| ConnectTimeout | 45s timeout, 503 + cache fallback | Client retry; check Open-Meteo status |
| Container sleeping | Hobby has no sleep | Free: cron ping `/health` |
| Failed to fetch | Smaller caches, longer timeouts | Cron keep-alive; `/clear-cache` |

---

## 6. Database Setup

### PostGIS Template

- Use **PostGIS** (not plain PostgreSQL)
- Templates: PostGIS, PG 17 + PostGIS 3.5, TimescaleDB + PostGIS
- Regular PostgreSQL does **not** support PostGIS

### Enable PostGIS

```bash
python init_db.py
```

Or manually:

```sql
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS postgis_topology;
SELECT PostGIS_version();
```

### Connection Test

```python
from sqlalchemy import create_engine, text
import os
from dotenv import load_dotenv

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+psycopg2://", 1)

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
with engine.connect() as conn:
    conn.execute(text("SELECT 1"))
    print("OK")
```

### Credentials Quick Reference

| Variable | Example | Required |
|----------|---------|----------|
| `DATABASE_URL` | `postgres://user:pass@host:port/railway` | Yes |
| `PGHOST` | `host.railway.app` | Optional |
| `PGPORT` | `5432` | Optional |
| `PGUSER` / `PGPASSWORD` | - | Optional |

---

## 7. Database Schema

### Core Tables

- **districts**: `id`, `district_name`, `state`, `geom` (POLYGON, SRID 4326)
- **village**: `id`, `village_name`, `district`, `sub_dist`, `state`
- **village_boundaries**: `id`, `village_id` (FK), `geom` (POLYGON)
- **field_boundaries**: `id`, `village_id`, `village_name`, `sub_dist`, `district`, `state`, `field_id`, `geom`, `area_ha`, `created_at`

### API Response Tables

- `api_response_pest_detection`, `api_response_growth`, `api_response_water_uptake`, `api_response_soil_moisture`, `api_response_canopy_height`, `api_response_weather_daily`, `api_response_weather_wind`
- Columns: `id`, `district`, `subdistrict`, `village`, `year_month`, `request_params` (JSONB), `response_data` (JSONB), `created_at`

### crop_data

- `district`, `subdistrict`, `village`, `crop_type`, `year_month`, `area_ha_plotwise`, `area_ha_pixelwise`, `colored_map_geojson`, `colored_map_kml`, `combined_classified_kml`

### api_index_timeseries

- `district`, `subdistrict`, `village`, `index_name`, `period_date`, `frequency`, `value`, `created_at`
- Stores NDVI, EVI, GNDVI, NDRE, NDWI, NDMI, RVI, NDBI, BSI, SAVI, OSAVI, RVI (radar), VH/VV, LST
- Frequency: weekly (52w), monthly (12mo), yearly (5yr×12mo)

---

## 8. Google Earth Engine (GEE)

### GCP Service Account

1. [Google Cloud Console](https://console.cloud.google.com) → enable Earth Engine API
2. **IAM & Admin** → **Service Accounts** → create `railway-gee-service`
3. Role: **Earth Engine User**
4. Create key (JSON) and download

### Register with Earth Engine

1. [code.earthengine.google.com](https://code.earthengine.google.com)
2. Add service account email to Assets / permissions

### Add to Railway

1. Convert JSON to Base64:
   ```bash
   python setup_gee_credentials.py path/to/service-account.json
   ```
2. Railway Variables:
   - `GOOGLE_APPLICATION_CREDENTIALS_JSON` = base64 string
   - `GEE_PROJECT_ID` (optional)

### Local Development

```bash
earthengine authenticate
# or
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
```

### Security

- Never commit service account JSON to git
- Add `*.json`, `credentials.json` to `.gitignore`
- Use Railway Variables for credentials

---

## 9. Villages & Farms

`GET /PalusVillages` and `GET /farms/{village_name}` use the **database** (`village`, `field_boundaries`) instead of the former GeoJSON file. No large file needed.

---

## 10. Performance & Caching

### Plot/Boundary Fetch Optimizations

- **`/fetch-boundaries`**: Uses `districts.geom` for district-level (fast single row vs ST_Union). Add `?simplify=0.005` for faster response.
- **`/field-boundaries`** and **`/field-boundaries/by-location`**: Add `?limit=500&simplify=0.005` to reduce payload and speed. Default limit 2000.
- **Indexes**: Run `python init_db.py` to create indexes on `field_boundaries.district` and `village_name` for faster queries.
- Prefer **`/districts/list`**, **`/subdistricts/list`**, **`/villages/list`** for dropdowns (names only, no geometry).

### Boundary Cache (24h TTL)

- Districts, subdistricts, villages, fetch-boundaries, locations, field-boundaries
- Geometry simplified with `ST_Simplify(geom, 0.002)`

### Analysis Cache (12h)

- Pest, growth, water uptake, soil moisture, canopy height
- Stored responses older than 12h trigger fresh GEE compute
- Add `?force_fresh=true` to bypass cache

### Cache-First (GEE)

- Checks for recent stored response (same location, < 12h)
- Returns with `"from_cache": true` when available

---

## 11. API Endpoints

### Upload

- `POST /upload-kml`, `POST /upload-district-kml`

### Query

- `GET /Alldistricts`, `GET /subdistricts`, `GET /villages`, `GET /districts`, `GET /subdistricts/by-district`, `GET /villages/by-district`, `GET /villages/by-subdist`, `GET /districts/geo`, `GET /subdistricts/by-district/geo`, `GET /villages/by-district/geo`, `GET /villages/by-subdist/geo`, `GET /village-by-subdist`, `GET /fetch-boundaries`, `GET /field-boundaries`, etc.

### Analysis (GEE)

- `POST /pest-detectionclasswise`, `POST /analyze_Growthclasswise`, `POST /wateruptakeclasswise`, `POST /SoilMoistureclasswise`, `POST /CanopyHeightAgeStructureclasswise`, weather endpoints, etc.

### Dashboard Indices (trend visualization)

- `POST /dashboard-indices/store` – Full workflow: ensures table exists, computes indices from GEE, stores. Params: district, subdistrict, village, frequency (weekly|monthly|yearly), years (e.g. 5 for last 60 months).
- `GET /dashboard-indices` – Get all stored index values for AOI. Optional: frequency, crop (sugarcane|wheat), index_names (comma-separated). Response: [{index_name, period_date, frequency, value, created_at}, ...]

### Water well detection

- `POST /water-well-detect` – Same hierarchy as other endpoints: `district` (required), `subdistrict`, `village` (optional). Optional `start_date` (default: end_date - 30 days) and `end_date` (default: today). Uses boundary from DB, satellite tiles + YOLO; returns `district`, `subdistrict`, `village`, `start_date`, `end_date`, `total_wells_detected`, and `wells` (list of `{ latitude, longitude, confidence }`). Requires `GOOGLE_MAPS_API_KEY` and `water_well_model.pt` in project root. **Python 3.10, 3.11 or 3.12 required** for this endpoint (PyTorch/ultralytics do not support Python 3.14+ yet).

### Utility

- `GET /health`, `GET /refresh`, `GET /clear-cache`, `GET /docs`

---

## 12. Contributing & Support

### Contributing

1. Fork the repository
2. Create a branch: `git checkout -b feature-name`
3. Commit: `git commit -am 'Add feature'`
4. Push: `git push origin feature-name`
5. Open a pull request

### Links

- Railway: [railway.app](https://railway.app) | [docs.railway.app](https://docs.railway.app)
- FastAPI: [fastapi.tiangolo.com](https://fastapi.tiangolo.com)
- PostGIS: [postgis.net/documentation](https://postgis.net/documentation)
- Earth Engine: [developers.google.com/earth-engine](https://developers.google.com/earth-engine)
- Open-Meteo: [status.open-meteo.com](https://status.open-meteo.com)

---

## Dependencies

- fastapi, uvicorn, sqlalchemy, psycopg2-binary, geoalchemy2, geopandas, shapely, fiona, pyproj, python-dotenv, lxml, python-multipart, httpx, requests, matplotlib, scikit-learn, pandas, cachetools, earthengine-api, geopy, xarray, rioxarray, rasterio, pystac-client, scipy
