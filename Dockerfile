# ============================================================
# Optimized slim Dockerfile for MegaProject (FastAPI + Geo)
# Railway-ready: uses $PORT, /app WORKDIR
# Base: python:3.12-slim-bookworm (~120MB)
# ============================================================

FROM python:3.12-slim-bookworm

WORKDIR /app

# Minimal runtime libs for geopandas, rasterio, fiona (Debian Bookworm)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgdal32 \
    libgeos-c1v5 \
    libproj25 \
    libsqlite3-0 \
    libxml2 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Install Python deps (--no-cache-dir reduces image size)
COPY requirements-docker.txt requirements-docker.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-docker.txt

# Application code (ensure GeoJSON is included - enable Git LFS in Railway if using LFS)
COPY . .
RUN chmod +x /app/start.sh

RUN chown -R nobody:nogroup /app

# Avoid matplotlib permission warning (nobody has home /nonexistent)
ENV MPLCONFIGDIR=/tmp/matplotlib

USER nobody

# Railway injects PORT (typically 8080)
EXPOSE 8080

# Script ensures $PORT expands (Railway may override CMD without shell)
CMD ["/app/start.sh"]
