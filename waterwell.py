import os
import time
import math
import requests
import geopandas as gpd


def meters_per_pixel(lat, zoom):
    """Calculate ground resolution (meters per pixel)."""
    return (156543.03392 * math.cos(math.radians(lat))) / (2 ** zoom)


def download_tile(lat, lon, idx, tile_dir, zoom, img_size, api_key):
    """Download single satellite tile."""
    url = (
        "https://maps.googleapis.com/maps/api/staticmap?"
        f"center={lat},{lon}"
        f"&zoom={zoom}"
        f"&size={img_size}x{img_size}"
        f"&maptype=satellite"
        f"&scale=2"
        f"&key={api_key}"
    )

    save_path = os.path.join(tile_dir, f"tile_{idx}.png")

    try:
        response = requests.get(url, timeout=15)

        if response.status_code == 200 and "image" in response.headers.get("Content-Type", ""):
            with open(save_path, "wb") as f:
                f.write(response.content)
            return True
        else:
            print(f"[WARN] Failed tile {idx}")
            return False

    except Exception as e:
        print(f"[ERROR] Tile {idx} download error:", e)
        return False


def run_tile_generation(
    kml_path: str,
    tile_dir: str,
    api_key: str,
    zoom: int,
    img_size: int,
    overlap_percent: float,
):
    """
    Generate satellite tiles from KML boundary.

    Returns:
        points (list): [(lat, lon), ...]
        mpp (float): meters per pixel
        tile_size_m (float): tile side length in meters
    """

    os.makedirs(tile_dir, exist_ok=True)

    print("[INFO] Loading KML...")
    gdf = gpd.read_file(kml_path).to_crs(epsg=4326)

    minx, miny, maxx, maxy = gdf.total_bounds

    # Calculate resolution
    avg_lat = (miny + maxy) / 2
    mpp = meters_per_pixel(avg_lat, zoom)

    tile_size_m = mpp * img_size
    step_m = tile_size_m * (1 - overlap_percent)

    # Convert meters to degrees
    meters_per_deg = 111320
    step_deg = step_m / meters_per_deg

    print("[INFO] Tile size (meters):", round(tile_size_m, 2))
    print("[INFO] Step size (meters):", round(step_m, 2))

    # Generate grid points
    points = []
    lat = miny

    while lat <= maxy:
        lon = minx
        while lon <= maxx:
            points.append((lat, lon))
            lon += step_deg
        lat += step_deg

    print("[INFO] Total tiles to download:", len(points))

    # Download tiles
    print("[INFO] Downloading tiles...")

    for i, (lat, lon) in enumerate(points):
        file_path = os.path.join(tile_dir, f"tile_{i}.png")

        if not os.path.exists(file_path):
            download_tile(lat, lon, i, tile_dir, zoom, img_size, api_key)
            time.sleep(0.25)  # avoid API throttling

    print("[INFO] Tile download complete.")

    return points, mpp, tile_size_m