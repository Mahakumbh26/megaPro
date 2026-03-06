from fastapi import FastAPI, UploadFile, File, HTTPException
from ultralytics import YOLO
from pathlib import Path
import tempfile
import os
import math
import torch

from tile import run_tile_generation

app = FastAPI(title="Water Well Detection API")

# ===========================
# CONFIG
# ===========================
MODEL_PATH = "model/water_well_model.pt"
API_KEY = "AIzaSyBIulIk9GjlhZ1p5SwPZJ3O19mbAki9lPY"  # 🔥 Replace with your real key
ZOOM = 19
IMG_SIZE = 640
OVERLAP = 0.25

CONF_THRESH = 0.55
DEDUP_DIST_M = 5.0
SCALE = 2  # Google static map scale

# ===========================
# LOAD MODEL ONCE
# ===========================
model = YOLO(MODEL_PATH)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ===========================
# HAVERSINE
# ===========================
def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def deduplicate(wells):
    unique = []
    for w in sorted(wells, key=lambda x: -x["confidence"]):
        if not any(
            haversine_m(
                w["latitude"],
                w["longitude"],
                u["latitude"],
                u["longitude"],
            ) < DEDUP_DIST_M
            for u in unique
        ):
            unique.append(w)
    return unique


# ===========================
# HOME
# ===========================
@app.get("/")
def home():
    return {"status": "Water Well Detection API Running 🚀"}


# ===========================
# PREDICT
# ===========================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:
        if not file.filename.lower().endswith(".kml"):
            raise HTTPException(status_code=400, detail="Upload a valid .kml file")

        with tempfile.TemporaryDirectory() as temp_dir:

            # Save uploaded KML
            kml_path = os.path.join(temp_dir, "input.kml")
            with open(kml_path, "wb") as f:
                f.write(await file.read())

            tile_dir = os.path.join(temp_dir, "tiles")
            os.makedirs(tile_dir, exist_ok=True)

            # =============================
            # RUN TILE GENERATION
            # =============================
            points, mpp, tile_size_m = run_tile_generation(
                kml_path,
                tile_dir,
                API_KEY,
                ZOOM,
                IMG_SIZE,
                OVERLAP,
            )

            # =============================
            # RUN YOLO
            # =============================
            detections = []

            tile_paths = sorted(
                Path(tile_dir).glob("tile_*.png"),
                key=lambda p: int(p.stem.split("_")[1])
            )

            for tile_path in tile_paths:
                idx = int(tile_path.stem.split("_")[1])

                if idx >= len(points):
                    continue

                results = model.predict(
                    source=str(tile_path),
                    conf=CONF_THRESH,
                    verbose=False,
                    device=device,
                )

                for result in results:
                    for box in result.boxes:
                        cx_n = float(box.xywhn[0][0])
                        cy_n = float(box.xywhn[0][1])
                        conf = float(box.conf[0])

                        lat_c, lon_c = points[idx]

                        # Pixel → lat/lon conversion
                        eff_mpp = mpp / SCALE
                        img_px = IMG_SIZE * SCALE

                        dx_px = (cx_n - 0.5) * img_px
                        dy_px = (cy_n - 0.5) * img_px

                        dx_m = dx_px * eff_mpp
                        dy_m = -dy_px * eff_mpp

                        d_lat = dy_m / 111320.0
                        d_lon = dx_m / (
                            111320.0 * math.cos(math.radians(lat_c))
                        )

                        lat = lat_c + d_lat
                        lon = lon_c + d_lon

                        detections.append({
                            "latitude": lat,
                            "longitude": lon,
                            "confidence": conf,
                        })

            # =============================
            # DEDUPLICATE
            # =============================
            unique_wells = deduplicate(detections)

            return {
                "total_wells_detected": len(unique_wells),
                "wells": unique_wells,
            }

    except Exception as e:
        print("🔥 ERROR:", e)
        raise HTTPException(status_code=500, detail=str(e))