from datetime import datetime
from sqlalchemy import Column, BigInteger, Text, Float, ForeignKey, DateTime, Date, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from geoalchemy2 import Geometry
from db import Base  # Use the same Base from db.py


class District(Base):
    __tablename__ = "districts"

    id = Column(BigInteger, primary_key=True, index=True)
    district_name = Column(Text, unique=True, nullable=False)
    state = Column(Text)
    geom = Column(Geometry("POLYGON", srid=4326))


class Village(Base):
    __tablename__ = "village"

    id = Column(BigInteger, primary_key=True, index=True)
    village_name = Column(Text, nullable=False)
    district = Column(Text, nullable=False)
    sub_dist = Column(Text)
    state = Column(Text)


class VillageBoundary(Base):
    __tablename__ = "village_boundaries"

    id = Column(BigInteger, primary_key=True, index=True)
    village_id = Column(
        BigInteger,
        ForeignKey("village.id", ondelete="CASCADE"),
        nullable=False
    )
    geom = Column(Geometry("POLYGON", srid=4326), nullable=False)


class FieldBoundary(Base):
    """Field/plot boundaries within village. Stored by colleague."""
    __tablename__ = "field_boundaries"

    id = Column(BigInteger, primary_key=True, index=True)
    village_id = Column(BigInteger, nullable=True)
    village_name = Column(Text, nullable=False)
    sub_dist = Column(Text, nullable=True)
    district = Column(Text, nullable=False)
    state = Column(Text, nullable=True)
    field_id = Column(BigInteger, nullable=False)
    geom = Column(Geometry("POLYGON", srid=4326), nullable=False)
    area_ha = Column(Float, nullable=True)
    created_at = Column(DateTime, nullable=True)


# ============================================
# API Response Storage Tables (Monthly format)
# For comparison and historical analysis
# ============================================

class ApiResponsePestDetection(Base):
    __tablename__ = "api_response_pest_detection"
    id = Column(BigInteger, primary_key=True, index=True, autoincrement=True)
    district = Column(Text, nullable=False, index=True)
    subdistrict = Column(Text, nullable=True, index=True)
    village = Column(Text, nullable=True, index=True)
    year_month = Column(Text, nullable=False, index=True)  # YYYY-MM format
    request_params = Column(JSONB, nullable=True)  # district, subdistrict, village, start_date, end_date
    response_data = Column(JSONB, nullable=False)  # complete endpoint response
    created_at = Column(DateTime, default=datetime.utcnow)


class ApiResponseGrowth(Base):
    __tablename__ = "api_response_growth"
    id = Column(BigInteger, primary_key=True, index=True, autoincrement=True)
    district = Column(Text, nullable=False, index=True)
    subdistrict = Column(Text, nullable=True, index=True)
    village = Column(Text, nullable=True, index=True)
    year_month = Column(Text, nullable=False, index=True)
    request_params = Column(JSONB, nullable=True)
    response_data = Column(JSONB, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class ApiResponseWaterUptake(Base):
    __tablename__ = "api_response_water_uptake"
    id = Column(BigInteger, primary_key=True, index=True, autoincrement=True)
    district = Column(Text, nullable=False, index=True)
    subdistrict = Column(Text, nullable=True, index=True)
    village = Column(Text, nullable=True, index=True)
    year_month = Column(Text, nullable=False, index=True)
    request_params = Column(JSONB, nullable=True)
    response_data = Column(JSONB, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class ApiResponseSoilMoisture(Base):
    __tablename__ = "api_response_soil_moisture"
    id = Column(BigInteger, primary_key=True, index=True, autoincrement=True)
    district = Column(Text, nullable=False, index=True)
    subdistrict = Column(Text, nullable=True, index=True)
    village = Column(Text, nullable=True, index=True)
    year_month = Column(Text, nullable=False, index=True)
    request_params = Column(JSONB, nullable=True)
    response_data = Column(JSONB, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class ApiResponseCanopyHeight(Base):
    __tablename__ = "api_response_canopy_height"
    id = Column(BigInteger, primary_key=True, index=True, autoincrement=True)
    district = Column(Text, nullable=False, index=True)
    subdistrict = Column(Text, nullable=True, index=True)
    village = Column(Text, nullable=True, index=True)
    year_month = Column(Text, nullable=False, index=True)
    request_params = Column(JSONB, nullable=True)
    response_data = Column(JSONB, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class ApiResponseWeatherDaily(Base):
    __tablename__ = "api_response_weather_daily"
    id = Column(BigInteger, primary_key=True, index=True, autoincrement=True)
    district = Column(Text, nullable=False, index=True)
    subdistrict = Column(Text, nullable=True, index=True)
    village = Column(Text, nullable=True, index=True)
    year_month = Column(Text, nullable=False, index=True)
    request_params = Column(JSONB, nullable=True)
    response_data = Column(JSONB, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class ApiResponseWeatherWind(Base):
    __tablename__ = "api_response_weather_wind"
    id = Column(BigInteger, primary_key=True, index=True, autoincrement=True)
    district = Column(Text, nullable=False, index=True)
    subdistrict = Column(Text, nullable=True, index=True)
    village = Column(Text, nullable=True, index=True)
    year_month = Column(Text, nullable=False, index=True)
    request_params = Column(JSONB, nullable=True)
    response_data = Column(JSONB, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class ApiIndexTimeseries(Base):
    """Dashboard indices time series: NDVI, EVI, NDMI, LST, etc. mean over AOI."""
    __tablename__ = "api_index_timeseries"
    id = Column(BigInteger, primary_key=True, index=True, autoincrement=True)
    district = Column(Text, nullable=False, index=True)
    subdistrict = Column(Text, nullable=True, index=True)
    village = Column(Text, nullable=True, index=True)
    index_name = Column(Text, nullable=False, index=True)
    period_date = Column(Date, nullable=False, index=True)
    frequency = Column(Text, nullable=False, index=True)
    value = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class ApiResponsePredictArea(Base):
    """Stores /predict-area endpoint response: crop detection summary (district, subdistrict, village, month, sugarcane/wheat with identified fields)."""
    __tablename__ = "api_response_predict_area"
    id = Column(BigInteger, primary_key=True, index=True, autoincrement=True)
    district = Column(Text, nullable=False, index=True)
    subdistrict = Column(Text, nullable=True, index=True)
    village = Column(Text, nullable=True, index=True)
    year_month = Column(Text, nullable=False, index=True)  # YYYY-MM
    request_params = Column(JSONB, nullable=True)  # district, subdistrict, village, month
    response_data = Column(JSONB, nullable=False)  # full crop detection response
    created_at = Column(DateTime, default=datetime.utcnow)


class ApiResponsePredictAreaBoundaries(Base):
    """Cache for /predict-area/field-boundaries response. One row per (district, subdistrict, village, month, crop_name)."""
    __tablename__ = "api_response_predict_area_boundaries"
    id = Column(BigInteger, primary_key=True, index=True, autoincrement=True)
    district = Column(Text, nullable=False, index=True)
    subdistrict = Column(Text, nullable=True, index=True)
    village = Column(Text, nullable=True, index=True)
    year_month = Column(Text, nullable=False, index=True)  # YYYY-MM
    crop_name = Column(Text, nullable=True, index=True)  # null or '' = all crops, else 'sugarcane'/'wheat'
    response_data = Column(JSONB, nullable=False)  # full field-boundaries response (count, plots, field_boundaries_geojson)
    created_at = Column(DateTime, default=datetime.utcnow)


class CropDataPredict(Base):
    """Cache for /predict-area results. One row per (district, subdistrict, village, month)."""
    __tablename__ = "cropdata"
    __table_args__ = (UniqueConstraint("district", "subdistrict", "village", "month", name="cropdata_unique_lookup"),)

    id = Column(BigInteger, primary_key=True, index=True, autoincrement=True)
    district = Column(Text, nullable=False)
    subdistrict = Column(Text, nullable=True)
    village = Column(Text, nullable=True)
    month = Column(Date, nullable=False)  # first day of month (YYYY-MM-01)
    sugarcane_area_ha = Column(Float, nullable=True)
    wheat_area_ha = Column(Float, nullable=True)
    sugarcane_fields = Column(JSONB, nullable=True)
    wheat_fields = Column(JSONB, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class CropData(Base):
    """Crop identification results: plot-wise & pixel-wise area, colored map (GeoJSON/KML)."""
    __tablename__ = "crop_data"
    id = Column(BigInteger, primary_key=True, index=True, autoincrement=True)
    district = Column(Text, nullable=False, index=True)
    subdistrict = Column(Text, nullable=True, index=True)
    village = Column(Text, nullable=True, index=True)
    crop_type = Column(Text, nullable=False, index=True)  # sugarcane | wheat
    year_month = Column(Text, nullable=False, index=True)  # YYYY-MM
    area_ha_plotwise = Column(Float, nullable=True)
    area_ha_pixelwise = Column(Float, nullable=True)
    colored_map_geojson = Column(JSONB, nullable=True)
    colored_map_kml = Column(Text, nullable=True)
    combined_classified_kml = Column(Text, nullable=True)  # sugarcane + wheat in one KML (when crop_type=all)
    created_at = Column(DateTime, default=datetime.utcnow)
