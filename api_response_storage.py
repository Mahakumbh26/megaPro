"""
Storage functions for API endpoint responses.
Stores complete responses on every hit in monthly format for comparison and historical analysis.
"""
import copy
from datetime import datetime, timedelta
from typing import Optional, Type

from sqlalchemy import or_
from sqlalchemy.orm import Session

from models import (
    ApiResponsePestDetection,
    ApiResponseGrowth,
    ApiResponseWaterUptake,
    ApiResponseSoilMoisture,
    ApiResponseCanopyHeight,
    ApiResponseWeatherDaily,
    ApiResponseWeatherWind,
    ApiResponsePredictArea,
    ApiResponsePredictAreaBoundaries,
)


# Keys to exclude from stored response (redundant location lists)
_EXCLUDE_FROM_STORE = {"villages", "subdistricts"}


def _sanitize_for_storage(response_data: dict) -> dict:
    """Remove villages/subdistricts lists from response before storing (keep only analysis data)."""
    data = copy.deepcopy(response_data)
    for key in _EXCLUDE_FROM_STORE:
        data.pop(key, None)
    return data


def _year_month_from_date(date_str: Optional[str]) -> str:
    """Extract YYYY-MM from date string (YYYY-MM-DD) or use current month."""
    if date_str:
        try:
            return date_str[:7]
        except (TypeError, IndexError):
            pass
    return datetime.utcnow().strftime("%Y-%m")


def _save_response(
    model_class: Type,
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    response_data: dict,
    request_params: dict,
    year_month: str,
) -> None:
    """
    Generic save: keep single response per (district, subdistrict, village, year_month).
    Replaces existing record for that month with latest data - ideal for charts/graphs.
    """
    try:
        # Delete existing record for same location + month (keep only latest)
        q = db.query(model_class).filter(
            model_class.district == district,
            model_class.year_month == year_month,
        )
        if subdistrict is not None:
            q = q.filter(model_class.subdistrict == subdistrict)
        else:
            q = q.filter(model_class.subdistrict.is_(None))
        if village is not None:
            q = q.filter(model_class.village == village)
        else:
            q = q.filter(model_class.village.is_(None))
        q.delete(synchronize_session=False)

        data_to_store = _sanitize_for_storage(response_data)
        record = model_class(
            district=district,
            subdistrict=subdistrict,
            village=village,
            year_month=year_month,
            request_params=request_params,
            response_data=data_to_store,
        )
        db.add(record)
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"Failed to store {model_class.__tablename__} response: {e}")


# Cache max age: 12h - auto-expires so fresh values load; balance speed vs freshness
_CACHE_MAX_AGE_HOURS = 12


def get_latest_stored_pest_detection(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    max_age_hours: int = None,
) -> Optional[dict]:
    """Return latest stored pest detection for location if within max_age_hours. For cache-first optimization."""
    try:
        hours = max_age_hours if max_age_hours is not None else _CACHE_MAX_AGE_HOURS
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        q = db.query(ApiResponsePestDetection).filter(
            ApiResponsePestDetection.district.ilike(district),
            ApiResponsePestDetection.created_at >= cutoff,
        )
        sub = (subdistrict or "").strip()
        vil = (village or "").strip()
        if sub:
            q = q.filter(ApiResponsePestDetection.subdistrict.ilike(sub))
        else:
            q = q.filter(or_(ApiResponsePestDetection.subdistrict.is_(None), ApiResponsePestDetection.subdistrict == ""))
        if vil:
            q = q.filter(ApiResponsePestDetection.village.ilike(vil))
        else:
            q = q.filter(or_(ApiResponsePestDetection.village.is_(None), ApiResponsePestDetection.village == ""))
        row = q.order_by(ApiResponsePestDetection.created_at.desc()).first()
        return row.response_data if row else None
    except Exception:
        return None


def get_latest_stored_growth(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    max_age_hours: int = None,
) -> Optional[dict]:
    """Return latest stored growth analysis for location if within max_age_hours. For cache-first optimization."""
    try:
        hours = max_age_hours if max_age_hours is not None else _CACHE_MAX_AGE_HOURS
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        q = db.query(ApiResponseGrowth).filter(
            ApiResponseGrowth.district.ilike(district),
            ApiResponseGrowth.created_at >= cutoff,
        )
        sub = (subdistrict or "").strip()
        vil = (village or "").strip()
        if sub:
            q = q.filter(ApiResponseGrowth.subdistrict.ilike(sub))
        else:
            q = q.filter(or_(ApiResponseGrowth.subdistrict.is_(None), ApiResponseGrowth.subdistrict == ""))
        if vil:
            q = q.filter(ApiResponseGrowth.village.ilike(vil))
        else:
            q = q.filter(or_(ApiResponseGrowth.village.is_(None), ApiResponseGrowth.village == ""))
        row = q.order_by(ApiResponseGrowth.created_at.desc()).first()
        return row.response_data if row else None
    except Exception:
        return None


def save_pest_detection(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    start_date: str,
    end_date: str,
    response_data: dict,
) -> None:
    _save_response(
        ApiResponsePestDetection,
        db,
        district,
        subdistrict,
        village,
        response_data,
        {"district": district, "subdistrict": subdistrict, "village": village, "start_date": start_date, "end_date": end_date},
        _year_month_from_date(end_date),
    )


def save_growth(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    end_date: str,
    start_date: Optional[str],
    response_data: dict,
) -> None:
    _save_response(
        ApiResponseGrowth,
        db,
        district,
        subdistrict,
        village,
        response_data,
        {"district": district, "subdistrict": subdistrict, "village": village, "start_date": start_date, "end_date": end_date},
        _year_month_from_date(end_date),
    )


def save_water_uptake(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    start_date: str,
    end_date: str,
    response_data: dict,
) -> None:
    _save_response(
        ApiResponseWaterUptake,
        db,
        district,
        subdistrict,
        village,
        response_data,
        {"district": district, "subdistrict": subdistrict, "village": village, "start_date": start_date, "end_date": end_date},
        _year_month_from_date(end_date),
    )


def get_latest_stored_water_uptake(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    max_age_hours: int = None,
) -> Optional[dict]:
    """Return latest stored water uptake for location if within max_age_hours."""
    try:
        hours = max_age_hours if max_age_hours is not None else _CACHE_MAX_AGE_HOURS
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        q = db.query(ApiResponseWaterUptake).filter(
            ApiResponseWaterUptake.district.ilike(district),
            ApiResponseWaterUptake.created_at >= cutoff,
        )
        sub = (subdistrict or "").strip()
        vil = (village or "").strip()
        if sub:
            q = q.filter(ApiResponseWaterUptake.subdistrict.ilike(sub))
        else:
            q = q.filter(or_(ApiResponseWaterUptake.subdistrict.is_(None), ApiResponseWaterUptake.subdistrict == ""))
        if vil:
            q = q.filter(ApiResponseWaterUptake.village.ilike(vil))
        else:
            q = q.filter(or_(ApiResponseWaterUptake.village.is_(None), ApiResponseWaterUptake.village == ""))
        row = q.order_by(ApiResponseWaterUptake.created_at.desc()).first()
        return row.response_data if row else None
    except Exception:
        return None


def get_latest_stored_soil_moisture(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    max_age_hours: int = None,
) -> Optional[dict]:
    """Return latest stored soil moisture for location if within max_age_hours."""
    try:
        hours = max_age_hours if max_age_hours is not None else _CACHE_MAX_AGE_HOURS
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        q = db.query(ApiResponseSoilMoisture).filter(
            ApiResponseSoilMoisture.district.ilike(district),
            ApiResponseSoilMoisture.created_at >= cutoff,
        )
        sub = (subdistrict or "").strip()
        vil = (village or "").strip()
        if sub:
            q = q.filter(ApiResponseSoilMoisture.subdistrict.ilike(sub))
        else:
            q = q.filter(or_(ApiResponseSoilMoisture.subdistrict.is_(None), ApiResponseSoilMoisture.subdistrict == ""))
        if vil:
            q = q.filter(ApiResponseSoilMoisture.village.ilike(vil))
        else:
            q = q.filter(or_(ApiResponseSoilMoisture.village.is_(None), ApiResponseSoilMoisture.village == ""))
        row = q.order_by(ApiResponseSoilMoisture.created_at.desc()).first()
        return row.response_data if row else None
    except Exception:
        return None


def get_latest_stored_canopy_height(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    max_age_hours: int = None,
) -> Optional[dict]:
    """Return latest stored canopy height for location if within max_age_hours."""
    try:
        hours = max_age_hours if max_age_hours is not None else _CACHE_MAX_AGE_HOURS
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        q = db.query(ApiResponseCanopyHeight).filter(
            ApiResponseCanopyHeight.district.ilike(district),
            ApiResponseCanopyHeight.created_at >= cutoff,
        )
        sub = (subdistrict or "").strip()
        vil = (village or "").strip()
        if sub:
            q = q.filter(ApiResponseCanopyHeight.subdistrict.ilike(sub))
        else:
            q = q.filter(or_(ApiResponseCanopyHeight.subdistrict.is_(None), ApiResponseCanopyHeight.subdistrict == ""))
        if vil:
            q = q.filter(ApiResponseCanopyHeight.village.ilike(vil))
        else:
            q = q.filter(or_(ApiResponseCanopyHeight.village.is_(None), ApiResponseCanopyHeight.village == ""))
        row = q.order_by(ApiResponseCanopyHeight.created_at.desc()).first()
        return row.response_data if row else None
    except Exception:
        return None


def save_soil_moisture(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    start_date: str,
    end_date: str,
    response_data: dict,
) -> None:
    _save_response(
        ApiResponseSoilMoisture,
        db,
        district,
        subdistrict,
        village,
        response_data,
        {"district": district, "subdistrict": subdistrict, "village": village, "start_date": start_date, "end_date": end_date},
        _year_month_from_date(end_date),
    )


def save_canopy_height(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    response_data: dict,
) -> None:
    _save_response(
        ApiResponseCanopyHeight,
        db,
        district,
        subdistrict,
        village,
        response_data,
        {"district": district, "subdistrict": subdistrict, "village": village},
        datetime.utcnow().strftime("%Y-%m"),
    )


def save_weather_daily(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    response_data: dict,
) -> None:
    year_month = datetime.utcnow().strftime("%Y-%m")
    if response_data.get("daily") and len(response_data["daily"]) > 0:
        first_date = response_data["daily"][0].get("date")
        if first_date:
            year_month = _year_month_from_date(first_date)
    _save_response(
        ApiResponseWeatherDaily,
        db,
        district,
        subdistrict,
        village,
        response_data,
        {"district": district, "subdistrict": subdistrict, "village": village},
        year_month,
    )


def save_weather_wind(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    response_data: dict,
) -> None:
    year_month = datetime.utcnow().strftime("%Y-%m")
    if response_data.get("wind") and len(response_data["wind"]) > 0:
        first_time = response_data["wind"][0].get("time")
        if first_time:
            year_month = _year_month_from_date(first_time[:10])
    _save_response(
        ApiResponseWeatherWind,
        db,
        district,
        subdistrict,
        village,
        response_data,
        {"district": district, "subdistrict": subdistrict, "village": village},
        year_month,
    )


def save_predict_area(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    month: str,
    response_data: dict,
) -> None:
    """Store /predict-area crop detection response. month in YYYY-MM format."""
    year_month = (month or datetime.utcnow().strftime("%Y-%m"))[:7]
    _save_response(
        ApiResponsePredictArea,
        db,
        district,
        subdistrict,
        village,
        response_data,
        {"district": district, "subdistrict": subdistrict, "village": village, "month": month},
        year_month,
    )


def get_stored_predict_area(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    year_month: str,
) -> Optional[dict]:
    """Return stored /predict-area response_data if exists, else None. year_month in YYYY-MM."""
    try:
        q = db.query(ApiResponsePredictArea).filter(
            ApiResponsePredictArea.district == (district or "").strip(),
            ApiResponsePredictArea.year_month == (year_month or "")[:7],
        )
        sub = (subdistrict or "").strip()
        vil = (village or "").strip()
        if sub:
            q = q.filter(ApiResponsePredictArea.subdistrict == sub)
        else:
            q = q.filter(or_(ApiResponsePredictArea.subdistrict.is_(None), ApiResponsePredictArea.subdistrict == ""))
        if vil:
            q = q.filter(ApiResponsePredictArea.village == vil)
        else:
            q = q.filter(or_(ApiResponsePredictArea.village.is_(None), ApiResponsePredictArea.village == ""))
        row = q.first()
        return row.response_data if row else None
    except Exception:
        return None


def get_stored_predict_area_boundaries(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    year_month: str,
    crop_name: Optional[str],
) -> Optional[dict]:
    """Return stored field-boundaries response_data if exists. crop_name '' or None = all crops."""
    try:
        crop_key = (crop_name or "").strip().lower() if crop_name else ""
        q = db.query(ApiResponsePredictAreaBoundaries).filter(
            ApiResponsePredictAreaBoundaries.district == (district or "").strip(),
            ApiResponsePredictAreaBoundaries.year_month == (year_month or "")[:7],
            ApiResponsePredictAreaBoundaries.crop_name == crop_key,
        )
        sub = (subdistrict or "").strip()
        vil = (village or "").strip()
        if sub:
            q = q.filter(ApiResponsePredictAreaBoundaries.subdistrict == sub)
        else:
            q = q.filter(or_(ApiResponsePredictAreaBoundaries.subdistrict.is_(None), ApiResponsePredictAreaBoundaries.subdistrict == ""))
        if vil:
            q = q.filter(ApiResponsePredictAreaBoundaries.village == vil)
        else:
            q = q.filter(or_(ApiResponsePredictAreaBoundaries.village.is_(None), ApiResponsePredictAreaBoundaries.village == ""))
        row = q.first()
        return row.response_data if row else None
    except Exception:
        return None


def save_predict_area_boundaries(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    year_month: str,
    crop_name: Optional[str],
    response_data: dict,
) -> None:
    """Store /predict-area/field-boundaries response. One per (district, subdistrict, village, year_month, crop_name)."""
    try:
        crop_key = (crop_name or "").strip().lower() if crop_name else ""
        q = db.query(ApiResponsePredictAreaBoundaries).filter(
            ApiResponsePredictAreaBoundaries.district == district,
            ApiResponsePredictAreaBoundaries.year_month == year_month,
            ApiResponsePredictAreaBoundaries.crop_name == crop_key,
        )
        sub = (subdistrict or "").strip() or None
        vil = (village or "").strip() or None
        if sub is not None:
            q = q.filter(ApiResponsePredictAreaBoundaries.subdistrict == sub)
        else:
            q = q.filter(or_(ApiResponsePredictAreaBoundaries.subdistrict.is_(None), ApiResponsePredictAreaBoundaries.subdistrict == ""))
        if vil is not None:
            q = q.filter(ApiResponsePredictAreaBoundaries.village == vil)
        else:
            q = q.filter(or_(ApiResponsePredictAreaBoundaries.village.is_(None), ApiResponsePredictAreaBoundaries.village == ""))
        q.delete(synchronize_session=False)
        record = ApiResponsePredictAreaBoundaries(
            district=(district or "").strip(),
            subdistrict=sub,
            village=vil,
            year_month=year_month,
            crop_name=crop_key,
            response_data=response_data,
        )
        db.add(record)
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"Failed to store predict_area_boundaries response: {e}")
