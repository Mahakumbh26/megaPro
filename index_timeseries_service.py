"""
Dashboard index timeseries: compute, store, and retrieve remote sensing indices.
Supports: weekly (52), monthly (12), yearly (5yr x 12mo).
"""
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session
from sqlalchemy import text


# Frequency -> (count, description) - daily removed (Sentinel often has gaps; weekly/monthly/yearly use composites)
FREQUENCY_CONFIG = {
    "weekly": (52, "full year weekly"),
    "monthly": (12, "last 12 months from current"),
    "yearly": (60, "last 5 years x 12 months"),
}

# Crop season month ranges (India: Maharashtra context). Month 1=Jan, 12=Dec.
# Sugarcane: long-duration, planting Feb-Apr, peak Jun-Sep, harvest Oct-Mar
# Wheat: Rabi, sowing Oct-Nov, harvest Mar-Apr
CROP_SEASON_MONTHS = {
    "sugarcane": (3, 4, 5, 6, 7, 8, 9, 10, 11),  # Mar–Nov
    "wheat": (10, 11, 12, 1, 2, 3, 4),            # Oct–Apr
}

# Phase 1 indices (Sentinel-2 optical, Sentinel-1 SAR, Landsat LST)
OPTICAL_INDICES = [
    "ndvi", "evi", "evi2", "gndvi", "ndre", "ndwi_mcfeeters", "ndwi_gao", "ndmi",
    "rvi_optical", "ndbi", "bsi", "savi", "osavi",
]
SAR_INDICES = ["rvi_radar", "vh_vv_ratio"]
THERMAL_INDICES = ["lst"]
WEATHER_INDICES = ["temperature", "precipitation"]


def get_period_dates(frequency: str, reference_date: Optional[date] = None, years_override: Optional[int] = None) -> List[Tuple[date, date]]:
    """
    Return list of (period_start, period_end) for the given frequency.
    reference_date: end date (default: today).
    years_override: if set, return last N years of monthly periods (ignores frequency).
    """
    ref = reference_date or date.today()
    periods = []

    if years_override is not None and years_override > 0:
        # Store complete last N years (monthly granularity)
        for i in range(years_override * 12 - 1, -1, -1):
            m = ref.month - i
            y = ref.year
            while m <= 0:
                m += 12
                y -= 1
            start = date(y, m, 1)
            end = date(y + (1 if m == 12 else 0), (m % 12) + 1, 1) - timedelta(days=1)
            periods.append((start, end))
        return periods

    if frequency == "weekly":
        # Full calendar year: 52 weeks ending at ref
        start = ref - timedelta(weeks=51)
        for i in range(52):
            ws = start + timedelta(weeks=i)
            we = ws + timedelta(days=6)
            periods.append((ws, we))

    elif frequency == "monthly":
        # Last 12 months from current month (chronological: oldest first)
        for i in range(11, -1, -1):
            m = ref.month - i
            y = ref.year
            while m <= 0:
                m += 12
                y -= 1
            start = date(y, m, 1)
            end = date(y + (1 if m == 12 else 0), (m % 12) + 1, 1) - timedelta(days=1)
            periods.append((start, end))

    elif frequency == "yearly":
        # Last 5 years, each with 12 months
        for y_off in range(4, -1, -1):
            year = ref.year - y_off
            for m in range(1, 13):
                start = date(year, m, 1)
                if m == 12:
                    end = date(year, 12, 31)
                else:
                    end = date(year, m + 1, 1) - timedelta(days=1)
                periods.append((start, end))

    else:
        raise ValueError(f"Unknown frequency: {frequency}")

    return periods


def ensure_index_timeseries_table(db: Session) -> None:
    """Create api_index_timeseries table and indexes if not exists."""
    db.execute(text("""
        CREATE TABLE IF NOT EXISTS api_index_timeseries (
            id BIGSERIAL PRIMARY KEY,
            district TEXT NOT NULL,
            subdistrict TEXT,
            village TEXT,
            index_name TEXT NOT NULL,
            period_date DATE NOT NULL,
            frequency TEXT NOT NULL,
            value FLOAT NOT NULL,
            created_at TIMESTAMP DEFAULT NOW()
        )
    """))
    db.execute(text("""
        CREATE INDEX IF NOT EXISTS idx_index_ts_location
        ON api_index_timeseries (LOWER(TRIM(district)), LOWER(TRIM(COALESCE(subdistrict,''))), LOWER(TRIM(COALESCE(village,''))))
    """))
    db.execute(text("CREATE INDEX IF NOT EXISTS idx_index_ts_index_name ON api_index_timeseries (index_name)"))
    db.execute(text("CREATE INDEX IF NOT EXISTS idx_index_ts_period ON api_index_timeseries (period_date)"))
    db.execute(text("CREATE INDEX IF NOT EXISTS idx_index_ts_frequency ON api_index_timeseries (frequency)"))
    db.commit()


def store_index_timeseries(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    index_name: str,
    period_date: date,
    frequency: str,
    value: float,
) -> None:
    """Insert or update a single index value. Replaces existing for same location/index/period/freq."""
    sub = subdistrict if subdistrict else ""
    vil = village if village else ""
    try:
        db.execute(
            text("""
                DELETE FROM api_index_timeseries
                WHERE LOWER(TRIM(district)) = LOWER(TRIM(:district))
                  AND LOWER(TRIM(COALESCE(subdistrict,''))) = LOWER(TRIM(:sub))
                  AND LOWER(TRIM(COALESCE(village,''))) = LOWER(TRIM(:vil))
                  AND index_name = :index_name
                  AND period_date = :period_date
                  AND frequency = :frequency
            """),
            {
                "district": district,
                "sub": sub,
                "vil": vil,
                "index_name": index_name,
                "period_date": period_date,
                "frequency": frequency,
            },
        )
        db.execute(
            text("""
                INSERT INTO api_index_timeseries (district, subdistrict, village, index_name, period_date, frequency, value)
                VALUES (:district, :subdistrict, :village, :index_name, :period_date, :frequency, :value)
            """),
            {
                "district": district,
                "subdistrict": subdistrict,
                "village": village,
                "index_name": index_name,
                "period_date": period_date,
                "frequency": frequency,
                "value": value,
            },
        )
        db.commit()
    except Exception as e:
        db.rollback()
        raise e


def retrieve_index_timeseries(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    frequency: str,
    index_names: Optional[List[str]] = None,
    crop: Optional[str] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Retrieve stored index timeseries. Returns { index_name: [ {period_date, value}, ... ] }.
    Applies frequency-based window: weekly 52, monthly 12, yearly 60.
    If crop=sugarcane|wheat, filters to that crop's season months only.
    """
    count, _ = FREQUENCY_CONFIG.get(frequency, (100, ""))
    indices = index_names or (OPTICAL_INDICES + SAR_INDICES + THERMAL_INDICES + WEATHER_INDICES)

    conditions = [
        "LOWER(TRIM(district)) = LOWER(TRIM(:district))",
        "LOWER(TRIM(COALESCE(subdistrict,''))) = LOWER(TRIM(:sub))",
        "LOWER(TRIM(COALESCE(village,''))) = LOWER(TRIM(:vil))",
        "frequency = :frequency",
    ]
    params = {
        "district": district,
        "sub": subdistrict.strip() if subdistrict else "",
        "vil": village.strip() if village else "",
        "frequency": frequency,
    }

    if indices:
        in_clause = ",".join(f"'{idx}'" for idx in indices)
        conditions.append(f"index_name IN ({in_clause})")

    sql = f"""
        SELECT index_name, period_date, value
        FROM api_index_timeseries
        WHERE {' AND '.join(conditions)}
        ORDER BY index_name, period_date DESC
    """
    rows = db.execute(text(sql), params).fetchall()

    season_months = CROP_SEASON_MONTHS.get((crop or "").strip().lower()) if crop else None

    result: Dict[str, List[Dict[str, Any]]] = {idx: [] for idx in indices}
    for r in rows:
        idx = r[0]
        if idx not in result or len(result[idx]) >= count:
            continue
        pd = r[1]
        if season_months and pd:
            if pd.month not in season_months:
                continue
        result[idx].append({"period_date": pd.isoformat() if pd else None, "value": float(r[2])})
    for idx in result:
        result[idx].sort(key=lambda x: x["period_date"] or "")
    return result


def get_all_stored_indices(
    db: Session,
    district: str,
    subdistrict: Optional[str],
    village: Optional[str],
    frequency: Optional[str] = None,
    crop: Optional[str] = None,
    index_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Return raw rows for all stored indices. Supports frequency, crop, index_names filters."""
    conditions = [
        "LOWER(TRIM(district)) = LOWER(TRIM(:district))",
        "LOWER(TRIM(COALESCE(subdistrict,''))) = LOWER(TRIM(:sub))",
        "LOWER(TRIM(COALESCE(village,''))) = LOWER(TRIM(:vil))",
    ]
    params: Dict[str, Any] = {
        "district": district,
        "sub": subdistrict.strip() if subdistrict else "",
        "vil": village.strip() if village else "",
    }

    known = set(OPTICAL_INDICES + SAR_INDICES + THERMAL_INDICES + WEATHER_INDICES)
    if index_names:
        valid = [n for n in index_names if n in known]
        if valid:
            placeholders = ", ".join(f"'{n}'" for n in valid)
            conditions.append(f"index_name IN ({placeholders})")

    if frequency:
        conditions.append("frequency = :frequency")
        params["frequency"] = frequency

    sql = f"""
        SELECT index_name, period_date, frequency, value, created_at
        FROM api_index_timeseries
        WHERE {' AND '.join(conditions)}
        ORDER BY index_name, period_date
    """
    rows = db.execute(text(sql), params).fetchall()
    season_months = CROP_SEASON_MONTHS.get((crop or "").strip().lower()) if crop else None

    out = []
    for r in rows:
        pd = r[1]
        if season_months and pd and pd.month not in season_months:
            continue
        out.append({
            "index_name": r[0],
            "period_date": pd.isoformat() if pd else None,
            "frequency": r[2],
            "value": float(r[3]),
            "created_at": r[4].isoformat() if r[4] else None,
        })
    return out
