"""
One-time backfill script: store API responses for Sangli + Palus subdistrict.
Runs from last complete month back 14 months (skips current month - satellite data may not exist yet).
Use: Start the API server first, then run: python backfill_stored_responses.py

Env vars:
  BACKFILL_BASE_URL  - API base URL (default: http://127.0.0.1:7005)
  BACKFILL_DISTRICT  - District name (default: Sangli)
  BACKFILL_SUBDISTRICT - Subdistrict name (default: Palus)
"""
import calendar
import os
import sys
from datetime import date, timedelta

import requests

BASE_URL = os.getenv("BACKFILL_BASE_URL", "http://127.0.0.1:7005")
DISTRICT = os.getenv("BACKFILL_DISTRICT", "Sangali")
SUBDISTRICT = os.getenv("BACKFILL_SUBDISTRICT", "Palus")
VILLAGE = None

# Number of months: last complete month back 14 months (skip current month - satellite data may not be available yet)
MONTHS_BACK = 14
# Set to True to include current month (often fails for recent dates)
INCLUDE_CURRENT_MONTH = False
# Use only last N days of each month for analysis (15 = last 15 days only)
DAYS_PER_MONTH = 15


def last_day_of_month(d: date) -> date:
    """Return last day of the given month."""
    _, last = calendar.monthrange(d.year, d.month)
    return date(d.year, d.month, last)


def get_months_to_process():
    """Yield (year, month, end_date_str, start_date_str) from last complete month back MONTHS_BACK months.
    Uses only last DAYS_PER_MONTH days of each month for analysis."""
    today = date.today()
    start_offset = 0 if INCLUDE_CURRENT_MONTH else 1
    for i in range(start_offset, start_offset + MONTHS_BACK):
        m = today.month - i
        y = today.year
        while m <= 0:
            m += 12
            y -= 1
        d = date(y, m, 1)
        end_date = last_day_of_month(d)
        start_date = end_date - timedelta(days=DAYS_PER_MONTH - 1)  # last 15 days inclusive
        yield y, m, end_date.strftime("%Y-%m-%d"), start_date.strftime("%Y-%m-%d")


def main():
    print("=" * 60)
    print("Backfill stored responses: Sangli / Palus subdistrict")
    print("=" * 60)
    print(f"Base URL: {BASE_URL}")
    print(f"District: {DISTRICT}, Subdistrict: {SUBDISTRICT}")
    print(f"Months: {MONTHS_BACK} (from last complete month, skip current={not INCLUDE_CURRENT_MONTH})")
    print(f"Date range per month: last {DAYS_PER_MONTH} days only")
    print()

    # Check server
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=10)
        r.raise_for_status()
    except requests.RequestException as e:
        print("ERROR: API server not reachable. Start it first:")
        print("  python -m uvicorn main:app --host 127.0.0.1 --port 7005")
        sys.exit(1)

    # Verify district/subdistrict exist
    try:
        r = requests.get(f"{BASE_URL}/subdistricts", params={"district": DISTRICT}, timeout=10)
        if r.ok:
            data = r.json()
            subs = data.get("subdistricts", [])
            names = [s.get("subdistrict") or s.get("sub_dist", "") for s in subs if s]
            if names and SUBDISTRICT not in names:
                print(f"WARN: Subdistrict '{SUBDISTRICT}' not found. Available: {names[:15]}")
                print("      Set BACKFILL_SUBDISTRICT=CorrectName if different.")
        else:
            print(f"WARN: District '{DISTRICT}' may not exist (got {r.status_code}).")
    except Exception as e:
        print(f"WARN: Pre-check failed: {e}")

    months = list(get_months_to_process())
    print(f"Processing {len(months)} months: {months[0][3]}..{months[0][2]} to {months[-1][3]}..{months[-1][2]}\n")

    # POST endpoints (need end_date, start_date for last 15 days only)
    post_endpoints = [
        "/pest-detectionclasswise",
        "/analyze_Growthclasswise",
        "/wateruptakeclasswise",
        "/SoilMoistureclasswise",
        "/CanopyHeightAgeStructureclasswise",
    ]

    # GET endpoints
    get_endpoints = ["/weather/daily", "/weather/wind"]

    ok, fail = 0, 0
    for year, month, end_date, start_date in months:
        print(f"--- Month {year}-{month:02d} ({start_date} to {end_date}, last {DAYS_PER_MONTH} days) ---")
        params = {"district": DISTRICT, "subdistrict": SUBDISTRICT, "end_date": end_date, "start_date": start_date}
        if VILLAGE:
            params["village"] = VILLAGE

        for path in post_endpoints:
            try:
                r = requests.post(f"{BASE_URL}{path}", params=params, timeout=120)
                if r.ok:
                    print(f"  OK   POST {path}")
                    ok += 1
                else:
                    try:
                        err = r.json().get("detail", r.text[:100])
                    except Exception:
                        err = r.text[:100] if r.text else r.status_code
                    print(f"  FAIL POST {path} -> {r.status_code} {err}")
                    fail += 1
            except Exception as e:
                print(f"  ERR  POST {path} -> {e}")
                fail += 1

    # Canopy height: no end_date, call once (result not date-dependent)
    print("--- CanopyHeight (no date) ---")
    params = {"district": DISTRICT, "subdistrict": SUBDISTRICT}
    if VILLAGE:
        params["village"] = VILLAGE
    try:
        r = requests.post(f"{BASE_URL}/CanopyHeightAgeStructureclasswise", params=params, timeout=120)
        if r.ok:
            print("  OK   POST /CanopyHeightAgeStructureclasswise")
            ok += 1
        else:
            print(f"  FAIL POST /CanopyHeightAgeStructureclasswise -> {r.status_code}")
            fail += 1
    except Exception as e:
        print(f"  ERR  POST /CanopyHeightAgeStructureclasswise -> {e}")
        fail += 1

    # Weather: GET once each (returns current data, stored with year_month from response)
    print("--- Weather ---")
    params = {"district": DISTRICT, "subdistrict": SUBDISTRICT}
    if VILLAGE:
        params["village"] = VILLAGE
    for path in get_endpoints:
        try:
            r = requests.get(f"{BASE_URL}{path}", params=params, timeout=30)
            if r.ok:
                print(f"  OK   GET  {path}")
                ok += 1
            else:
                print(f"  FAIL GET  {path} -> {r.status_code}")
                fail += 1
        except Exception as e:
            print(f"  ERR  GET  {path} -> {e}")
            fail += 1

    print()
    print("=" * 60)
    print(f"Done. OK: {ok}, Failed: {fail}")
    print("=" * 60)


if __name__ == "__main__":
    main()
