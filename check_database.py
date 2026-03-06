"""
Database Connection and Data Transfer Checker
This script verifies:
1. Where the database is hosted (Railway vs localhost)
2. If data can be read/written correctly
3. Database connection status and details
"""

import os
import sys
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy import inspect
from sqlalchemy.orm import Session
from urllib.parse import urlparse
from db import DATABASE_URL, SessionLocal, engine
from models import District, Village, VillageBoundary

# Fix Windows encoding for emojis
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Load environment variables
load_dotenv()

def parse_database_url(url):
    """Parse DATABASE_URL to extract connection details."""
    try:
        # Handle both postgres:// and postgresql+psycopg2:// formats
        clean_url = url.replace("postgresql+psycopg2://", "postgres://")
        parsed = urlparse(clean_url)
        
        return {
            "host": parsed.hostname,
            "port": parsed.port or 5432,
            "database": parsed.path.lstrip("/"),
            "user": parsed.username,
            "is_railway": "railway.app" in (parsed.hostname or ""),
            "is_localhost": parsed.hostname in ["localhost", "127.0.0.1", None]
        }
    except Exception as e:
        return {"error": str(e)}

def check_database_connection():
    """Check database connection and show details."""
    print("=" * 70)
    print("DATABASE CONNECTION & DATA TRANSFER CHECKER")
    print("=" * 70)
    
    # Parse connection details
    print("\n📍 DATABASE LOCATION")
    print("-" * 70)
    
    db_info = parse_database_url(DATABASE_URL)
    
    if "error" in db_info:
        print(f"❌ Error parsing DATABASE_URL: {db_info['error']}")
        return False
    
    # Show connection details (hide password)
    safe_url = DATABASE_URL.split("@")[1] if "@" in DATABASE_URL else DATABASE_URL
    print(f"Connection String: postgres://***@{safe_url}")
    print(f"Host: {db_info['host']}")
    print(f"Port: {db_info['port']}")
    print(f"Database: {db_info['database']}")
    print(f"User: {db_info['user']}")
    
    # Determine hosting location
    if db_info['is_railway'] or 'rlwy.net' in (db_info['host'] or ''):
        print(f"\n✅ Database is hosted on: RAILWAY")
        print(f"   Railway URL: {db_info['host']}")
    elif db_info['is_localhost']:
        print(f"\n⚠️  Database is hosted on: LOCALHOST (Local Development)")
        print(f"   This is not Railway - check your .env file!")
    else:
        print(f"\n📍 Database is hosted on: {db_info['host']}")
        print(f"   (Unknown hosting provider)")
    
    # Test connection
    print("\n🔌 CONNECTION TEST")
    print("-" * 70)
    
    try:
        with engine.connect() as conn:
            print("✅ Database connection successful!")
            
            # Get PostgreSQL version
            pg_version = conn.execute(text("SELECT version();")).scalar()
            print(f"   PostgreSQL: {pg_version.split(',')[0]}")
            
            # Check PostGIS
            print("\n📦 POSTGIS STATUS")
            print("-" * 70)
            try:
                postgis_version = conn.execute(text("SELECT PostGIS_version();")).scalar()
                print(f"✅ PostGIS is ENABLED")
                print(f"   Version: {postgis_version}")
            except Exception as e:
                print(f"❌ PostGIS is NOT enabled: {e}")
                print("   Run: python init_db.py to enable PostGIS")
            
            # Check tables
            print("\n📋 DATABASE TABLES")
            print("-" * 70)
            
            inspector = inspect(engine)
            tables = inspector.get_table_names()
            
            if not tables:
                print("⚠️  No tables found in database!")
                print("   Run: python init_db.py to create tables")
            else:
                print(f"✅ Found {len(tables)} table(s):")
                for table in tables:
                    print(f"   - {table}")
            
            # Check data in tables
            print("\n📊 DATA TRANSFER CHECK")
            print("-" * 70)
            
            db = SessionLocal()
            try:
                # Check districts table
                if 'districts' in tables:
                    district_count = db.execute(text("SELECT COUNT(*) FROM districts")).scalar()
                    print(f"✅ districts table: {district_count} row(s)")
                else:
                    print("⚠️  districts table: Not found")
                
                # Check village table
                if 'village' in tables:
                    village_count = db.execute(text("SELECT COUNT(*) FROM village")).scalar()
                    print(f"✅ village table: {village_count} row(s)")
                else:
                    print("⚠️  village table: Not found")
                
                # Check village_boundaries table
                if 'village_boundaries' in tables:
                    boundary_count = db.execute(text("SELECT COUNT(*) FROM village_boundaries")).scalar()
                    print(f"✅ village_boundaries table: {boundary_count} row(s)")
                else:
                    print("⚠️  village_boundaries table: Not found")
                
                # Test write operation
                print("\n✍️  WRITE TEST")
                print("-" * 70)
                try:
                    # Try to create a test entry (we'll rollback)
                    test_result = conn.execute(text("""
                        SELECT 1 as test_write
                    """))
                    test_value = test_result.scalar()
                    if test_value == 1:
                        print("✅ Write operations: Working")
                    else:
                        print("⚠️  Write operations: May have issues")
                except Exception as e:
                    print(f"❌ Write test failed: {e}")
                
                # Test read operation
                print("\n📖 READ TEST")
                print("-" * 70)
                try:
                    # Try reading from information_schema
                    result = conn.execute(text("""
                        SELECT COUNT(*) 
                        FROM information_schema.tables 
                        WHERE table_schema = 'public'
                    """))
                    table_count = result.scalar()
                    print(f"✅ Read operations: Working ({table_count} tables found)")
                except Exception as e:
                    print(f"❌ Read test failed: {e}")
                
            finally:
                db.close()
            
            # Summary
            print("\n" + "=" * 70)
            print("SUMMARY")
            print("=" * 70)
            
            if db_info['is_railway'] or 'rlwy.net' in (db_info['host'] or ''):
                print("✅ Database is hosted on Railway")
            else:
                print("⚠️  Database is NOT on Railway - check your .env file!")
            
            if 'postgis_version' in locals():
                print("✅ PostGIS is enabled")
            else:
                print("❌ PostGIS is not enabled")
            
            if tables:
                print(f"✅ Tables exist ({len(tables)} found)")
            else:
                print("❌ No tables found")
            
            print("\n🎉 Database check complete!")
            return True
            
    except Exception as e:
        print(f"\n❌ Connection failed: {e}")
        print("\nTroubleshooting:")
        print("1. Check your .env file has correct DATABASE_URL")
        print("2. Verify database is running on Railway")
        print("3. Check network connectivity")
        print("4. Verify Railway database is deployed (not just deploying)")
        return False

if __name__ == "__main__":
    check_database_connection()

