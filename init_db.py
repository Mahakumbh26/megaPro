"""
Database Initialization Script
This script creates the database tables and enables PostGIS extension.
Run this after setting up your Railway database.
"""

import os
import sys
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from db import Base, DATABASE_URL
# Import models to register them with Base.metadata
from models import (
    District,
    Village,
    VillageBoundary,
    FieldBoundary,
    ApiResponsePestDetection,
    ApiResponseGrowth,
    ApiResponseWaterUptake,
    ApiResponseSoilMoisture,
    ApiResponseCanopyHeight,
    ApiResponseWeatherDaily,
    ApiResponseWeatherWind,
    ApiIndexTimeseries,
    ApiResponsePredictArea,
    ApiResponsePredictAreaBoundaries,
    CropData,
    CropDataPredict,
)

# Fix Windows encoding for emojis
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Load environment variables
load_dotenv()

def init_database():
    """Initialize database with PostGIS and create tables."""
    
    print("🔌 Connecting to database...")
    print(f"📍 Host: {os.getenv('DB_HOST', 'localhost')}")
    
    try:
        # Create engine
        engine = create_engine(DATABASE_URL, pool_pre_ping=True)
        
        # Test connection
        with engine.connect() as conn:
            print("✅ Database connection successful!")
            
            # Enable PostGIS extension
            print("\n📦 Enabling PostGIS extension...")
            try:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis;"))
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis_topology;"))
                conn.commit()
                print("✅ PostGIS extension enabled!")
                
                # Verify PostGIS version
                result = conn.execute(text("SELECT PostGIS_version();"))
                version = result.scalar()
                print(f"   PostGIS version: {version}")
            except Exception as e:
                print(f"⚠️  PostGIS extension warning: {e}")
                print("   (This might be normal if PostGIS is already enabled)")
            
            # Create tables
            print("\n📋 Creating database tables...")
            Base.metadata.create_all(bind=engine)
            print("✅ Tables created successfully!")
            
            # Speed indexes for field_boundaries (plot fetches)
            print("\n📇 Creating performance indexes...")
            try:
                for idx_sql in [
                    "CREATE INDEX IF NOT EXISTS idx_field_boundaries_district ON field_boundaries (LOWER(TRIM(district)))",
                    "CREATE INDEX IF NOT EXISTS idx_field_boundaries_village ON field_boundaries (LOWER(TRIM(village_name)))",
                ]:
                    conn.execute(text(idx_sql))
                conn.commit()
                print("✅ Indexes created!")
            except Exception as ex:
                print(f"⚠️  Index warning (non-fatal): {ex}")

            # List created tables
            result = conn.execute(text("""
                SELECT table_name 
                FROM information_schema.tables 
                WHERE table_schema = 'public'
                ORDER BY table_name;
            """))
            tables = [row[0] for row in result]
            print(f"\n📊 Created tables: {', '.join(tables)}")
            
            print("\n🎉 Database initialization complete!")
            
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTroubleshooting:")
        print("1. Check your .env file has correct DATABASE_URL")
        print("2. Verify database is running on Railway")
        print("3. Check network connectivity")
        return False
    
    return True

if __name__ == "__main__":
    print("=" * 50)
    print("Database Initialization Script")
    print("=" * 50)
    init_database()

