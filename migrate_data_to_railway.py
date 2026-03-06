"""
Data Migration Script: Local Database to Railway
This script transfers all data from local PostgreSQL to Railway database using fast bulk operations.
"""

import os
import sys
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from psycopg2.extras import execute_batch
import psycopg2

# Fix Windows encoding for emojis
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Load environment variables
load_dotenv()

# Local database connection
LOCAL_URL = "postgresql+psycopg2://postgres:Admin@localhost:5432/villages"

def get_railway_connection():
    """Get Railway database connection string."""
    from db import DATABASE_URL
    # Convert SQLAlchemy URL to psycopg2 format
    url = DATABASE_URL.replace("postgresql+psycopg2://", "postgresql://")
    return url

def migrate_data():
    """Migrate data from local database to Railway using fast COPY operations."""
    
    print("=" * 70)
    print("DATA MIGRATION: Local Database → Railway (Fast Mode)")
    print("=" * 70)
    
    # Create engines for checking
    local_engine = create_engine(LOCAL_URL, pool_pre_ping=True)
    railway_engine = create_engine(get_railway_connection().replace("postgresql://", "postgresql+psycopg2://"), pool_pre_ping=True)
    
    try:
        # Check local data
        print("\n📊 Checking local database...")
        with local_engine.connect() as conn:
            dist_count = conn.execute(text("SELECT COUNT(*) FROM districts")).scalar()
            village_count = conn.execute(text("SELECT COUNT(*) FROM village")).scalar()
            boundary_count = conn.execute(text("SELECT COUNT(*) FROM village_boundaries")).scalar()
            
            print(f"   Districts: {dist_count}")
            print(f"   Villages: {village_count}")
            print(f"   Village Boundaries: {boundary_count}")
            
            if dist_count == 0 and village_count == 0:
                print("\n⚠️  No data found in local database!")
                return False
        
        # Check Railway data
        print("\n📊 Checking Railway database...")
        with railway_engine.connect() as conn:
            dist_count_r = conn.execute(text("SELECT COUNT(*) FROM districts")).scalar()
            village_count_r = conn.execute(text("SELECT COUNT(*) FROM village")).scalar()
            boundary_count_r = conn.execute(text("SELECT COUNT(*) FROM village_boundaries")).scalar()
            
            print(f"   Districts: {dist_count_r}")
            print(f"   Villages: {village_count_r}")
            print(f"   Village Boundaries: {boundary_count_r}")
        
        # Start migration using direct psycopg2 for speed
        print("\n🚀 Starting fast data migration...")
        print("-" * 70)
        
        # Parse Railway URL
        railway_url = get_railway_connection()
        from urllib.parse import urlparse
        parsed = urlparse(railway_url)
        
        # Connect to both databases
        local_conn = psycopg2.connect(
            host="localhost",
            port=5432,
            database="villages",
            user="postgres",
            password="Admin"
        )
        
        railway_conn = psycopg2.connect(
            host=parsed.hostname,
            port=parsed.port,
            database=parsed.path.lstrip('/'),
            user=parsed.username,
            password=parsed.password
        )
        
        local_cur = local_conn.cursor()
        railway_cur = railway_conn.cursor()
        
        try:
            # 1. Migrate Districts (fast)
            print("\n1️⃣  Migrating Districts...")
            local_cur.execute("SELECT id, district_name, state, ST_AsBinary(geom) FROM districts")
            districts = local_cur.fetchall()
            print(f"   Found {len(districts)} districts")
            
            execute_batch(railway_cur, """
                INSERT INTO districts (id, district_name, state, geom)
                VALUES (%s, %s, %s, ST_GeomFromWKB(%s, 4326))
                ON CONFLICT (id) DO NOTHING
            """, districts, page_size=100)
            railway_conn.commit()
            print(f"   ✅ Migrated {len(districts)} districts")
            
            # 2. Migrate Villages (fast)
            print("\n2️⃣  Migrating Villages...")
            local_cur.execute("SELECT id, village_name, district, sub_dist, state FROM village")
            villages = local_cur.fetchall()
            print(f"   Found {len(villages)} villages")
            
            execute_batch(railway_cur, """
                INSERT INTO village (id, village_name, district, sub_dist, state)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (id) DO NOTHING
            """, villages, page_size=5000)
            railway_conn.commit()
            print(f"   ✅ Migrated {len(villages)} villages")
            
            # 3. Migrate Village Boundaries (fast)
            print("\n3️⃣  Migrating Village Boundaries...")
            local_cur.execute("SELECT id, village_id, ST_AsBinary(geom) FROM village_boundaries")
            boundaries = local_cur.fetchall()
            print(f"   Found {len(boundaries)} boundaries")
            
            execute_batch(railway_cur, """
                INSERT INTO village_boundaries (id, village_id, geom)
                VALUES (%s, %s, ST_GeomFromWKB(%s, 4326))
                ON CONFLICT (id) DO NOTHING
            """, boundaries, page_size=5000)
            railway_conn.commit()
            print(f"   ✅ Migrated {len(boundaries)} boundaries")
            
            # Verify migration
            print("\n" + "=" * 70)
            print("✅ MIGRATION COMPLETE!")
            print("=" * 70)
            
            railway_cur.execute("SELECT COUNT(*) FROM districts")
            dist_count_final = railway_cur.fetchone()[0]
            railway_cur.execute("SELECT COUNT(*) FROM village")
            village_count_final = railway_cur.fetchone()[0]
            railway_cur.execute("SELECT COUNT(*) FROM village_boundaries")
            boundary_count_final = railway_cur.fetchone()[0]
            
            print(f"\n📊 Railway Database (After Migration):")
            print(f"   Districts: {dist_count_final}")
            print(f"   Villages: {village_count_final}")
            print(f"   Village Boundaries: {boundary_count_final}")
            
            if dist_count_final == dist_count and village_count_final == village_count:
                print("\n🎉 All data successfully migrated to Railway!")
                return True
            else:
                print(f"\n⚠️  Migration completed. Counts: Local({dist_count}/{village_count}) vs Railway({dist_count_final}/{village_count_final})")
                return True
                
        except Exception as e:
            railway_conn.rollback()
            print(f"\n❌ Error during migration: {e}")
            import traceback
            traceback.print_exc()
            return False
        finally:
            local_cur.close()
            railway_cur.close()
            local_conn.close()
            railway_conn.close()
            
    except Exception as e:
        print(f"\n❌ Connection error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = migrate_data()
    sys.exit(0 if success else 1)
