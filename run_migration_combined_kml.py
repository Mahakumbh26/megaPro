"""Add combined_classified_kml column to crop_data. Run once: python run_migration_combined_kml.py"""
from sqlalchemy import create_engine, text
from db import DATABASE_URL

def main():
    engine = create_engine(DATABASE_URL, pool_pre_ping=True)
    with engine.connect() as conn:
        conn.execute(text("ALTER TABLE crop_data ADD COLUMN IF NOT EXISTS combined_classified_kml TEXT"))
        conn.commit()
    print("Migration complete: combined_classified_kml column added to crop_data")

if __name__ == "__main__":
    main()
