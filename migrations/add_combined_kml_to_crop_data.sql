-- Add combined_classified_kml column to crop_data for storing sugarcane+wheat combined KML
-- Run: psql $DATABASE_URL -f migrations/add_combined_kml_to_crop_data.sql

ALTER TABLE crop_data
ADD COLUMN IF NOT EXISTS combined_classified_kml TEXT;
