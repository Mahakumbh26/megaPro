-- Speed up plot/field boundary fetches by location
-- Run: psql $DATABASE_URL -f migrations/add_field_boundaries_indexes.sql

CREATE INDEX IF NOT EXISTS idx_field_boundaries_district
ON field_boundaries (LOWER(TRIM(district)));

CREATE INDEX IF NOT EXISTS idx_field_boundaries_sub_dist
ON field_boundaries (LOWER(TRIM(sub_dist))) WHERE sub_dist IS NOT NULL AND TRIM(sub_dist) != '';

CREATE INDEX IF NOT EXISTS idx_field_boundaries_village
ON field_boundaries (LOWER(TRIM(village_name)));

-- Composite for common filter (district + subdistrict + village)
CREATE INDEX IF NOT EXISTS idx_field_boundaries_loc
ON field_boundaries (LOWER(TRIM(district)), LOWER(TRIM(COALESCE(sub_dist,''))), LOWER(TRIM(village_name)));
