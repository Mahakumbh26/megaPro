-- Crop prediction cache table (app 7 logic, field-level from DB)
CREATE TABLE IF NOT EXISTS cropdata (
    id BIGSERIAL PRIMARY KEY,
    district TEXT NOT NULL,
    subdistrict TEXT,
    village TEXT,
    month DATE NOT NULL,
    sugarcane_area_ha FLOAT,
    wheat_area_ha FLOAT,
    sugarcane_fields JSONB,
    wheat_fields JSONB,
    created_at TIMESTAMP DEFAULT NOW(),
    CONSTRAINT cropdata_unique_lookup UNIQUE (district, subdistrict, village, month)
);

-- Spatial index on field_boundaries for faster geometry queries
CREATE INDEX IF NOT EXISTS idx_field_boundaries_geom
ON field_boundaries USING GIST (geom);
