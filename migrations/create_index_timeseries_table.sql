-- Dashboard indices time series storage
-- Run: psql $DATABASE_URL -f migrations/create_index_timeseries_table.sql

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
);

CREATE INDEX IF NOT EXISTS idx_index_ts_location
ON api_index_timeseries (LOWER(TRIM(district)), LOWER(TRIM(COALESCE(subdistrict,''))), LOWER(TRIM(COALESCE(village,''))));

CREATE INDEX IF NOT EXISTS idx_index_ts_index_name
ON api_index_timeseries (index_name);

CREATE INDEX IF NOT EXISTS idx_index_ts_period
ON api_index_timeseries (period_date);

CREATE INDEX IF NOT EXISTS idx_index_ts_frequency
ON api_index_timeseries (frequency);
