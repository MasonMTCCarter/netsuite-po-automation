-- Schema for the blinded KU H1 Human Manual Baseline cohort study.
-- Stores zero PII: anonymous participant UUIDs, coarse device/viewport metadata,
-- per-participant shuffled quote order, and raw manual extraction submissions.

CREATE TABLE IF NOT EXISTS participants (
  participant_id TEXT PRIMARY KEY,
  cohort_code TEXT NOT NULL DEFAULT '',
  experience_level TEXT NOT NULL DEFAULT '',
  input_setup TEXT NOT NULL DEFAULT '',
  device_class TEXT NOT NULL DEFAULT '',
  viewport_w INTEGER NOT NULL DEFAULT 0,
  viewport_h INTEGER NOT NULL DEFAULT 0,
  consent_given INTEGER NOT NULL CHECK (consent_given IN (0, 1)),
  quote_order_json TEXT NOT NULL,
  created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS submissions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  participant_id TEXT NOT NULL,
  quote_id TEXT NOT NULL,
  shipping_cost_raw TEXT,
  items_json TEXT NOT NULL,
  telemetry_json TEXT NOT NULL,
  submitted_at_utc TEXT NOT NULL,
  UNIQUE(participant_id, quote_id),
  FOREIGN KEY (participant_id) REFERENCES participants(participant_id)
);

CREATE INDEX IF NOT EXISTS idx_submissions_participant
  ON submissions(participant_id);
