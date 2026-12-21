-- Remember how each file was split, so changing the settings re-ingests it.
-- Rows from before this migration get 0, which matches no real setting.
ALTER TABLE documents
    ADD COLUMN chunk_tokens  INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN chunk_overlap INTEGER NOT NULL DEFAULT 0;
