CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    path        TEXT NOT NULL UNIQUE,
    sha256      TEXT NOT NULL,          -- unchanged hash: ingest skips the file
    file_type   TEXT NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE chunks (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id     BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,   -- position in the document, from 0
    page            INTEGER,            -- NULL for formats without pages
    content         TEXT NOT NULL,
    token_count     INTEGER NOT NULL,
    embedding       vector(384) NOT NULL,   -- the size bge-small-en-v1.5 produces
    embedding_model TEXT NOT NULL,
    UNIQUE (document_id, chunk_index)
);

-- m: links per vector. ef_construction: candidates considered while building.
-- Higher values find better matches but cost memory and build time. These are pgvector's defaults.
CREATE INDEX chunks_embedding_hnsw ON chunks
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
