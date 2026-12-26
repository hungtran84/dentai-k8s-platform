-- DentAI RAG service — pgvector + full-text schema (idempotent).
-- Safe to run repeatedly: every statement uses IF NOT EXISTS.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per source document; content_hash drives incremental sync.
CREATE TABLE IF NOT EXISTS kb_documents (
    doc_id        TEXT PRIMARY KEY,
    source        TEXT NOT NULL,
    title         TEXT NOT NULL DEFAULT '',
    source_url    TEXT,
    content_hash  TEXT NOT NULL,
    metadata      JSONB NOT NULL DEFAULT '{}'::jsonb,
    source_updated_at TIMESTAMPTZ,
    indexed_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_kb_documents_source
    ON kb_documents (source);

-- Retrieval units. embedding dimension must match EMBEDDING_DIM (384 for multilingual-e5-small).
CREATE TABLE IF NOT EXISTS kb_chunks (
    id            BIGSERIAL PRIMARY KEY,
    doc_id        TEXT NOT NULL REFERENCES kb_documents (doc_id) ON DELETE CASCADE,
    chunk_index   INTEGER NOT NULL,
    title         TEXT NOT NULL DEFAULT '',
    heading_path  TEXT NOT NULL DEFAULT '',
    content       TEXT NOT NULL,
    citation_url  TEXT,
    metadata      JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding     vector(384) NOT NULL,
    tsv           tsvector GENERATED ALWAYS AS (
        to_tsvector('simple', coalesce(title, '') || ' ' || coalesce(heading_path, '') || ' ' || coalesce(content, ''))
    ) STORED,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (doc_id, chunk_index)
);

-- Dense semantic search (cosine distance).
CREATE INDEX IF NOT EXISTS idx_kb_chunks_hnsw
    ON kb_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Sparse keyword search (product names, error codes, SKUs).
CREATE INDEX IF NOT EXISTS idx_kb_chunks_tsv
    ON kb_chunks
    USING GIN (tsv);

-- Metadata filtering (product, lang, doc_type, version).
CREATE INDEX IF NOT EXISTS idx_kb_chunks_metadata
    ON kb_chunks
    USING GIN (metadata jsonb_path_ops);

CREATE INDEX IF NOT EXISTS idx_kb_chunks_doc_id
    ON kb_chunks (doc_id);

-- Per-source sync cursor for incremental ingestion.
CREATE TABLE IF NOT EXISTS kb_sync_state (
    source          TEXT PRIMARY KEY,
    last_sync_at    TIMESTAMPTZ,
    last_run_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_run_stats  JSONB NOT NULL DEFAULT '{}'::jsonb
);
