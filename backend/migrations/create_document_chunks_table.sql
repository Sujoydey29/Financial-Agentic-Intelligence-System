-- Create document_chunks table for storing text chunks with pgvector embeddings
-- Run this FIRST before enable_pgvector.sql

CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGINT PRIMARY KEY GENERATED ALWAYS AS IDENTITY,
    document_id VARCHAR(255) REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER DEFAULT 0,
    content TEXT NOT NULL,
    token_count INTEGER DEFAULT 0,
    embedding_id VARCHAR(255),
    chunk_metadata JSONB,
    embedding vector(384) DEFAULT NULL,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Create index on document_id for faster lookups
CREATE INDEX IF NOT EXISTS idx_document_chunks_document_id ON document_chunks(document_id);

-- Create index on chunk_index
CREATE INDEX IF NOT EXISTS idx_document_chunks_chunk_index ON document_chunks(chunk_index);

-- Grant permissions
GRANT ALL ON document_chunks TO authenticated;
GRANT ALL ON document_chunks TO service_role;
