-- Enable pgvector extension in Supabase and create vector index
-- IMPORTANT: Run create_document_chunks_table.sql FIRST!
-- Run this in Supabase SQL Editor

-- Create pgvector extension if not exists
CREATE EXTENSION IF NOT EXISTS vector SCHEMA extensions;

-- Create IVFFlat index for faster vector similarity searches
CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding 
ON document_chunks USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- Grant permissions
GRANT USAGE ON SCHEMA extensions TO postgres, anon, authenticated, service_role;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA extensions TO postgres, anon, authenticated, service_role;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA extensions TO postgres, anon, authenticated, service_role;
