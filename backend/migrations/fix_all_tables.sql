-- Complete fix for all tables - run in Supabase SQL Editor
-- This ensures proper auto-increment and foreign key relationships

-- 1. First, drop document_chunks if it exists (depends on documents)
DROP TABLE IF EXISTS document_chunks CASCADE;

-- 2. Drop documents table
DROP TABLE IF EXISTS documents CASCADE;

-- 3. Recreate documents with proper SERIAL primary key
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    filename VARCHAR(255) NOT NULL,
    document_type VARCHAR(100),
    content_hash VARCHAR(64) UNIQUE,
    file_path VARCHAR(500),
    file_size INTEGER,
    pages INTEGER DEFAULT 0,
    status VARCHAR(50) DEFAULT 'processed',
    extracted_entities JSONB,
    doc_metadata JSONB,
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

-- Create indexes for documents
CREATE INDEX idx_documents_user_id ON documents(user_id);
CREATE INDEX idx_documents_content_hash ON documents(content_hash);

-- 4. Recreate document_chunks with matching INTEGER document_id
CREATE TABLE document_chunks (
    id BIGINT PRIMARY KEY GENERATED ALWAYS AS IDENTITY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER DEFAULT 0,
    content TEXT NOT NULL,
    token_count INTEGER DEFAULT 0,
    embedding_id VARCHAR(255),
    chunk_metadata JSONB,
    embedding vector(384) DEFAULT NULL,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Create indexes for document_chunks
CREATE INDEX idx_document_chunks_document_id ON document_chunks(document_id);
CREATE INDEX idx_document_chunks_chunk_index ON document_chunks(chunk_index);

-- Grant permissions
GRANT ALL ON documents TO authenticated;
GRANT ALL ON documents TO service_role;
GRANT ALL ON document_chunks TO authenticated;
GRANT ALL ON document_chunks TO service_role;
