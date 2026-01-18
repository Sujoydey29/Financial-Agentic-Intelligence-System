-- pgvector Setup and Configuration for Supabase
-- This script sets up vector search capabilities in Supabase PostgreSQL
-- All tables should already exist - this adds functions and policies

-- ============================================
-- VERIFICATION QUERIES (Run these first)
-- ============================================

-- Verify pgvector extension is enabled
SELECT extname FROM pg_extension WHERE extname = 'vector';

-- List all tables
SELECT tablename FROM pg_tables WHERE schemaname = 'public';

-- ============================================
-- DROP EXISTING OBJECTS (Clean Start)
-- ============================================

-- Drop RLS policies if they exist
DROP POLICY IF EXISTS "Users can view their own data" ON users;
DROP POLICY IF EXISTS "Users can access their own documents" ON documents;
DROP POLICY IF EXISTS "Users can access their own vectors" ON document_vectors;

-- Drop existing functions if they exist
DROP FUNCTION IF EXISTS vector_search(vector, integer);
DROP FUNCTION IF EXISTS vector_search(vector, integer, BIGINT);

-- ============================================
-- CREATE VECTOR SEARCH FUNCTION
-- ============================================

CREATE FUNCTION vector_search(
    query_embedding vector,
    top_k integer DEFAULT 5,
    user_id_filter BIGINT DEFAULT NULL
)
RETURNS TABLE (
    id BIGINT,
    content TEXT,
    metadata JSONB,
    similarity FLOAT,
    document_id VARCHAR(255)
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        dv.id,
        dv.content,
        dv.metadata,
        1 - (dv.embedding <=> query_embedding)::float as similarity,
        dv.document_id
    FROM document_vectors dv
    JOIN documents d ON dv.document_id = d.id
    WHERE (user_id_filter IS NULL OR d.user_id = user_id_filter)
    ORDER BY dv.embedding <=> query_embedding
    LIMIT top_k;
END;
$$ LANGUAGE plpgsql;

-- ============================================
-- ENABLE ROW LEVEL SECURITY
-- ============================================

ALTER TABLE users ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE document_vectors ENABLE ROW LEVEL SECURITY;

-- ============================================
-- CREATE RLS POLICIES
-- ============================================

-- Policy 1: Users can only view their own record
CREATE POLICY "Users can view their own data" ON users
    FOR SELECT 
    USING (auth.uid()::text = supabase_user_id);

-- Policy 2: Users can only access their own documents
CREATE POLICY "Users can access their own documents" ON documents
    FOR ALL 
    USING (user_id = (SELECT id FROM users WHERE supabase_user_id = auth.uid()::text));

-- Policy 3: Users can only access vectors from their documents
CREATE POLICY "Users can access their own vectors" ON document_vectors
    FOR ALL 
    USING (
        document_id IN (
            SELECT d.id FROM documents d 
            WHERE d.user_id = (SELECT id FROM users WHERE supabase_user_id = auth.uid()::text)
        )
    );

-- ============================================
-- GRANT PERMISSIONS
-- ============================================

GRANT ALL ON users TO authenticated;
GRANT ALL ON documents TO authenticated;
GRANT ALL ON document_vectors TO authenticated;
GRANT EXECUTE ON FUNCTION vector_search TO authenticated;

-- Create users table (if not exists)
CREATE TABLE IF NOT EXISTS users (
    id BIGSERIAL PRIMARY KEY,
    supabase_user_id VARCHAR(255) UNIQUE,
    username VARCHAR(255) UNIQUE NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    hashed_password VARCHAR(500),
    full_name VARCHAR(255),
    is_active BOOLEAN DEFAULT true,
    role VARCHAR(50) DEFAULT 'analyst',
    auth_provider VARCHAR(50) DEFAULT 'supabase',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create documents table (if not exists)
CREATE TABLE IF NOT EXISTS documents (
    id VARCHAR(255) PRIMARY KEY,
    user_id BIGINT REFERENCES users(id) ON DELETE CASCADE,
    filename VARCHAR(255) NOT NULL,
    document_type VARCHAR(100),
    content_hash VARCHAR(64) UNIQUE,
    file_path VARCHAR(500),
    file_size INTEGER,
    pages INTEGER DEFAULT 0,
    status VARCHAR(50) DEFAULT 'processed',
    extracted_entities JSONB,
    doc_metadata JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create index on user_id
CREATE INDEX IF NOT EXISTS documents_user_id_idx ON documents(user_id);

-- Create document_vectors table
CREATE TABLE IF NOT EXISTS document_vectors (
    id BIGSERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    embedding vector(384),
    metadata JSONB,
    document_id VARCHAR(255) REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create index for vector search
CREATE INDEX IF NOT EXISTS document_vectors_embedding_idx ON document_vectors USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

-- Create index for document_id queries
CREATE INDEX IF NOT EXISTS document_vectors_document_id_idx ON document_vectors(document_id);

-- Create index for metadata queries
CREATE INDEX IF NOT EXISTS document_vectors_metadata_idx ON document_vectors USING GIN (metadata);

-- Create vector search RPC function
CREATE OR REPLACE FUNCTION vector_search(
    query_embedding vector,
    top_k integer DEFAULT 5
)
RETURNS TABLE (
    id BIGINT,
    content TEXT,
    metadata JSONB,
    similarity FLOAT
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        dv.id,
        dv.content,
        dv.metadata,
        1 - (dv.embedding <=> query_embedding) as similarity
    FROM document_vectors dv
    ORDER BY dv.embedding <=> query_embedding
    LIMIT top_k;
END;
$$ LANGUAGE plpgsql;

-- Enable RLS (Row Level Security)
ALTER TABLE users ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE document_vectors ENABLE ROW LEVEL SECURITY;

-- RLS Policies for users table
CREATE POLICY "Users can view their own data" ON users
    FOR SELECT USING (auth.uid()::text = supabase_user_id);

-- RLS Policies for documents table  
CREATE POLICY "Users can access their own documents" ON documents
    FOR ALL USING (user_id = (SELECT id FROM users WHERE supabase_user_id = auth.uid()::text));

-- RLS policy for document_vectors
CREATE POLICY "Users can access their own vectors" ON document_vectors
    FOR ALL USING (
        document_id IN (
            SELECT d.id FROM documents d 
            WHERE d.user_id = (SELECT id FROM users WHERE supabase_user_id = auth.uid()::text)
        )
    );

-- Grant permissions to authenticated users
GRANT ALL ON users TO authenticated;
GRANT ALL ON documents TO authenticated;
GRANT ALL ON document_vectors TO authenticated;
GRANT EXECUTE ON FUNCTION vector_search TO authenticated;
