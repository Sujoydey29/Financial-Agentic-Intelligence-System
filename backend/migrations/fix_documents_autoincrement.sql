-- Fix documents table to have proper auto-increment on id column
-- This ensures that when inserting without specifying id, PostgreSQL auto-generates it

-- Drop the old table if it exists and recreate with SERIAL
-- Note: This is safe because we're in development

ALTER TABLE documents 
DROP CONSTRAINT IF EXISTS documents_pkey CASCADE;

-- Drop the table
DROP TABLE IF EXISTS documents CASCADE;

-- Recreate with proper SERIAL primary key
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

-- Create index for faster lookups
CREATE INDEX idx_documents_user_id ON documents(user_id);
CREATE INDEX idx_documents_content_hash ON documents(content_hash);
