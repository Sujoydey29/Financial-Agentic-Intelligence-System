-- Fix RLS policies for document_chunks table
-- The table currently says "Unrestricted" meaning no policies are properly configured
-- Run this in Supabase SQL Editor

-- Disable existing RLS temporarily to check what we have
ALTER TABLE document_chunks DISABLE ROW LEVEL SECURITY;

-- Re-enable RLS
ALTER TABLE document_chunks ENABLE ROW LEVEL SECURITY;

-- Create policy for authenticated users to read their own documents' chunks
CREATE POLICY "Users can read their own document chunks" ON document_chunks
    FOR SELECT
    USING (
        EXISTS (
            SELECT 1 FROM documents 
            WHERE documents.id = document_chunks.document_id 
            AND documents.user_id = auth.uid()::text
        )
    );

-- Create policy for authenticated users to insert chunks for their documents
CREATE POLICY "Users can insert chunks for their documents" ON document_chunks
    FOR INSERT
    WITH CHECK (
        EXISTS (
            SELECT 1 FROM documents 
            WHERE documents.id = document_chunks.document_id 
            AND documents.user_id = auth.uid()::text
        )
    );

-- Create policy for authenticated users to update chunks for their documents
CREATE POLICY "Users can update chunks for their documents" ON document_chunks
    FOR UPDATE
    USING (
        EXISTS (
            SELECT 1 FROM documents 
            WHERE documents.id = document_chunks.document_id 
            AND documents.user_id = auth.uid()::text
        )
    );

-- Create policy for authenticated users to delete chunks for their documents
CREATE POLICY "Users can delete chunks for their documents" ON document_chunks
    FOR DELETE
    USING (
        EXISTS (
            SELECT 1 FROM documents 
            WHERE documents.id = document_chunks.document_id 
            AND documents.user_id = auth.uid()::text
        )
    );

-- Grant permissions
GRANT ALL ON document_chunks TO authenticated;
GRANT ALL ON document_chunks TO service_role;
