-- Create user_settings table for storing user RAG configuration
-- Run this in Supabase SQL Editor

CREATE TABLE IF NOT EXISTS user_settings (
    id BIGINT PRIMARY KEY GENERATED ALWAYS AS IDENTITY,
    user_id BIGINT NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
    top_k_retrieval INTEGER DEFAULT 10,
    confidence_threshold FLOAT DEFAULT 0.7,
    chunk_size INTEGER DEFAULT 512,
    embedding_model VARCHAR(255) DEFAULT 'sentence-transformers/all-MiniLM-L6-v2',
    llm_model VARCHAR(255) DEFAULT 'gpt-4',
    llm_provider VARCHAR(50) DEFAULT 'openai',
    enable_semantic_cache BOOLEAN DEFAULT TRUE,
    enable_feedback_learning BOOLEAN DEFAULT TRUE,
    enable_hallucination_detection BOOLEAN DEFAULT TRUE,
    enable_time_series_analysis BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

-- Create index on user_id for faster lookups
CREATE INDEX IF NOT EXISTS idx_user_settings_user_id ON user_settings(user_id);

-- Add RLS policy to allow users to read their own settings
ALTER TABLE user_settings ENABLE ROW LEVEL SECURITY;

CREATE POLICY "Users can read their own settings" ON user_settings
    FOR SELECT USING (auth.uid()::text = (SELECT supabase_user_id FROM users WHERE id = user_id));

CREATE POLICY "Users can update their own settings" ON user_settings
    FOR UPDATE USING (auth.uid()::text = (SELECT supabase_user_id FROM users WHERE id = user_id));

CREATE POLICY "Users can insert their own settings" ON user_settings
    FOR INSERT WITH CHECK (auth.uid()::text = (SELECT supabase_user_id FROM users WHERE id = user_id));

GRANT ALL ON user_settings TO authenticated;
