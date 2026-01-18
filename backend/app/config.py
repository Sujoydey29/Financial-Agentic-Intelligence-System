from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    # API Configuration
    API_TITLE: str = "Agentic RAG Investment Workbench"
    API_VERSION: str = "1.0.0"
    DEBUG: bool = True
    ENVIRONMENT: str = "development"  # development, production
    
    # ========== LLM PROVIDER CONFIGURATION ==========
    LLM_PROVIDER: str = "local"  # local, openai, perplexity
    
    # Local Ollama Configuration
    OLLAMA_API_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2:1b"  # Using llama3.2:1b as specified
    
    # OpenAI Configuration
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4"
    OPENAI_FAST_MODEL: str = "gpt-4-turbo-preview"
    
    # Perplexity Configuration
    PERPLEXITY_API_KEY: str = ""
    PERPLEXITY_MODEL: str = "sonar"
    
    # ========== EMBEDDING MODEL ==========
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384
    
    # Vector DB
    CHROMA_HOST: str = "localhost"
    CHROMA_PORT: int = 8000
    
    # Redis Cache
    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_TTL: int = 3600
    
    # Security
    SECRET_KEY: str = "your-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    
    # RAG Configuration
    TOP_K_RETRIEVAL: int = 10
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    MIN_SIMILARITY_THRESHOLD: float = 0.5
    CONFIDENCE_THRESHOLD: float = 0.7
    
    # Time Series
    DAYS_HISTORY: int = 365
    FORECAST_DAYS: int = 30
    
    # File Upload
    UPLOAD_FOLDER: str = "./uploads"  # Alias for UPLOAD_DIR
    UPLOAD_DIR: str = "./uploads"
    MAX_FILE_SIZE: int = 100 * 1024 * 1024  # 100 MB
    
    class Config:
        env_file = ".env"  # Looks for .env in the same directory as config.py's module
        extra = "ignore"  # Ignore extra fields from .env

@lru_cache()
def get_settings():
    return Settings()
