from sqlalchemy import Column, Integer, String, Text, DateTime, Boolean, Float, JSON, ForeignKey
from sqlalchemy import Column, Integer, String, Text, DateTime, Boolean, Float, JSON, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime

Base = declarative_base()


class User(Base):
    """User model"""
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True)
    supabase_user_id = Column(String(255), unique=True, nullable=True)  # Supabase Auth UUID
    username = Column(String(255), unique=True, nullable=False)
    email = Column(String(255), unique=True, nullable=False)
    hashed_password = Column(String(500), nullable=True)  # Can be null if using Supabase Auth
    full_name = Column(String(255))
    is_active = Column(Boolean, default=True)
    role = Column(String(50), default="analyst")
    auth_provider = Column(String(50), default="supabase")  # 'supabase' or 'local'
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    conversations = relationship("Conversation", back_populates="user")
    documents = relationship("Document", back_populates="user")
    settings = relationship("UserSettings", back_populates="user", uselist=False)


class UserSettings(Base):
    """User RAG and system settings"""
    __tablename__ = "user_settings"
    
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), unique=True)
    top_k_retrieval = Column(Integer, default=10)  # Top K documents to retrieve
    confidence_threshold = Column(Float, default=0.7)  # Minimum confidence score (0-1)
    chunk_size = Column(Integer, default=512)  # Token size for chunks
    embedding_model = Column(String(255), default="sentence-transformers/all-MiniLM-L6-v2")  # Embedding model
    llm_model = Column(String(255), default="gpt-4")  # LLM model
    llm_provider = Column(String(50), default="openai")  # Provider: openai, ollama, perplexity
    enable_semantic_cache = Column(Boolean, default=True)
    enable_feedback_learning = Column(Boolean, default=True)
    enable_hallucination_detection = Column(Boolean, default=True)
    enable_time_series_analysis = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    user = relationship("User", back_populates="settings")


class Document(Base):
    """Document model for ingested files"""
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    filename = Column(String(255), nullable=False)
    document_type = Column(String(100))
    content_hash = Column(String(64), unique=True)
    file_path = Column(String(500))
    file_size = Column(Integer)
    pages = Column(Integer, default=0)
    status = Column(String(50), default="processed")
    extracted_entities = Column(JSON)
    doc_metadata = Column(JSON)  # Renamed from 'metadata' to avoid SQLAlchemy conflict
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    user = relationship("User", back_populates="documents")
    chunks = relationship("DocumentChunk", back_populates="document")


class DocumentChunk(Base):
    """Document chunks for vector storage"""
    __tablename__ = "document_chunks"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    chunk_index = Column(Integer)
    content = Column(Text)
    token_count = Column(Integer)
    embedding_id = Column(String(255))
    chunk_metadata = Column(JSON)  # Renamed from 'metadata' to avoid SQLAlchemy conflict
    created_at = Column(DateTime, default=datetime.utcnow)
    
    document = relationship("Document", back_populates="chunks")


class Conversation(Base):
    """User conversation history"""
    __tablename__ = "conversations"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    title = Column(String(255))
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    user = relationship("User", back_populates="conversations")
    messages = relationship("Message", back_populates="conversation")
    feedbacks = relationship("Feedback", back_populates="conversation")


class Message(Base):
    """Messages in a conversation"""
    __tablename__ = "messages"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id"))
    role = Column(String(50))  # "user" or "assistant"
    content = Column(Text)
    retrieved_documents = Column(JSON)
    confidence_score = Column(Float)
    citations = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    conversation = relationship("Conversation", back_populates="messages")
    feedback = relationship("Feedback", back_populates="message", uselist=False)


class Feedback(Base):
    """User feedback on answers"""
    __tablename__ = "feedback"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id"))
    message_id = Column(Integer, ForeignKey("messages.id"))
    rating = Column(Integer)  # 1-5
    helpful = Column(Boolean)
    comments = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    conversation = relationship("Conversation", back_populates="feedbacks")
    message = relationship("Message", back_populates="feedback")


class CachedQuery(Base):
    """Semantic query cache for cost optimization"""
    __tablename__ = "cached_queries"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    query = Column(Text)
    query_embedding = Column(JSON)
    answer = Column(Text)
    confidence = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    accessed_count = Column(Integer, default=1)
    last_accessed = Column(DateTime, default=datetime.utcnow)


class MLModel(Base):
    """Machine learning models metadata"""
    __tablename__ = "ml_models"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), unique=True)
    model_type = Column(String(100))  # "relevance_scorer", "source_ranker", etc.
    version = Column(String(50))
    model_path = Column(String(500))
    performance_metrics = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class TrainingData(Base):
    """Training data for ML models"""
    __tablename__ = "training_data"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(Integer, ForeignKey("ml_models.id"))
    query = Column(Text)
    document = Column(Text)
    label = Column(String(50))  # "relevant", "irrelevant", etc.
    feedback_source = Column(String(100))  # "user_feedback", "manual", etc.
    created_at = Column(DateTime, default=datetime.utcnow)
