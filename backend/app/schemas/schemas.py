"""Pydantic schemas for request/response models"""
from pydantic import BaseModel, EmailStr
from typing import Optional, List, Dict, Any
from datetime import datetime


class UserBase(BaseModel):
    username: str
    email: EmailStr
    full_name: Optional[str] = None


class UserCreate(UserBase):
    password: str


class UserResponse(UserBase):
    id: int
    is_active: bool
    role: str
    created_at: datetime


class DocumentBase(BaseModel):
    filename: str
    document_type: Optional[str] = None


class DocumentResponse(DocumentBase):
    id: int
    status: str
    pages: int
    created_at: datetime


class ChunkResponse(BaseModel):
    id: int
    document_id: int
    chunk_index: int
    content: str
    token_count: int


class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    filters: Optional[Dict[str, Any]] = None


class QueryResponse(BaseModel):
    session_id: str
    query: str
    answer: str
    confidence: float
    sources: List[Dict]
    citations: List[Dict]


class FeedbackRequest(BaseModel):
    message_id: int
    conversation_id: int
    rating: Optional[int] = None
    helpful: Optional[bool] = None
    comments: Optional[str] = None


class ConversationResponse(BaseModel):
    id: int
    user_id: int
    title: str
    created_at: datetime
    messages: List[Dict] = []
