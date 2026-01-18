"""Documents router with in-memory storage (no database)"""
import logging
import hashlib
from datetime import datetime
from typing import Optional
from jose import JWTError, jwt

from fastapi import APIRouter, File, UploadFile, HTTPException, Header, Depends, status
from app.config import get_settings

logger = logging.getLogger(__name__)
router = APIRouter()
settings = get_settings()

# In-memory document storage
DOCUMENTS_DB: dict = {}


async def get_current_user_id(authorization: str = Header(None)) -> str:
    """Get user ID from JWT token"""
    try:
        if not authorization:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="No authorization header"
            )
        
        parts = authorization.split()
        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authorization header"
            )
        
        access_token = parts[1]
        
        try:
            payload = jwt.decode(access_token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
            user_id: str = payload.get("sub")
            if user_id is None:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid token"
                )
            return user_id
        except JWTError as e:
            if "expired" in str(e).lower():
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Token expired"
                )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token"
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Auth error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication failed"
        )


@router.post("/upload")
async def upload_document(file: UploadFile = File(...), user_id: str = Depends(get_current_user_id)):
    """Upload a document"""
    try:
        logger.info(f"📄 Uploading: {file.filename}")
        
        # Read file
        content = await file.read()
        file_hash = hashlib.sha256(content).hexdigest()
        
        # Check if exists
        for doc in DOCUMENTS_DB.values():
            if doc['content_hash'] == file_hash:
                raise HTTPException(
                    status_code=400,
                    detail="Document already uploaded"
                )
        
        # Store in memory
        doc_id = str(len(DOCUMENTS_DB) + 1)
        DOCUMENTS_DB[doc_id] = {
            "id": doc_id,
            "user_id": user_id,
            "filename": file.filename,
            "content_hash": file_hash,
            "file_size": len(content),
            "status": "processed",
            "created_at": datetime.utcnow().isoformat()
        }
        
        logger.info(f"✅ Document uploaded: {file.filename}")
        
        return {
            "success": True,
            "document_id": doc_id,
            "filename": file.filename,
            "file_size": len(content),
            "status": "processed"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Upload error: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Upload failed: {str(e)}")


@router.get("/list")
async def list_documents(user_id: str = Depends(get_current_user_id)):
    """List user's documents"""
    try:
        user_docs = [doc for doc in DOCUMENTS_DB.values() if doc['user_id'] == user_id]
        return {
            "documents": user_docs,
            "total": len(user_docs),
            "processed": sum(1 for d in user_docs if d['status'] == 'processed')
        }
    except Exception as e:
        logger.error(f"❌ List error: {str(e)}")
        raise HTTPException(status_code=400, detail="Failed to list documents")


@router.get("/{document_id}")
async def get_document(document_id: str, user_id: str = Depends(get_current_user_id)):
    """Get document details"""
    try:
        doc = DOCUMENTS_DB.get(document_id)
        
        if not doc or doc['user_id'] != user_id:
            raise HTTPException(status_code=404, detail="Document not found")
        
        return doc
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Get error: {str(e)}")
        raise HTTPException(status_code=400, detail="Failed to get document")


@router.delete("/{document_id}")
async def delete_document(document_id: str, user_id: str = Depends(get_current_user_id)):
    """Delete a document"""
    try:
        doc = DOCUMENTS_DB.get(document_id)
        
        if not doc or doc['user_id'] != user_id:
            raise HTTPException(status_code=404, detail="Document not found")
        
        del DOCUMENTS_DB[document_id]
        
        logger.info(f"✅ Document deleted: {doc['filename']}")
        
        return {
            "success": True,
            "message": f"Document {doc['filename']} deleted"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Delete error: {str(e)}")
        raise HTTPException(status_code=400, detail="Failed to delete document")


@router.get("/stats")
async def get_documents_stats():
    """Get documents statistics"""
    try:
        total_size = sum(doc.get('file_size', 0) for doc in DOCUMENTS_DB.values())
        
        return {
            "total_documents": len(DOCUMENTS_DB),
            "processed": sum(1 for d in DOCUMENTS_DB.values() if d['status'] == 'processed'),
            "total_size_mb": round(total_size / (1024 * 1024), 2)
        }
    except Exception as e:
        logger.error(f"❌ Stats error: {str(e)}")
        raise HTTPException(status_code=400, detail="Failed to get statistics")
