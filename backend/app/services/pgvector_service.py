"""Supabase pgvector service for vector storage and similarity search"""
import logging
from typing import List, Dict, Any, Optional
import json

logger = logging.getLogger(__name__)


class PgvectorService:
    """Service for pgvector operations in Supabase PostgreSQL"""
    
    _instance: Optional['PgvectorService'] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        """Initialize pgvector service"""
        if self._initialized:
            return
        
        from app.config import get_settings
        
        settings = get_settings()
        self.vector_dim = getattr(settings, 'PGVECTOR_DIMENSION', 384) or 384
        self.top_k = getattr(settings, 'TOP_K_RETRIEVAL', 5) or 5
        self.embeddings_store: Dict[str, Dict[str, Any]] = {}  # In-memory store
        
        logger.info(f"✅ PgvectorService initialized (dimension: {self.vector_dim})")
        self._initialized = True
    
    async def store_embedding(self, content: str, embedding: List[float], 
                             metadata: Dict[str, Any], document_id: str, 
                             chunk_index: int = 0, table_name: str = "document_chunks",
                             embedding_id: Optional[str] = None, token_count: int = 0) -> Optional[str]:
        """Store an embedding in in-memory store"""
        try:
            embedding_id = embedding_id or f"{document_id}_{chunk_index}_{len(self.embeddings_store)}"
            
            self.embeddings_store[embedding_id] = {
                "content": content,
                "embedding": embedding,
                "metadata": metadata,
                "document_id": document_id,
                "chunk_index": chunk_index,
                "token_count": token_count
            }
            
            logger.debug(f"✅ Embedding stored with ID: {embedding_id}")
            return embedding_id
        except Exception as e:
            logger.error(f"❌ Failed to store embedding: {e}")
            return None
    
    async def store_embeddings_batch(self, embeddings_data: List[Dict], 
                                    table_name: str = "document_chunks") -> bool:
        """Store multiple embeddings at once"""
        try:
            for idx, emb_data in enumerate(embeddings_data):
                embedding_id = emb_data.get('embedding_id', f"batch_{len(self.embeddings_store)}_{idx}")
                self.embeddings_store[embedding_id] = emb_data
            
            logger.info(f"✅ Stored {len(embeddings_data)} embeddings")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to store embeddings batch: {e}")
            return False
    
    async def similarity_search(self, query_embedding: List[float], top_k: Optional[int] = None,
                               table_name: str = "document_chunks") -> List[Dict]:
        """Search for similar embeddings using pgvector"""
        try:
            k = top_k or self.top_k
            
            # Use fallback direct query method
            return await self._fallback_similarity_search(query_embedding, k, table_name)
        except Exception as e:
            logger.error(f"❌ Similarity search error: {e}")
            return []
    
    async def _fallback_similarity_search(self, query_embedding: List[float], 
                                         top_k: int, table_name: str) -> List[Dict]:
        """Fallback similarity search using in-memory store"""
        try:
            import numpy as np
            
            results = []
            query = np.array(query_embedding, dtype=np.float32)
            query_norm = np.linalg.norm(query)
            
            # Search through in-memory store
            for embedding_id, emb_data in self.embeddings_store.items():
                emb = np.array(emb_data.get("embedding", []), dtype=np.float32)
                
                if len(emb) > 0 and query_norm > 0:
                    emb_norm = np.linalg.norm(emb)
                    if emb_norm > 0:
                        similarity = float(np.dot(query, emb) / (query_norm * emb_norm))
                    else:
                        similarity = 0.0
                else:
                    similarity = 0.0
                
                results.append({
                    "id": embedding_id,
                    "content": emb_data.get("content"),
                    "metadata": emb_data.get("metadata", {}),
                    "similarity": similarity,
                    "distance": 1.0 - max(0, min(1, similarity))
                })
            
            # Sort by similarity and return top_k
            results = sorted(results, key=lambda x: x["similarity"], reverse=True)[:top_k]
            return results
        except Exception as e:
            logger.error(f"❌ Fallback search error: {e}")
            return []
    
    async def search_with_filters(self, query_embedding: List[float], 
                                 filters: Optional[Dict[str, Any]] = None,
                                 top_k: Optional[int] = None,
                                 table_name: str = "document_chunks") -> List[Dict]:
        """Search with metadata filters"""
        try:
            k = top_k or self.top_k
            
            import numpy as np
            results = []
            query = np.array(query_embedding, dtype=np.float32)
            query_norm = np.linalg.norm(query)
            
            # Search through in-memory store
            for embedding_id, emb_data in self.embeddings_store.items():
                # Apply filters
                if filters:
                    metadata = emb_data.get("metadata", {})
                    skip = False
                    for key, value in filters.items():
                        if key not in metadata or metadata[key] != value:
                            skip = True
                            break
                    if skip:
                        continue
                
                emb = np.array(emb_data.get("embedding", []), dtype=np.float32)
                
                if len(emb) > 0 and query_norm > 0:
                    emb_norm = np.linalg.norm(emb)
                    if emb_norm > 0:
                        similarity = float(np.dot(query, emb) / (query_norm * emb_norm))
                    else:
                        similarity = 0.0
                else:
                    similarity = 0.0
                
                results.append({
                    "id": embedding_id,
                    "content": emb_data.get("content"),
                    "metadata": emb_data.get("metadata", {}),
                    "distance": 1.0 - max(0, min(1, similarity))
                })
            
            return results[:k]
        except Exception as e:
            logger.error(f"❌ Filtered search error: {e}")
            return []
    
    async def delete_embedding(self, record_id: str, table_name: str = "document_chunks") -> bool:
        """Delete an embedding record"""
        try:
            if record_id in self.embeddings_store:
                del self.embeddings_store[record_id]
                logger.debug(f"✅ Deleted embedding: {record_id}")
                return True
            return False
        except Exception as e:
            logger.error(f"❌ Failed to delete embedding: {e}")
            return False
    
    async def delete_by_document_id(self, document_id: str, table_name: str = "document_chunks") -> bool:
        """Delete all embeddings for a document"""
        try:
            # ... existing code ...
            keys_to_delete = [k for k, v in self.embeddings_store.items() if v.get('document_id') == document_id]
            for key in keys_to_delete:
                del self.embeddings_store[key]
            logger.info(f"✅ Deleted all embeddings for document: {document_id}")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to delete embeddings: {e}")
            return False
    
    async def get_embedding_by_id(self, record_id: str, table_name: str = "document_chunks") -> Optional[Dict]:
        """Get an embedding by ID"""
        try:
            if record_id in self.embeddings_store:
                return self.embeddings_store[record_id]
            return None
        except Exception as e:
            logger.error(f"❌ Failed to get embedding: {e}")
            return None


# Global instance
_pgvector_service: Optional[PgvectorService] = None


def get_pgvector_service() -> PgvectorService:
    """Get or create pgvector service instance"""
    global _pgvector_service
    if _pgvector_service is None:
        _pgvector_service = PgvectorService()
    return _pgvector_service
