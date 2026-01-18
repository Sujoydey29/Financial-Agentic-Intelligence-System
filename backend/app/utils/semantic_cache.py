"""Semantic cache system using Supabase pgvector"""
import logging
import hashlib
from typing import Optional, Dict, List
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class SemanticCache:
    """
    Cache system for semantic queries using pgvector
    - Stores query embeddings and answers in Supabase
    - Enables quick retrieval for similar queries  
    - Falls back to in-memory cache
    """
    
    def __init__(self, ttl_hours: int = 24, similarity_threshold: float = 0.95):
        """
        Initialize semantic cache
        
        Args:
            ttl_hours: Time to live for cache entries
            similarity_threshold: Minimum similarity for cache hit
        """
        from app.services.pgvector_service import get_pgvector_service
        
        self.pgvector_service = get_pgvector_service()
        self.ttl_hours = ttl_hours
        self.similarity_threshold = similarity_threshold
        self.in_memory_cache = {}
        logger.info("✅ Semantic cache initialized with pgvector backend")
    
    async def get(self, query: str, query_embedding: List[float]) -> Optional[Dict]:
        """
        Retrieve cached answer for a query
        
        Args:
            query: User query string
            query_embedding: Query embedding vector
            
        Returns:
            Cached answer dict or None
        """
        try:
            # Check in-memory cache first
            query_hash = self._hash_query(query)
            if query_hash in self.in_memory_cache:
                cached = self.in_memory_cache[query_hash]
                if self._is_valid(cached["created_at"]):
                    logger.info("📦 Cache hit (in-memory)")
                    return cached["data"]
                else:
                    del self.in_memory_cache[query_hash]
            
            # Search pgvector for similar queries
            similar_results = await self.pgvector_service.similarity_search(
                query_embedding,
                top_k=1,
                table_name="cached_queries"
            )
            
            if not similar_results:
                return None
            
            result = similar_results[0]
            
            # Check similarity threshold
            if result.get("similarity", 0) < self.similarity_threshold:
                return None
            
            # Check TTL
            metadata = result.get("metadata", {})
            created_at = metadata.get("created_at")
            if not self._is_valid(created_at):
                logger.debug("Cache entry expired")
                # Delete expired entry
                await self.pgvector_service.delete_embedding(str(result["id"]), "cached_queries")
                return None
            
            # Extract answer from metadata
            answer_data = {
                "query": metadata.get("query", ""),
                "answer": result.get("content", ""),
                "confidence": metadata.get("confidence", 0),
                "sources": metadata.get("sources", []),
                "from_cache": True,
                "cache_created_at": created_at
            }
            
            # Cache in memory
            self.in_memory_cache[query_hash] = {
                "data": answer_data,
                "created_at": datetime.fromisoformat(created_at) if isinstance(created_at, str) else created_at
            }
            
            logger.info("📦 Cache hit (pgvector)")
            return answer_data
            
        except Exception as e:
            logger.error(f"Cache retrieval error: {e}")
            return None
    
    async def set(self, query: str, query_embedding: List[float], 
                 answer: str, confidence: float, sources: List[Dict]) -> bool:
        """
        Store answer in cache
        
        Args:
            query: User query
            query_embedding: Query embedding
            answer: Generated answer
            confidence: Confidence score
            sources: List of source documents
            
        Returns:
            True if successful
        """
        try:
            query_hash = self._hash_query(query)
            
            # Store in pgvector
            await self.pgvector_service.store_embedding(
                content=answer,
                embedding=query_embedding,
                metadata={
                    "query": query,
                    "query_hash": query_hash,
                    "confidence": confidence,
                    "sources": sources,
                    "created_at": datetime.now().isoformat()
                },
                document_id="cache",
                chunk_index=0,
                table_name="cached_queries"
            )
            
            # Also cache in memory
            self.in_memory_cache[query_hash] = {
                "data": {
                    "query": query,
                    "answer": answer,
                    "confidence": confidence,
                    "sources": sources,
                    "from_cache": True
                },
                "created_at": datetime.now()
            }
            
            logger.info(f"✅ Cached query (confidence: {confidence:.2f})")
            return True
        except Exception as e:
            logger.error(f"Cache storage error: {e}")
            return False
    
    async def clear(self) -> bool:
        """Clear all cached entries"""
        try:
            # Clear in-memory cache
            self.in_memory_cache.clear()
            logger.info("✅ Cache cleared")
            return True
        except Exception as e:
            logger.error(f"Cache clear error: {e}")
            return False
    
    def _hash_query(self, query: str) -> str:
        """Generate hash for query"""
        return hashlib.sha256(query.lower().strip().encode()).hexdigest()
    
    def _is_valid(self, created_at) -> bool:
        """Check if cache entry is still valid"""
        try:
            if isinstance(created_at, str):
                created_dt = datetime.fromisoformat(created_at)
            else:
                created_dt = created_at
            
            expiry = created_dt + timedelta(hours=self.ttl_hours)
            return datetime.now() < expiry
        except Exception as e:
            logger.error(f"TTL check error: {e}")
            return False


# Global instance
_semantic_cache: Optional[SemanticCache] = None


def get_semantic_cache() -> SemanticCache:
    """Get or create semantic cache instance"""
    global _semantic_cache
    if _semantic_cache is None:
        _semantic_cache = SemanticCache()
    return _semantic_cache
