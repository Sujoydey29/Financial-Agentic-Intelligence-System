"""Redis Query Deduplication Service - Distributed semantic caching"""
import logging
from typing import Optional, Dict, List, Any
from datetime import datetime, timedelta
import json
import asyncio
import hashlib
from enum import Enum

logger = logging.getLogger(__name__)


class CacheLevel(str, Enum):
    """Cache importance levels"""
    CRITICAL = "critical"      # 7 days
    HIGH = "high"              # 3 days
    MEDIUM = "medium"          # 1 day
    LOW = "low"                # 6 hours


class RedisCacheEntry:
    """Redis cache entry with metadata"""
    
    def __init__(
        self,
        key: str,
        value: Any,
        embedding: List[float],
        query: str,
        level: CacheLevel = CacheLevel.MEDIUM,
        hits: int = 0
    ):
        self.key = key
        self.value = value
        self.embedding = embedding
        self.query = query
        self.level = level
        self.hits = hits
        self.created_at = datetime.now()
        self.accessed_at = datetime.now()
    
    def get_ttl_seconds(self) -> int:
        """Get TTL based on cache level"""
        ttl_map = {
            CacheLevel.CRITICAL: 7 * 24 * 3600,      # 7 days
            CacheLevel.HIGH: 3 * 24 * 3600,           # 3 days
            CacheLevel.MEDIUM: 24 * 3600,             # 1 day
            CacheLevel.LOW: 6 * 3600                  # 6 hours
        }
        return ttl_map.get(self.level, ttl_map[CacheLevel.MEDIUM])
    
    def record_hit(self) -> None:
        """Record cache hit"""
        self.hits += 1
        self.accessed_at = datetime.now()
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "key": self.key,
            "value": self.value,
            "embedding": self.embedding,
            "query": self.query,
            "level": self.level.value,
            "hits": self.hits,
            "created_at": self.created_at.isoformat(),
            "accessed_at": self.accessed_at.isoformat(),
            "ttl_seconds": self.get_ttl_seconds()
        }


class RedisCacheService:
    """
    Redis Query Deduplication Service
    
    Responsibilities:
    1. Store query results in distributed cache (Redis)
    2. Find semantically similar cached queries
    3. Return deduplicated results
    4. Track cache statistics
    5. Manage cache lifecycle (TTL, eviction)
    """
    
    def __init__(self, redis_url: str = "redis://localhost:6379"):
        """
        Initialize Redis cache service
        
        Args:
            redis_url: Redis connection URL
        """
        self.redis_url = redis_url
        self.redis_client = None
        self.local_cache: Dict[str, RedisCacheEntry] = {}  # Fallback in-memory
        self.similarity_threshold = 0.95
        self.stats = {
            "total_caches": 0,
            "total_hits": 0,
            "total_misses": 0,
            "deduplication_count": 0,
            "queries_deduplicated": []
        }
        
        # Try to connect to Redis (graceful degradation if unavailable)
        self._init_redis()
        logger.info("✅ RedisCacheService initialized")
    
    def _init_redis(self) -> None:
        """Initialize Redis connection"""
        try:
            import redis
            self.redis_client = redis.from_url(self.redis_url, decode_responses=True)
            # Test connection
            self.redis_client.ping()
            logger.info("✅ Connected to Redis")
        except Exception as e:
            logger.warning(f"⚠️ Redis connection failed: {e}. Using in-memory cache fallback.")
            self.redis_client = None
    
    def generate_cache_key(self, query: str) -> str:
        """Generate cache key from query"""
        return f"query_cache:{hashlib.md5(query.encode()).hexdigest()}"
    
    async def cache_result(
        self,
        query: str,
        embedding: List[float],
        result: Dict[str, Any],
        level: CacheLevel = CacheLevel.MEDIUM,
        metadata: Optional[Dict] = None
    ) -> Dict:
        """
        Cache a query result
        
        Args:
            query: Original query
            embedding: Query embedding vector
            result: Query result to cache
            level: Cache importance level
            metadata: Additional metadata
            
        Returns:
            Cache operation result
        """
        try:
            cache_key = self.generate_cache_key(query)
            
            # Add metadata to result
            if metadata:
                result["_cache_metadata"] = metadata
            
            entry = RedisCacheEntry(
                key=cache_key,
                value=result,
                embedding=embedding,
                query=query,
                level=level
            )
            
            # Store in Redis if available
            if self.redis_client:
                try:
                    cache_data = {
                        "value": json.dumps(result),
                        "embedding": json.dumps(embedding),
                        "query": query,
                        "level": level.value,
                        "created_at": entry.created_at.isoformat()
                    }
                    
                    ttl = entry.get_ttl_seconds()
                    self.redis_client.hset(cache_key, mapping=cache_data)
                    self.redis_client.expire(cache_key, ttl)
                    
                    logger.info(f"💾 Cached in Redis: {cache_key[:20]}... (TTL: {ttl}s)")
                except Exception as e:
                    logger.error(f"❌ Redis cache write failed: {e}")
            
            # Always store in local cache as fallback
            self.local_cache[cache_key] = entry
            self.stats["total_caches"] += 1
            
            return {
                "status": "cached",
                "cache_key": cache_key,
                "level": level.value,
                "ttl_seconds": entry.get_ttl_seconds(),
                "backend": "redis" if self.redis_client else "memory"
            }
        
        except Exception as e:
            logger.error(f"❌ Error caching result: {e}")
            return {"status": "error", "error": str(e)}
    
    async def find_similar_cached_query(
        self,
        query: str,
        embedding: List[float],
        similarity_threshold: Optional[float] = None
    ) -> Optional[Dict]:
        """
        Find semantically similar cached query result
        
        Uses cosine similarity to compare embeddings
        
        Args:
            query: Current query
            embedding: Current query embedding
            similarity_threshold: Minimum similarity (default 0.95)
            
        Returns:
            Cached result if found, None otherwise
        """
        try:
            threshold = similarity_threshold or self.similarity_threshold
            
            logger.info(f"🔍 Searching for similar cached queries (threshold: {threshold})")
            
            candidates = []
            
            # Search Redis
            if self.redis_client:
                try:
                    # Get all cache keys
                    keys = self.redis_client.keys("query_cache:*")
                    
                    for key in keys:
                        try:
                            cached_data = self.redis_client.hgetall(key)
                            if not cached_data:
                                continue
                            
                            cached_embedding = json.loads(cached_data.get("embedding", "[]"))
                            similarity = self._cosine_similarity(embedding, cached_embedding)
                            
                            if similarity >= threshold:
                                cached_result = json.loads(cached_data.get("value", "{}"))
                                cached_query = cached_data.get("query", "")
                                
                                candidates.append({
                                    "key": key,
                                    "similarity": similarity,
                                    "result": cached_result,
                                    "query": cached_query,
                                    "source": "redis"
                                })
                        except Exception as e:
                            logger.debug(f"Error processing key {key}: {e}")
                except Exception as e:
                    logger.warning(f"⚠️ Redis search failed: {e}")
            
            # Search local cache
            for key, entry in self.local_cache.items():
                similarity = self._cosine_similarity(embedding, entry.embedding)
                
                if similarity >= threshold:
                    candidates.append({
                        "key": key,
                        "similarity": similarity,
                        "result": entry.value,
                        "query": entry.query,
                        "source": "memory"
                    })
            
            if not candidates:
                logger.info("❌ No similar cached queries found")
                self.stats["total_misses"] += 1
                return None
            
            # Return best match
            best_match = max(candidates, key=lambda x: x["similarity"])
            
            logger.info(f"✅ Found similar query: {best_match['query'][:50]}... (similarity: {best_match['similarity']:.3f})")
            
            self.stats["total_hits"] += 1
            self.stats["deduplication_count"] += 1
            self.stats["queries_deduplicated"].append({
                "original": query,
                "matched": best_match["query"],
                "similarity": best_match["similarity"],
                "timestamp": datetime.now().isoformat()
            })
            
            # Record hit in Redis
            if best_match["source"] == "redis" and self.redis_client:
                try:
                    hits = int(self.redis_client.hget(best_match["key"], "hits") or 0) + 1
                    self.redis_client.hset(best_match["key"], "hits", hits)
                except Exception as e:
                    logger.debug(f"Error recording Redis hit: {e}")
            
            return {
                "status": "hit",
                "original_query": query,
                "matched_query": best_match["query"],
                "similarity": best_match["similarity"],
                "result": best_match["result"],
                "source": best_match["source"]
            }
        
        except Exception as e:
            logger.error(f"❌ Error searching cache: {e}")
            return None
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        try:
            if not vec1 or not vec2 or len(vec1) != len(vec2):
                return 0.0
            
            dot_product = sum(a * b for a, b in zip(vec1, vec2))
            norm1 = sum(a ** 2 for a in vec1) ** 0.5
            norm2 = sum(b ** 2 for b in vec2) ** 0.5
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return dot_product / (norm1 * norm2)
        except Exception as e:
            logger.error(f"❌ Error calculating similarity: {e}")
            return 0.0
    
    async def get_cached_result(
        self,
        query: str,
        embedding: List[float],
        exact_match: bool = False
    ) -> Optional[Dict]:
        """
        Get cached result (exact or similar match)
        
        Args:
            query: Query to search
            embedding: Query embedding
            exact_match: Only match identical queries
            
        Returns:
            Cached result if found
        """
        try:
            cache_key = self.generate_cache_key(query)
            
            # Try exact match first
            if self.redis_client:
                try:
                    cached_data = self.redis_client.hgetall(cache_key)
                    if cached_data:
                        result = json.loads(cached_data.get("value", "{}"))
                        logger.info(f"✅ Exact cache hit in Redis")
                        self.stats["total_hits"] += 1
                        return result
                except Exception as e:
                    logger.debug(f"Redis exact match check failed: {e}")
            
            # Check local cache
            if cache_key in self.local_cache:
                logger.info(f"✅ Exact cache hit in memory")
                self.stats["total_hits"] += 1
                return self.local_cache[cache_key].value
            
            # If not exact match and allowed, try semantic similarity
            if not exact_match:
                similar = await self.find_similar_cached_query(query, embedding)
                if similar and similar["status"] == "hit":
                    return similar["result"]
            
            self.stats["total_misses"] += 1
            return None
        
        except Exception as e:
            logger.error(f"❌ Error getting cached result: {e}")
            return None
    
    def clear_cache(self) -> Dict:
        """Clear all cache"""
        try:
            if self.redis_client:
                try:
                    keys = self.redis_client.keys("query_cache:*")
                    if keys:
                        self.redis_client.delete(*keys)
                    logger.info(f"🗑️ Cleared {len(keys)} Redis entries")
                except Exception as e:
                    logger.warning(f"⚠️ Redis clear failed: {e}")
            
            local_count = len(self.local_cache)
            self.local_cache.clear()
            logger.info(f"🗑️ Cleared {local_count} local cache entries")
            
            return {
                "status": "cleared",
                "redis_cleared": len(keys) if self.redis_client else 0,
                "local_cleared": local_count
            }
        except Exception as e:
            logger.error(f"❌ Error clearing cache: {e}")
            return {"status": "error", "error": str(e)}
    
    def get_cache_stats(self) -> Dict:
        """Get cache statistics"""
        hit_rate = 0.0
        total_requests = self.stats["total_hits"] + self.stats["total_misses"]
        
        if total_requests > 0:
            hit_rate = (self.stats["total_hits"] / total_requests) * 100
        
        local_size = len(self.local_cache)
        redis_size = 0
        
        if self.redis_client:
            try:
                redis_size = len(self.redis_client.keys("query_cache:*"))
            except Exception as e:
                logger.debug(f"Error getting Redis size: {e}")
        
        return {
            "total_cached": self.stats["total_caches"],
            "cache_hits": self.stats["total_hits"],
            "cache_misses": self.stats["total_misses"],
            "hit_rate_percent": hit_rate,
            "deduplication_count": self.stats["deduplication_count"],
            "local_cache_size": local_size,
            "redis_cache_size": redis_size,
            "total_cache_size": local_size + redis_size,
            "backend": "redis+memory" if self.redis_client else "memory_only",
            "recent_deduplication": self.stats["queries_deduplicated"][-5:]
        }
    
    def get_cache_entries(self, limit: int = 20) -> List[Dict]:
        """Get recent cache entries"""
        entries = []
        
        # From local cache (most recent)
        sorted_entries = sorted(
            self.local_cache.values(),
            key=lambda x: x.accessed_at,
            reverse=True
        )
        
        for entry in sorted_entries[:limit]:
            entries.append({
                "key": entry.key,
                "query": entry.query,
                "level": entry.level.value,
                "hits": entry.hits,
                "created_at": entry.created_at.isoformat(),
                "accessed_at": entry.accessed_at.isoformat(),
                "ttl_seconds": entry.get_ttl_seconds()
            })
        
        return entries


# Global instance
_redis_cache_service: Optional[RedisCacheService] = None


def get_redis_cache_service() -> RedisCacheService:
    """Get or create Redis cache service"""
    global _redis_cache_service
    if _redis_cache_service is None:
        _redis_cache_service = RedisCacheService()
    return _redis_cache_service
