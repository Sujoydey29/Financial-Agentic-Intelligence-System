"""Hybrid Retrieval Service - Dense + Sparse + RRF Fusion with Query Optimization"""
import logging
from typing import Dict, List, Optional, Tuple
import math
from datetime import datetime, timedelta
from collections import defaultdict
import time

from app.services.vector_db_service import get_pgvector_service, get_vector_db_service
from app.database.models import DocumentChunk, Document
from app.database.session import SessionLocal

logger = logging.getLogger(__name__)


class IndexConfiguration:
    """
    Configuration for vector indexing optimization
    
    IVFFLAT parameters:
    - lists: Number of index lists (clusters)
      - Low (10): Fast, less accurate
      - Medium (100): Balanced
      - High (1000): Slow, more accurate
    - probe: Number of probes during search
      - 1-10: Fast search
      - 10-100: Medium
      - 100+: Slow but comprehensive
    """
    
    def __init__(
        self,
        lists: int = 100,
        probe: int = 10,
        enable_hnsw: bool = False,
        ef_construction: int = 200,
        ef_search: int = 200
    ):
        self.lists = lists
        self.probe = probe
        self.enable_hnsw = enable_hnsw
        self.ef_construction = ef_construction
        self.ef_search = ef_search
    
    def get_sql(self) -> str:
        """Generate SQL for index creation"""
        if self.enable_hnsw:
            return f"""
            CREATE INDEX IF NOT EXISTS document_chunks_hnsw
            ON document_chunks
            USING hnsw (embedding vector_cosine_ops)
            WITH (ef_construction = {self.ef_construction});
            """
        else:
            return f"""
            CREATE INDEX IF NOT EXISTS document_chunks_ivfflat
            ON document_chunks
            USING ivfflat (embedding vector_cosine_ops)
            WITH (lists = {self.lists});
            """


class QueryOptimizationConfig:
    """
    Configuration for query optimization
    """
    
    def __init__(
        self,
        enable_prefiltering: bool = True,
        enable_postfiltering: bool = True,
        enable_reranking: bool = True,
        similarity_threshold: float = 0.3,
        max_candidates: int = 100
    ):
        self.enable_prefiltering = enable_prefiltering
        self.enable_postfiltering = enable_postfiltering
        self.enable_reranking = enable_reranking
        self.similarity_threshold = similarity_threshold
        self.max_candidates = max_candidates


class BM25Searcher:
    """
    BM25 (Best Matching 25) - Sparse/Keyword-based search
    
    Industry standard for full-text search with:
    - Term frequency weighting
    - Inverse document frequency
    - Document length normalization
    """
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        Initialize BM25 searcher
        
        Args:
            k1: Term frequency saturation parameter (default: 1.5)
            b: Length normalization parameter (default: 0.75)
        """
        self.k1 = k1
        self.b = b
        self.db = SessionLocal()
        self.idf_cache: Dict[str, float] = {}
        self.doc_lengths: Dict[int, int] = {}
        self.avg_doc_length = 0.0
        self.total_docs = 0
        
        logger.info("✅ BM25Searcher initialized")
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization - can be enhanced with NLTK"""
        return text.lower().split()
    
    def _calculate_idf(self, term: str) -> float:
        """
        Calculate Inverse Document Frequency for a term
        IDF = log((N - df + 0.5) / (df + 0.5))
        """
        if term in self.idf_cache:
            return self.idf_cache[term]
        
        try:
            # Count documents containing this term
            doc_count = self.db.query(DocumentChunk).filter(
                DocumentChunk.content.ilike(f'%{term}%')
            ).distinct(DocumentChunk.document_id).count()
        except AttributeError:
            # Database not available, return default IDF
            idf = 0.5
            self.idf_cache[term] = idf
            return idf
        
        idf = math.log((self.total_docs - doc_count + 0.5) / (doc_count + 0.5))
        self.idf_cache[term] = idf
        return idf
    
    def _build_statistics(self) -> None:
        """Build document statistics for BM25"""
        try:
            # Check if database session is valid
            try:
                chunks = self.db.query(DocumentChunk).all()
            except AttributeError:
                # StubSession or invalid session
                logger.warning("⚠️ BM25: No valid database session available, skipping statistics")
                self.total_docs = 0
                return
            
            self.total_docs = len(chunks)
            
            total_length = 0
            for chunk in chunks:
                chunk_length = len(self._tokenize(chunk.content))
                self.doc_lengths[chunk.id] = chunk_length
                total_length += chunk_length
            
            self.avg_doc_length = total_length / max(self.total_docs, 1)
            logger.info(f"📊 BM25 stats: {self.total_docs} docs, avg length: {self.avg_doc_length:.0f}")
        except Exception as e:
            logger.error(f"❌ Error building BM25 statistics: {e}")
            self.total_docs = 0
    
    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        Search using BM25 scoring
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of dicts with content, score, chunk_id
        """
        try:
            # Build statistics if needed
            if self.total_docs == 0:
                self._build_statistics()
            
            # If still no documents, return empty
            if self.total_docs == 0:
                logger.info("📄 BM25: No documents available")
                return []
            
            query_tokens = self._tokenize(query)
            scores = defaultdict(float)
            
            # Get all chunks
            try:
                chunks = self.db.query(DocumentChunk).all()
            except AttributeError:
                logger.warning("⚠️ BM25: Database not available, returning empty results")
                return []
            
            # Calculate BM25 score for each chunk
            for chunk in chunks:
                chunk_tokens = self._tokenize(chunk.content)
                chunk_length = len(chunk_tokens)
                
                for token in query_tokens:
                    # Term frequency in this document
                    tf = chunk_tokens.count(token)
                    
                    if tf == 0:
                        continue
                    
                    # IDF for this term
                    idf = self._calculate_idf(token)
                    
                    # BM25 formula
                    numerator = tf * (self.k1 + 1)
                    denominator = tf + self.k1 * (
                        1 - self.b + self.b * (chunk_length / max(self.avg_doc_length, 1))
                    )
                    
                    bm25_score = idf * (numerator / denominator)
                    scores[chunk.id] += bm25_score
            
            # Sort and return top-k
            ranked_results = sorted(
                [(chunk_id, score) for chunk_id, score in scores.items()],
                key=lambda x: x[1],
                reverse=True
            )[:top_k]
            
            # Fetch chunk details
            results = []
            for chunk_id, score in ranked_results:
                try:
                    chunk = self.db.query(DocumentChunk).filter_by(id=chunk_id).first()
                    if chunk:
                        results.append({
                            "chunk_id": chunk.id,
                            "document_id": chunk.document_id,
                            "content": chunk.content[:500],  # Preview
                            "score": float(score),
                            "method": "BM25"
                        })
                except AttributeError:
                    continue
            
            logger.info(f"🔤 BM25: Found {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"❌ BM25 search error: {e}")
            return []


class HybridRetriever:
    """
    Hybrid Retriever combining Dense (Vector) + Sparse (BM25) search
    with Reciprocal Rank Fusion (RRF) for result fusion
    """
    
    def __init__(self):
        self.vector_service = get_vector_db_service()
        self.pgvector_service = get_pgvector_service()
        self.bm25 = BM25Searcher()
        self.db = SessionLocal()
        
        logger.info("✅ HybridRetriever initialized")
    
    def search_dense(self, query: str, query_embedding: List[float], top_k: int = 20) -> List[Dict]:
        """
        Dense vector search using pgvector
        
        Args:
            query: Search query (for logging)
            query_embedding: Query embedding vector
            top_k: Number of results
            
        Returns:
            List of results with scores
        """
        try:
            logger.info(f"🧠 Dense search: {query[:50]}...")
            
            results = self.pgvector_service.search_vectors(
                vectors=[query_embedding],
                collection_name="documents",
                top_k=top_k
            )
            
            # Normalize scores to 0-1 range
            dense_results = []
            for result in results:
                dense_results.append({
                    "chunk_id": result.get("chunk_id"),
                    "document_id": result.get("document_id"),
                    "content": result.get("content", ""),
                    "score": float(result.get("score", 0.0)),
                    "method": "DENSE"
                })
            
            logger.info(f"✅ Dense: {len(dense_results)} results")
            return dense_results
            
        except Exception as e:
            logger.error(f"❌ Dense search error: {e}")
            return []
    
    def search_sparse(self, query: str, top_k: int = 20) -> List[Dict]:
        """
        Sparse keyword search using BM25
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of results with scores
        """
        try:
            logger.info(f"🔤 Sparse search: {query[:50]}...")
            
            results = self.bm25.search(query, top_k=top_k)
            
            logger.info(f"✅ Sparse: {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"❌ Sparse search error: {e}")
            return []
    
    def _normalize_scores(self, results: List[Dict]) -> List[Dict]:
        """
        Normalize scores to 0-1 range
        
        Args:
            results: Results with scores
            
        Returns:
            Results with normalized scores
        """
        if not results:
            return results
        
        max_score = max(r["score"] for r in results) if results else 1.0
        min_score = min(r["score"] for r in results) if results else 0.0
        
        score_range = max_score - min_score if max_score > min_score else 1.0
        
        normalized = []
        for result in results:
            norm_score = (result["score"] - min_score) / score_range if score_range > 0 else 0.5
            result["normalized_score"] = max(0.0, min(1.0, norm_score))
            normalized.append(result)
        
        return normalized
    
    def _apply_rrf(
        self,
        dense_results: List[Dict],
        sparse_results: List[Dict],
        k: int = 60
    ) -> List[Dict]:
        """
        Reciprocal Rank Fusion (RRF)
        
        RRF formula: score = 1 / (k + rank)
        Combines rankings from multiple retrieval methods
        
        Args:
            dense_results: Dense search results (ranked)
            sparse_results: Sparse search results (ranked)
            k: RRF parameter (default: 60)
            
        Returns:
            Fused results with combined scores
        """
        try:
            logger.info(f"🔀 Fusing {len(dense_results)} dense + {len(sparse_results)} sparse results")
            
            # Create rank maps
            fused_scores = defaultdict(float)
            chunk_info = {}
            
            # Process dense results
            for rank, result in enumerate(dense_results, 1):
                chunk_id = result["chunk_id"]
                rrf_score = 1.0 / (k + rank)
                fused_scores[chunk_id] += rrf_score
                chunk_info[chunk_id] = result
            
            # Process sparse results
            for rank, result in enumerate(sparse_results, 1):
                chunk_id = result["chunk_id"]
                rrf_score = 1.0 / (k + rank)
                fused_scores[chunk_id] += rrf_score
                
                if chunk_id not in chunk_info:
                    chunk_info[chunk_id] = result
            
            # Create fused results
            fused_results = []
            for chunk_id, rrf_score in sorted(
                fused_scores.items(),
                key=lambda x: x[1],
                reverse=True
            ):
                result = chunk_info[chunk_id].copy()
                result["rrf_score"] = rrf_score
                result["method"] = "RRF_FUSED"
                fused_results.append(result)
            
            logger.info(f"✅ Fused into {len(fused_results)} unique results")
            return fused_results
            
        except Exception as e:
            logger.error(f"❌ RRF fusion error: {e}")
            return dense_results  # Fallback to dense
    
    def _apply_metadata_filter(
        self,
        results: List[Dict],
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Pre/Post filtering based on metadata
        
        Filters:
        - document_type: Filter by type (web, pdf, article, etc.)
        - date_range: Filter by date range
        - source_url: Filter by source domain
        - min_relevance: Minimum relevance score
        - entities: Required entities in document
        
        Args:
            results: Results to filter
            filters: Filter criteria
            
        Returns:
            Filtered results
        """
        try:
            if not filters:
                return results
            
            logger.info(f"🔍 Applying filters: {list(filters.keys())}")
            
            filtered = []
            
            for result in results:
                chunk_id = result.get("chunk_id")
                chunk = self.db.query(DocumentChunk).filter_by(id=chunk_id).first()
                
                if not chunk:
                    continue
                
                # Document type filter
                if "document_type" in filters:
                    doc = self.db.query(Document).filter_by(id=chunk.document_id).first()
                    if doc and doc.document_type not in filters["document_type"]:
                        continue
                
                # Relevance threshold filter
                if "min_relevance" in filters:
                    if result.get("normalized_score", 0) < filters["min_relevance"]:
                        continue
                
                # Date range filter
                if "date_range" in filters:
                    doc = self.db.query(Document).filter_by(id=chunk.document_id).first()
                    if doc:
                        doc_date = doc.created_at
                        min_date, max_date = filters["date_range"]
                        if not (min_date <= doc_date <= max_date):
                            continue
                
                # Source domain filter
                if "source_url" in filters:
                    doc = self.db.query(Document).filter_by(id=chunk.document_id).first()
                    if doc:
                        doc_path = doc.file_path or ""
                        allowed_sources = filters["source_url"]
                        if not any(src in doc_path for src in allowed_sources):
                            continue
                
                # Entity filter
                if "entities" in filters:
                    doc = self.db.query(Document).filter_by(id=chunk.document_id).first()
                    if doc:
                        doc_entities = doc.extracted_entities or {}
                        required_entities = filters["entities"]
                        
                        if not any(
                            entity in str(doc_entities).lower()
                            for entity in required_entities
                        ):
                            continue
                
                filtered.append(result)
            
            logger.info(f"✅ Filtered: {len(results)} → {len(filtered)}")
            return filtered
            
        except Exception as e:
            logger.error(f"❌ Metadata filtering error: {e}")
            return results
    
    async def hybrid_search(
        self,
        query: str,
        query_embedding: List[float],
        top_k: int = 10,
        weights: Optional[Dict] = None,
        filters: Optional[Dict] = None
    ) -> Dict:
        """
        Complete hybrid search with RRF fusion
        
        Args:
            query: Search query
            query_embedding: Query embedding
            top_k: Number of results to return
            weights: Weights for different methods
                     {dense: 0.5, sparse: 0.5}
            filters: Metadata filters
            
        Returns:
            Dictionary with results and metadata
        """
        try:
            logger.info(f"🔄 Hybrid search: {query[:50]}...")
            
            # Default weights
            if weights is None:
                weights = {"dense": 0.5, "sparse": 0.5}
            
            # Step 1: Dense search
            dense_results = self.search_dense(query, query_embedding, top_k=20)
            
            # Step 2: Sparse search
            sparse_results = self.search_sparse(query, top_k=20)
            
            # Step 3: Normalize scores
            dense_results = self._normalize_scores(dense_results)
            sparse_results = self._normalize_scores(sparse_results)
            
            # Step 4: RRF Fusion
            fused_results = self._apply_rrf(dense_results, sparse_results)
            
            # Step 5: Metadata filtering
            filtered_results = self._apply_metadata_filter(fused_results, filters)
            
            # Step 6: Return top-k
            final_results = filtered_results[:top_k]
            
            # Enrich results with document info
            enriched = []
            for result in final_results:
                chunk = self.db.query(DocumentChunk).filter_by(id=result["chunk_id"]).first()
                doc = self.db.query(Document).filter_by(id=result["document_id"]).first()
                
                if chunk and doc:
                    enriched.append({
                        "chunk_id": result["chunk_id"],
                        "document_id": result["document_id"],
                        "content": result["content"],
                        "rrf_score": result.get("rrf_score", 0.0),
                        "normalized_score": result.get("normalized_score", 0.0),
                        "dense_score": next(
                            (r["score"] for r in dense_results if r["chunk_id"] == result["chunk_id"]),
                            None
                        ),
                        "sparse_score": next(
                            (r["score"] for r in sparse_results if r["chunk_id"] == result["chunk_id"]),
                            None
                        ),
                        "document_title": doc.filename,
                        "document_type": doc.document_type,
                        "source_url": doc.file_path,
                        "relevance": result.get("normalized_score", 0.0),
                        "retrieval_method": result["method"]
                    })
            
            response = {
                "status": "success",
                "query": query,
                "results": enriched,
                "total_results": len(enriched),
                "search_stats": {
                    "dense_results": len(dense_results),
                    "sparse_results": len(sparse_results),
                    "after_rrf": len(fused_results),
                    "after_filter": len(filtered_results),
                    "final": len(enriched),
                    "filters_applied": list(filters.keys()) if filters else []
                }
            }
            
            logger.info(f"✅ Hybrid search complete: {len(enriched)} results")
            return response
            
        except Exception as e:
            logger.error(f"❌ Hybrid search error: {e}")
            return {
                "status": "error",
                "error": str(e),
                "results": [],
                "total_results": 0
            }


class QueryOptimizer:
    """
    Query optimization for advanced retrieval
    
    Handles:
    - Pre-filtering (reduce search space)
    - Post-filtering (refine results)
    - Re-ranking (improve result order)
    - Cost estimation
    """
    
    def __init__(self):
        self.db = SessionLocal()
        logger.info("✅ QueryOptimizer initialized")
    
    def prefilter(self, query: str, filters: Optional[Dict] = None) -> Dict:
        """
        Apply pre-filters to reduce search space
        
        Extracts:
        - Date range from query
        - Entity constraints
        - Document type preferences
        
        Returns optimized filters
        """
        optimized_filters = filters or {}
        
        logger.info(f"🔍 Pre-filtering: {len(optimized_filters)} filters")
        
        # Extract date patterns from query
        import re
        date_pattern = r'(\d{4}|Q[1-4]|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)'
        dates = re.findall(date_pattern, query, re.IGNORECASE)
        if dates:
            optimized_filters["date_hints"] = dates
            logger.info(f"📅 Detected date hints: {dates}")
        
        # Extract entity patterns
        entity_pattern = r'(HDFC|ICICI|Axis|SBI|RBI|SEBI|NSE|BSE)'
        entities = re.findall(entity_pattern, query, re.IGNORECASE)
        if entities:
            optimized_filters["entity_hints"] = entities
            logger.info(f"💰 Detected entities: {entities}")
        
        return optimized_filters
    
    def postfilter(
        self,
        results: List[Dict],
        threshold: float = 0.3,
        quality_check: bool = True
    ) -> List[Dict]:
        """
        Apply post-filters to refine results
        
        Filters based on:
        - Relevance threshold
        - Content quality
        - Diversity
        """
        filtered = []
        
        for result in results:
            score = result.get("rrf_score", result.get("score", 0.0))
            
            # Threshold filtering
            if score < threshold:
                continue
            
            # Quality check
            if quality_check:
                content = result.get("content", "")
                if len(content) < 50:  # Too short
                    continue
                if content.count(" ") < 5:  # Too sparse
                    continue
            
            filtered.append(result)
        
        logger.info(f"✅ Post-filtered: {len(results)} → {len(filtered)} results")
        return filtered
    
    def rerank(
        self,
        results: List[Dict],
        query: str,
        method: str = "bm25"
    ) -> List[Dict]:
        """
        Re-rank results using different strategies
        
        Methods:
        - bm25: BM25-based re-ranking
        - relevance: Similarity-based
        - diversity: Reduce redundancy
        - freshness: Prefer recent documents
        """
        if method == "bm25":
            return self._rerank_bm25(results, query)
        elif method == "diversity":
            return self._rerank_diversity(results)
        elif method == "freshness":
            return self._rerank_freshness(results)
        else:
            return results
    
    def _rerank_bm25(self, results: List[Dict], query: str) -> List[Dict]:
        """Re-rank using BM25 scores"""
        bm25 = BM25Searcher()
        query_tokens = bm25._tokenize(query)
        
        for result in results:
            content_tokens = bm25._tokenize(result.get("content", ""))
            bm25_score = 0.0
            
            for token in query_tokens:
                tf = content_tokens.count(token)
                if tf > 0:
                    idf = bm25._calculate_idf(token)
                    bm25_score += idf * tf
            
            result["rerank_score"] = bm25_score
            result["rerank_method"] = "bm25"
        
        # Sort by rerank score
        return sorted(results, key=lambda x: x["rerank_score"], reverse=True)
    
    def _rerank_diversity(self, results: List[Dict]) -> List[Dict]:
        """Re-rank to increase diversity"""
        if not results:
            return results
        
        reranked = [results[0]]
        remaining = results[1:]
        
        while remaining:
            # Find most dissimilar from already selected
            best_idx = 0
            best_diversity = -1
            
            for idx, result in enumerate(remaining):
                # Simple: prefer different documents
                doc_ids = [r["document_id"] for r in reranked]
                if result["document_id"] not in doc_ids:
                    diversity_score = 1.0
                else:
                    diversity_score = 0.5
                
                if diversity_score > best_diversity:
                    best_diversity = diversity_score
                    best_idx = idx
            
            reranked.append(remaining.pop(best_idx))
        
        logger.info("✅ Diversity re-ranking applied")
        return reranked
    
    def _rerank_freshness(self, results: List[Dict]) -> List[Dict]:
        """Re-rank to prefer recent documents"""
        for result in results:
            # Boost score for recent documents
            created_at = result.get("created_at")
            if created_at:
                days_old = (datetime.now() - created_at).days
                freshness_boost = max(0, 1.0 - (days_old / 365.0))  # Decay over year
                result["freshness_score"] = freshness_boost
                result["rerank_method"] = "freshness"
        
        # Sort by freshness
        return sorted(results, key=lambda x: x.get("freshness_score", 0), reverse=True)
    
    def estimate_cost(self, query_complexity: str, num_results: int) -> Dict:
        """
        Estimate query cost in tokens and time
        """
        base_cost = {
            "simple": {"tokens": 100, "time_ms": 500},
            "moderate": {"tokens": 250, "time_ms": 1000},
            "complex": {"tokens": 500, "time_ms": 2000}
        }
        
        cost = base_cost.get(query_complexity, base_cost["moderate"])
        
        # Scale by number of results
        cost["tokens"] += num_results * 10
        cost["time_ms"] += num_results * 50
        
        return {
            "estimated_tokens": cost["tokens"],
            "estimated_time_ms": cost["time_ms"],
            "complexity": query_complexity
        }


def get_hybrid_retriever() -> HybridRetriever:
    """Get singleton HybridRetriever instance"""
    return HybridRetriever()


def get_query_optimizer() -> QueryOptimizer:
    """Get singleton QueryOptimizer instance"""
    return QueryOptimizer()
