import logging
from typing import List, Dict, Tuple, Optional
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("⚠️ sentence-transformers not installed. Install: pip install sentence-transformers")

logger = logging.getLogger(__name__)


class EmbeddingPipeline:
    """Generate semantic embeddings for text chunks using sentence-transformers"""
    
    # Financial domain-specific models
    FINANCIAL_MODELS = {
        "bge-finance-en-v2.5": {
            "name": "BGE Finance 2.5",
            "dimension": 384,
            "specialty": "Financial domain (earnings, filings, reports)",
            "quality": "High"
        },
        "all-MiniLM-L6-v2": {
            "name": "MiniLM (General)",
            "dimension": 384,
            "specialty": "General purpose",
            "quality": "Medium"
        },
        "all-mpnet-base-v2": {
            "name": "MPNet (High Quality)",
            "dimension": 768,
            "specialty": "General purpose, high quality",
            "quality": "High"
        }
    }
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedding pipeline with semantic model (financial or general)
        
        Args:
            model_name: HuggingFace model identifier
        """
        self.model_name = model_name
        self.model = None
        self.embedding_dimension = 384  # Default, will be updated
        self.model_type = "general"  # Will be updated based on model
        
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                logger.info(f"🚀 Loading embedding model: {model_name}...")
                self.model = SentenceTransformer(model_name)
                
                # Get actual embedding dimension from model
                test_embedding = self.model.encode("test")
                self.embedding_dimension = len(test_embedding)
                
                # Detect if this is a financial-domain model
                if "finance" in model_name.lower() or "bge-finance" in model_name:
                    self.model_type = "financial"
                    logger.info(f"💰 Financial domain model detected!")
                else:
                    self.model_type = "general"
                
                logger.info(f"✅ Embedding model loaded: {model_name} ({self.embedding_dimension}-dim, {self.model_type} domain)")
            except Exception as e:
                logger.error(f"❌ Failed to load model {model_name}: {e}")
                logger.warning(f"⚠️ Falling back to hash-based embeddings")
                self.model = None
        else:
            logger.warning(f"⚠️ sentence-transformers not available. Install: pip install sentence-transformers")
            logger.warning(f"⚠️ Using fallback hash-based embeddings (not semantic!)")
    
    def _generate_hash_embedding(self, text: str) -> List[float]:
        """
        Fallback: Hash-based embedding (NOT semantic - only used if model unavailable)
        
        This is a degradation mode. Real semantic embeddings are preferred.
        """
        import hashlib
        embeddings = []
        
        # Use multiple SHA256 hashes to get enough entropy
        for seed in range(12):  # 12 iterations * 32 bytes = 384 dimensions
            seed_text = f"{seed}:{text}"
            hash_obj = hashlib.sha256(seed_text.encode())
            hash_bytes = hash_obj.digest()  # 32 bytes
            
            for byte in hash_bytes:
                value = float((byte / 255.0) * 2 - 1)
                embeddings.append(value)
        
        return embeddings[:384]
    
    def _generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding using real semantic model or fallback
        
        Returns:
            Embedding vector (semantic if model available, hash-based fallback)
        """
        if self.model is not None:
            # Real semantic embedding
            try:
                embedding = self.model.encode(text, convert_to_numpy=True)
                return embedding.tolist()
            except Exception as e:
                logger.error(f"❌ Embedding generation failed: {e}. Using fallback.")
                return self._generate_hash_embedding(text)
        else:
            # Fallback to hash-based (degraded mode)
            logger.debug("⚠️ Using hash-based fallback embedding")
            return self._generate_hash_embedding(text)
    
    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector as list (384 dimensions)
        """
        return self._generate_embedding(text)
    
    def embed_financial_text(self, text: str, context: str = "") -> List[float]:
        """
        Generate embedding with financial domain context boost
        
        For financial domain models, adds context-aware weighting
        
        Args:
            text: Main text to embed
            context: Additional context (e.g., "earnings_report", "stock_price")
            
        Returns:
            Embedding vector with domain-specific attention
        """
        if self.model_type == "financial":
            # For financial models, combine main text with domain context
            combined_text = f"{text} {context}".strip()
            return self._generate_embedding(combined_text)
        else:
            # For general models, just use main text
            return self._generate_embedding(text)
    
    def get_model_info(self) -> Dict[str, any]:
        """
        Get information about current embedding model
        
        Returns:
            Dictionary with model metadata
        """
        is_semantic = self.model is not None
        
        info = {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "embedding_dimension": self.embedding_dimension,
            "is_semantic": is_semantic,
            "quality": "High - Semantic embeddings" if is_semantic else "Low - Hash-based fallback",
            "retrieval_quality": "OPTIMAL" if is_semantic else "DEGRADED"
        }
        
        # Add model-specific details if available
        if self.model_name in self.FINANCIAL_MODELS:
            info["specialty"] = self.FINANCIAL_MODELS[self.model_name]["specialty"]
            info["quality_level"] = self.FINANCIAL_MODELS[self.model_name]["quality"]
        
        return info
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts
        
        Args:
            texts: List of input texts
            batch_size: Batch size for processing (32 default)
            
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        if self.model is not None:
            # Real semantic embeddings with batch processing
            try:
                logger.info(f"🚀 Generating semantic embeddings for {len(texts)} texts (batch_size={batch_size})...")
                embeddings = self.model.encode(
                    texts,
                    batch_size=batch_size,
                    convert_to_numpy=True,
                    show_progress_bar=False
                )
                logger.info(f"✅ Generated {len(embeddings)} semantic embeddings ({self.embedding_dimension}-dim)")
                return embeddings.tolist()
            except Exception as e:
                logger.error(f"❌ Batch embedding failed: {e}. Using fallback.")
                return [self._generate_hash_embedding(text) for text in texts]
        else:
            # Fallback to hash-based
            logger.debug("⚠️ Generating hash-based fallback embeddings")
            return [self._generate_hash_embedding(text) for text in texts]
    
    def embed_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """Add embeddings to chunks"""
        texts = [chunk["content"] for chunk in chunks]
        embeddings = self.embed_batch(texts)
        
        for i, chunk in enumerate(chunks):
            chunk["embedding"] = embeddings[i]
        
        return chunks
    
    def similarity_search(self, query_embedding: List[float], stored_embeddings: List[List[float]], top_k: int = 10) -> Tuple[List[int], List[float]]:
        """
        Find most similar embeddings using cosine similarity
        
        Args:
            query_embedding: Query embedding vector
            stored_embeddings: List of stored embeddings
            top_k: Number of top results to return
            
        Returns:
            Tuple of (indices of top_k embeddings, similarity scores)
        """
        # Convert to numpy arrays
        query_array = np.array(query_embedding)
        embeddings_array = np.array(stored_embeddings)
        
        # Calculate cosine similarity
        query_norm = np.linalg.norm(query_array)
        embeddings_norms = np.linalg.norm(embeddings_array, axis=1)
        
        similarities = []
        for i, emb in enumerate(embeddings_array):
            if query_norm > 0 and embeddings_norms[i] > 0:
                sim = float(np.dot(query_array, emb) / (query_norm * embeddings_norms[i]))
            else:
                sim = 0.0
            similarities.append(sim)
        
        # Get top_k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        return top_indices.tolist(), [similarities[int(i)] for i in top_indices]


# Global instance for singleton pattern
_embedding_pipeline_instance = None


def get_embedding_pipeline(model_name: str = "all-MiniLM-L6-v2") -> EmbeddingPipeline:
    """
    Get or create global embedding pipeline instance (singleton)
    
    Args:
        model_name: Model name (only used on first initialization)
        Available models:
        - "all-MiniLM-L6-v2" (default, fast, 384-dim)
        - "all-mpnet-base-v2" (high quality, 768-dim)
        - "bge-finance-en-v2.5" (financial domain, 384-dim)
        
    Returns:
        EmbeddingPipeline instance
    """
    global _embedding_pipeline_instance
    if _embedding_pipeline_instance is None:
        _embedding_pipeline_instance = EmbeddingPipeline(model_name)
    return _embedding_pipeline_instance


def get_financial_embedding_pipeline() -> EmbeddingPipeline:
    """
    Get embedding pipeline with financial domain model
    
    Returns:
        EmbeddingPipeline configured for financial texts
    """
    return get_embedding_pipeline(model_name="bge-finance-en-v2.5")
