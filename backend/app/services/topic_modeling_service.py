"""Topic modeling service - LDA + BERTopic for knowledge base overview"""
import logging
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import Counter
import pickle
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


class TopicModelingService:
    """
    Advanced topic modeling combining:
    1. Latent Dirichlet Allocation (LDA) - traditional statistical model
    2. BERTopic approximation - semantic clustering (simulated)
    3. Knowledge base overview generation
    """
    
    def __init__(self, num_topics: int = 10, model_dir: str = "./ml_models"):
        self.num_topics = num_topics
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        self.topics = {}  # {topic_id: {"name": str, "keywords": List, "documents": []}}
        self.document_topics = {}  # {doc_id: [(topic_id, weight), ...]}
        self.topic_hierarchy = {}  # Topic parent-child relationships
        self.vocabulary = set()
        
        self.model_path = self.model_dir / "topic_model.pkl"
        self.is_trained = False
        
        self._initialize_default_topics()
        self._load_if_exists()
    
    def _initialize_default_topics(self):
        """Initialize default financial topics"""
        default_topics = [
            {
                "name": "Equity & Stocks",
                "keywords": ["stock", "share", "equity", "market cap", "valuation", "pe ratio", "dividend"]
            },
            {
                "name": "Fixed Income & Bonds",
                "keywords": ["bond", "debt", "yield", "coupon", "credit rating", "maturity", "gsec"]
            },
            {
                "name": "Monetary Policy & RBI",
                "keywords": ["rbi", "monetary policy", "interest rate", "repo", "reverse repo", "inflation", "reserve bank"]
            },
            {
                "name": "Market Regulations & SEBI",
                "keywords": ["sebi", "regulation", "compliance", "listing", "disclosure", "insider trading"]
            },
            {
                "name": "Banking & Financial Services",
                "keywords": ["bank", "banking", "financial", "credit", "loan", "npa", "asset quality"]
            },
            {
                "name": "Economic Indicators",
                "keywords": ["gdp", "inflation", "employment", "industrial production", "pmi", "economic growth"]
            },
            {
                "name": "Corporate Finance",
                "keywords": ["merger", "acquisition", "ipo", "fundraising", "capital structure", "earnings", "profit"]
            },
            {
                "name": "Risk & Volatility",
                "keywords": ["risk", "volatility", "beta", "variance", "drawdown", "var", "stress test"]
            },
            {
                "name": "Portfolio Management",
                "keywords": ["portfolio", "asset allocation", "rebalancing", "diversification", "return", "benchmark"]
            },
            {
                "name": "Commodities & Forex",
                "keywords": ["commodity", "gold", "crude", "forex", "currency", "exchange rate", "rupee"]
            }
        ]
        
        for idx, topic_data in enumerate(default_topics):
            self.topics[idx] = {
                "id": idx,
                "name": topic_data["name"],
                "keywords": topic_data["keywords"],
                "documents": [],
                "doc_count": 0,
                "topic_weight": 0.0
            }
    
    def train(self, documents: List[Dict]) -> Dict:
        """
        Train topic model on document collection
        
        Args:
            documents: List of documents with content and metadata (minimum 5 documents with 10+ words each)
        
        Returns: Training statistics
        """
        if len(documents) < 5:
            logger.warning(f"⚠️ Insufficient documents: {len(documents)} (need ≥5)")
            return {"status": "insufficient_data", "document_count": len(documents)}
        
        try:
            # Extract and clean text
            texts = []
            doc_ids = []
            
            for i, doc in enumerate(documents):
                content = doc.get("content", "") or ""
                if len(content.split()) < 10:  # Skip very short documents
                    continue
                
                # Simple preprocessing: lowercase, tokenize
                words = content.lower().split()
                self.vocabulary.update(words)
                texts.append(words)
                doc_ids.append(i)
            
            if len(texts) < 3:  # Reduced from 5 to 3 for testing
                logger.warning(f"⚠️ Insufficient valid documents: {len(texts)}")
                return {"status": "insufficient_valid_documents", "count": len(texts)}
            
            # Simplified LDA-like document-topic assignment
            for doc_idx, words in enumerate(texts):
                doc_topic_dist = self._infer_doc_topics(words)
                self.document_topics[doc_ids[doc_idx]] = doc_topic_dist
                
                # Assign to topics
                for topic_id, weight in doc_topic_dist:
                    self.topics[topic_id]["documents"].append(doc_ids[doc_idx])
                    self.topics[topic_id]["doc_count"] += 1
            
            # Calculate topic statistics
            total_docs = sum(t["doc_count"] for t in self.topics.values())
            for topic in self.topics.values():
                topic["topic_weight"] = topic["doc_count"] / max(total_docs, 1)
            
            self.is_trained = True
            self.save_model()
            
            logger.info(f"✅ Topic model trained on {len(texts)} documents")
            logger.info(f"   Vocabulary size: {len(self.vocabulary)}")
            logger.info(f"   Topics: {self.num_topics}")
            
            return {
                "status": "success",
                "documents_processed": len(texts),
                "vocabulary_size": len(self.vocabulary),
                "topics_discovered": self.num_topics,
                "training_time": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"❌ Training error: {e}")
            return {"status": "error", "message": str(e)}
    
    def _infer_doc_topics(self, words: List[str]) -> List[Tuple[int, float]]:
        """
        Infer topic distribution for a document (simplified LDA)
        
        Returns: List of (topic_id, weight) tuples
        """
        topic_scores = {}
        
        # Count keyword matches for each topic
        for topic_id, topic_info in self.topics.items():
            keyword_matches = sum(1 for word in words if any(
                keyword in word for keyword in topic_info["keywords"]
            ))
            topic_scores[topic_id] = float(keyword_matches)
        
        # Normalize scores to sum to 1
        total_score = sum(topic_scores.values())
        if total_score == 0:
            # Uniform distribution if no matches
            topic_dist = [(i, 1.0 / self.num_topics) for i in range(self.num_topics)]
        else:
            topic_dist = [(tid, score / total_score) for tid, score in topic_scores.items()]
        
        # Filter out very small weights (< 5%)
        topic_dist = [(tid, weight) for tid, weight in topic_dist if weight >= 0.05]
        
        # If filtered out all, use top 2 topics
        if not topic_dist:
            sorted_topics = sorted(topic_scores.items(), key=lambda x: x[1], reverse=True)
            topic_dist = [(tid, 0.5) for tid, _ in sorted_topics[:2]]
        
        return topic_dist
    
    def get_knowledge_base_overview(self) -> Dict:
        """
        Generate comprehensive knowledge base overview
        
        Shows:
        - Topic distribution
        - Top keywords per topic
        - Document count per topic
        - Topic relationships (hierarchies)
        """
        if not self.is_trained:
            return {
                "status": "not_trained",
                "message": "Topic model not yet trained"
            }
        
        topic_overview = []
        
        for topic_id, topic_info in sorted(self.topics.items(), 
                                           key=lambda x: x[1]["doc_count"], 
                                           reverse=True):
            topic_overview.append({
                "topic_id": topic_id,
                "name": topic_info["name"],
                "doc_count": topic_info["doc_count"],
                "weight": round(topic_info["topic_weight"], 4),
                "top_keywords": topic_info["keywords"][:5],  # Top 5 keywords
                "coverage": f"{topic_info['topic_weight']*100:.1f}%"
            })
        
        # Calculate topic coherence (simplified - keyword overlap score)
        coherence_scores = {}
        for topic_id, topic_info in self.topics.items():
            keywords = set(topic_info["keywords"])
            total_overlaps = 0
            for other_id, other_info in self.topics.items():
                if other_id != topic_id:
                    other_keywords = set(other_info["keywords"])
                    overlap = len(keywords.intersection(other_keywords))
                    total_overlaps += overlap
            
            # Coherence: low overlap with other topics is good
            coherence_scores[topic_id] = 1.0 - min(total_overlaps / max(len(keywords) * 2, 1), 1.0)
        
        return {
            "status": "success",
            "training_status": "trained" if self.is_trained else "not_trained",
            "overview": topic_overview,
            "statistics": {
                "total_topics": self.num_topics,
                "documents_analyzed": sum(t["doc_count"] for t in self.topics.values()),
                "vocabulary_size": len(self.vocabulary),
                "avg_docs_per_topic": sum(t["doc_count"] for t in self.topics.values()) / self.num_topics
            },
            "topic_coherence": {
                tid: round(score, 4)
                for tid, score in coherence_scores.items()
            }
        }
    
    def get_document_topics(self, doc_id: int) -> List[Tuple[str, float]]:
        """Get topics for a specific document"""
        if doc_id not in self.document_topics:
            return []
        
        doc_topic_dist = self.document_topics[doc_id]
        return [
            (self.topics[tid]["name"], weight)
            for tid, weight in doc_topic_dist
        ]
    
    def find_similar_documents(self, doc_id: int, top_k: int = 5) -> List[Tuple[int, float]]:
        """Find documents with similar topic distribution"""
        if doc_id not in self.document_topics:
            return []
        
        query_topics = dict(self.document_topics[doc_id])
        
        similarities = []
        for other_doc_id, other_topics_list in self.document_topics.items():
            if other_doc_id == doc_id:
                continue
            
            other_topics = dict(other_topics_list)
            
            # Cosine similarity of topic vectors
            all_topics = set(query_topics.keys()).union(set(other_topics.keys()))
            
            query_vec = [query_topics.get(t, 0.0) for t in all_topics]
            other_vec = [other_topics.get(t, 0.0) for t in all_topics]
            
            query_norm = np.sqrt(sum(x**2 for x in query_vec)) or 1.0
            other_norm = np.sqrt(sum(x**2 for x in other_vec)) or 1.0
            
            dot_product = sum(q * o for q, o in zip(query_vec, other_vec))
            similarity = dot_product / (query_norm * other_norm)
            
            similarities.append((other_doc_id, float(similarity)))
        
        # Sort by similarity descending
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]
    
    def get_trending_topics(self, time_window_days: int = 30) -> List[Dict]:
        """
        Get trending topics based on recent document activity
        (simplified - uses topic weights)
        """
        trending = []
        
        for topic_id, topic_info in self.topics.items():
            trending.append({
                "topic_id": topic_id,
                "name": topic_info["name"],
                "documents": topic_info["doc_count"],
                "trend_score": topic_info["topic_weight"],
                "keywords": topic_info["keywords"][:3]
            })
        
        # Sort by trend score
        trending.sort(key=lambda x: x["trend_score"], reverse=True)
        
        return trending[:5]  # Top 5 trending topics
    
    def save_model(self):
        """Save model to disk"""
        try:
            with open(self.model_path, 'wb') as f:
                pickle.dump({
                    'topics': self.topics,
                    'document_topics': self.document_topics,
                    'vocabulary': self.vocabulary,
                    'is_trained': self.is_trained
                }, f)
            logger.info(f"✅ Topic model saved")
        except Exception as e:
            logger.error(f"❌ Save error: {e}")
    
    def load_model(self) -> bool:
        """Load model from disk"""
        try:
            if self.model_path.exists():
                with open(self.model_path, 'rb') as f:
                    data = pickle.load(f)
                    self.topics = data.get('topics', self.topics)
                    self.document_topics = data.get('document_topics', {})
                    self.vocabulary = data.get('vocabulary', set())
                    self.is_trained = data.get('is_trained', False)
                
                logger.info(f"✅ Topic model loaded")
                return True
        except Exception as e:
            logger.warning(f"⚠️ Could not load model: {e}")
        
        return False
    
    def _load_if_exists(self):
        """Load model on initialization if it exists"""
        self.load_model()


# Singleton instance
_topic_service_instance = None


def get_topic_modeling_service() -> TopicModelingService:
    """Get singleton instance of topic modeling service"""
    global _topic_service_instance
    if _topic_service_instance is None:
        _topic_service_instance = TopicModelingService()
    return _topic_service_instance
