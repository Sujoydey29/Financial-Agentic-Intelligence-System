"""Machine Learning models for scoring and ranking documents"""
import logging
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
import pickle
import os
from datetime import datetime

logger = logging.getLogger(__name__)


class RelevanceScorer:
    """ML model for scoring document relevance to a query"""
    
    def __init__(self, model_path: str = "./ml_models/relevance_scorer.pkl"):
        self.model_path = model_path
        self.scaler = StandardScaler()
        self.model = None
        self.is_trained = False
        
        # Try to load existing model
        if os.path.exists(model_path):
            try:
                self.load_model()
            except Exception as e:
                logger.warning(f"Could not load existing model: {e}")
    
    def extract_features(self, query: str, document: str, 
                        similarity_score: float, 
                        metadata: Optional[Dict] = None) -> np.ndarray:
        """
        Extract features for relevance scoring
        
        Features:
        1. Semantic similarity score (0-1)
        2. Query-document keyword overlap (0-1)
        3. Document length (normalized)
        4. Named entity overlap (0-1)
        5. Recency score (0-1) - newer documents rank higher
        6. Source reliability (0-1)
        """
        metadata = metadata or {}
        
        # Feature 1: Semantic similarity (given)
        f1 = min(similarity_score, 1.0)
        
        # Feature 2: Keyword overlap
        query_words = set(query.lower().split())
        doc_words = set(document.lower().split())
        overlap = len(query_words.intersection(doc_words)) / max(len(query_words), 1)
        f2 = min(overlap / len(query_words), 1.0)
        
        # Feature 3: Document length (longer = more informative, but not too long)
        doc_length = len(document.split())
        f3 = min(doc_length / 1000, 1.0)  # Normalize to max 1000 words
        
        # Feature 4: Named entity overlap
        query_entities = metadata.get("query_entities", {})
        doc_entities = metadata.get("doc_entities", {})
        entity_overlap = 0
        for entity_type in query_entities:
            if entity_type in doc_entities:
                overlap_count = len(set(query_entities[entity_type]).intersection(
                    set(doc_entities[entity_type])
                ))
                entity_overlap += overlap_count
        f4 = min(entity_overlap / 5, 1.0)  # Normalize to max 5 entities
        
        # Feature 5: Recency (document date)
        doc_date = metadata.get("date")
        if doc_date:
            try:
                from datetime import datetime
                doc_datetime = datetime.fromisoformat(doc_date)
                days_old = (datetime.now() - doc_datetime).days
                f5 = max(1.0 - (days_old / 365), 0.0)  # Decay over 1 year
            except:
                f5 = 0.5
        else:
            f5 = 0.5
        
        # Feature 6: Source reliability
        source = metadata.get("source", "unknown").lower()
        source_scores = {
            "regulatory": 1.0,
            "rbi": 1.0,
            "sebi": 1.0,
            "brokerage": 0.9,
            "report": 0.85,
            "earnings": 0.8,
            "news": 0.6,
            "web": 0.4,
            "unknown": 0.5,
        }
        f6 = source_scores.get(source, 0.5)
        
        return np.array([[f1, f2, f3, f4, f5, f6]])
    
    def score(self, query: str, documents: List[Dict], 
             similarity_scores: List[float]) -> List[float]:
        """Score multiple documents for relevance"""
        
        if not self.is_trained and self.model is None:
            # Use a simple heuristic scoring when model not trained
            logger.info("Using heuristic scoring (model not trained)")
            return self._heuristic_score(documents, similarity_scores)
        
        scores = []
        for i, doc in enumerate(documents):
            features = self.extract_features(
                query, 
                doc.get("content", ""),
                similarity_scores[i],
                doc.get("metadata", {})
            )
            
            if self.model:
                try:
                    features_scaled = self.scaler.transform(features)
                    score = float(self.model.predict(features_scaled)[0])
                    score = max(0.0, min(score, 1.0))  # Clamp to [0, 1]
                except Exception as e:
                    logger.warning(f"Scoring error: {e}")
                    score = similarity_scores[i]
            else:
                score = similarity_scores[i]
            
            scores.append(score)
        
        return scores
    
    def _heuristic_score(self, documents: List[Dict], 
                        similarity_scores: List[float]) -> List[float]:
        """Simple heuristic scoring when ML model not available"""
        scores = []
        for i, doc in enumerate(documents):
            # Base score from similarity
            score = similarity_scores[i]
            
            # Boost score based on metadata
            metadata = doc.get("metadata", {})
            source = metadata.get("source", "").lower()
            
            # Source boost
            if any(x in source for x in ["regulatory", "rbi", "sebi"]):
                score *= 1.2
            elif any(x in source for x in ["brokerage", "report"]):
                score *= 1.1
            
            # Recency boost
            if metadata.get("date"):
                score *= 1.05
            
            # Cap at 1.0
            score = min(score, 1.0)
            scores.append(score)
        
        return scores
    
    def train(self, training_data: List[Dict]):
        """Train the relevance scorer model"""
        try:
            X = []
            y = []
            
            for data in training_data:
                features = self.extract_features(
                    data["query"],
                    data["document"],
                    data["similarity_score"],
                    data.get("metadata", {})
                )
                X.append(features[0])
                y.append(data["label"])  # Label: 0-1 relevance score
            
            X = np.array(X)
            y = np.array(y)
            
            # Fit scaler and model
            X_scaled = self.scaler.fit_transform(X)
            self.model = GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
            self.model.fit(X_scaled, y)
            
            self.is_trained = True
            logger.info("Relevance scorer trained successfully")
            
            # Save model
            self.save_model()
            
        except Exception as e:
            logger.error(f"Training error: {e}")
    
    def save_model(self):
        """Save model to disk"""
        try:
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            with open(self.model_path, 'wb') as f:
                pickle.dump({
                    'model': self.model,
                    'scaler': self.scaler
                }, f)
            logger.info(f"Model saved to {self.model_path}")
        except Exception as e:
            logger.error(f"Save error: {e}")
    
    def load_model(self):
        """Load model from disk"""
        try:
            with open(self.model_path, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.scaler = data['scaler']
            self.is_trained = True
            logger.info(f"Model loaded from {self.model_path}")
        except Exception as e:
            logger.error(f"Load error: {e}")


class SourceReliabilityRanker:
    """Ranking system for source reliability"""
    
    # Source reliability scores
    SOURCE_SCORES = {
        # Regulatory & Official
        "rbi": 1.0,
        "sebi": 1.0,
        "regulatory": 1.0,
        "regulatory circular": 1.0,
        "official": 1.0,
        
        # Financial Reports
        "annual report": 0.95,
        "quarterly report": 0.95,
        "earnings call": 0.9,
        "financial report": 0.9,
        
        # Brokerage Research
        "brokerage report": 0.85,
        "analyst report": 0.85,
        "research report": 0.85,
        
        # News & Media
        "financial news": 0.70,
        "news": 0.65,
        "article": 0.60,
        "blog": 0.50,
        
        # Unknown
        "unknown": 0.5,
    }
    
    @staticmethod
    def get_source_score(source: str) -> float:
        """Get reliability score for a source"""
        source_lower = source.lower()
        
        # Exact match first
        if source_lower in SourceReliabilityRanker.SOURCE_SCORES:
            return SourceReliabilityRanker.SOURCE_SCORES[source_lower]
        
        # Partial match
        for key, score in SourceReliabilityRanker.SOURCE_SCORES.items():
            if key in source_lower:
                return score
        
        return SourceReliabilityRanker.SOURCE_SCORES["unknown"]
    
    @staticmethod
    def rank_documents(documents: List[Dict]) -> List[Tuple[Dict, float]]:
        """Rank documents by source reliability"""
        ranked = []
        for doc in documents:
            metadata = doc.get("metadata", {})
            source = metadata.get("source", "unknown")
            score = SourceReliabilityRanker.get_source_score(source)
            ranked.append((doc, score))
        
        # Sort by score descending
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked


class ConfidenceCalculator:
    """Calculate confidence scores for answers"""
    
    @staticmethod
    def calculate_confidence(
        retrieval_scores: List[float],
        answer_quality: float,
        source_reliability_scores: List[float],
        num_sources: int
    ) -> float:
        """
        Calculate overall confidence in an answer
        
        Factors:
        - Retrieval quality (semantic similarity)
        - Answer quality (from validation)
        - Source reliability
        - Number of supporting sources
        """
        
        # Retrieval quality: average of top scores
        retrieval_quality = np.mean(retrieval_scores[:min(3, len(retrieval_scores))]) if retrieval_scores else 0.0
        
        # Source reliability: average of source scores
        source_quality = np.mean(source_reliability_scores) if source_reliability_scores else 0.5
        
        # Number of sources boost
        sources_boost = min(num_sources / 5, 1.0)  # Cap at 5 sources
        
        # Answer quality (from validation 0-1)
        answer_quality = max(0.0, min(answer_quality, 1.0))
        
        # Weighted average
        confidence = (
            retrieval_quality * 0.35 +
            source_quality * 0.30 +
            answer_quality * 0.25 +
            sources_boost * 0.10
        )
        
        return float(max(0.0, min(confidence, 1.0)))
    
    @staticmethod
    def get_confidence_label(confidence: float) -> str:
        """Get human-readable confidence label"""
        if confidence >= 0.85:
            return "Very High"
        elif confidence >= 0.7:
            return "High"
        elif confidence >= 0.5:
            return "Medium"
        else:
            return "Low"
