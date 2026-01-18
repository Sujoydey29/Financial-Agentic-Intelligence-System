"""Document relevance scorer trainer - Training on real user feedback data"""
import logging
import numpy as np
from typing import List, Dict, Optional, Tuple
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
import pickle
import os
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class DocumentRelevanceTrainer:
    """Train relevance scorer using real feedback data with feature engineering"""
    
    def __init__(self, model_dir: str = "./ml_models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.training_history = []
        self.feature_names = [
            "semantic_similarity",      # Query-doc cosine similarity
            "keyword_overlap",          # Exact keyword matches
            "doc_length_normalized",    # Informativeness
            "entity_overlap",           # Named entity matches
            "recency_score",            # Document freshness
            "source_reliability",       # Source authority
            "named_entity_types",       # Number of entity types
            "readability_score",        # Reading level (higher = easier)
            "quote_density",            # Relevant quotes per words
            "document_authority",       # Publication/author authority
        ]
        
        self.model_path = self.model_dir / "relevance_scorer_trained.pkl"
        self.metadata_path = self.model_dir / "relevance_scorer_metadata.pkl"
        
        self._load_if_exists()
    
    def extract_features(self, query: str, document: str, 
                        similarity_score: float,
                        metadata: Optional[Dict] = None) -> np.ndarray:
        """
        Extract 10 features for relevance scoring with real-world engineering
        
        Returns: np.array of shape (1, 10) with normalized features
        """
        metadata = metadata or {}
        
        # Feature 1: Semantic similarity (0-1)
        f1 = min(max(float(similarity_score), 0.0), 1.0)
        
        # Feature 2: Keyword overlap ratio
        query_words = set(w.lower() for w in query.split() if len(w) > 3)
        doc_words = set(w.lower() for w in document.split() if len(w) > 3)
        if query_words:
            keyword_overlap = len(query_words.intersection(doc_words)) / len(query_words)
        else:
            keyword_overlap = 0.0
        f2 = min(keyword_overlap, 1.0)
        
        # Feature 3: Document length (normalized to 0-1)
        doc_length = len(document.split())
        f3 = min(doc_length / 2000, 1.0)  # 2000 words = optimal length
        
        # Feature 4: Named entity overlap
        query_entities = metadata.get("query_entities", {})
        doc_entities = metadata.get("doc_entities", {})
        entity_overlap = 0
        for entity_type in query_entities:
            if entity_type in doc_entities:
                overlap_count = len(set(query_entities.get(entity_type, [])).intersection(
                    set(doc_entities.get(entity_type, []))
                ))
                entity_overlap += overlap_count
        f4 = min(entity_overlap / max(sum(len(v) for v in query_entities.values()), 1), 1.0)
        
        # Feature 5: Recency score (newer is better)
        doc_date = metadata.get("date")
        if doc_date:
            try:
                from datetime import datetime
                doc_datetime = datetime.fromisoformat(str(doc_date))
                days_old = (datetime.now() - doc_datetime).days
                f5 = max(1.0 - (days_old / 365), 0.0)  # Decay over 1 year
            except:
                f5 = 0.5
        else:
            f5 = 0.5
        
        # Feature 6: Source reliability (pre-computed scores)
        source = str(metadata.get("source", "unknown")).lower()
        source_scores = {
            "regulatory": 1.0, "rbi": 1.0, "sebi": 1.0, "official": 1.0,
            "annual report": 0.95, "quarterly report": 0.95, "earnings": 0.9,
            "brokerage": 0.85, "research": 0.85, "analyst": 0.85,
            "financial news": 0.70, "news": 0.65, "article": 0.60,
            "blog": 0.50, "social media": 0.30, "unknown": 0.5
        }
        f6 = source_scores.get(source, 0.5)
        for key, score in source_scores.items():
            if key in source:
                f6 = max(f6, score)
                break
        
        # Feature 7: Number of entity types mentioned (diversity)
        entity_type_count = len(set(query_entities.keys()).intersection(set(doc_entities.keys())))
        f7 = min(entity_type_count / 5, 1.0)  # Max 5 entity types
        
        # Feature 8: Readability score (Flesch Reading Ease approximation)
        words = document.split()
        sentences = document.count('.') + document.count('!') + document.count('?') + 1
        if len(words) > 0 and sentences > 0:
            avg_sentence_length = len(words) / sentences
            readability = 206.835 - 1.015 * avg_sentence_length - 84.6 * (len(words) / max(len(document), 1))
            f8 = min(max((readability + 100) / 200, 0.0), 1.0)  # Normalize to 0-1
        else:
            f8 = 0.5
        
        # Feature 9: Quote density (relevant quotes per 100 words)
        quote_count = document.count('"') // 2
        if len(words) > 0:
            quote_density = (quote_count * 100) / len(words)
            f9 = min(quote_density / 10, 1.0)  # Normalize: 10+ quotes per 100 = max
        else:
            f9 = 0.0
        
        # Feature 10: Document authority (author/publisher score)
        author = str(metadata.get("author", "")).lower()
        publisher = str(metadata.get("publisher", "")).lower()
        authority_boost = 0.5
        
        authority_keywords = ["rbi", "sebi", "academic", "research", "institute", 
                            "analyst", "expert", "professor", "ceo", "board"]
        for keyword in authority_keywords:
            if keyword in author or keyword in publisher:
                authority_boost = min(authority_boost + 0.15, 1.0)
        f10 = authority_boost
        
        return np.array([[f1, f2, f3, f4, f5, f6, f7, f8, f9, f10]])
    
    def train(self, training_data: List[Dict]) -> Dict:
        """
        Train relevance scorer on real feedback data
        
        training_data format:
        [
            {
                "query": "...",
                "document": "...",
                "similarity_score": 0.85,
                "metadata": {...},
                "label": 0.9  # relevance score 0-1
            },
            ...
        ]
        """
        if len(training_data) < 10:
            logger.warning(f"⚠️ Insufficient training data: {len(training_data)} samples (need ≥10)")
            return {"status": "insufficient_data", "samples": len(training_data)}
        
        try:
            X = []
            y = []
            
            # Feature extraction
            for data in training_data:
                try:
                    features = self.extract_features(
                        data["query"],
                        data["document"],
                        data["similarity_score"],
                        data.get("metadata", {})
                    )
                    X.append(features[0])
                    y.append(float(data["label"]))
                except Exception as e:
                    logger.warning(f"Skipping training sample: {e}")
                    continue
            
            if len(X) < 10:
                logger.warning(f"⚠️ Insufficient valid samples: {len(X)}")
                return {"status": "insufficient_valid_data", "samples": len(X)}
            
            X = np.array(X)
            y = np.array(y)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Fit scaler and train model
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Use GradientBoosting for better performance
            self.model = GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=7,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                verbose=0
            )
            
            self.model.fit(X_train_scaled, y_train)
            
            # Evaluate
            train_score = self.model.score(X_train_scaled, y_train)
            test_score = self.model.score(X_test_scaled, y_test)
            
            # Cross-validation
            cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5)
            
            self.is_trained = True
            
            # Save model
            self.save_model()
            
            training_record = {
                "timestamp": datetime.now().isoformat(),
                "samples": len(X),
                "train_score": float(train_score),
                "test_score": float(test_score),
                "cv_mean": float(cv_scores.mean()),
                "cv_std": float(cv_scores.std())
            }
            
            self.training_history.append(training_record)
            self._save_metadata()
            
            logger.info(f"✅ Relevance scorer trained:")
            logger.info(f"   Samples: {len(X)} (train={len(X_train)}, test={len(X_test)})")
            logger.info(f"   Train R²: {train_score:.4f}")
            logger.info(f"   Test R²: {test_score:.4f}")
            logger.info(f"   CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
            
            return training_record
            
        except Exception as e:
            logger.error(f"❌ Training error: {e}")
            return {"status": "error", "message": str(e)}
    
    def score(self, query: str, documents: List[Dict], 
             similarity_scores: List[float]) -> List[float]:
        """Score multiple documents for relevance"""
        
        if not self.is_trained or self.model is None:
            logger.warning("Model not trained, using heuristic scoring")
            return self._heuristic_score(documents, similarity_scores)
        
        scores = []
        for i, doc in enumerate(documents):
            try:
                features = self.extract_features(
                    query,
                    doc.get("content", ""),
                    similarity_scores[i],
                    doc.get("metadata", {})
                )
                
                features_scaled = self.scaler.transform(features)
                score = float(self.model.predict(features_scaled)[0])
                score = max(0.0, min(score, 1.0))  # Clamp to [0, 1]
            except Exception as e:
                logger.warning(f"Scoring error: {e}, using similarity score")
                score = similarity_scores[i]
            
            scores.append(score)
        
        return scores
    
    def _heuristic_score(self, documents: List[Dict], 
                        similarity_scores: List[float]) -> List[float]:
        """Fallback heuristic scoring"""
        scores = []
        for i, doc in enumerate(documents):
            score = similarity_scores[i] * 0.7
            
            metadata = doc.get("metadata", {})
            source = str(metadata.get("source", "")).lower()
            
            if any(x in source for x in ["regulatory", "rbi", "sebi"]):
                score *= 1.3
            elif any(x in source for x in ["brokerage", "research"]):
                score *= 1.2
            
            if metadata.get("date"):
                score *= 1.1
            
            scores.append(min(score, 1.0))
        
        return scores
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from trained model"""
        if not self.is_trained or self.model is None:
            return {}
        
        importances = self.model.feature_importances_
        return {
            name: float(importance)
            for name, importance in zip(self.feature_names, importances)
        }
    
    def save_model(self):
        """Save model to disk"""
        try:
            with open(self.model_path, 'wb') as f:
                pickle.dump({
                    'model': self.model,
                    'scaler': self.scaler,
                    'feature_names': self.feature_names
                }, f)
            logger.info(f"✅ Model saved to {self.model_path}")
        except Exception as e:
            logger.error(f"❌ Save error: {e}")
    
    def load_model(self) -> bool:
        """Load model from disk"""
        try:
            if self.model_path.exists():
                with open(self.model_path, 'rb') as f:
                    data = pickle.load(f)
                    self.model = data['model']
                    self.scaler = data['scaler']
                    self.feature_names = data.get('feature_names', self.feature_names)
                
                self._load_metadata()
                self.is_trained = True
                logger.info(f"✅ Model loaded from {self.model_path}")
                return True
        except Exception as e:
            logger.warning(f"⚠️ Could not load model: {e}")
        
        return False
    
    def _load_if_exists(self):
        """Load model on initialization if it exists"""
        self.load_model()
    
    def _save_metadata(self):
        """Save training metadata"""
        try:
            with open(self.metadata_path, 'wb') as f:
                pickle.dump({
                    'training_history': self.training_history,
                    'is_trained': self.is_trained,
                    'last_trained': datetime.now().isoformat()
                }, f)
        except Exception as e:
            logger.warning(f"⚠️ Failed to save metadata: {e}")
    
    def _load_metadata(self):
        """Load training metadata"""
        try:
            if self.metadata_path.exists():
                with open(self.metadata_path, 'rb') as f:
                    data = pickle.load(f)
                    self.training_history = data.get('training_history', [])
        except Exception as e:
            logger.warning(f"⚠️ Failed to load metadata: {e}")
    
    def get_training_info(self) -> Dict:
        """Get training information"""
        return {
            "is_trained": self.is_trained,
            "model_path": str(self.model_path),
            "feature_count": len(self.feature_names),
            "feature_names": self.feature_names,
            "training_history": self.training_history[-5:] if self.training_history else [],
            "feature_importance": self.get_feature_importance()
        }


# Singleton instance
_relevance_trainer_instance = None


def get_relevance_trainer() -> DocumentRelevanceTrainer:
    """Get singleton instance of relevance trainer"""
    global _relevance_trainer_instance
    if _relevance_trainer_instance is None:
        _relevance_trainer_instance = DocumentRelevanceTrainer()
    return _relevance_trainer_instance
