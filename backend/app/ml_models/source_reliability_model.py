"""Source reliability ranking - Trained model with rule-based hierarchy"""
import logging
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.preprocessing import StandardScaler
from datetime import datetime
import pickle
from pathlib import Path

logger = logging.getLogger(__name__)


class SourceReliabilityModel:
    """
    Trained model for source reliability ranking with hierarchical rule-based scoring.
    
    Combines:
    1. Rule-based authority hierarchy
    2. Historical performance metrics
    3. Content freshness
    4. Community reputation scores
    """
    
    def __init__(self, model_dir: str = "./ml_models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        # Hierarchical source reliability baseline (rules)
        self.HIERARCHY = {
            # Tier 1: Government & Regulatory (1.0)
            "regulatory": {
                "tier": 1,
                "base_score": 1.0,
                "sources": ["rbi", "sebi", "regulatory", "official", "government", "ministry"]
            },
            # Tier 2: Official Reports (0.95)
            "official_report": {
                "tier": 2,
                "base_score": 0.95,
                "sources": ["annual report", "quarterly report", "10-k", "10-q", "sec filing", "regulatory filing"]
            },
            # Tier 3: Institutional & Earnings (0.90)
            "institutional": {
                "tier": 3,
                "base_score": 0.90,
                "sources": ["earnings call", "earnings report", "investor presentation", 
                          "management discussion", "shareholder letter", "board report"]
            },
            # Tier 4: Brokerage & Research (0.85)
            "brokerage": {
                "tier": 4,
                "base_score": 0.85,
                "sources": ["brokerage report", "analyst report", "research report", "equity research",
                          "investment bank", "credit report", "rating"]
            },
            # Tier 5: Financial News & Media (0.70)
            "financial_news": {
                "tier": 5,
                "base_score": 0.70,
                "sources": ["financial news", "news", "bloomberg", "reuters", "economic times",
                          "financial express", "moneycontrol", "cnbc", "ndtv profit"]
            },
            # Tier 6: Articles & General Content (0.60)
            "article": {
                "tier": 6,
                "base_score": 0.60,
                "sources": ["article", "blog", "opinion", "analysis", "whitepaper"]
            },
            # Tier 7: Social & Unverified (0.30)
            "social": {
                "tier": 7,
                "base_score": 0.30,
                "sources": ["social media", "tweet", "reddit", "forum", "comment"]
            },
            # Tier 8: Unknown (0.50)
            "unknown": {
                "tier": 8,
                "base_score": 0.50,
                "sources": ["unknown", "other"]
            }
        }
        
        # Performance history for sources
        self.source_performance = {}
        self.community_scores = {}
        
        self.model_path = self.model_dir / "source_reliability_model.pkl"
        self.performance_path = self.model_dir / "source_performance.pkl"
        
        self._load_if_exists()
    
    def get_source_tier(self, source: str) -> Tuple[int, str]:
        """Get tier level and category for a source"""
        source_lower = source.lower().strip()
        
        # Direct hierarchy lookup
        for category, info in self.HIERARCHY.items():
            for source_keyword in info["sources"]:
                if source_keyword in source_lower or source_lower in source_keyword:
                    return info["tier"], category
        
        # Default to unknown
        return self.HIERARCHY["unknown"]["tier"], "unknown"
    
    def score_source(self, source: str, 
                     metadata: Optional[Dict] = None) -> float:
        """
        Score a source reliability with multi-factor consideration
        
        Factors:
        1. Hierarchy tier (40% weight)
        2. Historical performance (30% weight)
        3. Freshness (20% weight)
        4. Community reputation (10% weight)
        """
        metadata = metadata or {}
        
        # Factor 1: Hierarchy (40%)
        tier, category = self.get_source_tier(source)
        base_score = self.HIERARCHY[category]["base_score"]
        tier_score = base_score
        
        # Factor 2: Historical performance (30%)
        source_key = source.lower()
        perf_data = self.source_performance.get(source_key, {})
        if perf_data:
            avg_rating = perf_data.get("avg_rating", 0.5)
            accuracy_rate = perf_data.get("accuracy_rate", 0.5)
            perf_score = (avg_rating * 0.5 + accuracy_rate * 0.5)
        else:
            perf_score = 0.5
        
        # Factor 3: Freshness (20%)
        publish_date = metadata.get("publish_date") or metadata.get("date")
        if publish_date:
            try:
                from datetime import datetime
                pub_datetime = datetime.fromisoformat(str(publish_date))
                days_old = (datetime.now() - pub_datetime).days
                freshness = max(1.0 - (days_old / 730), 0.1)  # Decay over 2 years
            except:
                freshness = 0.7
        else:
            freshness = 0.7
        
        # Factor 4: Community reputation (10%)
        community_score = self.community_scores.get(source_key, 0.5)
        
        # Weighted combination
        final_score = (
            tier_score * 0.40 +
            perf_score * 0.30 +
            freshness * 0.20 +
            community_score * 0.10
        )
        
        return float(max(0.0, min(final_score, 1.0)))
    
    def rank_documents_by_source(self, documents: List[Dict]) -> List[Tuple[Dict, float, str]]:
        """
        Rank documents by source reliability
        
        Returns: List of (document, score, tier_category) tuples sorted by score descending
        """
        ranked = []
        
        for doc in documents:
            metadata = doc.get("metadata", {})
            source = metadata.get("source", "unknown")
            
            score = self.score_source(source, metadata)
            tier, category = self.get_source_tier(source)
            
            ranked.append((doc, score, category))
        
        # Sort by score descending
        ranked.sort(key=lambda x: x[1], reverse=True)
        
        return ranked
    
    def update_source_performance(self, source: str, 
                                 rating: float, 
                                 is_accurate: bool,
                                 feedback_count: int = 1):
        """
        Update source performance metrics based on user feedback
        
        Args:
            source: Source name
            rating: User rating (0-1 or 1-5, will normalize)
            is_accurate: Whether the information was factually correct
            feedback_count: Number of feedback samples to use for averaging
        """
        source_key = source.lower()
        
        # Normalize rating to 0-1
        if rating > 1:
            rating = min(rating / 5, 1.0)
        else:
            rating = min(max(rating, 0.0), 1.0)
        
        # Get or initialize performance data
        perf = self.source_performance.get(source_key, {
            "avg_rating": 0.5,
            "accuracy_rate": 0.5,
            "feedback_count": 0,
            "last_updated": None
        })
        
        # Update with exponential moving average
        alpha = 0.3  # Learning rate
        perf["avg_rating"] = (1 - alpha) * perf["avg_rating"] + alpha * rating
        perf["accuracy_rate"] = (1 - alpha) * perf["accuracy_rate"] + alpha * float(is_accurate)
        perf["feedback_count"] = perf.get("feedback_count", 0) + feedback_count
        perf["last_updated"] = datetime.now().isoformat()
        
        self.source_performance[source_key] = perf
        
        logger.info(f"📊 Updated {source}: rating={perf['avg_rating']:.2f}, accuracy={perf['accuracy_rate']:.2f}")
        
        # Persist
        self._save_performance()
    
    def set_community_score(self, source: str, score: float):
        """Set community reputation score (0-1)"""
        source_key = source.lower()
        self.community_scores[source_key] = max(0.0, min(score, 1.0))
        self._save_performance()
    
    def get_source_info(self, source: str) -> Dict:
        """Get detailed information about a source"""
        source_key = source.lower()
        tier, category = self.get_source_tier(source)
        base_score = self.HIERARCHY[category]["base_score"]
        
        perf = self.source_performance.get(source_key, {})
        community = self.community_scores.get(source_key, 0.5)
        
        return {
            "source": source,
            "category": category,
            "tier": tier,
            "base_score": base_score,
            "performance": {
                "avg_rating": perf.get("avg_rating", 0.5),
                "accuracy_rate": perf.get("accuracy_rate", 0.5),
                "feedback_count": perf.get("feedback_count", 0),
                "last_updated": perf.get("last_updated")
            },
            "community_score": community,
            "final_score": self.score_source(source, {})
        }
    
    def get_reliability_report(self) -> Dict:
        """Get overall reliability report"""
        sources_with_data = len(self.source_performance)
        avg_accuracy = np.mean([p["accuracy_rate"] for p in self.source_performance.values()]) \
                       if self.source_performance else 0.5
        
        tier_distribution = {}
        for source_key, perf in self.source_performance.items():
            tier, _ = self.get_source_tier(source_key)
            if tier not in tier_distribution:
                tier_distribution[tier] = []
            tier_distribution[tier].append(perf["accuracy_rate"])
        
        return {
            "sources_tracked": sources_with_data,
            "overall_accuracy": float(avg_accuracy),
            "tier_accuracy": {
                tier: float(np.mean(scores))
                for tier, scores in tier_distribution.items()
            },
            "hierarchy_tiers": {
                cat: info["tier"]
                for cat, info in self.HIERARCHY.items()
            }
        }
    
    def save_model(self):
        """Save model to disk"""
        try:
            with open(self.model_path, 'wb') as f:
                pickle.dump({
                    'hierarchy': self.HIERARCHY,
                    'source_performance': self.source_performance,
                    'community_scores': self.community_scores
                }, f)
            logger.info(f"✅ Source reliability model saved")
        except Exception as e:
            logger.error(f"❌ Save error: {e}")
    
    def load_model(self) -> bool:
        """Load model from disk"""
        try:
            if self.model_path.exists():
                with open(self.model_path, 'rb') as f:
                    data = pickle.load(f)
                    self.HIERARCHY = data.get('hierarchy', self.HIERARCHY)
                    self.source_performance = data.get('source_performance', {})
                    self.community_scores = data.get('community_scores', {})
                
                logger.info(f"✅ Source reliability model loaded")
                return True
        except Exception as e:
            logger.warning(f"⚠️ Could not load model: {e}")
        
        return False
    
    def _load_if_exists(self):
        """Load model on initialization if it exists"""
        self.load_model()
        self._load_performance()
    
    def _save_performance(self):
        """Save performance data"""
        try:
            with open(self.performance_path, 'wb') as f:
                pickle.dump({
                    'source_performance': self.source_performance,
                    'community_scores': self.community_scores
                }, f)
        except Exception as e:
            logger.warning(f"⚠️ Failed to save performance data: {e}")
    
    def _load_performance(self):
        """Load performance data"""
        try:
            if self.performance_path.exists():
                with open(self.performance_path, 'rb') as f:
                    data = pickle.load(f)
                    self.source_performance = data.get('source_performance', {})
                    self.community_scores = data.get('community_scores', {})
        except Exception as e:
            logger.warning(f"⚠️ Failed to load performance data: {e}")


# Singleton instance
_source_reliability_instance = None


def get_source_reliability_model() -> SourceReliabilityModel:
    """Get singleton instance of source reliability model"""
    global _source_reliability_instance
    if _source_reliability_instance is None:
        _source_reliability_instance = SourceReliabilityModel()
    return _source_reliability_instance
