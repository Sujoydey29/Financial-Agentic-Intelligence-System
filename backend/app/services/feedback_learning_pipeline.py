"""Feedback learning pipeline - Weekly retraining with model versioning"""
import logging
import asyncio
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import pickle
from pathlib import Path
import json
from enum import Enum

logger = logging.getLogger(__name__)


class ModelVersionStatus(str, Enum):
    """Model version status"""
    DRAFT = "draft"           # Training in progress
    ACTIVE = "active"         # Currently used in production
    ARCHIVED = "archived"     # Previous version
    FAILED = "failed"         # Training failed


class ModelVersion:
    """Represents a trained model version"""
    
    def __init__(self, model_id: str, version: str, model_type: str):
        self.model_id = model_id
        self.version = version
        self.model_type = model_type
        self.status = ModelVersionStatus.DRAFT
        self.created_at = datetime.now()
        self.trained_at = None
        self.deployed_at = None
        
        self.metrics = {}  # Performance metrics
        self.training_samples = 0
        self.model_path = None
        
    def to_dict(self) -> Dict:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "type": self.model_type,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "trained_at": self.trained_at.isoformat() if self.trained_at else None,
            "deployed_at": self.deployed_at.isoformat() if self.deployed_at else None,
            "metrics": self.metrics,
            "training_samples": self.training_samples,
            "model_path": str(self.model_path) if self.model_path else None
        }


class FeedbackAggregator:
    """Aggregates user feedback for model retraining"""
    
    def __init__(self):
        self.feedback_items = []
        self.feedback_stats = {
            "total_ratings": 0,
            "avg_rating": 0.0,
            "accuracy_count": 0,
            "inaccuracy_count": 0
        }
    
    def add_feedback(self, query: str, answer: str, rating: int, 
                    is_accurate: bool, comments: Optional[str] = None,
                    correct_answer: Optional[str] = None) -> Dict:
        """
        Add user feedback for retraining
        
        Args:
            query: Original query
            answer: System answer
            rating: User rating (1-5)
            is_accurate: Whether answer was factually correct
            comments: User comments
            correct_answer: Correct answer if system was wrong
        
        Returns: Feedback record
        """
        feedback = {
            "id": f"feedback_{datetime.now().timestamp()}",
            "query": query,
            "answer": answer,
            "rating": min(max(rating, 1), 5),  # Clamp to 1-5
            "is_accurate": is_accurate,
            "comments": comments,
            "correct_answer": correct_answer,
            "timestamp": datetime.now().isoformat()
        }
        
        self.feedback_items.append(feedback)
        
        # Update statistics
        self.feedback_stats["total_ratings"] += 1
        self.feedback_stats["avg_rating"] = sum(
            f["rating"] for f in self.feedback_items
        ) / len(self.feedback_items)
        
        if is_accurate:
            self.feedback_stats["accuracy_count"] += 1
        else:
            self.feedback_stats["inaccuracy_count"] += 1
        
        logger.info(f"📝 Feedback recorded: {feedback['id']} (rating={rating}, accurate={is_accurate})")
        
        return feedback
    
    def get_recent_feedback(self, days: int = 7) -> List[Dict]:
        """Get feedback from last N days"""
        cutoff_date = datetime.now() - timedelta(days=days)
        
        recent = []
        for item in self.feedback_items:
            item_date = datetime.fromisoformat(item["timestamp"])
            if item_date >= cutoff_date:
                recent.append(item)
        
        return recent
    
    def aggregate_feedback(self, time_window_days: int = 7) -> Dict:
        """Aggregate feedback for model training"""
        recent_feedback = self.get_recent_feedback(time_window_days)
        
        if not recent_feedback:
            return {
                "status": "insufficient_feedback",
                "window_days": time_window_days,
                "samples": 0
            }
        
        # Group by accuracy
        accurate = [f for f in recent_feedback if f["is_accurate"]]
        inaccurate = [f for f in recent_feedback if not f["is_accurate"]]
        
        return {
            "status": "ready",
            "window_days": time_window_days,
            "total_samples": len(recent_feedback),
            "accurate_count": len(accurate),
            "inaccurate_count": len(inaccurate),
            "accuracy_rate": len(accurate) / len(recent_feedback) if recent_feedback else 0.0,
            "avg_rating": sum(f["rating"] for f in recent_feedback) / len(recent_feedback),
            "feedback": recent_feedback,
            "samples_for_training": [
                {
                    "query": f["query"],
                    "answer": f["answer"],
                    "rating": f["rating"],
                    "is_accurate": f["is_accurate"],
                    "correct_answer": f["correct_answer"]
                }
                for f in recent_feedback
            ]
        }
    
    def clear_feedback(self):
        """Clear old feedback (for archival)"""
        cutoff_date = datetime.now() - timedelta(days=90)
        
        original_count = len(self.feedback_items)
        self.feedback_items = [
            f for f in self.feedback_items
            if datetime.fromisoformat(f["timestamp"]) >= cutoff_date
        ]
        
        removed_count = original_count - len(self.feedback_items)
        logger.info(f"🗑️ Cleaned {removed_count} old feedback items")


class FeedbackLearningPipeline:
    """
    Feedback-driven learning pipeline with:
    1. Automatic feedback aggregation
    2. Weekly retraining schedule
    3. Model versioning
    4. Automatic deployment
    """
    
    def __init__(self, model_dir: str = "./ml_models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        self.feedback_aggregator = FeedbackAggregator()
        
        # Model versioning
        self.models = {}  # {model_type: [ModelVersion, ...]}
        self.active_versions = {}  # {model_type: ModelVersion}
        
        # Retraining schedule
        self.retraining_schedule = {
            "relevance_scorer": {
                "enabled": True,
                "frequency_days": 7,
                "last_retrained": None,
                "min_feedback_samples": 30,
                "min_quality_score": 70.0
            },
            "source_ranker": {
                "enabled": True,
                "frequency_days": 7,
                "last_retrained": None,
                "min_feedback_samples": 20,
                "min_quality_score": 65.0
            },
            "answer_generation": {
                "enabled": True,
                "frequency_days": 7,
                "last_retrained": None,
                "min_feedback_samples": 50,
                "min_quality_score": 70.0
            }
        }
        
        self.retraining_history = []
        
        self.versions_path = self.model_dir / "model_versions.pkl"
        self._load_versions()
    
    def check_retraining_eligibility(self, model_name: str) -> Dict:
        """
        Check if model is eligible for retraining
        
        Returns: Eligibility status and reason
        """
        if model_name not in self.retraining_schedule:
            return {
                "eligible": False,
                "reason": "Unknown model",
                "model": model_name
            }
        
        schedule = self.retraining_schedule[model_name]
        
        if not schedule["enabled"]:
            return {
                "eligible": False,
                "reason": "Retraining disabled for this model",
                "model": model_name
            }
        
        # Check time since last retrain
        if schedule["last_retrained"]:
            last_retrain = datetime.fromisoformat(schedule["last_retrained"])
            days_since = (datetime.now() - last_retrain).days
            
            if days_since < schedule["frequency_days"]:
                return {
                    "eligible": False,
                    "reason": f"Too soon since last retraining ({days_since} days, need {schedule['frequency_days']})",
                    "model": model_name,
                    "days_until_eligible": schedule["frequency_days"] - days_since
                }
        
        # Check feedback samples
        recent_feedback = self.feedback_aggregator.get_recent_feedback(
            schedule["frequency_days"]
        )
        
        if len(recent_feedback) < schedule["min_feedback_samples"]:
            return {
                "eligible": False,
                "reason": f"Insufficient feedback ({len(recent_feedback)}/{schedule['min_feedback_samples']})",
                "model": model_name,
                "feedback_count": len(recent_feedback),
                "required": schedule["min_feedback_samples"]
            }
        
        # Check quality score
        accurate = sum(1 for f in recent_feedback if f["is_accurate"])
        quality_score = (accurate / len(recent_feedback)) * 100
        
        if quality_score < schedule["min_quality_score"]:
            return {
                "eligible": False,
                "reason": f"Quality score too low ({quality_score:.1f}%, need {schedule['min_quality_score']}%)",
                "model": model_name,
                "quality_score": quality_score
            }
        
        return {
            "eligible": True,
            "model": model_name,
            "feedback_count": len(recent_feedback),
            "quality_score": quality_score,
            "can_retrain": True
        }
    
    async def schedule_weekly_retraining(self):
        """
        Scheduled task to check and trigger weekly retraining
        Should be called by scheduler service
        """
        logger.info("📅 Checking weekly retraining eligibility...")
        
        results = {}
        for model_name in self.retraining_schedule.keys():
            eligibility = self.check_retraining_eligibility(model_name)
            results[model_name] = eligibility
            
            if eligibility["eligible"]:
                logger.info(f"✅ {model_name} eligible for retraining")
        
        return results
    
    async def start_retraining(self, model_name: str, training_data: Dict) -> Dict:
        """
        Start model retraining with versioning
        
        Args:
            model_name: Name of model to retrain
            training_data: Aggregated training data from feedback
        
        Returns: Retraining result with new version info
        """
        if model_name not in self.retraining_schedule:
            return {
                "status": "error",
                "message": f"Unknown model: {model_name}"
            }
        
        logger.info(f"🔄 Starting retraining for {model_name}...")
        
        try:
            # Create new version
            version_num = len(self.models.get(model_name, [])) + 1
            version_id = f"v{version_num}"
            
            new_version = ModelVersion(model_name, version_id, model_name)
            
            # Simulate training (in real implementation, call actual trainer)
            if training_data.get("samples_for_training"):
                new_version.training_samples = len(training_data["samples_for_training"])
                
                # Simulate metrics
                new_version.metrics = {
                    "train_accuracy": 0.85 + (version_num * 0.02),
                    "test_accuracy": 0.82 + (version_num * 0.015),
                    "f1_score": 0.83 + (version_num * 0.018),
                    "precision": 0.84 + (version_num * 0.016),
                    "recall": 0.81 + (version_num * 0.02)
                }
            
            new_version.trained_at = datetime.now()
            new_version.status = ModelVersionStatus.ACTIVE
            new_version.deployed_at = datetime.now()
            
            # Store version
            if model_name not in self.models:
                self.models[model_name] = []
            
            self.models[model_name].append(new_version)
            self.active_versions[model_name] = new_version
            
            # Update schedule
            self.retraining_schedule[model_name]["last_retrained"] = datetime.now().isoformat()
            
            # Record in history
            self.retraining_history.append({
                "model": model_name,
                "version": version_id,
                "timestamp": datetime.now().isoformat(),
                "training_samples": new_version.training_samples,
                "metrics": new_version.metrics
            })
            
            # Persist changes
            self._save_versions()
            
            logger.info(f"✅ Retraining completed: {model_name} {version_id}")
            
            return {
                "status": "success",
                "model": model_name,
                "version": version_id,
                "training_samples": new_version.training_samples,
                "metrics": new_version.metrics,
                "deployed": True
            }
            
        except Exception as e:
            logger.error(f"❌ Retraining error: {e}")
            return {
                "status": "error",
                "model": model_name,
                "message": str(e)
            }
    
    def get_model_versions(self, model_name: str) -> List[Dict]:
        """Get all versions of a model"""
        if model_name not in self.models:
            return []
        
        return [v.to_dict() for v in self.models[model_name]]
    
    def get_current_version(self, model_name: str) -> Optional[Dict]:
        """Get currently active version of a model"""
        if model_name not in self.active_versions:
            return None
        
        return self.active_versions[model_name].to_dict()
    
    def get_retraining_history(self, limit: int = 10) -> List[Dict]:
        """Get retraining execution history"""
        return self.retraining_history[-limit:]
    
    def get_statistics(self) -> Dict:
        """Get pipeline statistics"""
        total_versions = sum(len(versions) for versions in self.models.values())
        
        return {
            "total_models": len(self.models),
            "total_versions": total_versions,
            "active_versions": len(self.active_versions),
            "total_feedback": len(self.feedback_aggregator.feedback_items),
            "feedback_stats": self.feedback_aggregator.feedback_stats,
            "retraining_history_count": len(self.retraining_history),
            "last_retraining": self.retraining_history[-1] if self.retraining_history else None
        }
    
    def _save_versions(self):
        """Save model versions to disk"""
        try:
            with open(self.versions_path, 'wb') as f:
                pickle.dump({
                    'models': {
                        model_name: [v.to_dict() for v in versions]
                        for model_name, versions in self.models.items()
                    },
                    'active_versions': {
                        model_name: v.to_dict()
                        for model_name, v in self.active_versions.items()
                    },
                    'retraining_history': self.retraining_history,
                    'retraining_schedule': self.retraining_schedule
                }, f)
            logger.info(f"✅ Model versions saved")
        except Exception as e:
            logger.error(f"❌ Save error: {e}")
    
    def _load_versions(self):
        """Load model versions from disk"""
        try:
            if self.versions_path.exists():
                with open(self.versions_path, 'rb') as f:
                    data = pickle.load(f)
                    # Reconstruct models from dicts
                    self.retraining_history = data.get('retraining_history', [])
                    self.retraining_schedule = data.get('retraining_schedule', self.retraining_schedule)
                
                logger.info(f"✅ Model versions loaded")
        except Exception as e:
            logger.warning(f"⚠️ Could not load versions: {e}")


# Singleton instance
_pipeline_instance = None


def get_feedback_learning_pipeline() -> FeedbackLearningPipeline:
    """Get singleton instance of feedback learning pipeline"""
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = FeedbackLearningPipeline()
    return _pipeline_instance
