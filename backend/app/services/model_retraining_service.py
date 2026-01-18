"""Automated Model Retraining Service - Feedback-driven continuous improvement"""
import logging
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
import json
import hashlib
from collections import defaultdict

from app.database.session import StubSession
from app.database.models import Document
import asyncio

logger = logging.getLogger(__name__)


class ModelVersion:
    """Represents a model version"""
    
    def __init__(
        self,
        version_id: str,
        model_name: str,
        timestamp: datetime,
        metrics: Dict[str, float],
        training_data_size: int,
        feedback_samples: int
    ):
        self.version_id = version_id
        self.model_name = model_name
        self.timestamp = timestamp
        self.metrics = metrics
        self.training_data_size = training_data_size
        self.feedback_samples = feedback_samples
        self.is_active = False
        self.deployment_status = "pending"  # pending, deployed, archived
        self.created_at = datetime.now()
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "version_id": self.version_id,
            "model_name": self.model_name,
            "timestamp": self.timestamp.isoformat(),
            "metrics": self.metrics,
            "training_data_size": self.training_data_size,
            "feedback_samples": self.feedback_samples,
            "is_active": self.is_active,
            "deployment_status": self.deployment_status,
            "created_at": self.created_at.isoformat()
        }


class FeedbackAggregator:
    """Aggregates feedback for model retraining"""
    
    def __init__(self):
        self.feedback_items: List[Dict] = []
        self.aggregated_stats: Dict[str, Any] = {}
        self.db = StubSession()
    
    def add_feedback(
        self,
        query: str,
        answer: str,
        user_rating: int,
        is_accurate: bool,
        comments: Optional[str] = None,
        correct_answer: Optional[str] = None
    ) -> Dict:
        """
        Add feedback item
        
        Args:
            query: Original query
            answer: System answer
            user_rating: 1-5 rating
            is_accurate: Whether answer was factually correct
            comments: User comments
            correct_answer: Correct answer if wrong
            
        Returns:
            Feedback item dict
        """
        try:
            feedback_item = {
                "id": hashlib.md5(f"{query}{datetime.now()}".encode()).hexdigest()[:12],
                "query": query,
                "answer": answer,
                "user_rating": user_rating,
                "is_accurate": is_accurate,
                "comments": comments,
                "correct_answer": correct_answer,
                "timestamp": datetime.now(),
                "processed": False
            }
            
            self.feedback_items.append(feedback_item)
            logger.info(f"📝 Feedback added: {feedback_item['id']}")
            
            return feedback_item
        
        except Exception as e:
            logger.error(f"❌ Error adding feedback: {e}")
            return {}
    
    def aggregate_feedback(self, time_window_days: int = 7) -> Dict[str, Any]:
        """
        Aggregate feedback from specified time window
        
        Args:
            time_window_days: Days to look back
            
        Returns:
            Aggregated statistics
        """
        try:
            cutoff_time = datetime.now() - timedelta(days=time_window_days)
            
            recent_feedback = [
                item for item in self.feedback_items
                if item["timestamp"] >= cutoff_time
            ]
            
            if not recent_feedback:
                logger.warning("⚠️ No feedback in time window")
                return {}
            
            # Calculate statistics
            ratings = [item["user_rating"] for item in recent_feedback]
            accurate_count = sum(1 for item in recent_feedback if item["is_accurate"])
            
            self.aggregated_stats = {
                "total_feedback": len(recent_feedback),
                "average_rating": sum(ratings) / len(ratings),
                "accuracy_percentage": (accurate_count / len(recent_feedback)) * 100,
                "rating_distribution": self._distribution(ratings),
                "common_issues": self._extract_common_issues(recent_feedback),
                "improvement_areas": self._identify_improvements(recent_feedback),
                "data_quality_score": self._calculate_data_quality(recent_feedback),
                "time_window_days": time_window_days
            }
            
            logger.info(f"📊 Aggregated {len(recent_feedback)} feedback items")
            
            return self.aggregated_stats
        
        except Exception as e:
            logger.error(f"❌ Error aggregating feedback: {e}")
            return {}
    
    def _distribution(self, ratings: List[int]) -> Dict[int, int]:
        """Get rating distribution"""
        dist = defaultdict(int)
        for rating in ratings:
            dist[rating] += 1
        return dict(dist)
    
    def _extract_common_issues(self, feedback: List[Dict]) -> List[str]:
        """Extract common issues from feedback"""
        issues = defaultdict(int)
        
        for item in feedback:
            if not item["is_accurate"] and item.get("comments"):
                # Simple keyword extraction
                keywords = item["comments"].lower().split()
                for keyword in keywords:
                    if len(keyword) > 4:  # Filter short words
                        issues[keyword] += 1
        
        # Return top 5 issues
        return sorted(issues.items(), key=lambda x: x[1], reverse=True)[:5]
    
    def _identify_improvements(self, feedback: List[Dict]) -> Dict[str, float]:
        """Identify improvement areas"""
        improvements = {
            "answer_accuracy": 0,
            "answer_completeness": 0,
            "answer_clarity": 0,
            "source_relevance": 0,
            "retrieval_quality": 0
        }
        
        for item in feedback:
            if not item["is_accurate"]:
                improvements["answer_accuracy"] += 1
            if item["user_rating"] < 3:
                improvements["answer_completeness"] += 1
                improvements["answer_clarity"] += 1
            if item.get("comments"):
                if "source" in item["comments"].lower():
                    improvements["source_relevance"] += 1
                if "retrieve" in item["comments"].lower() or "find" in item["comments"].lower():
                    improvements["retrieval_quality"] += 1
        
        total = len(feedback)
        return {
            key: (count / total) * 100
            for key, count in improvements.items()
        }
    
    def _calculate_data_quality(self, feedback: List[Dict]) -> float:
        """Calculate data quality score for training"""
        quality_score = 0.0
        
        # Metrics for quality
        has_rating = sum(1 for item in feedback if item["user_rating"] > 0) / len(feedback)
        has_comments = sum(1 for item in feedback if item.get("comments")) / len(feedback)
        has_correct_answer = sum(1 for item in feedback if item.get("correct_answer")) / len(feedback)
        is_accurate = sum(1 for item in feedback if item["is_accurate"]) / len(feedback)
        
        quality_score = (has_rating * 0.25 + has_comments * 0.25 + has_correct_answer * 0.25 + is_accurate * 0.25) * 100
        
        return quality_score


class ModelRetrainingService:
    """
    Automated Model Retraining Service
    
    Responsibilities:
    1. Collect user feedback
    2. Prepare training data
    3. Train models
    4. Evaluate performance
    5. Deploy new versions
    6. Track version history
    """
    
    def __init__(self):
        self.feedback_aggregator = FeedbackAggregator()
        self.model_versions: Dict[str, List[ModelVersion]] = defaultdict(list)
        self.current_versions: Dict[str, str] = {}  # model_name -> active_version_id
        self.retraining_history: List[Dict] = []
        self.db = StubSession()
        
        logger.info("✅ ModelRetrainingService initialized")
    
    async def schedule_retraining(
        self,
        model_name: str,
        min_feedback_samples: int = 50,
        min_quality_score: float = 70.0
    ) -> Dict:
        """
        Schedule retraining if conditions are met
        
        Args:
            model_name: Name of model to retrain
            min_feedback_samples: Minimum feedback items needed
            min_quality_score: Minimum data quality score
            
        Returns:
            Retraining decision
        """
        try:
            logger.info(f"📊 Checking retraining conditions for {model_name}...")
            
            # Aggregate feedback from last 7 days
            aggregated = self.feedback_aggregator.aggregate_feedback(time_window_days=7)
            
            if not aggregated:
                return {
                    "status": "not_ready",
                    "reason": "No feedback collected yet",
                    "model_name": model_name
                }
            
            feedback_count = aggregated.get("total_feedback", 0)
            quality_score = aggregated.get("data_quality_score", 0)
            
            logger.info(f"📈 Feedback samples: {feedback_count}, Quality: {quality_score:.1f}%")
            
            if feedback_count < min_feedback_samples:
                return {
                    "status": "not_ready",
                    "reason": f"Insufficient feedback: {feedback_count}/{min_feedback_samples}",
                    "model_name": model_name,
                    "current_feedback": feedback_count,
                    "required_feedback": min_feedback_samples
                }
            
            if quality_score < min_quality_score:
                return {
                    "status": "not_ready",
                    "reason": f"Low data quality: {quality_score:.1f}%/{min_quality_score}%",
                    "model_name": model_name,
                    "current_quality": quality_score,
                    "required_quality": min_quality_score
                }
            
            # Conditions met - start retraining
            return await self.start_retraining(model_name, aggregated)
        
        except Exception as e:
            logger.error(f"❌ Error scheduling retraining: {e}")
            return {
                "status": "error",
                "error": str(e),
                "model_name": model_name
            }
    
    async def start_retraining(self, model_name: str, feedback_stats: Dict) -> Dict:
        """
        Start model retraining
        
        Args:
            model_name: Model to retrain
            feedback_stats: Aggregated feedback statistics
            
        Returns:
            Retraining result
        """
        try:
            logger.info(f"🚀 Starting retraining for {model_name}...")
            
            start_time = datetime.now()
            
            # Step 1: Prepare training data
            training_data = await self._prepare_training_data(feedback_stats)
            
            # Step 2: Train model (simulated)
            metrics = await self._train_model(model_name, training_data)
            
            # Step 3: Evaluate
            evaluation = await self._evaluate_model(model_name, metrics)
            
            # Step 4: Create version
            version_id = f"{model_name}_v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            model_version = ModelVersion(
                version_id=version_id,
                model_name=model_name,
                timestamp=datetime.now(),
                metrics=metrics,
                training_data_size=len(training_data),
                feedback_samples=feedback_stats.get("total_feedback", 0)
            )
            
            self.model_versions[model_name].append(model_version)
            
            # Step 5: Decision - deploy if better than current
            should_deploy = await self._should_deploy(model_name, model_version)
            
            if should_deploy:
                self._deploy_version(model_name, version_id)
                deployment_status = "deployed"
            else:
                model_version.deployment_status = "archived"
                deployment_status = "archived"
            
            execution_time = (datetime.now() - start_time).total_seconds()
            
            result = {
                "status": "completed",
                "model_name": model_name,
                "version_id": version_id,
                "deployment_status": deployment_status,
                "metrics": metrics,
                "evaluation": evaluation,
                "execution_time": execution_time,
                "training_data_size": len(training_data),
                "feedback_samples": feedback_stats.get("total_feedback", 0)
            }
            
            self.retraining_history.append(result)
            logger.info(f"✅ Retraining completed: {deployment_status}")
            
            return result
        
        except Exception as e:
            logger.error(f"❌ Retraining failed: {e}")
            return {
                "status": "failed",
                "model_name": model_name,
                "error": str(e)
            }
    
    async def _prepare_training_data(self, feedback_stats: Dict) -> List[Dict]:
        """Prepare training data from feedback"""
        try:
            logger.info("📚 Preparing training data...")
            
            # Convert feedback items to training samples
            training_samples = []
            
            for item in self.feedback_aggregator.feedback_items:
                if not item["processed"]:
                    training_samples.append({
                        "query": item["query"],
                        "answer": item["answer"],
                        "label": item["is_accurate"],
                        "rating": item["user_rating"],
                        "correct_answer": item.get("correct_answer"),
                        "timestamp": item["timestamp"]
                    })
                    item["processed"] = True
            
            logger.info(f"✅ Prepared {len(training_samples)} training samples")
            return training_samples
        
        except Exception as e:
            logger.error(f"❌ Error preparing training data: {e}")
            return []
    
    async def _train_model(self, model_name: str, training_data: List[Dict]) -> Dict:
        """
        Train model (simulated - in production would call actual ML training)
        
        Args:
            model_name: Model to train
            training_data: Training samples
            
        Returns:
            Training metrics
        """
        try:
            logger.info(f"🤖 Training {model_name} with {len(training_data)} samples...")
            
            # Simulate training
            await asyncio.sleep(0.5)
            
            # Calculate metrics from training data
            correct_predictions = sum(1 for item in training_data if item["label"])
            avg_rating = sum(item["rating"] for item in training_data) / len(training_data) if training_data else 0
            
            metrics = {
                "accuracy": (correct_predictions / len(training_data)) * 100 if training_data else 0,
                "precision": 0.87,  # Simulated
                "recall": 0.84,      # Simulated
                "f1_score": 0.85,    # Simulated
                "avg_rating": avg_rating,
                "training_loss": 0.12,
                "validation_loss": 0.15
            }
            
            logger.info(f"✅ Training metrics: Accuracy={metrics['accuracy']:.1f}%")
            return metrics
        
        except Exception as e:
            logger.error(f"❌ Error training model: {e}")
            return {}
    
    async def _evaluate_model(self, model_name: str, metrics: Dict) -> Dict:
        """Evaluate model performance"""
        try:
            logger.info(f"📊 Evaluating {model_name}...")
            
            evaluation = {
                "performance_score": (
                    metrics.get("accuracy", 0) * 0.4 +
                    metrics.get("precision", 0) * 0.3 +
                    metrics.get("recall", 0) * 0.3
                ),
                "improvement_potential": "high" if metrics.get("accuracy", 0) < 85 else "low",
                "ready_for_deployment": metrics.get("accuracy", 0) > 80,
                "recommended_action": "deploy" if metrics.get("accuracy", 0) > 80 else "retrain"
            }
            
            logger.info(f"✅ Evaluation: {evaluation['recommended_action']}")
            return evaluation
        
        except Exception as e:
            logger.error(f"❌ Error evaluating model: {e}")
            return {}
    
    async def _should_deploy(self, model_name: str, new_version: ModelVersion) -> bool:
        """Decide whether to deploy new version"""
        try:
            # Get current version metrics
            if model_name in self.current_versions:
                current_version_id = self.current_versions[model_name]
                current_version = next(
                    (v for v in self.model_versions[model_name] if v.version_id == current_version_id),
                    None
                )
                
                if current_version:
                    # Compare metrics
                    new_accuracy = new_version.metrics.get("accuracy", 0)
                    current_accuracy = current_version.metrics.get("accuracy", 0)
                    
                    # Deploy if improvement > 1%
                    return new_accuracy > current_accuracy + 1
            
            # First version - deploy if meets minimum threshold
            return new_version.metrics.get("accuracy", 0) > 75
        
        except Exception as e:
            logger.error(f"❌ Error in deployment decision: {e}")
            return False
    
    def _deploy_version(self, model_name: str, version_id: str) -> None:
        """Deploy a model version"""
        try:
            # Update current version
            self.current_versions[model_name] = version_id
            
            # Mark as active
            version = next(
                (v for v in self.model_versions[model_name] if v.version_id == version_id),
                None
            )
            if version:
                version.is_active = True
                version.deployment_status = "deployed"
            
            logger.info(f"🚀 Deployed {model_name} version: {version_id}")
        
        except Exception as e:
            logger.error(f"❌ Error deploying version: {e}")
    
    def get_model_versions(self, model_name: str) -> List[Dict]:
        """Get all versions of a model"""
        return [v.to_dict() for v in self.model_versions.get(model_name, [])]
    
    def get_current_version(self, model_name: str) -> Optional[Dict]:
        """Get current active version"""
        version_id = self.current_versions.get(model_name)
        if not version_id:
            return None
        
        version = next(
            (v for v in self.model_versions[model_name] if v.version_id == version_id),
            None
        )
        
        return version.to_dict() if version else None
    
    async def check_and_retrain_model(self, model_name: str, min_feedback_samples: int = 30) -> Dict:
        """Convenience method that checks conditions and retrains if met"""
        return await self.schedule_retraining(model_name, min_feedback_samples=min_feedback_samples)
    
    def get_retraining_history(self, limit: int = 10) -> List[Dict]:
        """Get retraining history"""
        return self.retraining_history[-limit:]
    
    def get_statistics(self) -> Dict:
        """Get retraining statistics"""
        total_versions = sum(len(v) for v in self.model_versions.values())
        
        return {
            "total_models": len(self.model_versions),
            "total_versions": total_versions,
            "active_versions": len(self.current_versions),
            "retraining_count": len(self.retraining_history),
            "feedback_collected": len(self.feedback_aggregator.feedback_items),
            "models": list(self.model_versions.keys())
        }


# Global instance
_retraining_service: Optional[ModelRetrainingService] = None


def get_retraining_service() -> ModelRetrainingService:
    """Get or create retraining service"""
    global _retraining_service
    if _retraining_service is None:
        _retraining_service = ModelRetrainingService()
    return _retraining_service
