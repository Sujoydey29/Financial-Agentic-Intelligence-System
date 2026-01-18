"""A/B Testing Framework - Experiment infrastructure for continuous improvement"""
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from enum import Enum
import random
import hashlib

logger = logging.getLogger(__name__)


class ExperimentStatus(str, Enum):
    """Experiment status"""
    DRAFT = "draft"
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"


class Variant:
    """Represents an experiment variant"""
    
    def __init__(self, variant_id: str, variant_name: str, description: str, config: Dict):
        self.variant_id = variant_id
        self.variant_name = variant_name
        self.description = description
        self.config = config
        self.impressions = 0  # Number of times this variant was shown
        self.conversions = 0  # Number of successful outcomes
        self.conversion_rate = 0.0
        self.total_metric_value = 0.0
        self.avg_metric_value = 0.0
        self.created_at = datetime.now()
    
    def record_impression(self) -> None:
        """Record that variant was shown"""
        self.impressions += 1
    
    def record_conversion(self, metric_value: float = 1.0) -> None:
        """Record a conversion/success"""
        self.conversions += 1
        self.total_metric_value += metric_value
        self._recalculate_metrics()
    
    def _recalculate_metrics(self) -> None:
        """Recalculate conversion rate and averages"""
        if self.impressions > 0:
            self.conversion_rate = (self.conversions / self.impressions) * 100
            self.avg_metric_value = self.total_metric_value / self.conversions if self.conversions > 0 else 0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "variant_id": self.variant_id,
            "variant_name": self.variant_name,
            "description": self.description,
            "config": self.config,
            "impressions": self.impressions,
            "conversions": self.conversions,
            "conversion_rate": self.conversion_rate,
            "avg_metric_value": self.avg_metric_value,
            "created_at": self.created_at.isoformat()
        }


class Experiment:
    """Represents an A/B test experiment"""
    
    def __init__(
        self,
        experiment_id: str,
        experiment_name: str,
        description: str,
        hypothesis: str,
        primary_metric: str,
        variants: List[Variant],
        traffic_allocation: Dict[str, float],  # variant_id -> percentage
        target_sample_size: int = 1000,
        min_duration_days: int = 7
    ):
        self.experiment_id = experiment_id
        self.experiment_name = experiment_name
        self.description = description
        self.hypothesis = hypothesis
        self.primary_metric = primary_metric
        self.variants = {v.variant_id: v for v in variants}
        self.traffic_allocation = traffic_allocation
        self.target_sample_size = target_sample_size
        self.min_duration_days = min_duration_days
        self.status = ExperimentStatus.DRAFT
        self.start_time: Optional[datetime] = None
        self.end_time: Optional[datetime] = None
        self.results: Optional[Dict] = None
        self.winner: Optional[str] = None
        self.created_at = datetime.now()
    
    def start(self) -> None:
        """Start the experiment"""
        self.status = ExperimentStatus.ACTIVE
        self.start_time = datetime.now()
        logger.info(f"🚀 Experiment started: {self.experiment_name}")
    
    def pause(self) -> None:
        """Pause the experiment"""
        self.status = ExperimentStatus.PAUSED
        logger.info(f"⏸️ Experiment paused: {self.experiment_name}")
    
    def resume(self) -> None:
        """Resume the experiment"""
        self.status = ExperimentStatus.ACTIVE
        logger.info(f"▶️ Experiment resumed: {self.experiment_name}")
    
    def end(self) -> None:
        """End the experiment"""
        self.status = ExperimentStatus.COMPLETED
        self.end_time = datetime.now()
        logger.info(f"🏁 Experiment ended: {self.experiment_name}")
    
    def is_ready_to_end(self) -> bool:
        """Check if experiment should be ended"""
        if not self.start_time:
            return False
        
        duration = (datetime.now() - self.start_time).days
        total_impressions = sum(v.impressions for v in self.variants.values())
        
        return duration >= self.min_duration_days and total_impressions >= self.target_sample_size
    
    def select_variant(self, user_id: str) -> str:
        """
        Select variant for user based on traffic allocation
        
        Uses consistent hashing to ensure same user gets same variant
        """
        # Create hash of user_id to make assignment consistent
        hash_value = int(hashlib.md5(user_id.encode()).hexdigest(), 16)
        random.seed(hash_value)
        
        rand = random.random() * 100
        cumulative = 0
        
        for variant_id, allocation in self.traffic_allocation.items():
            cumulative += allocation
            if rand <= cumulative:
                return variant_id
        
        # Fallback to first variant
        return list(self.traffic_allocation.keys())[0]
    
    def record_impression(self, variant_id: str) -> None:
        """Record that variant was shown to user"""
        if variant_id in self.variants:
            self.variants[variant_id].record_impression()
    
    def record_conversion(self, variant_id: str, metric_value: float = 1.0) -> None:
        """Record a conversion/success for variant"""
        if variant_id in self.variants:
            self.variants[variant_id].record_conversion(metric_value)
    
    def calculate_results(self) -> Dict:
        """Calculate experiment results"""
        try:
            logger.info(f"📊 Calculating results for {self.experiment_name}...")
            
            variants_data = [v.to_dict() for v in self.variants.values()]
            
            # Find winner (highest conversion rate)
            winner = max(self.variants.values(), key=lambda v: v.conversion_rate)
            self.winner = winner.variant_id
            
            # Calculate statistical significance (simplified)
            significance = self._calculate_significance()
            
            self.results = {
                "experiment_id": self.experiment_id,
                "winner": self.winner,
                "winner_name": self.variants[self.winner].variant_name,
                "winner_conversion_rate": winner.conversion_rate,
                "winner_avg_metric": winner.avg_metric_value,
                "variants": variants_data,
                "total_impressions": sum(v.impressions for v in self.variants.values()),
                "total_conversions": sum(v.conversions for v in self.variants.values()),
                "statistical_significance": significance,
                "duration_days": (self.end_time - self.start_time).days if self.end_time and self.start_time else 0
            }
            
            logger.info(f"✅ Results calculated: Winner={winner.variant_name}")
            return self.results
        
        except Exception as e:
            logger.error(f"❌ Error calculating results: {e}")
            return {}
    
    def _calculate_significance(self) -> float:
        """
        Simplified statistical significance calculation
        In production, would use Chi-square or t-test
        """
        variants_list = list(self.variants.values())
        
        if len(variants_list) < 2:
            return 0.0
        
        # Compare top 2 variants
        top_2 = sorted(variants_list, key=lambda v: v.conversion_rate, reverse=True)[:2]
        v1, v2 = top_2
        
        if v1.impressions == 0 or v2.impressions == 0:
            return 0.0
        
        # Simplified: if conversion rate difference > 3%, consider significant
        diff = abs(v1.conversion_rate - v2.conversion_rate)
        significance = min((diff / 3.0) * 100, 100.0)
        
        return significance
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "description": self.description,
            "hypothesis": self.hypothesis,
            "primary_metric": self.primary_metric,
            "status": self.status.value,
            "variants": [v.to_dict() for v in self.variants.values()],
            "traffic_allocation": self.traffic_allocation,
            "target_sample_size": self.target_sample_size,
            "min_duration_days": self.min_duration_days,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "results": self.results,
            "winner": self.winner,
            "created_at": self.created_at.isoformat()
        }


class ABTestingService:
    """
    A/B Testing Framework
    
    Responsibilities:
    1. Create and manage experiments
    2. Assign users to variants
    3. Record metrics
    4. Calculate results
    5. Determine winners
    """
    
    def __init__(self):
        self.experiments: Dict[str, Experiment] = {}
        self.user_assignments: Dict[str, Dict[str, str]] = {}  # user_id -> {exp_id: variant_id}
        self.results_history: List[Dict] = []
        
        logger.info("✅ ABTestingService initialized")
    
    def create_experiment(
        self,
        experiment_id: str,
        experiment_name: str,
        description: str,
        hypothesis: str,
        primary_metric: str,
        variants: List[Dict],  # [{id, name, description, config}, ...]
        traffic_allocation: Dict[str, float],
        target_sample_size: int = 1000,
        min_duration_days: int = 7
    ) -> Experiment:
        """Create a new experiment"""
        try:
            # Create variant objects
            variant_objects = [
                Variant(
                    variant_id=v["id"],
                    variant_name=v["name"],
                    description=v.get("description", ""),
                    config=v.get("config", {})
                )
                for v in variants
            ]
            
            experiment = Experiment(
                experiment_id=experiment_id,
                experiment_name=experiment_name,
                description=description,
                hypothesis=hypothesis,
                primary_metric=primary_metric,
                variants=variant_objects,
                traffic_allocation=traffic_allocation,
                target_sample_size=target_sample_size,
                min_duration_days=min_duration_days
            )
            
            self.experiments[experiment_id] = experiment
            logger.info(f"📝 Experiment created: {experiment_name}")
            
            return experiment
        
        except Exception as e:
            logger.error(f"❌ Error creating experiment: {e}")
            raise
    
    def start_experiment(self, experiment_id: str) -> Dict:
        """Start an experiment"""
        if experiment_id not in self.experiments:
            return {"status": "error", "error": f"Experiment not found: {experiment_id}"}
        
        self.experiments[experiment_id].start()
        return {"status": "started", "experiment_id": experiment_id}
    
    def get_variant_for_user(self, experiment_id: str, user_id: str) -> Dict:
        """
        Get variant for user in experiment
        
        Records impression
        """
        if experiment_id not in self.experiments:
            return {"status": "error", "error": f"Experiment not found: {experiment_id}"}
        
        experiment = self.experiments[experiment_id]
        
        # Check if user already assigned
        if user_id not in self.user_assignments:
            self.user_assignments[user_id] = {}
        
        if experiment_id not in self.user_assignments[user_id]:
            # Assign variant to user
            variant_id = experiment.select_variant(user_id)
            self.user_assignments[user_id][experiment_id] = variant_id
        else:
            variant_id = self.user_assignments[user_id][experiment_id]
        
        # Record impression
        experiment.record_impression(variant_id)
        
        variant = experiment.variants[variant_id]
        
        return {
            "experiment_id": experiment_id,
            "variant_id": variant_id,
            "variant_name": variant.variant_name,
            "config": variant.config,
            "status": "assigned"
        }
    
    def record_metric(self, experiment_id: str, variant_id: str, metric_value: float = 1.0) -> Dict:
        """Record metric/conversion for variant"""
        if experiment_id not in self.experiments:
            return {"status": "error", "error": f"Experiment not found: {experiment_id}"}
        
        experiment = self.experiments[experiment_id]
        experiment.record_conversion(variant_id, metric_value)
        
        return {
            "status": "recorded",
            "experiment_id": experiment_id,
            "variant_id": variant_id,
            "metric_value": metric_value
        }
    
    def end_experiment(self, experiment_id: str) -> Dict:
        """End experiment and calculate results"""
        if experiment_id not in self.experiments:
            return {"status": "error", "error": f"Experiment not found: {experiment_id}"}
        
        experiment = self.experiments[experiment_id]
        experiment.end()
        
        results = experiment.calculate_results()
        self.results_history.append(results)
        
        return {
            "status": "ended",
            "experiment_id": experiment_id,
            "results": results
        }
    
    def get_experiment(self, experiment_id: str) -> Optional[Dict]:
        """Get experiment details"""
        if experiment_id not in self.experiments:
            return None
        
        return self.experiments[experiment_id].to_dict()
    
    def get_active_experiments(self) -> List[Dict]:
        """Get all active experiments"""
        return [
            exp.to_dict()
            for exp in self.experiments.values()
            if exp.status == ExperimentStatus.ACTIVE
        ]
    
    def get_experiment_results(self, experiment_id: str) -> Optional[Dict]:
        """Get experiment results"""
        if experiment_id not in self.experiments:
            return None
        
        experiment = self.experiments[experiment_id]
        if experiment.results:
            return experiment.results
        
        return None
    
    def get_results_history(self, limit: int = 20) -> List[Dict]:
        """Get results history"""
        return self.results_history[-limit:]
    
    def get_statistics(self) -> Dict:
        """Get A/B testing statistics"""
        return {
            "total_experiments": len(self.experiments),
            "active_experiments": sum(1 for e in self.experiments.values() if e.status == ExperimentStatus.ACTIVE),
            "completed_experiments": sum(1 for e in self.experiments.values() if e.status == ExperimentStatus.COMPLETED),
            "users_in_experiments": len(self.user_assignments),
            "results_count": len(self.results_history)
        }


# Global instance
_ab_testing_service: Optional[ABTestingService] = None


def get_ab_testing_service() -> ABTestingService:
    """Get or create A/B testing service"""
    global _ab_testing_service
    if _ab_testing_service is None:
        _ab_testing_service = ABTestingService()
    return _ab_testing_service
