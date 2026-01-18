"""LLM Fine-tuning Pipeline - Specialized model training and adaptation"""
import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, asdict
import json

logger = logging.getLogger(__name__)


@dataclass
class TrainingExample:
    """Training example for fine-tuning"""
    prompt: str
    expected_output: str
    category: str  # e.g., "answer_generation", "report_generation"
    quality_score: float = 0.0  # 0.0-1.0, set by human review
    metadata: Dict[str, Any] = None


@dataclass
class FineTuneJob:
    """Fine-tuning job"""
    job_id: str
    model_id: str
    dataset_name: str
    training_examples: int
    validation_split: float
    learning_rate: float
    epochs: int
    status: str  # "queued", "running", "completed", "failed"
    created_at: str
    completed_at: Optional[str] = None
    loss: Optional[float] = None
    accuracy: Optional[float] = None
    error_message: Optional[str] = None


class FineTuningDataset:
    """Manages fine-tuning datasets"""
    
    def __init__(self):
        self.datasets: Dict[str, List[TrainingExample]] = {}
        self.dataset_metadata: Dict[str, Dict] = {}
    
    def create_dataset(
        self,
        dataset_name: str,
        description: str = "",
        category: str = "general"
    ) -> Dict[str, Any]:
        """Create a new dataset"""
        if dataset_name in self.datasets:
            logger.warning(f"⚠️ Dataset already exists: {dataset_name}")
            return {"status": "error", "message": "Dataset already exists"}
        
        self.datasets[dataset_name] = []
        self.dataset_metadata[dataset_name] = {
            "description": description,
            "category": category,
            "created_at": datetime.now().isoformat(),
            "example_count": 0,
            "average_quality": 0.0
        }
        
        logger.info(f"📊 Created dataset: {dataset_name}")
        return {
            "status": "created",
            "dataset_name": dataset_name,
            "metadata": self.dataset_metadata[dataset_name]
        }
    
    def add_example(
        self,
        dataset_name: str,
        prompt: str,
        expected_output: str,
        category: str,
        quality_score: float = 0.0,
        metadata: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """Add training example to dataset"""
        if dataset_name not in self.datasets:
            return {"status": "error", "message": f"Dataset not found: {dataset_name}"}
        
        if not 0.0 <= quality_score <= 1.0:
            return {"status": "error", "message": "Quality score must be between 0.0 and 1.0"}
        
        example = TrainingExample(
            prompt=prompt,
            expected_output=expected_output,
            category=category,
            quality_score=quality_score,
            metadata=metadata or {}
        )
        
        self.datasets[dataset_name].append(example)
        
        # Update metadata
        meta = self.dataset_metadata[dataset_name]
        meta["example_count"] = len(self.datasets[dataset_name])
        meta["average_quality"] = sum(e.quality_score for e in self.datasets[dataset_name]) / meta["example_count"]
        
        logger.info(f"✅ Added example to {dataset_name} (total: {meta['example_count']})")
        
        return {
            "status": "added",
            "dataset_name": dataset_name,
            "total_examples": meta["example_count"],
            "average_quality": meta["average_quality"]
        }
    
    def add_examples_batch(
        self,
        dataset_name: str,
        examples: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Add multiple examples at once"""
        if dataset_name not in self.datasets:
            return {"status": "error", "message": f"Dataset not found: {dataset_name}"}
        
        added_count = 0
        for example in examples:
            result = self.add_example(
                dataset_name=dataset_name,
                prompt=example["prompt"],
                expected_output=example["expected_output"],
                category=example.get("category", "general"),
                quality_score=example.get("quality_score", 0.0),
                metadata=example.get("metadata")
            )
            if result["status"] == "added":
                added_count += 1
        
        logger.info(f"📦 Batch added {added_count}/{len(examples)} examples")
        
        return {
            "status": "batch_added",
            "dataset_name": dataset_name,
            "added_count": added_count,
            "total_examples": self.dataset_metadata[dataset_name]["example_count"]
        }
    
    def get_dataset_stats(self, dataset_name: str) -> Dict[str, Any]:
        """Get dataset statistics"""
        if dataset_name not in self.datasets:
            return {"status": "error", "message": f"Dataset not found: {dataset_name}"}
        
        examples = self.datasets[dataset_name]
        meta = self.dataset_metadata[dataset_name]
        
        # Calculate statistics
        category_counts = {}
        quality_scores = []
        
        for example in examples:
            category_counts[example.category] = category_counts.get(example.category, 0) + 1
            quality_scores.append(example.quality_score)
        
        return {
            "dataset_name": dataset_name,
            "metadata": meta,
            "statistics": {
                "total_examples": len(examples),
                "by_category": category_counts,
                "quality": {
                    "average": sum(quality_scores) / len(quality_scores) if quality_scores else 0,
                    "min": min(quality_scores) if quality_scores else 0,
                    "max": max(quality_scores) if quality_scores else 0
                }
            }
        }
    
    def get_dataset(self, dataset_name: str) -> Optional[List[TrainingExample]]:
        """Get all examples from dataset"""
        return self.datasets.get(dataset_name)
    
    def list_datasets(self) -> Dict[str, Dict]:
        """List all datasets with metadata"""
        return self.dataset_metadata


class FineTuningPipeline:
    """Fine-tuning pipeline for LLM models"""
    
    def __init__(self):
        self.dataset_manager = FineTuningDataset()
        self.jobs: Dict[str, FineTuneJob] = {}
        self.job_counter = 0
    
    def create_finetune_job(
        self,
        model_id: str,
        dataset_name: str,
        learning_rate: float = 0.001,
        epochs: int = 3,
        validation_split: float = 0.1,
        batch_size: int = 32
    ) -> Dict[str, Any]:
        """
        Create fine-tuning job
        
        Args:
            model_id: Base model to fine-tune
            dataset_name: Dataset to use
            learning_rate: Learning rate for training
            epochs: Number of training epochs
            validation_split: Fraction of data to use for validation
            batch_size: Batch size for training
        """
        # Validate dataset
        if dataset_name not in self.dataset_manager.datasets:
            return {"status": "error", "message": f"Dataset not found: {dataset_name}"}
        
        examples = self.dataset_manager.get_dataset(dataset_name)
        if not examples or len(examples) < 10:
            return {
                "status": "error",
                "message": f"Dataset too small: {len(examples)} examples (min: 10)"
            }
        
        # Create job
        self.job_counter += 1
        job_id = f"ft-job-{self.job_counter}"
        
        job = FineTuneJob(
            job_id=job_id,
            model_id=model_id,
            dataset_name=dataset_name,
            training_examples=len(examples),
            validation_split=validation_split,
            learning_rate=learning_rate,
            epochs=epochs,
            status="queued",
            created_at=datetime.now().isoformat()
        )
        
        self.jobs[job_id] = job
        
        logger.info(f"📝 Created fine-tune job: {job_id}")
        logger.info(f"   Model: {model_id}, Dataset: {dataset_name}")
        logger.info(f"   Examples: {len(examples)}, Epochs: {epochs}")
        
        return {
            "status": "created",
            "job_id": job_id,
            "job": asdict(job)
        }
    
    def start_training(self, job_id: str) -> Dict[str, Any]:
        """Start training job"""
        if job_id not in self.jobs:
            return {"status": "error", "message": f"Job not found: {job_id}"}
        
        job = self.jobs[job_id]
        
        if job.status != "queued":
            return {
                "status": "error",
                "message": f"Job status is {job.status}, must be 'queued'"
            }
        
        job.status = "running"
        
        logger.info(f"🚀 Started training: {job_id}")
        
        # Simulate training (in production, would call actual training API)
        # For now, mark as completed
        self._simulate_training(job)
        
        return {
            "status": "training_started",
            "job_id": job_id,
            "job": asdict(job)
        }
    
    def _simulate_training(self, job: FineTuneJob):
        """Simulate training completion"""
        import random
        
        # Simulate training metrics
        job.status = "completed"
        job.completed_at = datetime.now().isoformat()
        job.loss = random.uniform(0.1, 0.5)  # Simulated loss
        job.accuracy = random.uniform(0.85, 0.98)  # Simulated accuracy
        
        logger.info(f"✅ Training completed: {job.job_id}")
        logger.info(f"   Loss: {job.loss:.4f}, Accuracy: {job.accuracy:.2%}")
    
    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        """Get fine-tuning job status"""
        if job_id not in self.jobs:
            return {"status": "error", "message": f"Job not found: {job_id}"}
        
        job = self.jobs[job_id]
        return {
            "job_id": job_id,
            "status": job.status,
            "job": asdict(job)
        }
    
    def get_all_jobs(self) -> Dict[str, Dict]:
        """Get all fine-tuning jobs"""
        return {
            job_id: asdict(job)
            for job_id, job in self.jobs.items()
        }
    
    def export_trained_model(self, job_id: str) -> Dict[str, Any]:
        """Export trained model for deployment"""
        if job_id not in self.jobs:
            return {"status": "error", "message": f"Job not found: {job_id}"}
        
        job = self.jobs[job_id]
        
        if job.status != "completed":
            return {
                "status": "error",
                "message": f"Job not completed. Status: {job.status}"
            }
        
        logger.info(f"📦 Exporting trained model from {job_id}")
        
        return {
            "status": "exported",
            "job_id": job_id,
            "model_name": f"{job.model_id}-ft-{job_id}",
            "model_id": f"ft_{job_id}",
            "accuracy": job.accuracy,
            "loss": job.loss,
            "deployment_ready": True
        }
    
    def get_training_pipeline_stats(self) -> Dict[str, Any]:
        """Get overall training statistics"""
        jobs = self.jobs.values()
        
        completed_jobs = [j for j in jobs if j.status == "completed"]
        
        return {
            "total_jobs": len(jobs),
            "by_status": {
                "queued": len([j for j in jobs if j.status == "queued"]),
                "running": len([j for j in jobs if j.status == "running"]),
                "completed": len(completed_jobs),
                "failed": len([j for j in jobs if j.status == "failed"])
            },
            "completed_stats": {
                "count": len(completed_jobs),
                "avg_accuracy": sum(j.accuracy or 0 for j in completed_jobs) / len(completed_jobs) if completed_jobs else 0,
                "avg_loss": sum(j.loss or 0 for j in completed_jobs) / len(completed_jobs) if completed_jobs else 0
            }
        }


def get_finetuning_pipeline() -> FineTuningPipeline:
    """Get or create fine-tuning pipeline"""
    if not hasattr(get_finetuning_pipeline, '_instance'):
        get_finetuning_pipeline._instance = FineTuningPipeline()
    return get_finetuning_pipeline._instance
