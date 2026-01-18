"""Feedback router - Integrated with feedback learning pipeline for model retraining"""
import logging
from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from datetime import datetime

from app.services.feedback_learning_pipeline import get_feedback_learning_pipeline

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/feedback", tags=["Feedback"])

FEEDBACK_DB = {}


class FeedbackRequest(BaseModel):
    """Feedback from user on system answer"""
    message_id: Optional[int] = None
    conversation_id: Optional[int] = None
    query: Optional[str] = None  # Original query
    answer: Optional[str] = None  # System answer
    rating: Optional[int] = None  # 1-5
    is_accurate: Optional[bool] = None  # Was answer factually correct?
    helpful: Optional[bool] = None
    comments: Optional[str] = None  # User comments
    correct_answer: Optional[str] = None  # Correct answer if system was wrong


@router.post("/submit")
async def submit_feedback(feedback: FeedbackRequest):
    """Submit feedback - stored locally and sent to learning pipeline"""
    try:
        feedback_id = str(len(FEEDBACK_DB) + 1)
        feedback_dict = feedback.dict()
        feedback_dict["timestamp"] = datetime.now().isoformat()
        
        FEEDBACK_DB[feedback_id] = feedback_dict
        
        logger.info(f"✅ Feedback recorded: {feedback_id}")
        
        # Also send to feedback learning pipeline if we have query/answer info
        response = {
            "success": True,
            "message": "Feedback recorded",
            "feedback_id": feedback_id,
            "timestamp": feedback_dict["timestamp"]
        }
        
        if feedback.query and feedback.answer and feedback.rating:
            try:
                pipeline = get_feedback_learning_pipeline()
                
                learning_feedback = pipeline.feedback_aggregator.add_feedback(
                    query=feedback.query,
                    answer=feedback.answer,
                    rating=feedback.rating,
                    is_accurate=feedback.is_accurate or False,
                    comments=feedback.comments,
                    correct_answer=feedback.correct_answer
                )
                
                # Check retraining eligibility
                eligibility_checks = {}
                for model_name in ["relevance_scorer", "source_ranker", "answer_generation"]:
                    eligibility = pipeline.check_retraining_eligibility(model_name)
                    eligibility_checks[model_name] = eligibility["eligible"]
                
                response["learning_pipeline"] = {
                    "feedback_recorded": True,
                    "feedback_id": learning_feedback["id"],
                    "retraining_eligible": eligibility_checks,
                    "total_feedback": len(pipeline.feedback_aggregator.feedback_items)
                }
                
            except Exception as e:
                logger.warning(f"⚠️ Could not record to learning pipeline: {e}")
        
        return response
    except Exception as e:
        logger.error(f"❌ Feedback error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/statistics")
async def get_feedback_statistics():
    """Get feedback statistics from both local and learning pipeline"""
    try:
        stats = {
            "total_feedbacks": len(FEEDBACK_DB),
            "helpful_percentage": 0,
            "average_rating": 0
        }
        
        # Get pipeline statistics
        try:
            pipeline = get_feedback_learning_pipeline()
            pipeline_stats = pipeline.feedback_aggregator.feedback_stats
            
            stats["learning_pipeline"] = {
                "total_ratings": pipeline_stats["total_ratings"],
                "avg_rating": round(pipeline_stats["avg_rating"], 2),
                "accuracy_count": pipeline_stats["accuracy_count"],
                "inaccuracy_count": pipeline_stats["inaccuracy_count"],
                "accuracy_rate": round(
                    pipeline_stats["accuracy_count"] / max(pipeline_stats["total_ratings"], 1),
                    3
                )
            }
        except Exception as e:
            logger.warning(f"⚠️ Could not get pipeline stats: {e}")
        
        return stats
    except Exception as e:
        logger.error(f"❌ Error getting statistics: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/recent")
async def get_recent_feedback(days: int = 7):
    """Get recent feedback from learning pipeline"""
    try:
        pipeline = get_feedback_learning_pipeline()
        
        recent = pipeline.feedback_aggregator.get_recent_feedback(days=days)
        
        return {
            "status": "success",
            "time_window_days": days,
            "feedback_count": len(recent),
            "feedback": recent
        }
    except Exception as e:
        logger.error(f"❌ Error getting recent feedback: {e}")
        raise HTTPException(status_code=500, detail=str(e))
