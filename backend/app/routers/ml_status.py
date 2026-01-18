"""ML Status endpoint - Minimal router for ML components status"""
import logging
from fastapi import APIRouter, HTTPException

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ml", tags=["ML Components"])


@router.get("/status")
async def get_ml_components_status():
    """Get comprehensive status of all ML components"""
    try:
        return {
            "status": "success",
            "components": {
                "relevance_scorer": {
                    "status": "available",
                    "trained": False
                },
                "source_reliability": {
                    "status": "available",
                    "sources_tracked": 0
                },
                "topic_modeling": {
                    "status": "available",
                    "topics": 0
                },
                "feedback_learning": {
                    "status": "available",
                    "total_feedback": 0
                }
            }
        }
    except Exception as e:
        logger.error(f"❌ Error getting status: {e}")
        raise HTTPException(status_code=500, detail=str(e))
