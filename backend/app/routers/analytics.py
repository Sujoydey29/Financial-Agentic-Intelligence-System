"""Analytics router stub (in-memory)"""
import logging
from fastapi import APIRouter

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/dashboard")
async def get_dashboard():
    return {
        "total_queries": 0,
        "total_documents": 0,
        "system_health": "healthy"
    }


@router.get("/statistics")
async def get_statistics():
    return {
        "total_users": 0,
        "total_conversations": 0,
        "avg_response_time": 0
    }
