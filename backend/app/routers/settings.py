"""Settings router stub"""
import logging
from fastapi import APIRouter
from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter()


class SettingsUpdate(BaseModel):
    theme: str = "light"
    notifications: bool = True


@router.get("/")
async def get_settings():
    return {
        "theme": "light",
        "notifications": True
    }


@router.put("/")
async def update_settings(settings: SettingsUpdate):
    logger.info(f"✅ Settings updated")
    return {"success": True, "settings": settings.dict()}
