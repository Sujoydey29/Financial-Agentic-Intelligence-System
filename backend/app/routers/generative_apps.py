"""Generative AI Apps Router - Report generation and automation endpoints"""
import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict
import asyncio

from app.services.generative_apps_service import get_generative_apps_service
from app.services.automated_generation_service import get_automated_generation_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/generative-apps", tags=["Generative AI Apps"])


class GenerateReportRequest(BaseModel):
    """Request to generate a report"""
    report_type: str
    context: Dict
    template_id: Optional[str] = None


class CreateScheduleRequest(BaseModel):
    """Request to create generation schedule"""
    schedule_id: str
    report_type: str
    frequency: str  # daily, weekly, monthly, hourly
    config: Dict


class UpdateScheduleRequest(BaseModel):
    """Request to update schedule"""
    frequency: Optional[str] = None
    config: Optional[Dict] = None
    enabled: Optional[bool] = None


class BatchGenerateRequest(BaseModel):
    """Request to batch generate reports"""
    reports: List[GenerateReportRequest]


# ==================== REPORT GENERATION ====================

@router.post("/generate")
async def generate_report(request: GenerateReportRequest):
    """
    Generate a single report using LLM and template
    
    Supports:
    - investment_memo: Investment analysis memo
    - market_summary: Daily market summary
    - research_report: Detailed research report
    - equity_research: Equity research note
    """
    try:
        service = get_generative_apps_service()
        
        logger.info(f"🔄 Generating {request.report_type} report...")
        
        result = await service.generate_report(
            request.report_type,
            request.context,
            request.template_id
        )
        
        if result.get("status") != "success":
            raise HTTPException(status_code=400, detail=result.get("message"))
        
        logger.info(f"✅ Report generated: {result['report']['id']}")
        
        return {
            "status": "success",
            "report": result["report"]
        }
    except Exception as e:
        logger.error(f"❌ Generation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/batch-generate")
async def batch_generate_reports(request: BatchGenerateRequest):
    """Generate multiple reports in batch"""
    try:
        service = get_generative_apps_service()
        
        logger.info(f"🔄 Batch generating {len(request.reports)} reports...")
        
        configs = [
            {
                "type": r.report_type,
                "context": r.context,
                "template": r.template_id
            }
            for r in request.reports
        ]
        
        result = await service.batch_generate_reports(configs)
        
        return result
    except Exception as e:
        logger.error(f"❌ Batch generation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/daily-market-summary")
async def generate_daily_market_summary():
    """Generate daily market summary automatically"""
    try:
        service = get_generative_apps_service()
        
        logger.info("📊 Generating daily market summary...")
        
        result = await service.generate_daily_market_summary()
        
        if result.get("status") != "success":
            raise HTTPException(status_code=400, detail=result.get("message"))
        
        logger.info(f"✅ Daily summary generated")
        
        return result
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/investment-memo")
async def generate_investment_memo(company: str, analysis_data: Dict = None):
    """Generate investment memo for a company"""
    try:
        service = get_generative_apps_service()
        
        analysis_data = analysis_data or {}
        
        logger.info(f"💼 Generating investment memo for {company}...")
        
        result = await service.generate_investment_memo(company, analysis_data)
        
        if result.get("status") != "success":
            raise HTTPException(status_code=400, detail=result.get("message"))
        
        logger.info(f"✅ Investment memo generated")
        
        return result
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== TEMPLATES ====================

@router.get("/templates")
async def list_templates():
    """List all available templates"""
    try:
        service = get_generative_apps_service()
        templates = service.template_manager.list_templates()
        
        return {
            "status": "success",
            "templates": templates,
            "total": len(templates)
        }
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/templates/{template_id}")
async def get_template(template_id: str):
    """Get specific template details"""
    try:
        service = get_generative_apps_service()
        template = service.template_manager.get_template(template_id)
        
        if not template:
            raise HTTPException(status_code=404, detail="Template not found")
        
        return {
            "status": "success",
            "template": {
                "id": template_id,
                "name": template.get("name"),
                "sections": template.get("sections", [])
            }
        }
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/templates")
async def create_custom_template(template_id: str, template_data: Dict):
    """Create a custom report template"""
    try:
        service = get_generative_apps_service()
        
        result = service.template_manager.create_custom_template(
            template_id,
            template_data
        )
        
        if result.get("status") != "success":
            raise HTTPException(status_code=400, detail=result.get("message"))
        
        return result
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.put("/templates/{template_id}")
async def update_template(template_id: str, template_data: Dict):
    """Update existing template"""
    try:
        service = get_generative_apps_service()
        
        result = service.template_manager.update_template(
            template_id,
            template_data
        )
        
        if result.get("status") != "success":
            raise HTTPException(status_code=400, detail=result.get("message"))
        
        return result
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== SCHEDULING ====================

@router.post("/schedules")
async def create_schedule(request: CreateScheduleRequest):
    """Create a new generation schedule (automated daily/weekly/monthly)"""
    try:
        service = get_automated_generation_service()
        
        logger.info(f"📅 Creating schedule: {request.schedule_id} ({request.frequency})")
        
        result = service.create_schedule(
            request.schedule_id,
            request.report_type,
            request.frequency,
            request.config
        )
        
        if result.get("status") != "success":
            raise HTTPException(status_code=400, detail=result.get("message"))
        
        return result
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/schedules")
async def list_schedules():
    """List all generation schedules"""
    try:
        service = get_automated_generation_service()
        schedules = service.list_schedules()
        
        return {
            "status": "success",
            "schedules": schedules,
            "total": len(schedules)
        }
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/schedules/{schedule_id}")
async def get_schedule(schedule_id: str):
    """Get specific schedule details"""
    try:
        service = get_automated_generation_service()
        schedule = service.get_schedule(schedule_id)
        
        if not schedule:
            raise HTTPException(status_code=404, detail="Schedule not found")
        
        return {
            "status": "success",
            "schedule": schedule
        }
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.put("/schedules/{schedule_id}")
async def update_schedule(schedule_id: str, request: UpdateScheduleRequest):
    """Update existing schedule"""
    try:
        service = get_automated_generation_service()
        
        updates = {}
        if request.frequency:
            updates["frequency"] = request.frequency
        if request.config:
            updates["config"] = request.config
        if request.enabled is not None:
            updates["enabled"] = request.enabled
        
        result = service.update_schedule(schedule_id, updates)
        
        if result.get("status") != "success":
            raise HTTPException(status_code=400, detail=result.get("message"))
        
        return result
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/schedules/{schedule_id}")
async def delete_schedule(schedule_id: str):
    """Delete a schedule"""
    try:
        service = get_automated_generation_service()
        result = service.delete_schedule(schedule_id)
        
        if result.get("status") != "success":
            raise HTTPException(status_code=400, detail=result.get("message"))
        
        return result
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/schedules/{schedule_id}/history")
async def get_schedule_execution_history(schedule_id: str, limit: int = 10):
    """Get execution history for a schedule"""
    try:
        service = get_automated_generation_service()
        history = service.get_execution_history(schedule_id, limit)
        
        return {
            "status": "success",
            "schedule_id": schedule_id,
            "executions": history,
            "total": len(history)
        }
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/pending-executions")
async def get_pending_executions():
    """Get schedules that are due for execution"""
    try:
        service = get_automated_generation_service()
        pending = service.get_pending_executions()
        
        return {
            "status": "success",
            "pending": pending,
            "count": len(pending)
        }
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== HISTORY & EXPORT ====================

@router.get("/history")
async def get_generation_history(limit: int = 20):
    """Get recent generation history"""
    try:
        service = get_generative_apps_service()
        history = service.get_generation_history(limit)
        
        return {
            "status": "success",
            "history": history,
            "total": len(history)
        }
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/reports/{report_id}/export")
async def export_report(report_id: str, format: str = "json"):
    """
    Export generated report in various formats
    
    Formats: json, text, html
    """
    try:
        service = get_generative_apps_service()
        result = service.export_report(report_id, format)
        
        if result.get("status") != "success":
            raise HTTPException(status_code=400, detail=result.get("message"))
        
        return result
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/generated-reports")
async def get_generated_reports(schedule_id: Optional[str] = None, limit: int = 20):
    """Get list of generated reports"""
    try:
        service = get_automated_generation_service()
        reports = service.get_generated_reports(schedule_id, limit)
        
        return {
            "status": "success",
            "reports": reports,
            "total": len(reports)
        }
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== STATISTICS ====================

@router.get("/statistics")
async def get_statistics():
    """Get generative AI apps statistics"""
    try:
        service = get_automated_generation_service()
        stats = service.get_statistics()
        
        return {
            "status": "success",
            "statistics": stats
        }
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/generative-apps/history")
async def get_generation_history():
    """Get history of generated reports"""
    try:
        service = get_generative_apps_service()
        
        # Return empty history or mock history
        return {
            "status": "success",
            "history": []
        }
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
