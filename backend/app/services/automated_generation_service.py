"""Automated Generation Service - Cron jobs for daily report generation"""
import logging
import asyncio
from typing import Dict, List, Optional, Callable
from datetime import datetime, time
from enum import Enum
import json
import pickle
from pathlib import Path

logger = logging.getLogger(__name__)


class ScheduleFrequency(str, Enum):
    """Schedule frequency options"""
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    HOURLY = "hourly"


class GenerationSchedule:
    """Represents a scheduled generation task"""
    
    def __init__(self, schedule_id: str, report_type: str, frequency: str,
                 config: Dict, enabled: bool = True):
        self.schedule_id = schedule_id
        self.report_type = report_type
        self.frequency = frequency
        self.config = config
        self.enabled = enabled
        self.created_at = datetime.now()
        self.last_execution = None
        self.next_execution = self._calculate_next_execution()
        self.execution_count = 0
        self.execution_history = []
    
    def _calculate_next_execution(self) -> datetime:
        """Calculate next execution time"""
        now = datetime.now()
        
        if self.frequency == ScheduleFrequency.DAILY:
            # Daily at 09:00 AM
            next_time = now.replace(hour=9, minute=0, second=0, microsecond=0)
            if next_time <= now:
                from datetime import timedelta
                next_time += timedelta(days=1)
            return next_time
        elif self.frequency == ScheduleFrequency.HOURLY:
            # Every hour
            from datetime import timedelta
            return now + timedelta(hours=1)
        elif self.frequency == ScheduleFrequency.WEEKLY:
            # Every Monday at 09:00 AM
            from datetime import timedelta
            next_time = now.replace(hour=9, minute=0, second=0, microsecond=0)
            days_ahead = 0 - now.weekday()  # Monday is 0
            if days_ahead <= 0:
                days_ahead += 7
            return next_time + timedelta(days=days_ahead)
        else:  # MONTHLY
            # First day of next month at 09:00 AM
            from datetime import timedelta
            if now.month == 12:
                next_time = now.replace(year=now.year+1, month=1, day=1, 
                                       hour=9, minute=0, second=0, microsecond=0)
            else:
                next_time = now.replace(month=now.month+1, day=1,
                                       hour=9, minute=0, second=0, microsecond=0)
            return next_time
    
    def record_execution(self, success: bool, message: str = ""):
        """Record execution in history"""
        self.execution_count += 1
        self.last_execution = datetime.now()
        self.next_execution = self._calculate_next_execution()
        
        self.execution_history.append({
            "timestamp": self.last_execution.isoformat(),
            "success": success,
            "message": message
        })
        
        # Keep only last 50 executions
        if len(self.execution_history) > 50:
            self.execution_history = self.execution_history[-50:]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "schedule_id": self.schedule_id,
            "report_type": self.report_type,
            "frequency": self.frequency,
            "enabled": self.enabled,
            "config": self.config,
            "created_at": self.created_at.isoformat(),
            "last_execution": self.last_execution.isoformat() if self.last_execution else None,
            "next_execution": self.next_execution.isoformat() if self.next_execution else None,
            "execution_count": self.execution_count
        }


class AutomatedGenerationService:
    """
    Service for scheduling automated report generation
    Supports multiple schedules with cron-like functionality
    """
    
    def __init__(self, model_dir: str = "./ml_models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        self.schedules: Dict[str, GenerationSchedule] = {}
        self.schedules_path = self.model_dir / "generation_schedules.pkl"
        self.generated_reports = []
        self.reports_path = self.model_dir / "generated_reports.pkl"
        
        self._load_schedules()
    
    def create_schedule(self, schedule_id: str, report_type: str, 
                       frequency: str, config: Dict) -> Dict:
        """
        Create a new generation schedule
        
        Args:
            schedule_id: Unique schedule ID
            report_type: Type of report (market_summary, investment_memo, etc.)
            frequency: Frequency (daily, weekly, hourly, monthly)
            config: Configuration for report generation
                    {
                        "template": "market_summary",
                        "context": {...},
                        "recipients": ["email@example.com"]
                    }
        """
        try:
            if schedule_id in self.schedules:
                return {"status": "error", "message": "Schedule already exists"}
            
            schedule = GenerationSchedule(schedule_id, report_type, frequency, config)
            self.schedules[schedule_id] = schedule
            
            self._save_schedules()
            
            logger.info(f"✅ Schedule created: {schedule_id} ({frequency})")
            return {
                "status": "success",
                "schedule": schedule.to_dict()
            }
        except Exception as e:
            logger.error(f"❌ Error creating schedule: {e}")
            return {"status": "error", "message": str(e)}
    
    def update_schedule(self, schedule_id: str, updates: Dict) -> Dict:
        """Update an existing schedule"""
        try:
            if schedule_id not in self.schedules:
                return {"status": "error", "message": "Schedule not found"}
            
            schedule = self.schedules[schedule_id]
            
            if "frequency" in updates:
                schedule.frequency = updates["frequency"]
                schedule.next_execution = schedule._calculate_next_execution()
            
            if "config" in updates:
                schedule.config.update(updates["config"])
            
            if "enabled" in updates:
                schedule.enabled = updates["enabled"]
            
            self._save_schedules()
            
            logger.info(f"✅ Schedule updated: {schedule_id}")
            return {
                "status": "success",
                "schedule": schedule.to_dict()
            }
        except Exception as e:
            logger.error(f"❌ Error updating schedule: {e}")
            return {"status": "error", "message": str(e)}
    
    def delete_schedule(self, schedule_id: str) -> Dict:
        """Delete a schedule"""
        try:
            if schedule_id not in self.schedules:
                return {"status": "error", "message": "Schedule not found"}
            
            del self.schedules[schedule_id]
            self._save_schedules()
            
            logger.info(f"✅ Schedule deleted: {schedule_id}")
            return {"status": "success"}
        except Exception as e:
            logger.error(f"❌ Error deleting schedule: {e}")
            return {"status": "error", "message": str(e)}
    
    def get_schedule(self, schedule_id: str) -> Optional[Dict]:
        """Get a specific schedule"""
        if schedule_id not in self.schedules:
            return None
        
        return self.schedules[schedule_id].to_dict()
    
    def list_schedules(self) -> List[Dict]:
        """List all schedules"""
        return [s.to_dict() for s in self.schedules.values()]
    
    def get_pending_executions(self) -> List[Dict]:
        """Get schedules that are due for execution"""
        now = datetime.now()
        pending = []
        
        for schedule_id, schedule in self.schedules.items():
            if not schedule.enabled:
                continue
            
            if schedule.next_execution and schedule.next_execution <= now:
                pending.append({
                    "schedule_id": schedule_id,
                    "report_type": schedule.report_type,
                    "frequency": schedule.frequency,
                    "config": schedule.config,
                    "due_since": (now - schedule.next_execution).total_seconds()
                })
        
        return pending
    
    async def execute_schedule(self, schedule_id: str, 
                              generation_func: Callable) -> Dict:
        """
        Execute a single schedule
        
        Args:
            schedule_id: Schedule to execute
            generation_func: Async function that generates the report
                           Should accept (report_type, config) and return report dict
        """
        try:
            if schedule_id not in self.schedules:
                return {"status": "error", "message": "Schedule not found"}
            
            schedule = self.schedules[schedule_id]
            
            logger.info(f"🔄 Executing schedule: {schedule_id}")
            
            # Generate report
            result = await generation_func(
                schedule.report_type,
                schedule.config
            )
            
            if result.get("status") == "success":
                # Record execution
                schedule.record_execution(True, "Report generated successfully")
                
                # Store generated report
                report = result.get("report", {})
                self.generated_reports.append({
                    "report_id": report.get("id"),
                    "schedule_id": schedule_id,
                    "generated_at": datetime.now().isoformat(),
                    "report_type": schedule.report_type
                })
                self._save_reports()
                
                logger.info(f"✅ Schedule executed successfully: {schedule_id}")
                return {
                    "status": "success",
                    "schedule_id": schedule_id,
                    "report_id": report.get("id")
                }
            else:
                schedule.record_execution(False, result.get("message", "Unknown error"))
                logger.error(f"❌ Schedule execution failed: {schedule_id}")
                return {
                    "status": "error",
                    "message": result.get("message", "Generation failed")
                }
        
        except Exception as e:
            if schedule_id in self.schedules:
                self.schedules[schedule_id].record_execution(False, str(e))
            logger.error(f"❌ Execution error: {e}")
            return {"status": "error", "message": str(e)}
    
    async def execute_all_pending(self, generation_func: Callable) -> Dict:
        """Execute all pending schedules"""
        pending = self.get_pending_executions()
        
        logger.info(f"🔄 Executing {len(pending)} pending schedules...")
        
        results = []
        for pending_schedule in pending:
            result = await self.execute_schedule(
                pending_schedule["schedule_id"],
                generation_func
            )
            results.append(result)
        
        success_count = sum(1 for r in results if r.get("status") == "success")
        
        logger.info(f"✅ Executed {success_count}/{len(pending)} schedules")
        
        return {
            "status": "success",
            "total_pending": len(pending),
            "executed": success_count,
            "results": results
        }
    
    def get_execution_history(self, schedule_id: str, limit: int = 10) -> List[Dict]:
        """Get execution history for a schedule"""
        if schedule_id not in self.schedules:
            return []
        
        schedule = self.schedules[schedule_id]
        return schedule.execution_history[-limit:]
    
    def get_generated_reports(self, schedule_id: Optional[str] = None, 
                            limit: int = 20) -> List[Dict]:
        """Get generated reports, optionally filtered by schedule"""
        self._load_reports()
        
        reports = self.generated_reports
        if schedule_id:
            reports = [r for r in reports if r.get("schedule_id") == schedule_id]
        
        return reports[-limit:]
    
    def get_statistics(self) -> Dict:
        """Get service statistics"""
        total_schedules = len(self.schedules)
        enabled_schedules = sum(1 for s in self.schedules.values() if s.enabled)
        total_executions = sum(s.execution_count for s in self.schedules.values())
        successful_executions = sum(
            len([e for e in s.execution_history if e.get("success")])
            for s in self.schedules.values()
        )
        
        return {
            "total_schedules": total_schedules,
            "enabled_schedules": enabled_schedules,
            "total_executions": total_executions,
            "successful_executions": successful_executions,
            "success_rate": (successful_executions / max(total_executions, 1)) * 100,
            "total_generated_reports": len(self.generated_reports),
            "last_updated": datetime.now().isoformat()
        }
    
    def _save_schedules(self):
        """Save schedules to disk"""
        try:
            schedules_data = {
                sid: {
                    "schedule": s.to_dict(),
                    "execution_history": s.execution_history
                }
                for sid, s in self.schedules.items()
            }
            
            with open(self.schedules_path, 'wb') as f:
                pickle.dump(schedules_data, f)
            logger.info(f"✅ Schedules saved ({len(self.schedules)} total)")
        except Exception as e:
            logger.error(f"❌ Error saving schedules: {e}")
    
    def _load_schedules(self):
        """Load schedules from disk"""
        try:
            if not self.schedules_path.exists():
                return
            
            with open(self.schedules_path, 'rb') as f:
                schedules_data = pickle.load(f)
            
            for schedule_id, data in schedules_data.items():
                schedule_dict = data["schedule"]
                schedule = GenerationSchedule(
                    schedule_dict["schedule_id"],
                    schedule_dict["report_type"],
                    schedule_dict["frequency"],
                    schedule_dict["config"],
                    schedule_dict["enabled"]
                )
                schedule.execution_history = data.get("execution_history", [])
                schedule.execution_count = len(schedule.execution_history)
                
                self.schedules[schedule_id] = schedule
            
            logger.info(f"✅ Schedules loaded ({len(self.schedules)} total)")
        except Exception as e:
            logger.warning(f"⚠️ Error loading schedules: {e}")
    
    def _save_reports(self):
        """Save generated reports to disk"""
        try:
            with open(self.reports_path, 'wb') as f:
                pickle.dump(self.generated_reports, f)
        except Exception as e:
            logger.warning(f"⚠️ Error saving reports: {e}")
    
    def _load_reports(self):
        """Load generated reports from disk"""
        try:
            if self.reports_path.exists():
                with open(self.reports_path, 'rb') as f:
                    self.generated_reports = pickle.load(f)
        except Exception as e:
            logger.warning(f"⚠️ Error loading reports: {e}")


# Singleton instance
_automated_generation_instance = None


def get_automated_generation_service() -> AutomatedGenerationService:
    """Get singleton instance of automated generation service"""
    global _automated_generation_instance
    if _automated_generation_instance is None:
        _automated_generation_instance = AutomatedGenerationService()
    return _automated_generation_instance
