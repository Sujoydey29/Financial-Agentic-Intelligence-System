"""Scheduled Task Manager - Handles periodic crawling and retraining"""
import logging
from typing import Dict, List, Optional, Callable
from datetime import datetime, timedelta
import asyncio
from enum import Enum
import json

logger = logging.getLogger(__name__)


class TaskStatus(str, Enum):
    """Task execution status"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SCHEDULED = "scheduled"


class ScheduledTask:
    """Represents a scheduled task"""
    
    def __init__(
        self,
        task_id: str,
        task_name: str,
        task_type: str,  # "crawl", "retrain", "cleanup", etc.
        handler: Callable,
        schedule: str,  # "daily", "weekly", "hourly"
        schedule_time: Optional[str] = None,  # "14:30" for daily
        enabled: bool = True
    ):
        self.task_id = task_id
        self.task_name = task_name
        self.task_type = task_type
        self.handler = handler
        self.schedule = schedule
        self.schedule_time = schedule_time
        self.enabled = enabled
        self.status = TaskStatus.SCHEDULED
        self.last_run: Optional[datetime] = None
        self.next_run: Optional[datetime] = None
        self.last_result: Optional[Dict] = None
        self.execution_count = 0
        self.failure_count = 0
        self.created_at = datetime.now()
    
    def calculate_next_run(self) -> datetime:
        """Calculate when this task should run next"""
        now = datetime.now()
        
        if self.schedule == "hourly":
            self.next_run = now + timedelta(hours=1)
        elif self.schedule == "daily":
            if self.schedule_time:
                hour, minute = map(int, self.schedule_time.split(":"))
                next_run = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
                if next_run <= now:
                    next_run += timedelta(days=1)
                self.next_run = next_run
            else:
                self.next_run = now + timedelta(days=1)
        elif self.schedule == "weekly":
            self.next_run = now + timedelta(weeks=1)
        else:
            self.next_run = now + timedelta(hours=1)
        
        return self.next_run
    
    def is_ready_to_run(self) -> bool:
        """Check if task is ready to run"""
        if not self.enabled:
            return False
        
        if self.next_run is None:
            self.calculate_next_run()
        
        return datetime.now() >= self.next_run
    
    async def execute(self) -> Dict:
        """Execute the task"""
        try:
            self.status = TaskStatus.RUNNING
            logger.info(f"🚀 Executing task: {self.task_name}")
            
            # Call the handler
            result = await self.handler() if asyncio.iscoroutinefunction(self.handler) else self.handler()
            
            self.status = TaskStatus.COMPLETED
            self.last_run = datetime.now()
            self.execution_count += 1
            self.last_result = result
            self.calculate_next_run()
            
            logger.info(f"✅ Task completed: {self.task_name}")
            
            return {
                "status": "success",
                "task_id": self.task_id,
                "task_name": self.task_name,
                "result": result,
                "executed_at": self.last_run.isoformat(),
                "next_run": self.next_run.isoformat() if self.next_run else None
            }
        
        except Exception as e:
            self.status = TaskStatus.FAILED
            self.last_run = datetime.now()
            self.failure_count += 1
            self.calculate_next_run()
            
            logger.error(f"❌ Task failed: {self.task_name} - {e}")
            
            return {
                "status": "failed",
                "task_id": self.task_id,
                "task_name": self.task_name,
                "error": str(e),
                "executed_at": self.last_run.isoformat(),
                "next_run": self.next_run.isoformat() if self.next_run else None
            }
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "task_id": self.task_id,
            "task_name": self.task_name,
            "task_type": self.task_type,
            "schedule": self.schedule,
            "schedule_time": self.schedule_time,
            "enabled": self.enabled,
            "status": self.status.value,
            "last_run": self.last_run.isoformat() if self.last_run else None,
            "next_run": self.next_run.isoformat() if self.next_run else None,
            "execution_count": self.execution_count,
            "failure_count": self.failure_count,
            "created_at": self.created_at.isoformat(),
            "last_result": self.last_result
        }


class SchedulerService:
    """
    Task Scheduler Service - Manages periodic tasks
    
    Responsibilities:
    1. Register scheduled tasks
    2. Check task readiness
    3. Execute tasks on schedule
    4. Track execution history
    5. Handle failures and retries
    """
    
    def __init__(self):
        self.tasks: Dict[str, ScheduledTask] = {}
        self.execution_history: List[Dict] = []
        self.is_running = False
        self.background_task = None
        
        logger.info("✅ SchedulerService initialized")
    
    def register_task(
        self,
        task_id: str,
        task_name: str,
        task_type: str,
        handler: Callable,
        schedule: str,
        schedule_time: Optional[str] = None
    ) -> ScheduledTask:
        """
        Register a new scheduled task
        
        Args:
            task_id: Unique task identifier
            task_name: Human-readable task name
            task_type: Type of task (crawl, retrain, etc.)
            handler: Async function to execute
            schedule: Schedule frequency (daily, weekly, hourly)
            schedule_time: Time to run (HH:MM for daily tasks)
            
        Returns:
            ScheduledTask instance
        """
        try:
            task = ScheduledTask(
                task_id=task_id,
                task_name=task_name,
                task_type=task_type,
                handler=handler,
                schedule=schedule,
                schedule_time=schedule_time
            )
            
            task.calculate_next_run()
            self.tasks[task_id] = task
            
            logger.info(f"📋 Registered task: {task_name} (next run: {task.next_run})")
            
            return task
        
        except Exception as e:
            logger.error(f"❌ Error registering task: {e}")
            raise
    
    async def check_and_execute(self) -> List[Dict]:
        """
        Check all tasks and execute those ready to run
        
        Returns:
            List of execution results
        """
        results = []
        
        for task_id, task in self.tasks.items():
            try:
                if task.is_ready_to_run():
                    logger.info(f"⏰ Task ready: {task.task_name}")
                    result = await task.execute()
                    results.append(result)
                    self.execution_history.append(result)
            
            except Exception as e:
                logger.error(f"❌ Error checking task {task_id}: {e}")
        
        return results
    
    async def execute_task_immediately(self, task_id: str) -> Dict:
        """
        Execute a specific task immediately (override schedule)
        
        Args:
            task_id: ID of task to execute
            
        Returns:
            Execution result
        """
        if task_id not in self.tasks:
            return {
                "status": "error",
                "error": f"Task not found: {task_id}"
            }
        
        task = self.tasks[task_id]
        result = await task.execute()
        self.execution_history.append(result)
        
        return result
    
    def enable_task(self, task_id: str) -> Dict:
        """Enable a task"""
        if task_id not in self.tasks:
            return {"status": "error", "error": f"Task not found: {task_id}"}
        
        self.tasks[task_id].enabled = True
        logger.info(f"✅ Enabled task: {self.tasks[task_id].task_name}")
        
        return {"status": "enabled", "task_id": task_id}
    
    def disable_task(self, task_id: str) -> Dict:
        """Disable a task"""
        if task_id not in self.tasks:
            return {"status": "error", "error": f"Task not found: {task_id}"}
        
        self.tasks[task_id].enabled = False
        logger.info(f"⏸️ Disabled task: {self.tasks[task_id].task_name}")
        
        return {"status": "disabled", "task_id": task_id}
    
    def get_task_status(self, task_id: str) -> Optional[Dict]:
        """Get status of a specific task"""
        if task_id not in self.tasks:
            return None
        
        return self.tasks[task_id].to_dict()
    
    def get_all_tasks(self) -> List[Dict]:
        """Get all tasks"""
        return [task.to_dict() for task in self.tasks.values()]
    
    def get_task_by_type(self, task_type: str) -> List[Dict]:
        """Get all tasks of a specific type"""
        return [
            task.to_dict()
            for task in self.tasks.values()
            if task.task_type == task_type
        ]
    
    def get_execution_history(self, limit: int = 20) -> List[Dict]:
        """Get execution history"""
        return self.execution_history[-limit:]
    
    def get_statistics(self) -> Dict:
        """Get scheduler statistics"""
        total_tasks = len(self.tasks)
        enabled_tasks = sum(1 for t in self.tasks.values() if t.enabled)
        total_executions = sum(t.execution_count for t in self.tasks.values())
        total_failures = sum(t.failure_count for t in self.tasks.values())
        
        return {
            "total_tasks": total_tasks,
            "enabled_tasks": enabled_tasks,
            "disabled_tasks": total_tasks - enabled_tasks,
            "total_executions": total_executions,
            "total_failures": total_failures,
            "success_rate": (total_executions - total_failures) / max(total_executions, 1),
            "execution_history_count": len(self.execution_history)
        }
    
    async def start_background_scheduler(self, check_interval: int = 60):
        """
        Start background scheduler loop
        
        Args:
            check_interval: Seconds between checks
        """
        self.is_running = True
        logger.info(f"🔄 Starting background scheduler (check every {check_interval}s)")
        
        try:
            while self.is_running:
                await self.check_and_execute()
                await asyncio.sleep(check_interval)
        except asyncio.CancelledError:
            logger.info("🛑 Background scheduler stopped")
            self.is_running = False
        except Exception as e:
            logger.error(f"❌ Background scheduler error: {e}")
            self.is_running = False
    
    def stop_background_scheduler(self):
        """Stop the background scheduler"""
        self.is_running = False
        logger.info("⏹️ Stopping background scheduler")


# Global scheduler instance
_scheduler: Optional[SchedulerService] = None


def get_scheduler() -> SchedulerService:
    """Get or create the global scheduler instance"""
    global _scheduler
    if _scheduler is None:
        _scheduler = SchedulerService()
    return _scheduler
