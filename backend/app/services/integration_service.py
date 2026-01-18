"""Complete System Integration - Links all components with scheduled automation"""
import logging
from typing import Dict, List, Optional
from datetime import datetime
import asyncio

from app.services.scheduler_service import get_scheduler
from app.services.web_crawler_service import get_web_crawler
from app.services.model_retraining_service import get_retraining_service
from app.services.feedback_learning_pipeline import get_feedback_learning_pipeline

logger = logging.getLogger(__name__)


class SystemIntegrationManager:
    """
    Manages all scheduled tasks and system automation:
    - Scheduled web crawling (hourly/daily)
    - Model retraining (weekly)
    - Feedback aggregation (daily)
    - Document ingestion (continuous)
    """
    
    def __init__(self):
        self.scheduler = get_scheduler()
        self.web_crawler = get_web_crawler()
        self.retraining_service = get_retraining_service()
        self.feedback_pipeline = get_feedback_learning_pipeline()
        self.initialized = False
        logger.info("✅ SystemIntegrationManager initialized")
    
    async def initialize_automation(self):
        """Initialize all scheduled tasks on startup"""
        if self.initialized:
            logger.info("⚠️ Automation already initialized")
            return
        
        logger.info("🚀 Initializing system automation tasks...")
        
        # Register crawling tasks
        await self._register_crawling_tasks()
        
        # Register retraining tasks
        await self._register_retraining_tasks()
        
        # Register feedback aggregation tasks
        await self._register_feedback_tasks()
        
        self.initialized = True
        logger.info("✅ All automation tasks registered")
        
        # Note: Background scheduler loop can be started separately if needed
        # await self.scheduler.start_background_scheduler()
        # For now, tasks are registered and can be triggered manually or via API
    
    async def _register_crawling_tasks(self):
        """Register web crawling tasks"""
        logger.info("📝 Registering crawling tasks...")
        
        # Task 1: Hourly financial news crawl
        async def hourly_news_crawl():
            logger.info("🕷️ Executing hourly financial news crawl...")
            try:
                result = await self.web_crawler.crawl_source(
                    source_name="financial_news",
                    topics=["stocks", "markets", "earnings"],
                    max_documents=10
                )
                logger.info(f"✅ News crawl: {result.get('documents_found', 0)} articles found")
                return result
            except Exception as e:
                logger.error(f"❌ News crawl failed: {e}")
                return {"status": "failed", "error": str(e)}
        
        self.scheduler.register_task(
            task_id="hourly_news_crawl",
            task_name="Hourly Financial News Crawl",
            task_type="crawl",
            handler=hourly_news_crawl,
            schedule="hourly"
        )
        logger.info("✅ Registered: Hourly News Crawl")
        
        # Task 2: Daily market data crawl
        async def daily_market_crawl():
            logger.info("📈 Executing daily market data crawl...")
            try:
                result = await self.web_crawler.crawl_source(
                    source_name="market_data",
                    topics=["indices", "stocks", "commodities"],
                    max_documents=20
                )
                logger.info(f"✅ Market crawl: {result.get('documents_found', 0)} data points")
                return result
            except Exception as e:
                logger.error(f"❌ Market crawl failed: {e}")
                return {"status": "failed", "error": str(e)}
        
        self.scheduler.register_task(
            task_id="daily_market_crawl",
            task_name="Daily Market Data Crawl",
            task_type="crawl",
            handler=daily_market_crawl,
            schedule="daily",
            schedule_time="09:30"  # Market open
        )
        logger.info("✅ Registered: Daily Market Crawl")
        
        # Task 3: Weekly earnings reports crawl
        async def weekly_earnings_crawl():
            logger.info("📊 Executing weekly earnings reports crawl...")
            try:
                result = await self.web_crawler.crawl_source(
                    source_name="earnings_reports",
                    topics=["earnings", "results", "guidance"],
                    max_documents=30
                )
                logger.info(f"✅ Earnings crawl: {result.get('documents_found', 0)} reports")
                return result
            except Exception as e:
                logger.error(f"❌ Earnings crawl failed: {e}")
                return {"status": "failed", "error": str(e)}
        
        self.scheduler.register_task(
            task_id="weekly_earnings_crawl",
            task_name="Weekly Earnings Reports Crawl",
            task_type="crawl",
            handler=weekly_earnings_crawl,
            schedule="weekly",
            schedule_time="10:00"  # Monday 10 AM
        )
        logger.info("✅ Registered: Weekly Earnings Crawl")
    
    async def _register_retraining_tasks(self):
        """Register model retraining tasks"""
        logger.info("🤖 Registering retraining tasks...")
        
        # Task 1: Weekly document relevance model retraining
        async def weekly_relevance_retraining():
            logger.info("🎯 Executing weekly relevance scorer retraining...")
            try:
                result = await self.retraining_service.check_and_retrain_model(
                    model_name="document_relevance_scorer",
                    min_feedback_samples=30
                )
                logger.info(f"✅ Relevance retraining: {result.get('status')}")
                return result
            except Exception as e:
                logger.error(f"❌ Relevance retraining failed: {e}")
                return {"status": "failed", "error": str(e)}
        
        self.scheduler.register_task(
            task_id="weekly_relevance_retrain",
            task_name="Weekly Relevance Scorer Retraining",
            task_type="retrain",
            handler=weekly_relevance_retraining,
            schedule="weekly",
            schedule_time="02:00"  # 2 AM Monday
        )
        logger.info("✅ Registered: Weekly Relevance Retraining")
        
        # Task 2: Weekly source reliability model retraining
        async def weekly_source_retraining():
            logger.info("📊 Executing weekly source reliability retraining...")
            try:
                result = await self.retraining_service.check_and_retrain_model(
                    model_name="source_reliability_ranker",
                    min_feedback_samples=20
                )
                logger.info(f"✅ Source retraining: {result.get('status')}")
                return result
            except Exception as e:
                logger.error(f"❌ Source retraining failed: {e}")
                return {"status": "failed", "error": str(e)}
        
        self.scheduler.register_task(
            task_id="weekly_source_retrain",
            task_name="Weekly Source Reliability Retraining",
            task_type="retrain",
            handler=weekly_source_retraining,
            schedule="weekly",
            schedule_time="03:00"  # 3 AM Monday
        )
        logger.info("✅ Registered: Weekly Source Retraining")
        
        # Task 3: Weekly topic modeling retraining
        async def weekly_topic_retraining():
            logger.info("🏷️ Executing weekly topic modeling retraining...")
            try:
                result = await self.retraining_service.check_and_retrain_model(
                    model_name="topic_model",
                    min_feedback_samples=50
                )
                logger.info(f"✅ Topic retraining: {result.get('status')}")
                return result
            except Exception as e:
                logger.error(f"❌ Topic retraining failed: {e}")
                return {"status": "failed", "error": str(e)}
        
        self.scheduler.register_task(
            task_id="weekly_topic_retrain",
            task_name="Weekly Topic Modeling Retraining",
            task_type="retrain",
            handler=weekly_topic_retraining,
            schedule="weekly",
            schedule_time="04:00"  # 4 AM Monday
        )
        logger.info("✅ Registered: Weekly Topic Retraining")
    
    async def _register_feedback_tasks(self):
        """Register feedback aggregation tasks"""
        logger.info("📝 Registering feedback tasks...")
        
        # Task 1: Daily feedback aggregation
        async def daily_feedback_aggregation():
            logger.info("📊 Executing daily feedback aggregation...")
            try:
                result = self.feedback_pipeline.feedback_aggregator.aggregate_feedback(time_window_days=1)
                feedback_count = result.get("total_samples", 0) if isinstance(result, dict) else 0
                logger.info(f"✅ Feedback aggregation: {feedback_count} items processed")
                return {"status": "success", "feedback_count": feedback_count, "details": result}
            except Exception as e:
                logger.error(f"❌ Feedback aggregation failed: {e}")
                return {"status": "failed", "error": str(e)}
        
        self.scheduler.register_task(
            task_id="daily_feedback_agg",
            task_name="Daily Feedback Aggregation",
            task_type="feedback",
            handler=daily_feedback_aggregation,
            schedule="daily",
            schedule_time="23:00"  # 11 PM daily
        )
        logger.info("✅ Registered: Daily Feedback Aggregation")
    
    async def get_automation_status(self) -> Dict:
        """Get status of all scheduled tasks"""
        tasks_status = []
        for task_id, task in self.scheduler.tasks.items():
            tasks_status.append({
                "task_id": task_id,
                "task_name": task.task_name,
                "task_type": task.task_type,
                "schedule": task.schedule,
                "enabled": task.enabled,
                "status": task.status.value,
                "last_run": task.last_run.isoformat() if task.last_run else None,
                "next_run": task.next_run.isoformat() if task.next_run else None,
                "execution_count": task.execution_count,
                "failure_count": task.failure_count
            })
        
        return {
            "total_tasks": len(tasks_status),
            "initialized": self.initialized,
            "scheduler_running": self.scheduler.is_running,
            "tasks": tasks_status,
            "last_check": datetime.now().isoformat()
        }
    
    async def trigger_task_manually(self, task_id: str) -> Dict:
        """Manually trigger a scheduled task"""
        if task_id not in self.scheduler.tasks:
            return {"status": "error", "message": f"Task {task_id} not found"}
        
        task = self.scheduler.tasks[task_id]
        logger.info(f"🔄 Manually triggering task: {task.task_name}")
        
        result = await task.execute()
        logger.info(f"✅ Task execution complete: {result.get('status')}")
        
        return result


# Singleton instance
_integration_manager: Optional[SystemIntegrationManager] = None


def get_integration_manager() -> SystemIntegrationManager:
    """Get or create integration manager"""
    global _integration_manager
    if _integration_manager is None:
        _integration_manager = SystemIntegrationManager()
    return _integration_manager
