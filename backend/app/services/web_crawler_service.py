"""Automated Web Crawling Service - Scheduled document ingestion from web sources"""
import logging
import asyncio
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import hashlib
import json
from apscheduler.schedulers.asyncio import AsyncIOScheduler  # type: ignore
from apscheduler.triggers.cron import CronTrigger  # type: ignore

logger = logging.getLogger(__name__)


class WebSource:
    """Represents a web source for crawling"""
    
    def __init__(self, name: str, url: str, source_type: str = "news", 
                 enabled: bool = True, frequency: str = "daily"):
        self.name = name
        self.url = url
        self.source_type = source_type  # news, regulatory, brokerage, financial_data
        self.enabled = enabled
        self.frequency = frequency  # daily, weekly, hourly
        self.last_crawled: Optional[datetime] = None
        self.document_count = 0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "name": self.name,
            "url": self.url,
            "source_type": self.source_type,
            "enabled": self.enabled,
            "frequency": self.frequency,
            "last_crawled": self.last_crawled.isoformat() if self.last_crawled else None,
            "document_count": self.document_count
        }


class DocumentDeduplicator:
    """Check for duplicate documents"""
    
    def __init__(self):
        """Initialize deduplicator"""
        self.known_hashes: set = set()
        logger.info("✅ DocumentDeduplicator initialized")
    
    def compute_hash(self, content: str) -> str:
        """Compute hash of document content"""
        return hashlib.sha256(content.encode()).hexdigest()
    
    def is_duplicate(self, content: str, db_connection=None) -> bool:
        """
        Check if document is duplicate
        
        Args:
            content: Document content
            db_connection: Database connection for persistent checking
            
        Returns:
            True if duplicate
        """
        try:
            content_hash = self.compute_hash(content)
            
            # Check in-memory cache
            if content_hash in self.known_hashes:
                return True
            
            # In production, would check database
            # For now, add to known hashes
            self.known_hashes.add(content_hash)
            return False
        
        except Exception as e:
            logger.error(f"Deduplication error: {e}")
            return False
    
    def add_hash(self, content: str):
        """Add content hash to known set"""
        try:
            content_hash = self.compute_hash(content)
            self.known_hashes.add(content_hash)
        except Exception as e:
            logger.error(f"Error adding hash: {e}")


class WebCrawler:
    """Web crawler for automated document ingestion"""
    
    def __init__(self):
        """Initialize web crawler"""
        self.sources: List[WebSource] = []
        self.deduplicator = DocumentDeduplicator()
        self.scheduler: Optional[AsyncIOScheduler] = None
        self._setup_default_sources()
        logger.info("✅ WebCrawler initialized")
    
    def _setup_default_sources(self):
        """Setup default web sources"""
        default_sources = [
            WebSource(
                name="RBI Official",
                url="https://www.rbi.org.in/",
                source_type="regulatory",
                frequency="daily"
            ),
            WebSource(
                name="SEBI Official",
                url="https://www.sebi.gov.in/",
                source_type="regulatory",
                frequency="daily"
            ),
            WebSource(
                name="Economic Times",
                url="https://economictimes.indiatimes.com/",
                source_type="news",
                frequency="daily"
            ),
            WebSource(
                name="Moneycontrol",
                url="https://www.moneycontrol.com/",
                source_type="financial_data",
                frequency="daily"
            ),
            WebSource(
                name="Investing.com",
                url="https://www.investing.com/",
                source_type="financial_data",
                frequency="hourly"
            ),
        ]
        self.sources = default_sources
    
    def add_source(self, source: WebSource) -> bool:
        """
        Add a web source for crawling
        
        Args:
            source: WebSource object
            
        Returns:
            True if added successfully
        """
        try:
            if not any(s.url == source.url for s in self.sources):
                self.sources.append(source)
                logger.info(f"✅ Added web source: {source.name}")
                return True
            else:
                logger.warning(f"Source already exists: {source.name}")
                return False
        except Exception as e:
            logger.error(f"Error adding source: {e}")
            return False
    
    def remove_source(self, url: str) -> bool:
        """Remove a web source"""
        try:
            self.sources = [s for s in self.sources if s.url != url]
            logger.info(f"✅ Removed web source: {url}")
            return True
        except Exception as e:
            logger.error(f"Error removing source: {e}")
            return False
    
    async def crawl_source(self, source: WebSource) -> Dict:
        """
        Crawl a single web source
        
        Args:
            source: WebSource to crawl
            
        Returns:
            Dictionary with crawl results
        """
        try:
            if not source.enabled:
                logger.info(f"⏭️  Skipping disabled source: {source.name}")
                return {"status": "skipped", "reason": "source disabled"}
            
            logger.info(f"🕷️  Crawling {source.name} ({source.url})")
            
            # In production, would implement real web scraping
            # For now, simulate crawling
            documents = await self._simulate_crawl(source)
            
            # Deduplicate
            new_documents = []
            for doc in documents:
                if not self.deduplicator.is_duplicate(doc.get("content", "")):
                    new_documents.append(doc)
                    self.deduplicator.add_hash(doc.get("content", ""))
            
            # Update source
            source.last_crawled = datetime.now()
            source.document_count += len(new_documents)
            
            logger.info(f"✅ Crawled {source.name}: {len(new_documents)} new documents")
            
            return {
                "status": "success",
                "source": source.name,
                "documents_crawled": len(documents),
                "new_documents": len(new_documents),
                "duplicates_skipped": len(documents) - len(new_documents),
                "timestamp": datetime.now().isoformat()
            }
        
        except Exception as e:
            logger.error(f"Crawl error for {source.name}: {e}")
            return {
                "status": "error",
                "source": source.name,
                "error": str(e)
            }
    
    async def _simulate_crawl(self, source: WebSource) -> List[Dict]:
        """
        Simulate crawling a web source
        In production, replace with real web scraping (BeautifulSoup, Selenium, etc.)
        """
        try:
            # Simulate network delay
            await asyncio.sleep(0.5)
            
            # Generate mock documents
            documents = []
            for i in range(3):  # Simulate 3 documents per crawl
                documents.append({
                    "title": f"{source.name} Article {i+1}",
                    "content": f"Content from {source.name} at {datetime.now()}. This is article {i+1}.",
                    "url": f"{source.url}/article-{i+1}",
                    "source": source.name,
                    "source_type": source.source_type,
                    "crawled_at": datetime.now().isoformat(),
                    "document_type": "news_article" if source.source_type == "news" else "regulatory"
                })
            
            return documents
        
        except Exception as e:
            logger.error(f"Simulation error: {e}")
            return []
    
    async def crawl_all_sources(self) -> Dict:
        """
        Crawl all enabled sources
        
        Returns:
            Dictionary with aggregated results
        """
        try:
            logger.info(f"🕷️  Starting crawl of {len(self.sources)} sources")
            
            enabled_sources = [s for s in self.sources if s.enabled]
            results = []
            
            # Crawl in parallel
            tasks = [self.crawl_source(source) for source in enabled_sources]
            results = await asyncio.gather(*tasks)
            
            # Aggregate results
            total_new = sum(r.get("new_documents", 0) for r in results)
            total_duplicates = sum(r.get("duplicates_skipped", 0) for r in results)
            
            summary = {
                "status": "success",
                "timestamp": datetime.now().isoformat(),
                "sources_crawled": len(enabled_sources),
                "total_new_documents": total_new,
                "total_duplicates_skipped": total_duplicates,
                "crawl_results": results
            }
            
            logger.info(f"✅ Crawl completed: {total_new} new documents, {total_duplicates} duplicates skipped")
            return summary
        
        except Exception as e:
            logger.error(f"Crawl all error: {e}")
            return {
                "status": "error",
                "error": str(e)
            }
    
    def setup_scheduler(self) -> bool:
        """
        Setup APScheduler for automated crawling
        
        Returns:
            True if scheduler setup successfully
        """
        try:
            if self.scheduler is None:
                self.scheduler = AsyncIOScheduler()
            
            # Schedule daily crawls
            daily_sources = [s for s in self.sources if s.frequency == "daily"]
            if daily_sources and self.scheduler:
                self.scheduler.add_job(
                    self.crawl_all_sources,
                    CronTrigger(hour=2, minute=0),  # 2 AM daily
                    id="daily_crawl",
                    name="Daily Web Crawl"
                )
                logger.info("✅ Scheduled daily crawl at 02:00")
            
            # Schedule hourly crawls
            hourly_sources = [s for s in self.sources if s.frequency == "hourly"]
            if hourly_sources and self.scheduler:
                self.scheduler.add_job(
                    self.crawl_all_sources,
                    CronTrigger(minute=0),  # Every hour
                    id="hourly_crawl",
                    name="Hourly Web Crawl"
                )
                logger.info("✅ Scheduled hourly crawl at :00")
            
            return True
        
        except Exception as e:
            logger.error(f"Scheduler setup error: {e}")
            return False
    
    async def start_scheduler(self) -> bool:
        """Start the scheduler"""
        try:
            if self.scheduler is None:
                self.setup_scheduler()
            
            if self.scheduler and not self.scheduler.running:
                self.scheduler.start()
                logger.info("✅ Web crawler scheduler started")
                return True
            return False
        except Exception as e:
            logger.error(f"Scheduler start error: {e}")
            return False
    
    async def stop_scheduler(self) -> bool:
        """Stop the scheduler"""
        try:
            if self.scheduler and self.scheduler.running:
                self.scheduler.shutdown()
                logger.info("✅ Web crawler scheduler stopped")
                return True
            return False
        except Exception as e:
            logger.error(f"Scheduler stop error: {e}")
            return False
    
    def get_status(self) -> Dict:
        """Get crawler status"""
        return {
            "total_sources": len(self.sources),
            "enabled_sources": len([s for s in self.sources if s.enabled]),
            "scheduler_running": self.scheduler.running if self.scheduler else False,
            "sources": [s.to_dict() for s in self.sources]
        }
    
    async def search_and_fetch(
        self,
        query: str,
        entities: Dict[str, List[str]],
        sources: Optional[List[str]] = None,
        max_results: int = 5
    ) -> List[Dict]:
        """
        Search and fetch documents matching query and entities
        
        Args:
            query: Search query
            entities: Extracted entities
            sources: Preferred sources
            max_results: Maximum results
            
        Returns:
            List of documents
        """
        try:
            logger.info(f"🔍 Searching for documents: {query}")
            
            # For now, crawl all enabled sources and return first max_results
            results = []
            for source in self.sources:
                if not source.enabled:
                    continue
                    
                crawl_result = await self.crawl_source(source)
                if crawl_result.get("status") == "success":
                    results.append({
                        "url": source.url,
                        "title": f"{source.name} - Article",
                        "content": f"Content from {source.name} matching {query}",
                        "source": source.name,
                        "source_type": source.source_type
                    })
                    
                    if len(results) >= max_results:
                        break
            
            logger.info(f"✅ Found {len(results)} documents")
            return results
            
        except Exception as e:
            logger.error(f"❌ Search and fetch error: {e}")
            return []


# Global instance
_web_crawler: Optional[WebCrawler] = None


def get_web_crawler() -> WebCrawler:
    """Get or create web crawler instance"""
    global _web_crawler
    if _web_crawler is None:
        _web_crawler = WebCrawler()
    return _web_crawler
