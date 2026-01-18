"""Core agent implementations for agentic AI workflow"""
import logging
import json
from typing import Dict, List, Optional, Any
from datetime import datetime
import asyncio

from app.services.llm_service import get_llm_service
from app.services.hybrid_retrieval_service import HybridRetriever

logger = logging.getLogger(__name__)


class QueryUnderstandingAgent:
    """
    First agent: Understands user queries and plans retrieval strategy
    """
    
    def __init__(self, nlp_pipeline):
        self.nlp_pipeline = nlp_pipeline
    
    def analyze_query(self, query: str) -> Dict[str, Any]:
        """
        Analyze query to extract entities, intent, and retrieval strategy
        
        Returns:
            Dictionary with analysis results
        """
        try:
            # Extract entities
            entities = self.nlp_pipeline.ner.extract_entities(query)
            
            # Determine query intent
            intent = self._determine_intent(query)
            
            # Plan retrieval strategy
            strategy = self._plan_retrieval_strategy(query, intent)
            
            return {
                "original_query": query,
                "entities": entities,
                "intent": intent,
                "retrieval_strategy": strategy,
                "should_search_web": strategy.get("search_web", False),
                "should_search_internal": strategy.get("search_internal", True),
                "filters": strategy.get("filters", {})
            }
        except Exception as e:
            logger.error(f"Query understanding error: {e}")
            return {
                "original_query": query,
                "entities": {},
                "intent": "unknown",
                "retrieval_strategy": {"search_internal": True}
            }
    
    def _determine_intent(self, query: str) -> str:
        """Determine query intent"""
        query_lower = query.lower()
        
        intents = {
            "summary": ["summarize", "summary", "brief", "overview"],
            "comparison": ["compare", "versus", "vs", "difference"],
            "forecast": ["forecast", "predict", "expect", "will"],
            "analysis": ["analyze", "analysis", "why", "how"],
            "search": ["find", "search", "which", "what"],
            "report": ["report", "memo", "presentation"],
        }
        
        for intent, keywords in intents.items():
            if any(kw in query_lower for kw in keywords):
                return intent
        
        return "search"
    
    def _plan_retrieval_strategy(self, query: str, intent: str) -> Dict:
        """Plan how to retrieve information"""
        strategy = {
            "search_internal": True,
            "search_web": False,
            "top_k": 10,
            "filters": {}
        }
        
        # Adjust based on intent
        if intent in ["forecast", "report"]:
            strategy["top_k"] = 15  # More documents for comprehensive analysis
        elif intent == "comparison":
            strategy["top_k"] = 20  # Multiple items to compare
        
        # Detect if web search needed
        if any(word in query.lower() for word in ["latest", "recent", "today", "news"]):
            strategy["search_web"] = True
        
        return strategy


class RetrieverAgent:
    """
    Second agent: Retrieves relevant documents using HYBRID retrieval
    (Dense + Sparse + RRF Fusion)
    """
    
    def __init__(self, embedding_pipeline, vector_db_service):
        self.embedding_pipeline = embedding_pipeline
        self.vector_db_service = vector_db_service
        self.hybrid_retriever = HybridRetriever()
    
    async def retrieve(self, query: str, strategy: Dict) -> Dict:
        """
        Retrieve relevant documents using HYBRID retrieval
        
        Args:
            query: User query
            strategy: Retrieval strategy from QueryUnderstandingAgent
            
        Returns:
            Dictionary with retrieved documents (hybrid search results)
        """
        try:
            logger.info(f"🔄 RetrieverAgent: Hybrid retrieval for '{query[:50]}...'")
            
            # Embed query
            query_embedding = self.embedding_pipeline.embed_text(query)
            
            # Extract filters from strategy
            filters = strategy.get("filters", {})
            top_k = strategy.get("top_k", 10)
            
            # Weights for dense/sparse combination
            weights = {
                "dense": 0.5,  # Vector semantic similarity
                "sparse": 0.5  # Keyword matching
            }
            
            # Perform HYBRID search with RRF fusion
            hybrid_results = await self.hybrid_retriever.hybrid_search(
                query=query,
                query_embedding=query_embedding,
                top_k=top_k,
                weights=weights,
                filters=filters if filters else None
            )
            
            # Extract results
            results = hybrid_results.get("results", [])
            
            # Search web if needed
            web_results = []
            if strategy.get("search_web", False):
                web_results = await self._search_web(query)
            
            # Combine all results
            all_results = results + web_results
            
            logger.info(f"✅ Hybrid retrieval: {len(results)} hybrid + {len(web_results)} web")
            
            return {
                "query": query,
                "hybrid_results": results,
                "web_results": web_results,
                "total_results": len(all_results),
                "search_stats": hybrid_results.get("search_stats", {}),
                "sources": [r.get("source_url", "unknown") for r in results],
                "retrieval_method": "HYBRID_RRF"
            }
        except Exception as e:
            logger.error(f"❌ Retrieval error: {e}")
            return {
                "query": query,
                "hybrid_results": [],
                "web_results": [],
                "total_results": 0,
                "error": str(e),
                "retrieval_method": "FAILED"
            }
    
    async def _search_web(self, query: str) -> List[Dict]:
        """Search web (placeholder - would integrate real API)"""
        logger.info(f"🌐 Web search requested for: {query}")
        # In production, would call actual web search API
        return []


class TimeSeriesAgent:
    """
    Agent for time series analysis and forecasting
    Uses real market data and advanced forecasting (Prophet, ARIMA, TFT)
    """
    
    def __init__(self, forecaster):
        self.forecaster = forecaster
        from app.services.real_market_data_service import get_market_data_service
        from app.services.tft_forecasting import get_tft_service
        self.market_data_service = get_market_data_service()
        self.tft_service = get_tft_service()
    
    async def analyze(self, query: str, entities: Dict) -> Optional[Dict]:
        """
        Analyze time series if relevant to query
        Uses real market data and multiple forecasting methods
        
        Args:
            query: User query
            entities: Extracted entities with ticker
            
        Returns:
            Time series analysis with real data and forecasts
        """
        # Check if query involves financial time series
        if not self._is_timeseries_query(query, entities):
            return None
        
        try:
            # Get entity (company/ticker)
            tickers = entities.get("ticker", [])
            if not tickers:
                return None
            
            ticker = tickers[0]
            logger.info(f"📊 TimeSeriesAgent analyzing {ticker}")
            
            # ===== FETCH REAL MARKET DATA =====
            market_data = await self.market_data_service.get_stock_data(ticker, days=365)
            if not market_data or 'prices' not in market_data:
                logger.warning(f"⚠️ Failed to get market data for {ticker}")
                return None
            
            prices = market_data['prices']
            dates = market_data['dates']
            source = market_data.get('source', 'Unknown')
            
            logger.info(f"✅ Got {len(prices)} days of {source} for {ticker}")
            
            # ===== TREND ANALYSIS =====
            trend_analysis = self._analyze_trend(prices, dates)
            
            # ===== MULTIPLE FORECASTS =====
            forecasts = {}
            
            # 1. TFT Forecast (Advanced)
            if self.tft_service.enabled:
                tft_forecast = await self.tft_service.forecast(prices, forecast_days=30)
                forecasts['tft'] = tft_forecast
                logger.info(f"✅ TFT forecast generated")
            
            # 2. Prophet Forecast
            try:
                df = self.forecaster.prepare_data(prices)
                prophet_forecast = self.forecaster.forecast_prophet(df, periods=30)
                if 'error' not in prophet_forecast:
                    forecasts['prophet'] = prophet_forecast
                    logger.info(f"✅ Prophet forecast generated")
            except Exception as e:
                logger.warning(f"⚠️ Prophet forecast failed: {e}")
            
            # 3. ARIMA Forecast
            try:
                df = self.forecaster.prepare_data(prices)
                arima_forecast = self.forecaster.forecast_arima(df, periods=30)
                if 'error' not in arima_forecast:
                    forecasts['arima'] = arima_forecast
                    logger.info(f"✅ ARIMA forecast generated")
            except Exception as e:
                logger.warning(f"⚠️ ARIMA forecast failed: {e}")
            
            # Use TFT as primary forecast, fallback to others
            primary_forecast = forecasts.get('tft', forecasts.get('prophet', forecasts.get('arima', {})))
            
            return {
                "ticker": ticker,
                "data_source": source,
                "trend_analysis": trend_analysis,
                "forecast": primary_forecast,
                "all_forecasts": forecasts,
                "chart_data": {
                    "historical_dates": dates[-90:],  # Last 90 days
                    "historical_prices": prices[-90:],
                    "forecast_dates": primary_forecast.get('forecast_dates', []),
                    "forecast_values": primary_forecast.get('forecast_values', []),
                    "forecast_method": primary_forecast.get('method', 'Unknown'),
                    "confidence_interval": {
                        "lower": primary_forecast.get('lower_bound', []),
                        "upper": primary_forecast.get('upper_bound', [])
                    }
                },
                "forecast_metadata": {
                    "methods_available": list(forecasts.keys()),
                    "data_points": len(prices),
                    "confidence_level": primary_forecast.get('confidence', 0.9)
                }
            }
        except Exception as e:
            logger.error(f"❌ Time series analysis error: {e}")
            return None
    
    def _analyze_trend(self, prices: List[float], dates: List[str]) -> Dict:
        """
        Comprehensive trend analysis
        """
        try:
            import numpy as np
            prices_array = np.array(prices)
            
            # Current metrics
            current_price = prices_array[-1]
            high_52w = np.max(prices_array[-252:] if len(prices_array) >= 252 else prices_array)
            low_52w = np.min(prices_array[-252:] if len(prices_array) >= 252 else prices_array)
            
            # Returns
            returns_1d = (prices_array[-1] - prices_array[-2]) / prices_array[-2] if len(prices_array) > 1 else 0
            returns_1m = (prices_array[-1] - prices_array[-22]) / prices_array[-22] if len(prices_array) > 22 else returns_1d
            returns_3m = (prices_array[-1] - prices_array[-66]) / prices_array[-66] if len(prices_array) > 66 else returns_1m
            returns_1y = (prices_array[-1] - prices_array[0]) / prices_array[0]
            
            # Volatility (annualized)
            daily_returns = np.diff(prices_array) / prices_array[:-1]
            volatility = np.std(daily_returns) * np.sqrt(252)
            
            # Trend direction
            ma_short = np.mean(prices_array[-20:])
            ma_long = np.mean(prices_array[-60:])
            trend_direction = "Uptrend" if ma_short > ma_long else "Downtrend"
            
            # Momentum (RSI-like)
            gains = np.sum(np.maximum(daily_returns, 0))
            losses = np.sum(np.maximum(-daily_returns, 0))
            momentum = (gains / losses) if losses > 0 else 0
            
            return {
                'current_price': float(current_price),
                'high_52w': float(high_52w),
                'low_52w': float(low_52w),
                'price_range_52w': float(high_52w - low_52w),
                'returns': {
                    '1d': float(returns_1d),
                    '1m': float(returns_1m),
                    '3m': float(returns_3m),
                    '1y': float(returns_1y)
                },
                'volatility_annualized': float(volatility),
                'trend_direction': trend_direction,
                'momentum': float(momentum),
                'moving_avg_20': float(ma_short),
                'moving_avg_60': float(ma_long)
            }
        except Exception as e:
            logger.error(f"Trend analysis error: {e}")
            return {}
    
    def _is_timeseries_query(self, query: str, entities: Dict) -> bool:
        """Check if query involves time series analysis"""
        timeseries_keywords = [
            "price", "forecast", "trend", "volatility", "performance",
            "historical", "stock", "market", "technical"
        ]
        
        query_lower = query.lower()
        has_keyword = any(kw in query_lower for kw in timeseries_keywords)
        has_ticker = bool(entities.get("ticker"))
        
        return has_keyword and has_ticker


class AnswerAgent:
    """
    Core agent: Synthesizes context and generates answer
    """
    
    def __init__(self, embedding_pipeline=None):
        self.embedding_pipeline = embedding_pipeline
    
    async def generate_answer(self, query: str, context: Dict) -> Dict:
        """
        Generate answer from context
        
        Args:
            query: User query
            context: Dictionary with retrieved documents, time series data, etc.
            
        Returns:
            Generated answer with citations
        """
        try:
            # Extract components from context
            documents = context.get("internal_results", [])
            timeseries_data = context.get("timeseries", {})
            
            # Generate answer (in production, would call LLM like GPT-4)
            answer_text = self._generate_answer_text(query, documents, timeseries_data)
            
            # Create citations
            citations = self._create_citations(documents)
            
            # Calculate confidence
            confidence = self._calculate_confidence(documents, timeseries_data)
            
            return {
                "query": query,
                "answer": answer_text,
                "citations": citations,
                "confidence": confidence,
                "sources": [d.get("metadata", {}) for d in documents[:5]],
                "includes_timeseries": bool(timeseries_data)
            }
        except Exception as e:
            logger.error(f"Answer generation error: {e}")
            return {
                "query": query,
                "answer": f"Error generating answer: {str(e)}",
                "citations": [],
                "confidence": 0.0
            }
    
    def _generate_answer_text(self, query: str, documents: List[Dict], 
                             timeseries_data: Dict) -> str:
        """Generate answer text using LLM service"""
        try:
            llm_service = get_llm_service()
            
            # ... existing code ...
            # Even without documents, let LLM try to answer from its knowledge
            
            # Build context from documents if available
            context_parts = []
            if documents:
                for i, doc in enumerate(documents[:3], 1):
                    content = doc.get("content", "")[:300]
                    source = doc.get("metadata", {}).get("source", "Unknown")
                    context_parts.append(f"[Source {i} - {source}]: {content}")
                context_text = "\n\n".join(context_parts)
            else:
                context_text = "(No documents retrieved - using knowledge base)"
            
            # Add time series info if available
            if timeseries_data:
                ts_info = timeseries_data.get("trend_analysis", {})
                context_text += f"\n\nTime Series Analysis:\n"
                context_text += f"Current Price: ${ts_info.get('current_price', 'N/A')}\n"
                context_text += f"Trend: {ts_info.get('trend_direction', 'N/A')}\n"
                context_text += f"52-Week High: ${ts_info.get('high_52w', 'N/A')}"
            
            # Generate answer using LLM
            prompt = f"""Based on the following information, provide a comprehensive answer to the question.

Question: {query}

Context:
{context_text}

Provide a detailed, well-structured answer with key insights. Be specific and reference the sources where applicable."""
            
            answer = llm_service.generate(prompt, temperature=0.7, max_tokens=1500)
            logger.info(f"✅ Answer generated using {llm_service.get_provider_info()['provider']}")
            return answer
            
        except Exception as e:
            logger.error(f"❌ LLM generation error: {e}")
            # Fallback to simple answer
            answer_parts = []
            answer_parts.append(f"Based on the retrieved documents:\n")
            for i, doc in enumerate(documents[:3], 1):
                content = doc.get("content", "")[:200]
                answer_parts.append(f"{i}. {content}...")
            return "\n".join(answer_parts)
    
    def _create_citations(self, documents: List[Dict]) -> List[Dict]:
        """Create citations for retrieved documents"""
        citations = []
        for i, doc in enumerate(documents[:5], 1):
            metadata = doc.get("metadata", {})
            citations.append({
                "index": i,
                "source": metadata.get("source", "Unknown"),
                "date": metadata.get("date", ""),
                "document_id": doc.get("id", ""),
                "relevance": 1 - doc.get("distance", 0.5)
            })
        return citations
    
    def _calculate_confidence(self, documents: List[Dict], 
                             timeseries_data: Dict) -> float:
        """Calculate answer confidence"""
        confidence = 0.5  # Base confidence
        
        # Boost based on number of sources
        confidence += min(len(documents) * 0.05, 0.3)
        
        # Boost if has time series analysis
        if timeseries_data:
            confidence += 0.1
        
        # Use document similarity scores
        if documents:
            avg_similarity = 1 - sum(d.get("distance", 0.5) for d in documents) / len(documents)
            confidence = (confidence * 0.6) + (avg_similarity * 0.4)
        
        return min(confidence, 0.95)


class ValidationAgent:
    """
    Validation agent: Checks answers for hallucinations and validates against sources
    """
    
    async def validate_answer(self, answer: str, context: Dict) -> Dict:
        """
        Validate answer against retrieved context
        
        Args:
            answer: Generated answer
            context: Retrieved context and sources
            
        Returns:
            Validation result
        """
        try:
            documents = context.get("internal_results", [])
            
            # Check if answer is supported by sources (simplified)
            validation_result = {
                "is_valid": True,
                "hallucination_score": 0.0,  # 0 = no hallucination, 1 = full hallucination
                "issues": [],
                "recommendations": []
            }
            
            # Check for length reasonableness
            answer_words = len(answer.split())
            if answer_words > 1000:
                validation_result["issues"].append("Answer is unusually long")
            
            # Check if sources support answer
            if not documents:
                validation_result["is_valid"] = False
                validation_result["hallucination_score"] = 0.8
                validation_result["recommendations"].append("Retrieve more documents before answering")
            
            return validation_result
        except Exception as e:
            logger.error(f"Validation error: {e}")
            return {
                "is_valid": False,
                "hallucination_score": 0.5,
                "error": str(e)
            }


class ReportWriterAgent:
    """
    Specialized agent: Generates structured reports and investment memos
    """
    
    async def write_report(self, query: str, context: Dict, report_type: str = "memo") -> Dict:
        """
        Generate a structured report
        
        Args:
            query: User query
            context: Analysis context
            report_type: Type of report ("memo", "summary", "analysis")
            
        Returns:
            Generated report
        """
        try:
            if report_type == "memo":
                return self._generate_investment_memo(query, context)
            elif report_type == "summary":
                return self._generate_summary(query, context)
            else:
                return self._generate_analysis(query, context)
        except Exception as e:
            logger.error(f"Report generation error: {e}")
            return {"error": str(e)}
    
    def _generate_investment_memo(self, query: str, context: Dict) -> Dict:
        """Generate investment memo"""
        return {
            "type": "investment_memo",
            "title": f"Investment Analysis: {query}",
            "date": datetime.now().isoformat(),
            "sections": {
                "executive_summary": "Summary of findings",
                "key_findings": ["Finding 1", "Finding 2", "Finding 3"],
                "risks": ["Risk 1", "Risk 2"],
                "catalysts": ["Catalyst 1", "Catalyst 2"],
                "recommendation": "BUY/HOLD/SELL",
                "confidence": 0.85
            }
        }
    
    def _generate_summary(self, query: str, context: Dict) -> Dict:
        """Generate summary report"""
        return {
            "type": "summary",
            "title": f"Summary: {query}",
            "content": "Concise summary of findings",
            "key_points": ["Point 1", "Point 2", "Point 3"]
        }
    
    def _generate_analysis(self, query: str, context: Dict) -> Dict:
        """Generate detailed analysis"""
        return {
            "type": "analysis",
            "title": f"Analysis: {query}",
            "sections": {
                "context": "Background information",
                "analysis": "Detailed analysis",
                "implications": "Implications and recommendations"
            }
        }


# Agent orchestrator
class AgentOrchestrator:
    """Orchestrates the multi-agent workflow"""
    
    def __init__(self, agents: Dict):
        self.agents = agents
        self.workflow_history = []
    
    async def execute_workflow(self, query: str) -> Dict:
        """
        Execute complete agentic workflow
        
        Flow:
        1. Query Understanding Agent -> plan
        2. Retriever Agent -> find documents
        3. Time Series Agent -> analyze if relevant
        4. Answer Agent -> generate answer
        5. Validation Agent -> validate
        6. Report Writer Agent -> create report if needed
        """
        try:
            logger.info(f"🚀 Starting agentic workflow for: {query}")
            
            # Step 1: Understand query
            query_analysis = self.agents["query"].analyze_query(query)
            
            # Step 2: Retrieve documents
            retrieval_result = await self.agents["retriever"].retrieve(
                query,
                query_analysis["retrieval_strategy"]
            )
            
            # Step 3: Time series analysis (if relevant)
            timeseries_result = await self.agents["timeseries"].analyze(
                query,
                query_analysis["entities"]
            )
            
            # Step 4: Generate answer
            context = {
                **retrieval_result,
                "timeseries": timeseries_result or {}
            }
            answer_result = await self.agents["answer"].generate_answer(query, context)
            
            # Step 5: Validate
            validation_result = await self.agents["validation"].validate_answer(
                answer_result["answer"],
                context
            )
            
            # Combine results
            final_result = {
                "query": query,
                "analysis": query_analysis,
                "retrieval": retrieval_result,
                "timeseries": timeseries_result,
                "answer": answer_result["answer"],
                "citations": answer_result["citations"],
                "confidence": answer_result["confidence"],
                "validation": validation_result,
                "workflow_status": "completed"
            }
            
            logger.info("✅ Agentic workflow completed")
            return final_result
            
        except Exception as e:
            logger.error(f"Workflow error: {e}")
            return {
                "query": query,
                "error": str(e),
                "workflow_status": "failed"
            }
