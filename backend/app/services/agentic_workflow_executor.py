"""Integrated Agentic Workflow with LangGraph - Complete orchestration"""
import logging
import asyncio
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum
from datetime import datetime

logger = logging.getLogger(__name__)


class WorkflowStage(str, Enum):
    """Workflow execution stages"""
    QUERY_UNDERSTANDING = "query_understanding"
    RETRIEVER_TIMESERIES = "retriever_timeseries"  # Parallel
    ANSWER_GENERATION = "answer_generation"
    VALIDATION = "validation"
    CORRECTION_LOOP = "correction_loop"
    REPORT_WRITER = "report_writer"


@dataclass
class WorkflowState:
    """Central state object passed through workflow"""
    # Input
    query: str
    session_id: str
    
    # Query Understanding
    query_analysis: Optional[Dict] = None
    
    # Document Retrieval
    retrieval_result: Optional[Dict] = None
    timeseries_result: Optional[Dict] = None
    
    # Answer Generation
    answer_result: Optional[Dict] = None
    
    # Validation
    validation_result: Optional[Dict] = None
    hallucination_score: float = 0.0
    validation_status: str = "pending"
    
    # Correction Loop
    correction_attempts: int = 0
    max_corrections: int = 3
    needs_correction: bool = False
    correction_queries: List[str] = None
    
    # Report
    report: Optional[Dict] = None
    
    # Metadata
    execution_path: List[str] = None
    execution_times: Dict[str, float] = None
    
    def __post_init__(self):
        if self.correction_queries is None:
            self.correction_queries = []
        if self.execution_path is None:
            self.execution_path = []
        if self.execution_times is None:
            self.execution_times = {}


class AgenticWorkflowExecutor:
    """
    Integrated agentic workflow with LangGraph execution,
    parallel retrieval, and correction loops
    """
    
    def __init__(self, agents: Dict, services: Dict):
        """
        Initialize executor with agents and services
        
        Args:
            agents: Dict with keys: query, retriever, timeseries, answer, validation, report
            services: Dict with keys: validation_loop_manager, hallucination_detector, etc.
        """
        self.agents = agents
        self.services = services
        self.workflow_id = None
        logger.info("✅ AgenticWorkflowExecutor initialized")
    
    async def execute_workflow(self, query: str, session_id: str, 
                              require_approval: bool = False,
                              include_report: bool = False,
                              auto_fetch_documents: bool = False) -> WorkflowState:
        """
        Execute complete agentic workflow with LangGraph coordination
        
        Flow:
        1. Query Understanding
        2. Parallel: Retriever + TimeSeries
        3. Answer Generation
        4. Validation
        5. [Loop back to 2 if invalid]
        6. Report Writing (if requested)
        """
        import time
        workflow_start = time.time()
        
        try:
            logger.info(f"🚀 Starting agentic workflow for: {query[:60]}...")
            
            # Initialize state
            state = WorkflowState(
                query=query,
                session_id=session_id,
                correction_queries=[]
            )
            
            # ===== STAGE 1: QUERY UNDERSTANDING =====
            logger.info("🔍 Stage 1: Query Understanding")
            stage_start = time.time()
            
            state.query_analysis = await self.agents["query"].analyze_query(query)
            state.execution_path.append(WorkflowStage.QUERY_UNDERSTANDING.value)
            state.execution_times[WorkflowStage.QUERY_UNDERSTANDING.value] = time.time() - stage_start
            
            # ===== STAGE 2: PARALLEL RETRIEVER + TIMESERIES =====
            logger.info("⚡ Stage 2: Parallel Retriever + TimeSeries (Conditional Routing)")
            stage_start = time.time()
            
            # Create parallel tasks
            retriever_task = self.agents["retriever"].retrieve(
                query,
                state.query_analysis.get("retrieval_strategy", {})
            )
            
            timeseries_task = self.agents["timeseries"].analyze(
                query,
                state.query_analysis.get("entities", {})
            )
            
            # Execute in parallel using asyncio.gather
            retriever_result, timeseries_result = await asyncio.gather(
                retriever_task,
                timeseries_task,
                return_exceptions=True
            )
            
            # Handle results
            state.retrieval_result = retriever_result if isinstance(retriever_result, dict) else {}
            state.timeseries_result = timeseries_result if isinstance(timeseries_result, dict) else None
            
            state.execution_path.append(WorkflowStage.RETRIEVER_TIMESERIES.value)
            state.execution_times[WorkflowStage.RETRIEVER_TIMESERIES.value] = time.time() - stage_start
            
            logger.info(f"✅ Parallel execution: Retrieval in {state.execution_times[WorkflowStage.RETRIEVER_TIMESERIES.value]:.2f}s")
            
            # ===== STAGE 3: ANSWER GENERATION =====
            logger.info("💡 Stage 3: Answer Generation")
            stage_start = time.time()
            
            context = {
                **state.retrieval_result,
                "timeseries": state.timeseries_result or {},
            }
            
            state.answer_result = await self.agents["answer"].generate_answer(query, context)
            state.execution_path.append(WorkflowStage.ANSWER_GENERATION.value)
            state.execution_times[WorkflowStage.ANSWER_GENERATION.value] = time.time() - stage_start
            
            # ===== STAGE 4+5: VALIDATION WITH CORRECTION LOOP =====
            max_validation_loops = 3
            validation_loop_count = 0
            
            while validation_loop_count < max_validation_loops:
                validation_loop_count += 1
                logger.info(f"✔️ Stage 4: Validation (Attempt {validation_loop_count}/{max_validation_loops})")
                stage_start = time.time()
                
                # Validate answer
                state.validation_result = await self.agents["validation"].validate_answer(
                    state.answer_result.get("answer", ""),
                    context
                )
                
                state.hallucination_score = state.validation_result.get("hallucination_score", 0.0)
                
                state.execution_path.append(WorkflowStage.VALIDATION.value)
                state.execution_times[f"{WorkflowStage.VALIDATION.value}_{validation_loop_count}"] = time.time() - stage_start
                
                logger.info(f"🔬 Hallucination score: {state.hallucination_score:.2%}")
                
                # Decision: Is answer valid?
                if state.hallucination_score < 0.5:
                    logger.info("✅ Validation passed - answer is valid")
                    state.validation_status = "passed"
                    state.needs_correction = False
                    break
                else:
                    logger.warning(f"⚠️ Validation failed - hallucination score too high")
                    state.validation_status = "failed"
                    state.needs_correction = True
                    state.correction_attempts = validation_loop_count
                    
                    # Check if we should retry
                    if validation_loop_count < max_validation_loops:
                        logger.info("🔄 Stage 5: Correction Loop - Re-retrieving with specific queries")
                        stage_start = time.time()
                        
                        # Generate correction queries
                        correction_queries = await self._generate_correction_queries(
                            state.query_analysis,
                            state.validation_result
                        )
                        state.correction_queries.extend(correction_queries)
                        
                        # Re-retrieve with correction queries
                        for corr_query in correction_queries[:2]:  # Limit to 2 corrections
                            logger.info(f"🔍 Correction retrieval: {corr_query[:50]}...")
                            
                            corr_result = await self.agents["retriever"].retrieve(
                                corr_query,
                                state.query_analysis.get("retrieval_strategy", {})
                            )
                            
                            # Merge results
                            if isinstance(corr_result, dict):
                                state.retrieval_result["hybrid_results"].extend(
                                    corr_result.get("hybrid_results", [])
                                )
                        
                        state.execution_path.append(WorkflowStage.CORRECTION_LOOP.value)
                        state.execution_times[f"{WorkflowStage.CORRECTION_LOOP.value}_{validation_loop_count}"] = time.time() - stage_start
                        
                        # Re-generate answer with improved context
                        logger.info("💡 Re-generating answer with improved context...")
                        context["hybrid_results"] = state.retrieval_result.get("hybrid_results", [])
                        
                        state.answer_result = await self.agents["answer"].generate_answer(query, context)
                        state.execution_path.append(WorkflowStage.ANSWER_GENERATION.value)
                    else:
                        logger.error("❌ Max validation attempts reached")
                        state.validation_status = "failed_max_attempts"
                        break
            
            # ===== STAGE 6: REPORT GENERATION =====
            if include_report:
                logger.info("📄 Stage 6: Report Writing")
                stage_start = time.time()
                
                state.report = await self.agents["report"].generate_report(
                    query=query,
                    analysis=state.query_analysis,
                    retrieval_result=state.retrieval_result,
                    timeseries_result=state.timeseries_result,
                    answer=state.answer_result.get("answer", ""),
                    validation_result=state.validation_result
                )
                
                state.execution_path.append(WorkflowStage.REPORT_WRITER.value)
                state.execution_times[WorkflowStage.REPORT_WRITER.value] = time.time() - stage_start
            
            logger.info(f"✅ Workflow completed in {time.time() - workflow_start:.2f}s")
            logger.info(f"📊 Execution path: {' → '.join(state.execution_path)}")
            
            return state
        
        except Exception as e:
            logger.error(f"❌ Workflow execution error: {e}")
            raise
    
    async def _generate_correction_queries(self, query_analysis: Dict, 
                                           validation_result: Dict) -> List[str]:
        """
        Generate specific queries for correction loop
        
        Args:
            query_analysis: Original query analysis
            validation_result: Validation results with issues
            
        Returns:
            List of specific queries for correction
        """
        try:
            queries = []
            issues = validation_result.get("issues", [])
            
            # Generate queries based on unsupported claims
            unsupported_claims = validation_result.get("unsupported_claims", [])
            
            for claim in unsupported_claims[:2]:
                specific_query = f"Evidence for: {claim}"
                queries.append(specific_query)
                logger.info(f"📍 Correction query: {specific_query}")
            
            # Generate queries based on missing information
            if not queries and "missing_info" in validation_result:
                missing = validation_result.get("missing_info", "")
                queries.append(f"Details about: {missing}")
            
            return queries
        
        except Exception as e:
            logger.error(f"Correction query generation error: {e}")
            return []


# Global executor instance
_executor: Optional[AgenticWorkflowExecutor] = None


def get_agentic_executor() -> AgenticWorkflowExecutor:
    """Get or create executor singleton"""
    global _executor
    if _executor is None:
        logger.warning("⚠️ Executor not initialized - will be set by query router")
    return _executor


def initialize_executor(agents: Dict, services: Dict) -> AgenticWorkflowExecutor:
    """Initialize executor with agents and services"""
    global _executor
    _executor = AgenticWorkflowExecutor(agents, services)
    return _executor
