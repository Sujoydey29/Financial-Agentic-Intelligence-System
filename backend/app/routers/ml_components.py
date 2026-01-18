"""ML Components router - API endpoints for document relevance, source ranking, topic modeling, and feedback learning"""
import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict
import asyncio

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ml", tags=["ML Components"])


# ==================== COMPREHENSIVE ML STATUS ====================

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


# Heavy dependencies imported lazily inside functions to avoid module load delays


class RelevanceTrainingRequest(BaseModel):
    """Request to train relevance scorer"""
    training_data: List[Dict]
    force_retrain: bool = False


class RelevanceScoreRequest(BaseModel):
    """Request to score documents for relevance"""
    query: str
    documents: List[Dict]
    similarity_scores: List[float]


class SourceFeedbackRequest(BaseModel):
    """Request to provide feedback on source reliability"""
    source: str
    rating: float
    is_accurate: bool
    metadata: Optional[Dict] = None


class TopicTrainingRequest(BaseModel):
    """Request to train topic model"""
    documents: List[Dict]


class FeedbackRequest(BaseModel):
    """Request to add feedback for learning"""
    query: str
    answer: str
    rating: int
    is_accurate: bool
    comments: Optional[str] = None
    correct_answer: Optional[str] = None


class RettrainingRequest(BaseModel):
    """Request to start retraining"""
    model_name: str
    time_window_days: int = 7


# ==================== RELEVANCE SCORING ====================

@router.post("/relevance/train")
async def train_relevance_scorer(request: RelevanceTrainingRequest):
    """
    Train document relevance scorer on real feedback data
    
    Features extracted:
    - Semantic similarity
    - Keyword overlap
    - Document length
    - Entity overlap
    - Recency
    - Source reliability
    - Entity type diversity
    - Readability
    - Quote density
    - Author authority
    """
    from app.ml_models.document_relevance_trainer import get_relevance_trainer
    
    try:
        relevance_trainer = get_relevance_trainer()
        
        logger.info(f"🔄 Training relevance scorer with {len(request.training_data)} samples...")
        
        result = relevance_trainer.train(request.training_data)
        
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result.get("message"))
        
        logger.info(f"✅ Relevance scorer trained: {result}")
        
        return {
            "status": "success",
            "training_result": result,
            "model_info": relevance_trainer.get_training_info()
        }
    except Exception as e:
        logger.error(f"❌ Training error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/relevance/score")
async def score_documents_relevance(request: RelevanceScoreRequest):
    """
    Score documents for relevance to a query using trained ML model
    
    Returns ranked documents with relevance scores (0-1)
    """
    from app.ml_models.document_relevance_trainer import get_relevance_trainer
    
    try:
        relevance_trainer = get_relevance_trainer()
        
        scores = relevance_trainer.score(
            query=request.query,
            documents=request.documents,
            similarity_scores=request.similarity_scores
        )
        
        # Rank documents by score
        ranked = list(zip(request.documents, scores))
        ranked.sort(key=lambda x: x[1], reverse=True)
        
        logger.info(f"📊 Scored {len(request.documents)} documents, avg score: {sum(scores)/len(scores):.3f}")
        
        return {
            "status": "success",
            "query": request.query,
            "ranked_documents": [
                {
                    "document": doc,
                    "relevance_score": float(score),
                    "ranking": idx + 1
                }
                for idx, (doc, score) in enumerate(ranked)
            ],
            "model_status": "trained" if relevance_trainer.is_trained else "not_trained"
        }
    except Exception as e:
        logger.error(f"❌ Scoring error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/relevance/info")
async def get_relevance_info():
    """Get relevance scorer training information"""
    from app.ml_models.document_relevance_trainer import get_relevance_trainer
    
    try:
        relevance_trainer = get_relevance_trainer()
        return {
            "status": "success",
            "relevance_scorer": relevance_trainer.get_training_info()
        }
    except Exception as e:
        logger.error(f"❌ Error getting info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== SOURCE RELIABILITY ====================

@router.post("/source-reliability/feedback")
async def provide_source_feedback(request: SourceFeedbackRequest):
    """
    Provide feedback on source reliability to update the trained model
    
    Uses exponential moving average to update source performance metrics
    """
    from app.ml_models.source_reliability_model import get_source_reliability_model
    
    try:
        source_model = get_source_reliability_model()
        
        logger.info(f"📝 Processing feedback for {request.source}: rating={request.rating}, accurate={request.is_accurate}")
        
        # Update source performance
        source_model.update_source_performance(
            source=request.source,
            rating=request.rating,
            is_accurate=request.is_accurate
        )
        
        # Get updated source info
        source_info = source_model.get_source_info(request.source)
        
        return {
            "status": "success",
            "source": request.source,
            "updated_info": source_info
        }
    except Exception as e:
        logger.error(f"❌ Feedback error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/source-reliability/rank")
async def rank_sources(documents: List[Dict]):
    """
    Rank documents by source reliability
    
    Uses hierarchical model with:
    - Government & regulatory (1.0)
    - Official reports (0.95)
    - Institutional (0.90)
    - Brokerage research (0.85)
    - Financial news (0.70)
    - Articles (0.60)
    - Social media (0.30)
    """
    from app.ml_models.source_reliability_model import get_source_reliability_model
    
    try:
        source_model = get_source_reliability_model()
        
        ranked = source_model.rank_documents_by_source(documents)
        
        return {
            "status": "success",
            "ranked_documents": [
                {
                    "document": doc,
                    "source_reliability_score": float(score),
                    "source_category": category,
                    "ranking": idx + 1
                }
                for idx, (doc, score, category) in enumerate(ranked)
            ]
        }
    except Exception as e:
        logger.error(f"❌ Ranking error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/source-reliability/report")
async def get_source_reliability_report():
    """Get source reliability report with accuracy breakdown by tier"""
    try:
        source_model = get_source_reliability_model()
        report = source_model.get_reliability_report()
        
        return {
            "status": "success",
            "report": report
        }
    except Exception as e:
        logger.error(f"❌ Error getting report: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/source-reliability/info/{source}")
async def get_source_info(source: str):
    """Get detailed information about a specific source"""
    try:
        source_model = get_source_reliability_model()
        info = source_model.get_source_info(source)
        
        return {
            "status": "success",
            "source_info": info
        }
    except Exception as e:
        logger.error(f"❌ Error getting source info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== TOPIC MODELING ====================

@router.post("/topic-modeling/train")
async def train_topic_model(request: TopicTrainingRequest):
    """
    Train topic model on document collection
    
    Combines:
    - Latent Dirichlet Allocation (LDA) for statistical topics
    - BERTopic-like semantic clustering
    - Financial domain keywords
    """
    from app.services.topic_modeling_service import get_topic_modeling_service
    
    try:
        topic_service = get_topic_modeling_service()
        
        logger.info(f"🔄 Training topic model with {len(request.documents)} documents...")
        
        result = await asyncio.to_thread(topic_service.train, request.documents)
        
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result.get("message"))
        
        logger.info(f"✅ Topic model trained: {result}")
        
        return {
            "status": "success",
            "training_result": result
        }
    except Exception as e:
        logger.error(f"❌ Training error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/topic-modeling/overview")
async def get_knowledge_base_overview():
    """
    Get knowledge base overview with:
    - Topic distribution
    - Top keywords per topic
    - Document count per topic
    - Topic coherence scores
    """
    from app.services.topic_modeling_service import get_topic_modeling_service
    
    try:
        topic_service = get_topic_modeling_service()
        overview = topic_service.get_knowledge_base_overview()
        
        return {
            "status": "success",
            "overview": overview
        }
    except Exception as e:
        logger.error(f"❌ Error getting overview: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/topic-modeling/trending")
async def get_trending_topics():
    """Get trending topics in knowledge base"""
    from app.services.topic_modeling_service import get_topic_modeling_service
    
    try:
        topic_service = get_topic_modeling_service()
        trending = topic_service.get_trending_topics(time_window_days=30)
        
        return {
            "status": "success",
            "trending_topics": trending
        }
    except Exception as e:
        logger.error(f"❌ Error getting trending: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/topic-modeling/similar/{doc_id}")
async def find_similar_documents(doc_id: int, top_k: int = 5):
    """Find documents similar to a given document based on topics"""
    from app.services.topic_modeling_service import get_topic_modeling_service
    
    try:
        topic_service = get_topic_modeling_service()
        similar = topic_service.find_similar_documents(doc_id, top_k=top_k)
        
        return {
            "status": "success",
            "query_document_id": doc_id,
            "similar_documents": [
                {"document_id": doc_id, "similarity_score": float(score)}
                for doc_id, score in similar
            ]
        }
    except Exception as e:
        logger.error(f"❌ Error finding similar: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== FEEDBACK LEARNING ====================

@router.post("/feedback/add")
async def add_feedback_for_learning(request: FeedbackRequest):
    """
    Add user feedback for model retraining
    
    Accumulates feedback that triggers weekly retraining
    """
    from app.services.feedback_learning_pipeline import get_feedback_learning_pipeline
    
    try:
        pipeline = get_feedback_learning_pipeline()
        
        feedback = pipeline.feedback_aggregator.add_feedback(
            query=request.query,
            answer=request.answer,
            rating=request.rating,
            is_accurate=request.is_accurate,
            comments=request.comments,
            correct_answer=request.correct_answer
        )
        
        # Check if retraining should be scheduled
        eligibility_checks = {}
        for model_name in ["relevance_scorer", "source_ranker", "answer_generation"]:
            eligibility = pipeline.check_retraining_eligibility(model_name)
            eligibility_checks[model_name] = eligibility
        
        logger.info(f"✅ Feedback recorded: {feedback['id']}")
        
        return {
            "status": "success",
            "feedback_id": feedback["id"],
            "timestamp": feedback["timestamp"],
            "retraining_eligibility": eligibility_checks
        }
    except Exception as e:
        logger.error(f"❌ Feedback error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/feedback/aggregated")
async def get_aggregated_feedback(days: int = 7):
    """Get aggregated feedback for specified time window"""
    from app.services.feedback_learning_pipeline import get_feedback_learning_pipeline
    
    try:
        pipeline = get_feedback_learning_pipeline()
        
        aggregated = pipeline.feedback_aggregator.aggregate_feedback(time_window_days=days)
        
        return {
            "status": "success",
            "aggregated_feedback": aggregated
        }
    except Exception as e:
        logger.error(f"❌ Error getting feedback: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/retraining/check")
async def check_retraining_eligibility(model_name: str):
    """Check if model is eligible for retraining"""
    from app.services.feedback_learning_pipeline import get_feedback_learning_pipeline
    
    try:
        pipeline = get_feedback_learning_pipeline()
        
        eligibility = pipeline.check_retraining_eligibility(model_name)
        
        return {
            "status": "success",
            "eligibility": eligibility
        }
    except Exception as e:
        logger.error(f"❌ Error checking eligibility: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/retraining/start")
async def start_model_retraining(request: RettrainingRequest):
    """
    Start model retraining with versioning
    
    Creates new model version and automatically deploys if metrics are better
    """
    from app.services.feedback_learning_pipeline import get_feedback_learning_pipeline
    
    try:
        pipeline = get_feedback_learning_pipeline()
        
        logger.info(f"🔄 Starting retraining for {request.model_name}...")
        
        # Get aggregated feedback
        aggregated = pipeline.feedback_aggregator.aggregate_feedback(
            time_window_days=request.time_window_days
        )
        
        if aggregated.get("status") == "insufficient_feedback":
            raise HTTPException(
                status_code=400,
                detail=f"Insufficient feedback: {aggregated['samples']} samples"
            )
        
        # Start retraining
        result = await pipeline.start_retraining(request.model_name, aggregated)
        
        if result.get("status") == "error":
            raise HTTPException(status_code=500, detail=result.get("message"))
        
        logger.info(f"✅ Retraining completed: {result}")
        
        return {
            "status": "success",
            "retraining_result": result,
            "versions": pipeline.get_model_versions(request.model_name),
            "current": pipeline.get_current_version(request.model_name)
        }
    except Exception as e:
        logger.error(f"❌ Retraining error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/retraining/history")
async def get_retraining_history(limit: int = 10):
    """Get retraining execution history"""
    try:
        pipeline = get_feedback_learning_pipeline()
        
        history = pipeline.get_retraining_history(limit=limit)
        
        return {
            "status": "success",
            "history": history,
            "count": len(history)
        }
    except Exception as e:
        logger.error(f"❌ Error getting history: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/retraining/statistics")
async def get_pipeline_statistics():
    """Get feedback learning pipeline statistics"""
    try:
        pipeline = get_feedback_learning_pipeline()
        
        stats = pipeline.get_statistics()
        
        return {
            "status": "success",
            "statistics": stats
        }
    except Exception as e:
        logger.error(f"❌ Error getting statistics: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/retraining/versions/{model_name}")
async def get_model_versions(model_name: str):
    """Get all versions of a model with their metrics"""
    try:
        pipeline = get_feedback_learning_pipeline()
        
        versions = pipeline.get_model_versions(model_name)
        current = pipeline.get_current_version(model_name)
        
        return {
            "status": "success",
            "model_name": model_name,
            "versions": versions,
            "current_version": current,
            "version_count": len(versions)
        }
    except Exception as e:
        logger.error(f"❌ Error getting versions: {e}")

