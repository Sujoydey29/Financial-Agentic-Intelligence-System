"""Main FastAPI application for Agentic RAG Investment Workbench"""
import logging
import warnings
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
import time

from app.config import get_settings
from app.routers.auth import router as auth_router
from app.routers.query import router as query_router
from app.routers.documents import router as documents_router
from app.routers.feedback import router as feedback_router
from app.routers.analytics import router as analytics_router
from app.routers.generative_apps import router as generative_apps_router
from app.routers.settings import router as settings_router
from app.startup import startup_checks

# Import ml_components with error handling
try:
    from app.routers.ml_components import router as ml_components_router
except Exception as e:
    print(f"ERROR: Failed to import ml_components router: {e}")
    import traceback
    traceback.print_exc()
    ml_components_router = None

# Suppress bcrypt version warning from passlib
warnings.filterwarnings('ignore', category=UserWarning, message='.*bcrypt.*')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress passlib warnings
logging.getLogger('passlib').setLevel(logging.ERROR)

# Get settings
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for app startup/shutdown"""
    # Startup
    logger.info("🚀 Starting Agentic RAG Investment Workbench...")
    logger.info(f"📍 API Server: http://localhost:8000")
    logger.info(f"📚 Docs: http://localhost:8000/docs")
    logger.info("✅ Using in-memory authentication (no database required)")
    
    # Run system validation checks
    try:
        startup_checks()
    except Exception as e:
        logger.error(f"⚠️ Startup checks error: {e}")
    
    # Initialize system automation
    try:
        from app.services.integration_service import get_integration_manager
        integration_manager = get_integration_manager()
        await integration_manager.initialize_automation()
        logger.info("✅ System automation initialized")
    except Exception as e:
        logger.error(f"⚠️ Automation initialization error: {e}")
    
    yield
    
    # Shutdown
    logger.info("🛑 Shutting down Agentic RAG Investment Workbench...")


# Create FastAPI app
app = FastAPI(
    title=settings.API_TITLE,
    description="AI-powered financial research and analysis platform with RAG and multi-agent architecture",
    version=settings.API_VERSION,
    lifespan=lifespan,
)

# Logging middleware
class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start_time = time.time()
        
        # Log the incoming request
        logger.info(f"📨 {request.method} {request.url.path}")
        
        try:
            response = await call_next(request)
            process_time = time.time() - start_time
            
            # Log the response
            logger.info(f"📤 {request.method} {request.url.path} -> {response.status_code} ({process_time:.3f}s)")
            
            return response
        except Exception as e:
            process_time = time.time() - start_time
            logger.error(f"❌ {request.method} {request.url.path} -> Error: {str(e)} ({process_time:.3f}s)")
            raise

app.add_middleware(LoggingMiddleware)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Include routers
app.include_router(auth_router, prefix="/api/auth", tags=["Authentication"])
app.include_router(query_router, prefix="/api/query", tags=["Query"])
app.include_router(documents_router, prefix="/api/documents", tags=["Documents"])
app.include_router(feedback_router, prefix="/api/feedback", tags=["Feedback"])
if ml_components_router:
    app.include_router(ml_components_router, prefix="/api/ml", tags=["ML Components"])
    print("✅ ML Components router included")
else:
    print("❌ ML Components router NOT included - import failed")
app.include_router(generative_apps_router, prefix="/api", tags=["Generative AI"])
app.include_router(analytics_router, tags=["Analytics"])
app.include_router(settings_router, tags=["Settings"])


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Welcome to Agentic RAG Investment Workbench",
        "version": settings.API_VERSION,
        "docs": "http://localhost:8000/docs",
        "status": "running",
    }


# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint with embedding model status"""
    from app.pipelines.embedding_pipeline import get_embedding_pipeline
    
    embedding_pipeline = get_embedding_pipeline()
    is_semantic = embedding_pipeline.model is not None
    
    return {
        "status": "healthy",
        "service": "Agentic RAG Investment Workbench",
        "version": settings.API_VERSION,
        "embedding_model": {
            "model_name": embedding_pipeline.model_name,
            "model_type": "semantic" if is_semantic else "hash-based (fallback)",
            "embedding_dimension": embedding_pipeline.embedding_dimension,
            "quality": "High - Optimal RAG" if is_semantic else "Low - Degraded RAG"
        },
        "rag_quality": "OPTIMAL" if is_semantic else "DEGRADED"
    }


@app.get("/api/status")
async def system_status():
    """Get system status"""
    return {
        "status": "running",
        "services": {
            "auth": "online",
            "api_server": "running",
        },
        "mode": "in-memory"
    }


@app.get("/api/ml/status")
async def get_ml_status():
    """Get ML components status"""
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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
