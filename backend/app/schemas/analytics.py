"""
Analytics Response Schemas
Pydantic models for analytics API responses.
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class DashboardMetricsResponse(BaseModel):
    """Response model for dashboard metrics endpoint."""
    total_queries: int = Field(..., description="Total number of queries in period")
    success_rate: float = Field(..., description="Percentage of successful queries (0-100)")
    cache_hit_rate: float = Field(..., description="Percentage of cached responses (0-100)")
    avg_response_time_ms: float = Field(..., description="Average response time in milliseconds")
    avg_confidence: float = Field(..., description="Average confidence score (0-1)")
    trend: str = Field(..., description="Current trend: increasing, decreasing, or stable")
    period: Optional[str] = Field(None, description="Time period analyzed")
    
    class Config:
        schema_extra = {
            "example": {
                "total_queries": 1250,
                "success_rate": 98.5,
                "cache_hit_rate": 72.0,
                "avg_response_time_ms": 1200,
                "avg_confidence": 0.82,
                "trend": "increasing",
                "period": "week"
            }
        }


class QueryVolumeResponse(BaseModel):
    """Response model for query volume time series."""
    timestamps: List[str] = Field(..., description="Array of time labels")
    values: List[int] = Field(..., description="Array of query counts")
    total: int = Field(..., description="Total queries in period")
    average_per_period: float = Field(..., description="Average queries per period")
    max_per_period: int = Field(..., description="Maximum queries in single period")
    granularity: str = Field(..., description="Granularity: hourly, daily, or weekly")
    period_days: int = Field(..., description="Number of days analyzed")


class DocumentDistributionResponse(BaseModel):
    """Response model for document distribution analysis."""
    by_type: Dict[str, int] = Field(..., description="Distribution by document type")
    by_source: Dict[str, int] = Field(..., description="Distribution by document source")
    total_documents: int = Field(..., description="Total number of documents")
    total_chunks: int = Field(..., description="Total number of text chunks")
    average_chunks_per_doc: float = Field(..., description="Average chunks per document")


class ConfidenceDistributionResponse(BaseModel):
    """Response model for confidence score distribution."""
    bin_edges: List[float] = Field(..., description="Edges of confidence score bins")
    bin_centers: List[float] = Field(..., description="Center values of bins")
    counts: List[int] = Field(..., description="Count of queries in each bin")
    mean: float = Field(..., description="Mean confidence score")
    std: float = Field(..., description="Standard deviation of confidence scores")
    min: float = Field(..., description="Minimum confidence score")
    max: float = Field(..., description="Maximum confidence score")


class DetailedMetricsResponse(BaseModel):
    """Response model for detailed metrics breakdown."""
    total_queries: int
    total_sessions: int
    hallucination_rate: float = Field(..., description="Percentage of queries with hallucinations")
    avg_retrieval_quality: float = Field(..., description="Average retrieval score (0-1)")
    avg_validation_score: float = Field(..., description="Average validation score (0-1)")
    user_satisfaction: float = Field(..., description="Average user satisfaction rating")
    queries_with_feedback: int = Field(..., description="Number of queries with user feedback")
    error_rate: float = Field(..., description="Percentage of failed queries")
    period: Optional[str] = None


class TrendAnalysisResponse(BaseModel):
    """Response model for trend analysis."""
    metric: str = Field(..., description="Metric name being analyzed")
    current: float = Field(..., description="Current value")
    average: float = Field(..., description="Average value over period")
    min: float = Field(..., description="Minimum value")
    max: float = Field(..., description="Maximum value")
    trend_direction: str = Field(..., description="Direction: increasing, decreasing, or stable")
    change_percent: float = Field(..., description="Percentage change from start to end")
    days: int = Field(..., description="Number of days analyzed")
    data_points: int = Field(..., description="Number of data points analyzed")


class ForecastResponse(BaseModel):
    """Response model for forecast predictions."""
    method: str = Field(..., description="Forecasting method used")
    forecast: List[float] = Field(..., description="Forecasted values")
    confidence_interval_lower: Optional[List[float]] = Field(None, description="Lower confidence bounds")
    confidence_interval_upper: Optional[List[float]] = Field(None, description="Upper confidence bounds")
    periods: int = Field(..., description="Number of periods forecasted")


class PopularQuery(BaseModel):
    """Model for a popular query."""
    query: str
    count: int
    avg_confidence: Optional[float] = None
    avg_response_time: Optional[float] = None


class PopularQueriesResponse(BaseModel):
    """Response model for popular queries."""
    queries: List[PopularQuery]
    total: int = Field(..., description="Total number of popular queries returned")
    limit: int = Field(..., description="Limit parameter used")


class TopicDistributionResponse(BaseModel):
    """Response model for topic distribution."""
    topics: Dict[str, int] = Field(..., description="Topics and their mention counts")
    total_unique_topics: int = Field(..., description="Number of unique topics identified")
    total_mentions: int = Field(..., description="Total mentions across all queries")
