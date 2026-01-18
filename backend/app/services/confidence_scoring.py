"""Confidence Scoring Service - Aggregate signals to produce confidence metrics"""
import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ConfidenceSignals:
    """Container for all confidence scoring signals"""
    retrieval_score: float = 0.5  # Average similarity of retrieved chunks (0-1)
    validation_score: float = 0.5  # Proportion of supported claims (0-1)
    source_reliability: float = 0.7  # Avg reliability of source documents (0-1)
    context_coverage: float = 0.5  # How well context answers the query (0-1)
    num_sources: int = 1  # Number of source documents used
    query_ambiguity: float = 0.5  # How clear/unambiguous the query is (0-1)


class ConfidenceScoringService:
    """Service for computing and presenting confidence scores"""
    
    def __init__(self):
        """Initialize the service"""
        # Weights for combining signals
        self.weights = {
            "retrieval_score": 0.35,  # Increased - if documents are highly relevant, trust them
            "validation_score": 0.25,  # Decreased - hallucination detection is too strict
            "source_reliability": 0.20,
            "context_coverage": 0.20   # Increased
        }
        logger.info("✅ ConfidenceScoringService initialized")
    
    def compute_confidence(self, signals: ConfidenceSignals) -> Dict[str, Any]:
        """
        Compute overall confidence score from individual signals.
        
        Returns:
            {
                "score": 0.75,  # 0-1
                "percentage": 75,  # 0-100
                "level": "HIGH",  # HIGH, MEDIUM, LOW
                "label": "High Confidence",
                "color": "green",  # For UI
                "explanation": "Answer is well-supported by retrieved documents..."
            }
        """
        try:
            # CRITICAL CHECK 1: If retrieval is poor, answer is likely hallucinating
            # Use STRICT threshold: < 0.5 means question not well-matched to PDF
            if signals.retrieval_score < 0.5:
                # Poor retrieval = question not in source = hallucination
                total_score = 0.15  # Force VERY LOW confidence
                logger.info(f"⚠️ CRITICAL: Poor retrieval ({signals.retrieval_score:.2f}) - Strong hallucination signal")
            # CRITICAL CHECK 2: If validation shows hallucination, lower score significantly
            elif signals.validation_score < 0.15:
                # Very low validation + contradictions = likely hallucination
                total_score = 0.25  # Force LOW confidence
                logger.info(f"⚠️ WARNING: Very low validation ({signals.validation_score:.2f}) - Likely hallucination")
            elif signals.retrieval_score >= 0.85:
                # EXCELLENT retrieval = question IS in the PDF
                # Weighted average with higher emphasis on retrieval
                total_score = (
                    signals.retrieval_score * 0.45 +  # HIGH weight on retrieval
                    signals.validation_score * 0.20 +  # Lower weight on validation
                    signals.source_reliability * 0.15 +
                    signals.context_coverage * 0.20
                )
            else:
                # Medium retrieval - use standard weights
                total_score = (
                    signals.retrieval_score * self.weights["retrieval_score"] +
                    signals.validation_score * self.weights["validation_score"] +
                    signals.source_reliability * self.weights["source_reliability"] +
                    signals.context_coverage * self.weights["context_coverage"]
                )
            
            # Boost score if multiple sources are used
            if signals.num_sources > 1:
                source_boost = min(0.1, signals.num_sources * 0.05)
                total_score = min(1.0, total_score + source_boost)
            
            # Penalize if query is ambiguous
            total_score = total_score * (1 - signals.query_ambiguity * 0.15)
            
            # Clamp to 0-1 range
            total_score = max(0.0, min(1.0, total_score))
            
            # Determine confidence level
            if total_score >= 0.8:
                level = "HIGH"
                label = "High Confidence"
                color = "green"
                icon = "✅"
            elif total_score >= 0.6:
                level = "MEDIUM"
                label = "Medium Confidence"
                color = "yellow"
                icon = "⚠️"
            else:
                level = "LOW"
                label = "Low Confidence"
                color = "red"
                icon = "❌"
            
            # Generate explanation
            explanation = self._generate_explanation(signals, total_score, level)
            
            result = {
                "score": round(total_score, 3),
                "percentage": int(total_score * 100),
                "level": level,
                "label": label,
                "color": color,
                "icon": icon,
                "explanation": explanation,
                "signal_breakdown": {
                    "retrieval_score": round(signals.retrieval_score, 3),
                    "validation_score": round(signals.validation_score, 3),
                    "source_reliability": round(signals.source_reliability, 3),
                    "context_coverage": round(signals.context_coverage, 3),
                    "num_sources": signals.num_sources,
                    "query_ambiguity": round(signals.query_ambiguity, 3)
                }
            }
            
            logger.info(f"📊 Confidence Score: {result['label']} ({result['percentage']}%)")
            return result
        
        except Exception as e:
            logger.error(f"❌ Error computing confidence: {e}")
            return {
                "score": 0.5,
                "percentage": 50,
                "level": "MEDIUM",
                "label": "Medium Confidence",
                "color": "yellow",
                "explanation": "Unable to compute confidence score",
                "error": str(e)
            }
    
    def _generate_explanation(self, signals: ConfidenceSignals, score: float, level: str) -> str:
        """Generate a human-readable explanation of the confidence score"""
        try:
            parts = []
            
            # Retrieval quality
            if signals.retrieval_score > 0.8:
                parts.append("Retrieved documents are highly relevant")
            elif signals.retrieval_score > 0.6:
                parts.append("Retrieved documents are reasonably relevant")
            else:
                parts.append("Retrieved documents may have limited relevance")
            
            # Validation results
            if signals.validation_score > 0.8:
                parts.append("Most claims are directly supported by source documents")
            elif signals.validation_score > 0.6:
                parts.append("Many claims are supported, but some lack direct evidence")
            else:
                parts.append("Several claims are not directly supported by sources")
            
            # Source reliability
            if signals.source_reliability > 0.8:
                parts.append("Sources are highly reliable (e.g., regulatory filings)")
            elif signals.source_reliability > 0.6:
                parts.append("Sources are reasonably trustworthy")
            else:
                parts.append("Source reliability is uncertain")
            
            # Number of sources
            if signals.num_sources > 2:
                parts.append(f"Answer draws from {signals.num_sources} independent sources")
            elif signals.num_sources > 1:
                parts.append("Answer is supported by multiple sources")
            else:
                parts.append("Answer relies on a single source")
            
            # Query clarity
            if signals.query_ambiguity > 0.5:
                parts.append("The query was somewhat ambiguous, which may affect answer precision")
            
            explanation = ". ".join(parts) + "."
            return explanation
        
        except Exception as e:
            logger.warning(f"⚠️ Error generating explanation: {e}")
            return "Unable to generate confidence explanation"
    
    def compute_signals_from_rag_results(self, 
                                         retrieval_results: List[Dict[str, Any]],
                                         validation_results: Dict[str, Any],
                                         num_sources: int = 1) -> ConfidenceSignals:
        """
        Automatically compute confidence signals from RAG pipeline results.
        
        Args:
            retrieval_results: List of retrieved chunks with similarity scores
            validation_results: Output from hallucination detection
            num_sources: Number of unique source documents used
        
        Returns:
            ConfidenceSignals object
        """
        try:
            signals = ConfidenceSignals()
            
            # Retrieval Score: Average similarity of top results
            if retrieval_results:
                similarities = []
                for r in retrieval_results:
                    # pgvector <-> operator: returns 1 - dot_product
                    # For normalized vectors: range is [0, 2]
                    # 0 = identical, 2 = opposite
                    distance = r.get('distance', 1)
                    
                    # Convert distance to similarity [0, 1]
                    # similarity = 1 - (distance / 2)
                    similarity = max(0, 1 - (distance / 2))
                    similarities.append(min(1, similarity))
                
                signals.retrieval_score = sum(similarities) / len(similarities) if similarities else 0.5
                
                # CRITICAL: If retrieval quality is poor (< 0.7), the question is likely NOT in the PDF
                # This helps distinguish PDF-related vs non-PDF questions
                if signals.retrieval_score < 0.7:
                    # Poor retrieval = question NOT well-matched to PDF = likely hallucination
                    logger.info(f"⚠️  Poor retrieval quality ({signals.retrieval_score:.2f}) - Question may not be in source document")
            
            # Validation Score: From hallucination detection
            if validation_results:
                # If hallucinating, score should be much lower
                is_hallucinating = validation_results.get('is_hallucinating', False)
                supported_claims = validation_results.get('supported_claims', 0)
                total_claims = validation_results.get('total_claims', 1)
                contradicted = validation_results.get('contradicted_claims', 0)
                
                # Use the average confidence which weights partially_supported higher
                avg_confidence = sum([c.get('confidence', 0.2) for c in validation_results.get('detailed_results', [])])
                if validation_results.get('detailed_results'):
                    avg_confidence = avg_confidence / len(validation_results['detailed_results'])
                else:
                    avg_confidence = 0.5
                
                # BOOST SCORE: If no contradictions AND good validation, answer is likely valid
                # If there ARE contradictions OR low validation, it's likely hallucination
                if contradicted == 0 and avg_confidence >= 0.5:
                    # No contradictions + decent validation = trustworthy
                    signals.validation_score = min(1.0, 0.5 + (avg_confidence * 0.7))
                elif contradicted > 0:
                    # Has contradictions: heavily penalize
                    signals.validation_score = avg_confidence * 0.3
                else:
                    # No contradictions but low validation: moderate penalty
                    signals.validation_score = avg_confidence * 0.5
            
            # Source Reliability: Based on document types/sources
            signals.source_reliability = self._estimate_source_reliability(retrieval_results)
            
            # Context Coverage: How well context answers the query
            signals.context_coverage = self._estimate_context_coverage(retrieval_results)
            
            # Number of sources
            unique_sources = set()
            for result in retrieval_results:
                source_id = result.get('metadata', {}).get('filename', 'unknown')
                unique_sources.add(source_id)
            signals.num_sources = max(1, len(unique_sources))
            
            logger.info(f"📊 Computed signals: retrieval={signals.retrieval_score:.2f}, "
                       f"validation={signals.validation_score:.2f}, "
                       f"reliability={signals.source_reliability:.2f}, "
                       f"coverage={signals.context_coverage:.2f}, "
                       f"sources={signals.num_sources}")
            
            return signals
        
        except Exception as e:
            logger.error(f"❌ Error computing signals: {e}")
            return ConfidenceSignals()
    
    def _estimate_source_reliability(self, retrieval_results: List[Dict[str, Any]]) -> float:
        """Estimate reliability based on document source type"""
        try:
            if not retrieval_results:
                return 0.5
            
            reliability_scores = []
            
            for result in retrieval_results:
                metadata = result.get('metadata', {})
                doc_type = metadata.get('document_type', 'unknown').lower()
                filename = metadata.get('filename', 'unknown').lower()
                
                # Define reliability tiers
                if any(x in doc_type for x in ['regulatory', 'filing', 'sebi', 'rbi']):
                    score = 0.95  # Regulatory documents are most reliable
                elif any(x in doc_type for x in ['earnings', 'annual report', 'financial']):
                    score = 0.90  # Company financials
                elif any(x in doc_type for x in ['brokerage', 'research']):
                    score = 0.75  # Brokerage reports
                elif any(x in doc_type for x in ['news', 'article']):
                    score = 0.60  # News articles
                else:
                    score = 0.65  # Unknown
                
                reliability_scores.append(score)
            
            avg_score = sum(reliability_scores) / len(reliability_scores) if reliability_scores else 0.65
            return min(1.0, avg_score)
        
        except Exception as e:
            logger.warning(f"⚠️ Error estimating source reliability: {e}")
            return 0.65
    
    def _estimate_context_coverage(self, retrieval_results: List[Dict[str, Any]]) -> float:
        """Estimate how well the context covers the query"""
        try:
            if not retrieval_results:
                return 0.3
            
            # Heuristic 1: Number of results
            num_results = len(retrieval_results)
            coverage = min(0.7, num_results / 5 * 0.7)  # Max 0.7 from number
            
            # Heuristic 2: Relevance variance (if results are all very similar, likely good coverage)
            if num_results > 1:
                similarities = [r.get('similarity', 1 - r.get('distance', 0)) for r in retrieval_results]
                avg_similarity = sum(similarities) / len(similarities)
                if avg_similarity > 0.7:
                    coverage += 0.2
                elif avg_similarity > 0.5:
                    coverage += 0.1
            else:
                coverage += 0.15
            
            return min(1.0, coverage)
        
        except Exception as e:
            logger.warning(f"⚠️ Error estimating context coverage: {e}")
            return 0.5


# Global instance
_confidence_service: Optional[ConfidenceScoringService] = None


def get_confidence_scoring_service() -> ConfidenceScoringService:
    """Get or create the confidence scoring service"""
    global _confidence_service
    if _confidence_service is None:
        _confidence_service = ConfidenceScoringService()
    return _confidence_service
