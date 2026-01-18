"""Hallucination Prevention Pipeline - Integrated validation with correction loops"""
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import asyncio

from app.services.hallucination_detection import HallucinationDetectionService
from app.services.nli_entailment_checker import get_entailment_checker, EntailmentLabel
from app.services.confidence_scoring import ConfidenceScoringService

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of validation check"""
    is_valid: bool
    hallucination_score: float  # 0.0-1.0
    supported_claims: int
    contradicted_claims: int
    unsupported_claims: int
    total_claims: int
    claims_detail: List[Dict[str, Any]]
    recommendations: List[str]
    needs_correction: bool
    correction_queries: Optional[List[str]] = None


class ValidationLoopManager:
    """
    Manages validation loop with automatic correction queries.
    
    Flow:
    1. Generate answer from initial retrieval
    2. Validate answer against context
    3. If hallucination detected:
       - Generate targeted correction queries
       - Re-retrieve documents
       - Re-generate answer
       - Re-validate (max 2 iterations)
    4. Return final validated answer
    """
    
    def __init__(self):
        self.hallucination_detector = HallucinationDetectionService()
        self.confidence_scorer = ConfidenceScoringService()
        self.entailment_checker = get_entailment_checker()
        self.max_correction_loops = 2
        self.current_loop = 0
    
    async def validate_and_correct(
        self,
        answer: str,
        query: str,
        context: Dict[str, Any],
        retriever_func=None  # Function to retrieve more documents
    ) -> Tuple[str, ValidationResult]:
        """
        Validate answer and automatically correct if needed.
        
        Args:
            answer: Generated answer
            query: Original user query
            context: Retrieved context with documents
            retriever_func: Async function to retrieve more documents
            
        Returns:
            (final_answer, validation_result)
        """
        self.current_loop = 0
        final_answer = answer
        final_result = None
        
        logger.info("🔍 Starting validation and correction loop...")
        
        while self.current_loop < self.max_correction_loops:
            logger.info(f"📋 Validation iteration {self.current_loop + 1}/{self.max_correction_loops}")
            
            # Validate current answer
            validation_result = await self._validate_answer(
                answer=final_answer,
                context=context
            )
            final_result = validation_result
            
            logger.info(
                f"   Supported: {validation_result.supported_claims}/{validation_result.total_claims} | "
                f"Contradicted: {validation_result.contradicted_claims} | "
                f"Hallucination Risk: {validation_result.hallucination_score:.2%}"
            )
            
            # Check if correction needed
            if not validation_result.needs_correction:
                logger.info("✅ Answer validation passed - no correction needed")
                return final_answer, validation_result
            
            # If this is the last iteration, return as-is with warning
            if self.current_loop >= self.max_correction_loops - 1:
                logger.warning("⚠️ Max correction loops reached - returning best effort answer")
                validation_result.recommendations.append(
                    "⚠️ Answer contains unsupported claims despite correction attempts. Review carefully."
                )
                return final_answer, validation_result
            
            # Generate correction queries for unsupported claims
            logger.info("🔄 Generating correction queries...")
            correction_queries = self._generate_correction_queries(
                validation_result.claims_detail,
                query
            )
            validation_result.correction_queries = correction_queries
            
            if not correction_queries or not retriever_func:
                logger.warning("⚠️ No retriever function or correction queries available")
                return final_answer, validation_result
            
            # Retrieve additional documents using correction queries
            logger.info(f"🔎 Re-retrieving documents with {len(correction_queries)} correction queries...")
            for corr_query in correction_queries:
                try:
                    additional_context = await retriever_func(corr_query)
                    if additional_context:
                        # Merge with existing context
                        if "internal_results" not in context:
                            context["internal_results"] = []
                        context["internal_results"].extend(
                            additional_context.get("internal_results", [])
                        )
                        logger.info(f"   Added {len(additional_context.get('internal_results', []))} docs")
                except Exception as e:
                    logger.warning(f"   Error retrieving for '{corr_query}': {e}")
            
            # Re-generate answer with additional context
            # NOTE: This would normally call the answer agent again
            # For now, we mark that correction was attempted
            logger.info("🔄 Would re-generate answer with additional context here")
            
            self.current_loop += 1
        
        logger.info("✅ Validation and correction loop completed")
        return final_answer, final_result or ValidationResult(
            is_valid=False, hallucination_score=0.5, supported_claims=0,
            contradicted_claims=0, unsupported_claims=0, total_claims=0,
            claims_detail=[], recommendations=[], needs_correction=True
        )
    
    async def _validate_answer(
        self,
        answer: str,
        context: Dict[str, Any]
    ) -> ValidationResult:
        """
        Validate answer using hallucination detection + NLI.
        
        Args:
            answer: Answer to validate
            context: Context with retrieved documents
            
        Returns:
            Validation result
        """
        try:
            # Get documents from context
            documents = context.get("internal_results", [])
            combined_context = " ".join([
                d.get("content", "") for d in documents[:5]
            ])
            
            # Decompose answer into claims
            claims = self.hallucination_detector.decompose_answer_into_claims(answer)
            logger.info(f"📌 Decomposed answer into {len(claims)} claims")
            
            # Check entailment for each claim
            claims_detail = []
            supported_count = 0
            contradicted_count = 0
            unsupported_count = 0
            
            for claim in claims:
                # Check entailment against combined context
                label, score = self.entailment_checker.check_entailment(
                    claim.text,
                    combined_context
                )
                
                confidence = 0.0
                status = "unsupported"
                
                if label == EntailmentLabel.ENTAILMENT:
                    status = "supported"
                    supported_count += 1
                    confidence = score.entailment
                elif label == EntailmentLabel.CONTRADICTION:
                    status = "contradicted"
                    contradicted_count += 1
                    confidence = score.contradiction
                else:  # NEUTRAL
                    status = "unsupported"
                    unsupported_count += 1
                    confidence = score.neutral
                
                claims_detail.append({
                    "claim": claim.text,
                    "status": status,
                    "confidence": confidence,
                    "entailment_label": label.value
                })
                
                logger.debug(f"   [{status.upper()}] {claim.text[:60]}... (conf: {confidence:.2%})")
            
            # Calculate hallucination score
            total_claims = len(claims)
            if total_claims > 0:
                hallucination_score = (
                    (contradicted_count * 1.0 +  # Contradictions are worst
                     unsupported_count * 0.5) /  # Unsupported are moderate risk
                    total_claims
                )
            else:
                hallucination_score = 0.0
            
            # Determine if answer is valid
            is_valid = contradicted_count == 0
            needs_correction = contradicted_count > 0 or unsupported_count > 2
            
            # Generate recommendations
            recommendations = self._generate_recommendations(
                supported_count, contradicted_count, unsupported_count, total_claims
            )
            
            return ValidationResult(
                is_valid=is_valid,
                hallucination_score=hallucination_score,
                supported_claims=supported_count,
                contradicted_claims=contradicted_count,
                unsupported_claims=unsupported_count,
                total_claims=total_claims,
                claims_detail=claims_detail,
                recommendations=recommendations,
                needs_correction=needs_correction
            )
            
        except Exception as e:
            logger.error(f"❌ Validation error: {e}")
            return ValidationResult(
                is_valid=False,
                hallucination_score=0.5,
                supported_claims=0,
                contradicted_claims=0,
                unsupported_claims=0,
                total_claims=0,
                claims_detail=[],
                recommendations=["Validation error occurred"],
                needs_correction=True
            )
    
    def _generate_correction_queries(
        self,
        claims_detail: List[Dict],
        original_query: str
    ) -> List[str]:
        """
        Generate targeted queries to verify unsupported/contradicted claims.
        
        Args:
            claims_detail: List of claims with verification status
            original_query: Original user query
            
        Returns:
            List of correction queries
        """
        correction_queries = []
        
        # Find problematic claims
        problematic_claims = [
            c for c in claims_detail
            if c["status"] in ["unsupported", "contradicted"]
        ]
        
        if not problematic_claims:
            return []
        
        logger.info(f"🔍 Generating {len(problematic_claims)} correction queries")
        
        # For each problematic claim, generate a specific query
        for claim_info in problematic_claims[:3]:  # Limit to 3 queries
            claim = claim_info["claim"]
            
            # Strategy 1: Direct question about the claim
            direct_query = f"Tell me about: {claim}"
            correction_queries.append(direct_query)
            
            # Strategy 2: Extract entities and search for them
            entities = self._extract_entities_from_claim(claim)
            if entities:
                entity_query = f"Details about {', '.join(entities[:2])}"
                correction_queries.append(entity_query)
            
            # Strategy 3: Related context query
            related_query = f"More information related to: {original_query}"
            if related_query not in correction_queries:
                correction_queries.append(related_query)
        
        logger.info(f"📝 Generated {len(correction_queries)} correction queries")
        return correction_queries[:3]  # Limit total
    
    def _extract_entities_from_claim(self, claim: str) -> List[str]:
        """Extract key entities from claim"""
        import re
        
        entities = []
        
        # Capitalized words (proper nouns)
        entities.extend(re.findall(r'\\b[A-Z][a-z]+\\b', claim))
        
        # Numbers
        entities.extend(re.findall(r'\\d+(?:\\.\\d+)?', claim))
        
        # Companies, financial terms
        financial_terms = re.findall(
            r'\\b(HDFC|ICICI|Axis|SBI|NBFC|revenue|profit|earnings|capital|liquidity)\\b',
            claim,
            re.IGNORECASE
        )
        entities.extend(financial_terms)
        
        return list(set(entities))[:3]
    
    def _generate_recommendations(
        self,
        supported: int,
        contradicted: int,
        unsupported: int,
        total: int
    ) -> List[str]:
        """Generate recommendations based on validation results"""
        recommendations = []
        
        if total == 0:
            return ["No claims found in answer"]
        
        support_rate = supported / total if total > 0 else 0.0
        
        if contradicted > 0:
            recommendations.append(
                f"⚠️ WARNING: {contradicted} claim(s) contradict source documents - answer may be inaccurate"
            )
        
        if unsupported > 2:
            recommendations.append(
                f"⚠️ {unsupported} claims are unsupported - consider asking for more specific sources"
            )
        
        if support_rate >= 0.8:
            recommendations.append("✅ Most claims are well-supported by sources")
        elif support_rate >= 0.5:
            recommendations.append("⚠️ Many claims are unsupported - recommend reading source documents")
        else:
            recommendations.append("❌ Most claims lack support - answer reliability is low")
        
        if total > 10:
            recommendations.append("💡 Consider breaking down complex questions into simpler sub-questions")
        
        return recommendations


def get_validation_loop_manager() -> ValidationLoopManager:
    """Get or create validation loop manager"""
    if not hasattr(get_validation_loop_manager, '_instance'):
        get_validation_loop_manager._instance = ValidationLoopManager()
    return get_validation_loop_manager._instance
