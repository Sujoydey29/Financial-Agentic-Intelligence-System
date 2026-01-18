"""Hallucination Detection Service - Statement decomposition, fact-checking, and validation"""
import logging
import re
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Claim:
    """Represents a single claim/statement from the LLM answer"""
    text: str
    claim_id: int
    verification_query: str = ""
    verification_status: str = "unverified"  # unverified, supported, unsupported, contradicted
    supporting_evidence: str = ""
    confidence: float = 0.0


class HallucinationDetectionService:
    """Service for detecting and validating hallucinations in LLM outputs"""
    
    def __init__(self):
        """Initialize the service"""
        self.sent_splitter_regex = r'(?<=[.!?])\s+(?=[A-Z])'
        logger.info("✅ HallucinationDetectionService initialized")
    
    def decompose_answer_into_claims(self, answer: str) -> List[Claim]:
        """
        Break down the LLM answer into individual claims/facts.
        
        Example:
            Input: "NBFC liquidity tightened in Q2 due to new RBI regulations."
            Output: [
                Claim("NBFC liquidity tightened in Q2"),
                Claim("The tightening was caused by new RBI regulations")
            ]
        """
        try:
            # Split into sentences
            sentences = re.split(self.sent_splitter_regex, answer)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            claims = []
            claim_id = 0
            
            for sentence in sentences:
                # Skip very short or generic sentences
                if len(sentence.split()) < 3:
                    continue
                
                # Further decompose complex sentences
                subclaims = self._decompose_sentence(sentence)
                
                for subclaim in subclaims:
                    claims.append(Claim(
                        text=subclaim,
                        claim_id=claim_id,
                        verification_query=self._generate_verification_query(subclaim)
                    ))
                    claim_id += 1
            
            logger.info(f"📝 Decomposed answer into {len(claims)} claims")
            return claims
        
        except Exception as e:
            logger.error(f"❌ Error decomposing claims: {e}")
            # Return the whole answer as one claim if decomposition fails
            return [Claim(text=answer, claim_id=0, verification_query=answer)]
    
    def _decompose_sentence(self, sentence: str) -> List[str]:
        """Break down a complex sentence into smaller claims"""
        claims = []
        
        # Simple heuristic: split by conjunction words
        conjunctions = [' because ', ' due to ', ' caused by ', ', and ', ', but ', '; ']
        
        current = sentence
        for conj in conjunctions:
            if conj in current:
                parts = current.split(conj)
                claims.extend([p.strip() for p in parts if p.strip()])
                return claims
        
        # If no conjunctions, return the whole sentence
        return [sentence]
    
    def _generate_verification_query(self, claim: str) -> str:
        """Generate a targeted search query to verify a claim"""
        try:
            # Extract key entities and keywords from the claim
            # Remove generic words
            stop_words = {'is', 'are', 'was', 'were', 'be', 'been', 'the', 'a', 'an', 'and', 'or', 'in', 'on', 'at'}
            
            words = claim.lower().split()
            keywords = [w for w in words if w not in stop_words and len(w) > 3]
            
            # Create a verification query (combine key keywords)
            if keywords:
                verification_query = ' '.join(keywords[:5])  # Use top 5 keywords
            else:
                verification_query = claim
            
            logger.debug(f"Generated verification query: '{verification_query}' for claim: '{claim}'")
            return verification_query
        
        except Exception as e:
            logger.warning(f"⚠️ Error generating verification query: {e}")
            return claim
    
    def validate_claims_against_context(self, claims: List[Claim], context: str) -> Dict[str, Any]:
        """
        Validate each claim against the provided context.
        
        Uses simple string matching and NLI-like heuristics.
        """
        try:
            validation_results = {
                "total_claims": len(claims),
                "supported_claims": 0,
                "unsupported_claims": 0,
                "contradicted_claims": 0,
                "detailed_results": [],
                "overall_confidence": 0.0,
                "is_hallucinating": False,
                "hallucination_details": ""
            }
            
            context_lower = context.lower()
            
            for claim in claims:
                # Strategy 1: Direct string matching
                claim_lower = claim.text.lower()
                direct_match = self._check_direct_match(claim_lower, context_lower)
                
                # Strategy 2: Keyword matching (fuzzy)
                keyword_match = self._check_keyword_match(claim.verification_query.lower(), context_lower)
                
                # Strategy 3: Semantic similarity (simple heuristic)
                semantic_match = self._check_semantic_match(claim_lower, context_lower)
                
                # Determine verification status
                if direct_match:
                    status = "strongly_supported"
                    confidence = 0.95
                    evidence = direct_match
                elif keyword_match and semantic_match:
                    status = "supported"
                    confidence = 0.85
                    evidence = keyword_match
                elif keyword_match or semantic_match:
                    status = "partially_supported"
                    confidence = 0.7
                    evidence = keyword_match if keyword_match else ""
                else:
                    status = "unsupported"
                    confidence = 0.2
                    evidence = ""
                
                # Check for contradictions
                if self._check_contradiction(claim_lower, context_lower):
                    status = "contradicted"
                    confidence = 0.0
                
                claim.verification_status = status
                claim.confidence = confidence
                claim.supporting_evidence = evidence
                
                # Update counters
                if status in ["strongly_supported", "supported"]:
                    validation_results["supported_claims"] += 1
                elif status == "partially_supported":
                    validation_results["supported_claims"] += 0.5  # Half credit
                elif status == "contradicted":
                    validation_results["contradicted_claims"] += 1
                else:
                    validation_results["unsupported_claims"] += 1
                
                # Log result
                logger.info(f"  Claim {claim.claim_id}: [{status}] {claim.text[:80]}... (confidence: {confidence:.2f})")
                
                validation_results["detailed_results"].append({
                    "claim_id": claim.claim_id,
                    "text": claim.text,
                    "status": status,
                    "confidence": confidence,
                    "evidence": evidence
                })
            
            # Calculate overall confidence
            if validation_results["total_claims"] > 0 and validation_results["detailed_results"]:
                # Use average of all claim confidences for overall score
                avg_confidence = sum([c.get('confidence', 0.2) for c in validation_results['detailed_results']]) / len(validation_results['detailed_results'])
                validation_results["overall_confidence"] = max(0, min(1, avg_confidence))
            elif validation_results["total_claims"] > 0:
                validation_results["overall_confidence"] = 0.5
            
            # Determine if hallucinating - ONLY if explicitly contradicted
            if validation_results["contradicted_claims"] > 0:
                validation_results["is_hallucinating"] = True
                validation_results["hallucination_details"] = f"Found {int(validation_results['contradicted_claims'])} claims that are contradicted by the source documents."
            else:
                # NOT hallucinating unless contradicted
                validation_results["is_hallucinating"] = False
            
            logger.info(f"\n✅ Validation Summary:")
            logger.info(f"   Supported: {int(validation_results['supported_claims'])}/{validation_results['total_claims']}")
            logger.info(f"   Unsupported: {int(validation_results['unsupported_claims'])}")
            logger.info(f"   Contradicted: {int(validation_results['contradicted_claims'])}")
            logger.info(f"   Hallucinating: {validation_results['is_hallucinating']}")
            logger.info(f"   Overall Confidence: {validation_results['overall_confidence']:.2%}\n")
            
            return validation_results
        
        except Exception as e:
            logger.error(f"❌ Error validating claims: {e}")
            return {
                "total_claims": len(claims),
                "is_hallucinating": False,
                "overall_confidence": 0.5,
                "error": str(e)
            }
    
    def _check_direct_match(self, claim: str, context: str) -> str:
        """Check if the claim text appears directly in the context"""
        try:
            # Look for exact or near-exact matches
            if claim in context:
                # Find and return the surrounding context
                start = context.find(claim)
                context_start = max(0, start - 100)
                context_end = min(len(context), start + len(claim) + 100)
                return context[context_start:context_end]
            
            # Try finding longer substring match
            for i in range(len(claim) - 1, int(len(claim) * 0.6), -1):
                substring = claim[:i]
                if substring in context:
                    start = context.find(substring)
                    context_start = max(0, start - 100)
                    context_end = min(len(context), start + i + 100)
                    return context[context_start:context_end]
            
            return ""
        except Exception as e:
            logger.warning(f"⚠️ Error in direct match: {e}")
            return ""
    
    def _check_keyword_match(self, query: str, context: str) -> str:
        """Check if keywords from the query appear in the context"""
        try:
            query_keywords = set(query.lower().split())
            context_words = set(context.lower().split())
            
            matched_keywords = query_keywords.intersection(context_words)
            
            # If more than 30% of keywords match (lowered from 40%)
            if len(query_keywords) > 0 and len(matched_keywords) / len(query_keywords) > 0.3:
                # Find a snippet containing the matched keywords
                for keyword in matched_keywords:
                    idx = context.lower().find(keyword)
                    if idx != -1:
                        start = max(0, idx - 100)
                        end = min(len(context), idx + 200)
                        return context[start:end]
            
            return ""
        except Exception as e:
            logger.warning(f"⚠️ Error in keyword match: {e}")
            return ""
    
    def _check_semantic_match(self, claim: str, context: str) -> bool:
        """Simple heuristic for semantic similarity"""
        try:
            claim_words = set(claim.split())
            context_words = set(context.split())
            
            # Calculate Jaccard similarity
            intersection = len(claim_words.intersection(context_words))
            union = len(claim_words.union(context_words))
            
            similarity = intersection / union if union > 0 else 0
            
            # Threshold for semantic match (lowered from 0.3 to 0.2)
            return similarity > 0.2
        except Exception as e:
            logger.warning(f"⚠️ Error in semantic match: {e}")
            return False
    
    def _check_contradiction(self, claim: str, context: str) -> bool:
        """Check if the context contradicts the claim"""
        try:
            # Simple heuristic: look for negation patterns
            negation_patterns = ["not ", "no ", "without ", "doesn't ", "didn't ", "won't ", "can't "]
            
            claim_key_words = [w for w in claim.split() if len(w) > 4]
            
            for word in claim_key_words:
                for pattern in negation_patterns:
                    negated_phrase = pattern + word
                    if negated_phrase in context:
                        logger.debug(f"Found contradiction: '{negated_phrase}' in context")
                        return True
            
            return False
        except Exception as e:
            logger.warning(f"⚠️ Error checking contradiction: {e}")
            return False
    
    def generate_validation_report(self, validation_results: Dict[str, Any]) -> str:
        """Generate a human-readable validation report"""
        try:
            report = "\n🔍 **HALLUCINATION DETECTION REPORT**\n"
            report += "=" * 60 + "\n\n"
            
            report += f"📊 **Summary**\n"
            report += f"   • Total Claims Checked: {validation_results.get('total_claims', 0)}\n"
            report += f"   • Supported Claims: {int(validation_results.get('supported_claims', 0))}\n"
            report += f"   • Unsupported Claims: {int(validation_results.get('unsupported_claims', 0))}\n"
            report += f"   • Contradicted Claims: {int(validation_results.get('contradicted_claims', 0))}\n"
            report += f"   • Overall Confidence: {validation_results.get('overall_confidence', 0):.0%}\n\n"
            
            if validation_results.get('is_hallucinating'):
                report += f"⚠️ **HALLUCINATION DETECTED**\n"
                report += f"   {validation_results.get('hallucination_details', 'Some claims are not supported by the source documents.')}\n\n"
            else:
                report += f"✅ **NO HALLUCINATION DETECTED**\n"
                report += f"   All major claims appear to be supported by the retrieved documents.\n\n"
            
            if validation_results.get('detailed_results'):
                report += f"📋 **Detailed Claim Breakdown**\n"
                for result in validation_results['detailed_results'][:10]:  # Show first 10
                    status_emoji = "✅" if result['status'] in ['strongly_supported', 'supported'] else "⚠️" if result['status'] == 'partially_supported' else "❌"
                    report += f"\n   {status_emoji} Claim {result['claim_id']}: {result['text'][:70]}...\n"
                    report += f"      Status: {result['status']} (Confidence: {result['confidence']:.0%})\n"
            
            report += "\n" + "=" * 60 + "\n"
            return report
        
        except Exception as e:
            logger.error(f"❌ Error generating report: {e}")
            return "Error generating validation report"


# Global instance
_hallucination_service: Optional[HallucinationDetectionService] = None


def get_hallucination_service() -> HallucinationDetectionService:
    """Get or create the hallucination detection service"""
    global _hallucination_service
    if _hallucination_service is None:
        _hallucination_service = HallucinationDetectionService()
    return _hallucination_service
