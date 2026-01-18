"""NLI Entailment Checker - Natural Language Inference for claim verification"""
import logging
from typing import Dict, List, Optional, Tuple
from enum import Enum
import re

logger = logging.getLogger(__name__)


class EntailmentLabel(str, Enum):
    """Entailment relationship between claim and evidence"""
    ENTAILMENT = "entailment"       # Evidence supports claim
    CONTRADICTION = "contradiction" # Evidence contradicts claim
    NEUTRAL = "neutral"             # No clear relationship


class EntailmentScore:
    """Confidence scores for each entailment relationship"""
    
    def __init__(self, entailment: float = 0.0, contradiction: float = 0.0, neutral: float = 0.0):
        self.entailment = entailment
        self.contradiction = contradiction
        self.neutral = neutral
        
        # Normalize to probabilities
        total = entailment + contradiction + neutral
        if total > 0:
            self.entailment = entailment / total
            self.contradiction = contradiction / total
            self.neutral = neutral / total
    
    def get_predicted_label(self) -> EntailmentLabel:
        """Get most likely label"""
        scores = {
            EntailmentLabel.ENTAILMENT: self.entailment,
            EntailmentLabel.CONTRADICTION: self.contradiction,
            EntailmentLabel.NEUTRAL: self.neutral
        }
        return max(scores, key=scores.get)


class EntailmentChecker:
    """
    Check if evidence entails (supports), contradicts, or is neutral to a claim.
    Uses heuristic-based approach (no model needed) with NLI-like reasoning.
    """
    
    def __init__(self):
        self.contradiction_keywords = {
            "not", "no", "never", "cannot", "failed", "failed to",
            "contradicts", "contradicted", "opposite", "contrary",
            "declined", "decreased", "dropped", "fell", "downward",
            "reduced", "loss", "lost", "wrong", "incorrect"
        }
        
        self.entailment_keywords = {
            "confirmed", "verified", "shows", "demonstrates", "proves",
            "indicates", "suggests", "evidence", "found", "reported",
            "stated", "noted", "mentioned", "increased", "grew",
            "improved", "gained", "rising", "upward", "positive"
        }
        
        logger.info("✅ EntailmentChecker initialized")
    
    def check_entailment(
        self,
        claim: str,
        evidence: str,
        use_semantic: bool = True
    ) -> Tuple[EntailmentLabel, EntailmentScore]:
        """
        Check if evidence entails, contradicts, or is neutral to claim.
        
        Args:
            claim: Claim to verify
            evidence: Evidence text
            use_semantic: Use semantic matching (more expensive but better)
            
        Returns:
            (predicted_label, scores)
        """
        try:
            # If evidence is empty, it's neutral
            if not evidence or len(evidence.strip()) < 10:
                score = EntailmentScore(neutral=1.0)
                return EntailmentLabel.NEUTRAL, score
            
            # Step 1: Check for direct string match
            direct_match = self._check_direct_match(claim, evidence)
            if direct_match:
                score = EntailmentScore(entailment=0.95)
                logger.info(f"✅ Direct match found: {claim[:50]}...")
                return EntailmentLabel.ENTAILMENT, score
            
            # Step 2: Check for contradictions
            contradiction_score = self._check_contradiction(claim, evidence)
            if contradiction_score > 0.6:
                score = EntailmentScore(contradiction=contradiction_score, neutral=1-contradiction_score)
                logger.warning(f"❌ Contradiction detected: {claim[:50]}...")
                return EntailmentLabel.CONTRADICTION, score
            
            # Step 3: Semantic matching (entity overlap + keyword matching)
            if use_semantic:
                entailment_score = self._check_semantic_entailment(claim, evidence)
                neutral_score = 1.0 - entailment_score
                score = EntailmentScore(entailment=entailment_score, neutral=neutral_score)
                
                if entailment_score > 0.5:
                    logger.info(f"📊 Semantic match found (confidence: {entailment_score:.2%})")
                    return EntailmentLabel.ENTAILMENT, score
                else:
                    logger.info(f"❓ Neutral relationship (confidence: {neutral_score:.2%})")
                    return EntailmentLabel.NEUTRAL, score
            
            # Default to neutral
            score = EntailmentScore(neutral=1.0)
            return EntailmentLabel.NEUTRAL, score
            
        except Exception as e:
            logger.error(f"❌ Entailment check error: {e}")
            # Default to neutral on error
            score = EntailmentScore(neutral=1.0)
            return EntailmentLabel.NEUTRAL, score
    
    def _check_direct_match(self, claim: str, evidence: str) -> bool:
        """Check if claim text directly appears in evidence"""
        claim_lower = claim.lower()
        evidence_lower = evidence.lower()
        
        # Remove punctuation for matching
        claim_clean = re.sub(r'[^\w\s]', '', claim_lower)
        evidence_clean = re.sub(r'[^\w\s]', '', evidence_lower)
        
        # Check for exact substring match
        if claim_clean in evidence_clean:
            return True
        
        # Check if claim words are in evidence
        claim_words = set(claim_clean.split())
        evidence_words = set(evidence_clean.split())
        
        # At least 70% of claim words must be in evidence
        if len(claim_words) > 0:
            overlap = len(claim_words & evidence_words) / len(claim_words)
            if overlap >= 0.7:
                return True
        
        return False
    
    def _check_contradiction(self, claim: str, evidence: str) -> float:
        """
        Check if evidence contradicts the claim.
        Returns confidence score (0.0-1.0) that evidence contradicts claim.
        """
        claim_lower = claim.lower()
        evidence_lower = evidence.lower()
        
        contradiction_count = 0
        total_indicators = 0
        
        # Check for explicit negation patterns
        negation_patterns = [
            r'not\s+' + re.escape(word) for word in self._extract_key_entities(claim)
        ]
        
        for pattern in negation_patterns:
            if re.search(pattern, evidence_lower):
                contradiction_count += 1
                total_indicators += 1
        
        # Check for contradiction keywords followed by claim entities
        for entity in self._extract_key_entities(claim):
            for keyword in self.contradiction_keywords:
                pattern = rf'{keyword}\s+.*{re.escape(entity)}'
                if re.search(pattern, evidence_lower):
                    contradiction_count += 1
            total_indicators += 1
        
        # Check for opposite claims
        if self._check_opposite_claims(claim, evidence):
            contradiction_count += 1
            total_indicators += 1
        
        if total_indicators == 0:
            return 0.0
        
        return min(contradiction_count / total_indicators, 1.0)
    
    def _check_semantic_entailment(self, claim: str, evidence: str) -> float:
        """
        Check semantic entailment through entity overlap and keyword matching.
        Returns confidence score (0.0-1.0).
        """
        claim_lower = claim.lower()
        evidence_lower = evidence.lower()
        
        # Extract key entities from claim
        claim_entities = self._extract_key_entities(claim)
        
        if not claim_entities:
            # No entities found, check word overlap
            claim_words = set(claim_lower.split())
            evidence_words = set(evidence_lower.split())
            if len(claim_words) > 0:
                overlap = len(claim_words & evidence_words) / len(claim_words)
                return max(0.3, overlap)  # At least 0.3 for any match
            return 0.3
        
        # Count entity matches
        matched_entities = sum(
            1 for entity in claim_entities 
            if entity.lower() in evidence_lower
        )
        
        entity_score = matched_entities / len(claim_entities) if claim_entities else 0.0
        
        # Count supporting keywords
        supporting_count = sum(
            1 for keyword in self.entailment_keywords
            if keyword.lower() in evidence_lower
        )
        
        # Normalize keyword score
        keyword_score = min(supporting_count * 0.2, 1.0)
        
        # Combine scores
        final_score = (entity_score * 0.6) + (keyword_score * 0.4)
        
        return final_score
    
    def _extract_key_entities(self, text: str) -> List[str]:
        """Extract key entities (nouns, numbers) from text"""
        # Simple heuristic: capitalize words, numbers, proper nouns
        entities = []
        
        # Extract capitalized words (likely proper nouns)
        capitalized = re.findall(r'\b[A-Z][a-z]+\b', text)
        entities.extend(capitalized)
        
        # Extract numbers
        numbers = re.findall(r'\d+(?:\.\d+)?', text)
        entities.extend(numbers)
        
        # Extract financial terms
        financial_terms = re.findall(
            r'\b(revenue|profit|earnings|margin|liquidity|capital|assets|liabilities|cash|flow|growth|increase|decrease|quarter|year|q[1-4]|fy\d+)\b',
            text.lower()
        )
        entities.extend(financial_terms)
        
        # Remove duplicates
        return list(set(entities))
    
    def _check_opposite_claims(self, claim: str, evidence: str) -> bool:
        """Check if claim and evidence make opposite statements"""
        claim_lower = claim.lower()
        evidence_lower = evidence.lower()
        
        # Common opposite pairs
        opposites = [
            ("increased", "decreased"),
            ("grown", "declined"),
            ("positive", "negative"),
            ("up", "down"),
            ("high", "low"),
            ("good", "bad"),
            ("yes", "no"),
            ("true", "false")
        ]
        
        for positive, negative in opposites:
            if positive in claim_lower and negative in evidence_lower:
                return True
            if negative in claim_lower and positive in evidence_lower:
                return True
        
        return False
    
    def batch_check_entailment(
        self,
        claims: List[str],
        evidence: str
    ) -> List[Tuple[str, EntailmentLabel, EntailmentScore]]:
        """
        Check entailment for multiple claims against same evidence.
        
        Args:
            claims: List of claims to verify
            evidence: Evidence text
            
        Returns:
            List of (claim, label, score) tuples
        """
        results = []
        for claim in claims:
            label, score = self.check_entailment(claim, evidence)
            results.append((claim, label, score))
        
        return results
    
    def get_verification_summary(
        self,
        claims_with_results: List[Tuple[str, EntailmentLabel, EntailmentScore]]
    ) -> Dict:
        """
        Generate summary of entailment checks.
        
        Returns:
            Dictionary with counts and metrics
        """
        entailed = sum(1 for _, label, _ in claims_with_results if label == EntailmentLabel.ENTAILMENT)
        contradicted = sum(1 for _, label, _ in claims_with_results if label == EntailmentLabel.CONTRADICTION)
        neutral = sum(1 for _, label, _ in claims_with_results if label == EntailmentLabel.NEUTRAL)
        
        total = len(claims_with_results)
        
        return {
            "total_claims": total,
            "entailed": entailed,
            "contradicted": contradicted,
            "neutral": neutral,
            "entailment_rate": entailed / total if total > 0 else 0.0,
            "contradiction_rate": contradicted / total if total > 0 else 0.0,
            "claims_with_results": claims_with_results
        }


def get_entailment_checker() -> EntailmentChecker:
    """Get or create entailment checker"""
    if not hasattr(get_entailment_checker, '_instance'):
        get_entailment_checker._instance = EntailmentChecker()
    return get_entailment_checker._instance
