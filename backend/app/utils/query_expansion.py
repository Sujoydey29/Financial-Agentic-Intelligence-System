"""Query Expansion module - Generate synonyms, variations, and step-back prompts"""
import logging
from typing import List, Dict, Optional
import re

logger = logging.getLogger(__name__)


class QueryExpander:
    """Expand user queries to improve retrieval"""
    
    def __init__(self):
        """Initialize query expander"""
        self.synonyms_map = self._build_synonyms_map()
        logger.info("✅ QueryExpander initialized")
    
    def _build_synonyms_map(self) -> Dict[str, List[str]]:
        """Build financial domain synonyms map"""
        return {
            "stock": ["equity", "share", "ticker", "security"],
            "price": ["valuation", "cost", "rate", "quote"],
            "increase": ["rise", "grow", "surge", "climb", "uptrend"],
            "decrease": ["fall", "decline", "drop", "downtrend"],
            "investor": ["stakeholder", "shareholder", "trader", "analyst"],
            "risk": ["hazard", "threat", "exposure", "vulnerability"],
            "opportunity": ["prospect", "potential", "upside", "catalyst"],
            "revenue": ["sales", "turnover", "income", "earnings"],
            "profit": ["gain", "margin", "return", "benefit"],
            "loss": ["deficit", "negative", "decline", "shortfall"],
            "growth": ["expansion", "increase", "development", "progress"],
            "volatility": ["fluctuation", "instability", "variability"],
            "forecast": ["predict", "estimate", "project", "anticipate"],
            "analysis": ["study", "examination", "review", "assessment"],
            "trend": ["pattern", "direction", "tendency", "movement"],
            "sector": ["industry", "segment", "category", "field"],
            "bull": ["positive", "upside", "optimistic", "strength"],
            "bear": ["negative", "downside", "pessimistic", "weakness"],
        }
    
    def expand_query(self, original_query: str, max_variations: int = 3) -> Dict:
        """
        Expand query with variations and related queries
        
        Args:
            original_query: Original user query
            max_variations: Maximum variations to generate
            
        Returns:
            Dictionary with expanded queries
        """
        try:
            variations = []
            
            # Strategy 1: Synonym replacement
            variations.extend(self._generate_synonym_variations(original_query, max_variations // 2))
            
            # Strategy 2: Step-back prompting
            step_back = self._generate_step_back_query(original_query)
            if step_back:
                variations.append(step_back)
            
            # Strategy 3: Question decomposition
            decomposed = self._decompose_query(original_query)
            variations.extend(decomposed[:max_variations // 2])
            
            # Remove duplicates while preserving order
            seen = set()
            unique_variations = []
            for var in variations:
                if var not in seen and var != original_query:
                    seen.add(var)
                    unique_variations.append(var)
            
            return {
                "original_query": original_query,
                "variations": unique_variations[:max_variations],
                "step_back": step_back,
                "total_variations": len(unique_variations[:max_variations])
            }
        
        except Exception as e:
            logger.error(f"Query expansion error: {e}")
            return {
                "original_query": original_query,
                "variations": [],
                "error": str(e)
            }
    
    def _generate_synonym_variations(self, query: str, count: int) -> List[str]:
        """Generate query variations using synonyms"""
        variations = []
        query_lower = query.lower()
        
        for original, synonyms in self.synonyms_map.items():
            if original in query_lower:
                for synonym in synonyms[:count]:
                    variation = query_lower.replace(original, synonym, 1)
                    if variation != query_lower:
                        variations.append(variation)
                
                if len(variations) >= count:
                    break
        
        return variations[:count]
    
    def _generate_step_back_query(self, query: str) -> Optional[str]:
        """
        Generate a step-back (more general) question
        
        Example:
            Specific: "What are the risks for HDFC Bank in Q3 2024?"
            Step-back: "What are the general risks for banking sector?"
        """
        try:
            # Pattern: Extract entity and ask more general question
            # Look for specific companies/stocks
            company_pattern = r'\b([A-Z][A-Z\s]+(?:Bank|Ltd|Inc|Corp|NBFC))\b'
            match = re.search(company_pattern, query)
            
            if match:
                company = match.group(1)
                # Create general question
                step_back = query.replace(company, "financial institutions").lower()
                return step_back
            
            # Look for time periods and generalize
            if any(period in query.lower() for period in ["q1", "q2", "q3", "q4", "2024", "2025"]):
                step_back = re.sub(r'(Q[1-4]|20\d{2})', "current period", query.lower())
                return step_back
            
            # Look for specific metrics and generalize
            if "compared to" in query.lower():
                step_back = query.lower().replace("compared to", "relative to")
                return step_back
            
            return None
        
        except Exception as e:
            logger.warning(f"Step-back generation error: {e}")
            return None
    
    def _decompose_query(self, query: str) -> List[str]:
        """
        Decompose complex queries into sub-questions
        
        Example:
            "What is the growth of HDFC Bank and its risks?"
            Decomposed:
            - "What is the growth of HDFC Bank?"
            - "What are the risks of HDFC Bank?"
        """
        try:
            decomposed = []
            
            # Split by conjunctions
            conjunctions = [" and ", " but ", " or ", " yet "]
            parts = [query]
            
            for conj in conjunctions:
                if conj in query.lower():
                    parts = query.split(conj, 1)
                    decomposed.extend([p.strip() for p in parts if p.strip()])
                    break
            
            # Split by ":" (often used for specifics)
            if ":" in query:
                parts = query.split(":")
                decomposed.extend([p.strip() for p in parts if p.strip()])
            
            # Remove duplicates
            decomposed = list(set(decomposed))
            
            return decomposed[:3]
        
        except Exception as e:
            logger.warning(f"Query decomposition error: {e}")
            return []
    
    def generate_multi_queries(self, original_query: str, count: int = 3) -> List[str]:
        """
        Generate multiple variations for parallel retrieval
        
        Args:
            original_query: Original query
            count: Number of variations
            
        Returns:
            List of query variations for retrieval
        """
        expansion = self.expand_query(original_query, max_variations=count)
        queries = [original_query] + expansion.get("variations", [])
        return queries[:count + 1]  # Include original + variations


class RetrieverWithExpansion:
    """Enhanced retriever with query expansion"""
    
    def __init__(self, embedding_pipeline, vector_db_service):
        """Initialize retriever with expansion"""
        self.embedding_pipeline = embedding_pipeline
        self.vector_db_service = vector_db_service
        self.query_expander = QueryExpander()
        logger.info("✅ RetrieverWithExpansion initialized")
    
    async def retrieve_with_expansion(self, query: str, top_k: int = 10) -> Dict:
        """
        Retrieve documents using query expansion
        
        Args:
            query: Original query
            top_k: Number of top results
            
        Returns:
            Dictionary with retrieved documents
        """
        try:
            logger.info(f"🔍 Expanding query: {query}")
            
            # Generate query variations
            expansion = self.query_expander.expand_query(query, max_variations=2)
            queries_to_search = [query] + expansion.get("variations", [])
            
            logger.info(f"🔄 Generated {len(queries_to_search)} queries for retrieval")
            
            # Retrieve for each query
            all_results = {}
            for i, q in enumerate(queries_to_search):
                logger.info(f"   [{i+1}] Searching: {q[:60]}...")
                query_embedding = self.embedding_pipeline.embed_text(q)
                results = self.vector_db_service.search(
                    "documents",
                    query_embedding,
                    top_k=top_k
                )
                
                for j, result in enumerate(results):
                    result_id = result.get("id")
                    if result_id not in all_results:
                        all_results[result_id] = result
                        all_results[result_id]["score"] = result.get("distance", 0)
                        all_results[result_id]["query_count"] = 1
                    else:
                        # Boost score if found in multiple queries
                        all_results[result_id]["query_count"] += 1
                        all_results[result_id]["score"] = min(
                            all_results[result_id]["score"],
                            result.get("distance", 0)
                        )
            
            # Sort by score and boost by query_count
            final_results = list(all_results.values())
            final_results.sort(key=lambda x: (x.get("score", 1), -x.get("query_count", 1)))
            
            return {
                "original_query": query,
                "expanded_queries": expansion,
                "retrieved_documents": final_results[:top_k],
                "total_unique_results": len(final_results),
                "multi_query_matches": sum(1 for r in final_results if r.get("query_count", 1) > 1)
            }
        
        except Exception as e:
            logger.error(f"Retrieval with expansion error: {e}")
            return {
                "original_query": query,
                "error": str(e)
            }


# Global instance
_query_expander: Optional[QueryExpander] = None


def get_query_expander() -> QueryExpander:
    """Get or create query expander instance"""
    global _query_expander
    if _query_expander is None:
        _query_expander = QueryExpander()
    return _query_expander
