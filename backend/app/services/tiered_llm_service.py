"""Tiered LLM Usage Service - Smart model selection by complexity"""
import logging
from typing import Optional, Dict, List, Any
from enum import Enum
from datetime import datetime
import asyncio

logger = logging.getLogger(__name__)


class ComplexityLevel(str, Enum):
    """Query complexity levels"""
    SIMPLE = "simple"          # Simple factual questions
    MODERATE = "moderate"      # Requires some reasoning
    COMPLEX = "complex"        # Multi-step reasoning needed
    CRITICAL = "critical"      # Sensitive/high-stakes decisions


class LLMModel:
    """Represents an LLM configuration"""
    
    def __init__(
        self,
        model_id: str,
        model_name: str,
        provider: str,  # "openai", "anthropic", "local", etc.
        tier: str,      # "budget", "standard", "premium"
        cost_per_1k_tokens: float,
        context_window: int,
        reasoning_capability: float,  # 0.0 to 1.0
        speed: float,  # 0.0 to 1.0 (1.0 = fastest)
        is_enabled: bool = True
    ):
        self.model_id = model_id
        self.model_name = model_name
        self.provider = provider
        self.tier = tier
        self.cost_per_1k_tokens = cost_per_1k_tokens
        self.context_window = context_window
        self.reasoning_capability = reasoning_capability
        self.speed = speed
        self.is_enabled = is_enabled
        self.usage_count = 0
        self.total_tokens = 0
        self.total_cost = 0.0
        self.created_at = datetime.now()
    
    def calculate_cost(self, tokens: int) -> float:
        """Calculate cost for tokens"""
        return (tokens / 1000) * self.cost_per_1k_tokens
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "provider": self.provider,
            "tier": self.tier,
            "cost_per_1k_tokens": self.cost_per_1k_tokens,
            "context_window": self.context_window,
            "reasoning_capability": self.reasoning_capability,
            "speed": self.speed,
            "is_enabled": self.is_enabled,
            "usage_count": self.usage_count,
            "total_tokens": self.total_tokens,
            "total_cost": self.total_cost,
            "created_at": self.created_at.isoformat()
        }


class ComplexityAnalyzer:
    """Analyzes query complexity"""
    
    # Complexity indicators
    COMPLEX_KEYWORDS = {
        "explain": 0.2,
        "analyze": 0.3,
        "compare": 0.25,
        "predict": 0.4,
        "forecast": 0.4,
        "strategy": 0.35,
        "impact": 0.3,
        "recommend": 0.35,
        "evaluate": 0.3,
        "summarize": 0.15,
        "why": 0.25,
        "how": 0.25,
        "what if": 0.5,
        "scenario": 0.4,
        "optimize": 0.4,
        "calculate": 0.2
    }
    
    @staticmethod
    def analyze_query(query: str, entities: Optional[Dict] = None) -> ComplexityLevel:
        """
        Analyze query complexity
        
        Args:
            query: User query
            entities: Extracted entities from query understanding
            
        Returns:
            Complexity level
        """
        try:
            score = 0.0
            query_lower = query.lower()
            
            # Check complexity keywords
            for keyword, weight in ComplexityAnalyzer.COMPLEX_KEYWORDS.items():
                if keyword in query_lower:
                    score += weight
            
            # Check query length (longer = more complex)
            words = query.split()
            if len(words) > 15:
                score += 0.2
            elif len(words) > 25:
                score += 0.4
            
            # Check for multiple questions
            if query.count("?") > 1:
                score += 0.3
            
            # Check for financial calculations
            if any(indicator in query_lower for indicator in ["roi", "margin", "spread", "yield", "return", "tvr"]):
                score += 0.3
            
            # Check for predictions/forecasts
            if any(indicator in query_lower for indicator in ["next", "future", "forecast", "predict", "expect"]):
                score += 0.3
            
            # Check for sensitive operations
            if any(indicator in query_lower for indicator in ["risk", "critical", "urgent", "emergency"]):
                score += 0.2
            
            # Check number of entities
            if entities:
                entity_count = sum(len(v) for v in entities.values() if isinstance(v, list))
                if entity_count > 3:
                    score += 0.2
            
            # Classify based on score
            if score >= 1.5:
                return ComplexityLevel.CRITICAL
            elif score >= 1.0:
                return ComplexityLevel.COMPLEX
            elif score >= 0.5:
                return ComplexityLevel.MODERATE
            else:
                return ComplexityLevel.SIMPLE
        
        except Exception as e:
            logger.error(f"❌ Error analyzing complexity: {e}")
            return ComplexityLevel.MODERATE  # Default to moderate
    
    @staticmethod
    def get_complexity_score(level: ComplexityLevel) -> float:
        """Get numerical complexity score"""
        scores = {
            ComplexityLevel.SIMPLE: 0.2,
            ComplexityLevel.MODERATE: 0.5,
            ComplexityLevel.COMPLEX: 0.8,
            ComplexityLevel.CRITICAL: 1.0
        }
        return scores.get(level, 0.5)


class TieredLLMService:
    """
    Tiered LLM Usage Service
    
    Responsibilities:
    1. Register multiple LLM models
    2. Analyze query complexity
    3. Select appropriate model based on complexity
    4. Track usage and costs
    5. Generate cost reports
    6. Optimize costs while maintaining quality
    """
    
    def __init__(self):
        self.models: Dict[str, LLMModel] = {}
        self.complexity_to_model: Dict[ComplexityLevel, str] = {}
        self.usage_history: List[Dict] = []
        self.cost_tracker: Dict[str, float] = {}
        self.total_cost = 0.0
        
        # Register default models
        self._register_default_models()
        
        logger.info("✅ TieredLLMService initialized")
    
    def _register_default_models(self) -> None:
        """Register default LLM models"""
        from app.config import get_settings
        settings = get_settings()
        
        # Check if using local Ollama provider
        if settings.LLM_PROVIDER == "local":
            # Register local Ollama model
            local_model = LLMModel(
                model_id="ollama-local",
                model_name=f"Ollama ({settings.OLLAMA_MODEL})",
                provider="local",
                tier="budget",
                cost_per_1k_tokens=0.0,  # Free
                context_window=4096,
                reasoning_capability=0.7,
                speed=0.8
            )
            self.register_model(local_model)
            
            # Map all complexities to local model
            self.complexity_to_model[ComplexityLevel.SIMPLE] = "ollama-local"
            self.complexity_to_model[ComplexityLevel.MODERATE] = "ollama-local"
            self.complexity_to_model[ComplexityLevel.COMPLEX] = "ollama-local"
            self.complexity_to_model[ComplexityLevel.CRITICAL] = "ollama-local"
            
            logger.info(f"✅ Using local Ollama provider: {settings.OLLAMA_MODEL}")
            return
        
        # Register OpenAI models (default)
        budget_model = LLMModel(
            model_id="gpt-4-mini",
            model_name="GPT-4 Mini",
            provider="openai",
            tier="budget",
            cost_per_1k_tokens=0.015,  # Cheap
            context_window=128000,
            reasoning_capability=0.6,
            speed=0.9
        )
        self.register_model(budget_model)
        
        # Standard model for moderate tasks
        standard_model = LLMModel(
            model_id="gpt-4-turbo",
            model_name="GPT-4 Turbo",
            provider="openai",
            tier="standard",
            cost_per_1k_tokens=0.03,  # Medium
            context_window=128000,
            reasoning_capability=0.85,
            speed=0.7
        )
        self.register_model(standard_model)
        
        # Premium model for complex reasoning
        premium_model = LLMModel(
            model_id="gpt-4",
            model_name="GPT-4",
            provider="openai",
            tier="premium",
            cost_per_1k_tokens=0.06,  # Expensive
            context_window=8192,
            reasoning_capability=1.0,
            speed=0.5
        )
        self.register_model(premium_model)
        
        # Critical model with extended reasoning
        critical_model = LLMModel(
            model_id="gpt-4-extended",
            model_name="GPT-4 Extended Reasoning",
            provider="openai",
            tier="critical",
            cost_per_1k_tokens=0.10,  # Very expensive
            context_window=8192,
            reasoning_capability=1.0,
            speed=0.3
        )
        self.register_model(critical_model)
        
        # Set routing preferences
        self.complexity_to_model[ComplexityLevel.SIMPLE] = "gpt-4-mini"
        self.complexity_to_model[ComplexityLevel.MODERATE] = "gpt-4-turbo"
        self.complexity_to_model[ComplexityLevel.COMPLEX] = "gpt-4"
        self.complexity_to_model[ComplexityLevel.CRITICAL] = "gpt-4-extended"
        
        logger.info("✅ Default models registered")
    
    def register_model(self, model: LLMModel) -> None:
        """Register a new LLM model"""
        self.models[model.model_id] = model
        self.cost_tracker[model.model_id] = 0.0
        logger.info(f"📝 Registered model: {model.model_name} ({model.tier})")
    
    def select_model_for_complexity(self, complexity: ComplexityLevel) -> Optional[LLMModel]:
        """
        Select appropriate model for query complexity
        
        Args:
            complexity: Analyzed query complexity
            
        Returns:
            Selected LLM model
        """
        try:
            model_id = self.complexity_to_model.get(complexity)
            
            if not model_id:
                logger.warning(f"⚠️ No model mapped for complexity: {complexity}")
                return None
            
            model = self.models.get(model_id)
            
            if not model:
                logger.warning(f"⚠️ Model not found: {model_id}")
                return None
            
            if not model.is_enabled:
                logger.warning(f"⚠️ Selected model disabled: {model.model_name}")
                return None
            
            logger.info(f"🎯 Selected {model.model_name} for {complexity} complexity")
            
            return model
        
        except Exception as e:
            logger.error(f"❌ Error selecting model: {e}")
            return None
    
    async def call_llm(
        self,
        query: str,
        prompt: str,
        complexity: ComplexityLevel,
        entities: Optional[Dict] = None,
        expected_tokens: int = 500
    ) -> Dict:
        """
        Call appropriate LLM based on complexity
        
        Args:
            query: Original user query
            prompt: LLM prompt
            complexity: Analyzed complexity level
            entities: Extracted entities
            expected_tokens: Estimated output tokens
            
        Returns:
            LLM response with cost tracking
        """
        try:
            # Select model
            model = self.select_model_for_complexity(complexity)
            
            if not model:
                return {
                    "status": "error",
                    "error": f"No model available for {complexity} complexity"
                }
            
            logger.info(f"🚀 Calling {model.model_name} for {complexity} query")
            
            # Simulate LLM call (in production, would call actual API)
            response_text = f"Response from {model.model_name} for: {query[:50]}..."
            
            # Calculate tokens (simplified: ~4 chars per token)
            input_tokens = len(prompt) // 4
            output_tokens = min(expected_tokens, model.context_window)
            total_tokens = input_tokens + output_tokens
            
            # Calculate cost
            cost = model.calculate_cost(total_tokens)
            
            # Record usage
            model.usage_count += 1
            model.total_tokens += total_tokens
            model.total_cost += cost
            self.cost_tracker[model.model_id] += cost
            self.total_cost += cost
            
            # Record history
            self.usage_history.append({
                "query": query,
                "model_id": model.model_id,
                "model_name": model.model_name,
                "complexity": complexity.value,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "cost": cost,
                "timestamp": datetime.now().isoformat()
            })
            
            logger.info(f"✅ LLM call completed (Cost: ${cost:.4f}, Tokens: {total_tokens})")
            
            return {
                "status": "success",
                "response": response_text,
                "model_id": model.model_id,
                "model_name": model.model_name,
                "complexity": complexity.value,
                "tokens_used": total_tokens,
                "cost": cost,
                "savings": self._calculate_savings_vs_premium(total_tokens, model, complexity)
            }
        
        except Exception as e:
            logger.error(f"❌ Error calling LLM: {e}")
            return {"status": "error", "error": str(e)}
    
    def _calculate_savings_vs_premium(
        self,
        tokens: int,
        used_model: LLMModel,
        complexity: ComplexityLevel
    ) -> Dict:
        """Calculate savings from not using premium model"""
        try:
            # Get premium model (GPT-4 Extended)
            premium_model = self.models.get("gpt-4-extended")
            
            if not premium_model:
                return {"savings_percent": 0.0, "savings_amount": 0.0}
            
            used_cost = used_model.calculate_cost(tokens)
            premium_cost = premium_model.calculate_cost(tokens)
            
            savings_amount = premium_cost - used_cost
            savings_percent = (savings_amount / premium_cost) * 100 if premium_cost > 0 else 0
            
            return {
                "savings_percent": savings_percent,
                "savings_amount": savings_amount,
                "cost_with_premium": premium_cost,
                "cost_with_selected": used_cost
            }
        
        except Exception as e:
            logger.error(f"❌ Error calculating savings: {e}")
            return {"savings_percent": 0.0, "savings_amount": 0.0}
    
    def get_model_info(self, model_id: str) -> Optional[Dict]:
        """Get model information"""
        model = self.models.get(model_id)
        return model.to_dict() if model else None
    
    def get_all_models(self) -> List[Dict]:
        """Get all registered models"""
        return [model.to_dict() for model in self.models.values()]
    
    def get_usage_statistics(self) -> Dict:
        """Get usage statistics"""
        try:
            total_calls = sum(m.usage_count for m in self.models.values())
            total_tokens = sum(m.total_tokens for m in self.models.values())
            
            model_stats = {}
            for model_id, model in self.models.items():
                if model.usage_count > 0:
                    model_stats[model_id] = {
                        "model_name": model.model_name,
                        "tier": model.tier,
                        "usage_count": model.usage_count,
                        "total_tokens": model.total_tokens,
                        "total_cost": model.total_cost,
                        "avg_tokens_per_call": model.total_tokens // model.usage_count if model.usage_count > 0 else 0,
                        "avg_cost_per_call": model.total_cost / model.usage_count if model.usage_count > 0 else 0
                    }
            
            return {
                "total_calls": total_calls,
                "total_tokens": total_tokens,
                "total_cost": self.total_cost,
                "average_cost_per_call": self.total_cost / total_calls if total_calls > 0 else 0,
                "model_breakdown": model_stats,
                "complexity_to_model": {k.value: v for k, v in self.complexity_to_model.items()}
            }
        
        except Exception as e:
            logger.error(f"❌ Error getting statistics: {e}")
            return {}
    
    def get_cost_analysis(self) -> Dict:
        """Analyze costs and show potential savings"""
        try:
            # Calculate what would have been spent if all queries used premium model
            premium_model = self.models.get("gpt-4-extended")
            actual_cost = self.total_cost
            
            if premium_model and len(self.usage_history) > 0:
                total_tokens_used = sum(u["total_tokens"] for u in self.usage_history)
                premium_cost = premium_model.calculate_cost(total_tokens_used)
                savings = premium_cost - actual_cost
                savings_percent = (savings / premium_cost) * 100 if premium_cost > 0 else 0
            else:
                premium_cost = 0
                savings = 0
                savings_percent = 0
            
            return {
                "actual_cost": actual_cost,
                "cost_if_all_premium": premium_cost,
                "total_savings": savings,
                "savings_percent": savings_percent,
                "efficiency_rating": self._rate_efficiency(savings_percent),
                "recommendation": self._get_recommendation(savings_percent)
            }
        
        except Exception as e:
            logger.error(f"❌ Error analyzing costs: {e}")
            return {}
    
    def _rate_efficiency(self, savings_percent: float) -> str:
        """Rate cost efficiency"""
        if savings_percent >= 50:
            return "Excellent 🌟"
        elif savings_percent >= 30:
            return "Good ✅"
        elif savings_percent >= 10:
            return "Fair ⚠️"
        else:
            return "Poor ❌"
    
    def _get_recommendation(self, savings_percent: float) -> str:
        """Get optimization recommendation"""
        if savings_percent >= 50:
            return "Tiering strategy is very effective"
        elif savings_percent >= 30:
            return "Tiering strategy is working well"
        elif savings_percent >= 10:
            return "Consider refining complexity detection"
        else:
            return "Review complexity thresholds"
    
    def get_recent_usage(self, limit: int = 20) -> List[Dict]:
        """Get recent usage history"""
        return self.usage_history[-limit:]
    
    def set_model_enabled(self, model_id: str, enabled: bool) -> Dict:
        """Enable/disable a model"""
        if model_id not in self.models:
            return {"status": "error", "error": f"Model not found: {model_id}"}
        
        self.models[model_id].is_enabled = enabled
        status = "enabled" if enabled else "disabled"
        
        logger.info(f"{'✅' if enabled else '⏸️'} Model {status}: {self.models[model_id].model_name}")
        
        return {"status": status, "model_id": model_id}


# Global instance
_tiered_llm_service: Optional[TieredLLMService] = None


def get_tiered_llm_service() -> TieredLLMService:
    """Get or create tiered LLM service"""
    global _tiered_llm_service
    if _tiered_llm_service is None:
        _tiered_llm_service = TieredLLMService()
    return _tiered_llm_service
