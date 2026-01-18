"""LLM Provider Service - Support for Local Ollama, OpenAI, and Perplexity"""
import logging
from typing import Optional, Dict, Any
from abc import ABC, abstractmethod
import requests
import json

logger = logging.getLogger(__name__)


# ========== ABSTRACT BASE CLASS ==========

class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers"""
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate response from prompt"""
        pass
    
    @abstractmethod
    def validate_config(self) -> bool:
        """Validate provider configuration"""
        pass


# ========== LOCAL OLLAMA PROVIDER ==========

class OllamaProvider(BaseLLMProvider):
    """Local Ollama LLM Provider"""
    
    def __init__(self, api_url: str, model: str):
        self.api_url = api_url
        self.model = model
        logger.info(f"🤖 Ollama Provider initialized: {model}")
    
    def validate_config(self) -> bool:
        """Validate Ollama configuration"""
        try:
            response = requests.get(f"{self.api_url}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception as e:
            logger.error(f"❌ Ollama validation failed: {e}")
            return False
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate response using Ollama"""
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "temperature": kwargs.get("temperature", 0.7),
                "top_p": kwargs.get("top_p", 0.9),
            }
            
            response = requests.post(
                f"{self.api_url}/api/generate",
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            
            result = response.json()
            logger.debug(f"✅ Ollama response: {result['response'][:100]}...")
            return result.get("response", "")
        except Exception as e:
            logger.error(f"❌ Ollama generation error: {e}")
            return f"Error: {str(e)}"


# ========== OPENAI PROVIDER ==========

class OpenAIProvider(BaseLLMProvider):
    """OpenAI LLM Provider"""
    
    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model
        logger.info(f"🔓 OpenAI Provider initialized: {model}")
    
    def validate_config(self) -> bool:
        """Validate OpenAI configuration"""
        try:
            from openai import OpenAI
            client = OpenAI(api_key=self.api_key)
            # Try to list models to verify API key
            models = client.models.list()
            return bool(models)
        except Exception as e:
            logger.error(f"❌ OpenAI validation failed: {e}")
            return False
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate response using OpenAI"""
        try:
            from openai import OpenAI
            client = OpenAI(api_key=self.api_key)
            
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant for financial research and analysis."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=kwargs.get("temperature", 0.7),
                max_tokens=kwargs.get("max_tokens", 2000),
                top_p=kwargs.get("top_p", 0.9),
            )
            
            answer = response.choices[0].message.content or ""
            logger.debug(f"✅ OpenAI response: {answer[:100] if answer else ''}...")
            return answer
        except Exception as e:
            logger.error(f"❌ OpenAI generation error: {e}")
            return f"Error: {str(e)}"


# ========== PERPLEXITY PROVIDER ==========

class PerplexityProvider(BaseLLMProvider):
    """Perplexity LLM Provider"""
    
    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model
        self.api_url = "https://api.perplexity.ai/chat/completions"
        logger.info(f"🚀 Perplexity Provider initialized: {model}")
    
    def validate_config(self) -> bool:
        """Validate Perplexity configuration"""
        try:
            # Simple validation - try to check API key format
            return len(self.api_key) > 0
        except Exception as e:
            logger.error(f"❌ Perplexity validation failed: {e}")
            return False
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate response using Perplexity"""
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a helpful assistant for financial research and analysis."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "temperature": kwargs.get("temperature", 0.7),
                "max_tokens": kwargs.get("max_tokens", 2000),
                "top_p": kwargs.get("top_p", 0.9),
            }
            
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            
            result = response.json()
            answer = result.get("choices", [{}])[0].get("message", {}).get("content", "")
            logger.debug(f"✅ Perplexity response: {answer[:100]}...")
            return answer
        except Exception as e:
            logger.error(f"❌ Perplexity generation error: {e}")
            return f"Error: {str(e)}"


# ========== LLM SERVICE FACTORY ==========

class LLMService:
    """LLM Service with support for multiple providers"""
    
    _instance: Optional['LLMService'] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        """Initialize LLM service with configured provider"""
        if self._initialized:
            return
        
        from app.config import get_settings
        
        settings = get_settings()
        self.provider_name = settings.LLM_PROVIDER.lower()
        
        try:
            if self.provider_name == "local":
                self.provider = OllamaProvider(
                    api_url=settings.OLLAMA_API_URL,
                    model=settings.OLLAMA_MODEL
                )
            elif self.provider_name == "openai":
                self.provider = OpenAIProvider(
                    api_key=settings.OPENAI_API_KEY,
                    model=settings.OPENAI_MODEL
                )
            elif self.provider_name == "perplexity":
                self.provider = PerplexityProvider(
                    api_key=settings.PERPLEXITY_API_KEY,
                    model=settings.PERPLEXITY_MODEL
                )
            else:
                logger.warning(f"Unknown LLM provider: {self.provider_name}, defaulting to Ollama")
                self.provider = OllamaProvider(
                    api_url=settings.OLLAMA_API_URL,
                    model=settings.OLLAMA_MODEL
                )
            
            if self.provider.validate_config():
                logger.info(f"✅ LLM Service initialized with {self.provider_name}")
            else:
                logger.warning(f"⚠️ LLM provider validation failed for {self.provider_name}")
            
            self._initialized = True
        except Exception as e:
            logger.error(f"❌ Failed to initialize LLM service: {e}")
            self._initialized = True
    
    def generate(self, prompt: str, **kwargs) -> str:
        """
        Generate response from LLM
        
        Args:
            prompt: Input prompt
            **kwargs: Additional parameters (temperature, max_tokens, etc.)
            
        Returns:
            Generated response
        """
        try:
            logger.debug(f"Generating response with {self.provider_name}...")
            response = self.provider.generate(prompt, **kwargs)
            return response
        except Exception as e:
            logger.error(f"❌ LLM generation error: {e}")
            return f"Error generating response: {str(e)}"
    
    async def generate_async(self, prompt: str, **kwargs) -> str:
        """
        Asynchronously generate response from LLM
        
        Args:
            prompt: Input prompt
            **kwargs: Additional parameters (temperature, max_tokens, etc.)
            
        Returns:
            Generated response
        """
        try:
            logger.debug(f"Async generating response with {self.provider_name}...")
            response = self.provider.generate(prompt, **kwargs)
            return response
        except Exception as e:
            logger.error(f"❌ LLM async generation error: {e}")
            return f"Error generating response: {str(e)}"
    
    def generate_with_system_prompt(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
        """
        Generate response with custom system prompt
        
        Args:
            system_prompt: System instruction
            user_prompt: User input
            **kwargs: Additional parameters
            
        Returns:
            Generated response
        """
        combined_prompt = f"{system_prompt}\n\n{user_prompt}"
        return self.generate(combined_prompt, **kwargs)
    
    def switch_provider(self, provider_name: str, **config) -> bool:
        """
        Switch to different LLM provider
        
        Args:
            provider_name: Provider name (local, openai, perplexity)
            **config: Provider configuration
            
        Returns:
            Success status
        """
        try:
            if provider_name == "local":
                self.provider = OllamaProvider(
                    api_url=config.get("api_url", "http://localhost:11434"),
                    model=config.get("model", settings.OLLAMA_MODEL)  # Use config default
                )
            elif provider_name == "openai":
                self.provider = OpenAIProvider(
                    api_key=config.get("api_key", ""),
                    model=config.get("model", "gpt-4")
                )
            elif provider_name == "perplexity":
                self.provider = PerplexityProvider(
                    api_key=config.get("api_key", ""),
                    model=config.get("model", "sonar")
                )
            else:
                logger.error(f"Unknown provider: {provider_name}")
                return False
            
            self.provider_name = provider_name
            logger.info(f"✅ Switched to {provider_name} provider")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to switch provider: {e}")
            return False
    
    def get_provider_info(self) -> Dict[str, str]:
        """Get current provider information"""
        return {
            "provider": self.provider_name,
            "model": self.provider.model if hasattr(self.provider, 'model') else "unknown"
        }


# ========== GLOBAL INSTANCE ==========

_llm_service: Optional[LLMService] = None


def get_llm_service() -> LLMService:
    """Get or create LLM service instance"""
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service
