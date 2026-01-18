"""LLM Prompt Templates - Centralized prompt management with JSON schema enforcement"""
import logging
import json
from typing import Dict, List, Any, Optional
from enum import Enum
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class PromptType(str, Enum):
    """Types of prompts in the system"""
    ANSWER_GENERATION = "answer_generation"
    QUERY_EXPANSION = "query_expansion"
    SUMMARIZATION = "summarization"
    REPORT_GENERATION = "report_generation"
    VALIDATION = "validation"
    ENTITY_EXTRACTION = "entity_extraction"
    SENTIMENT_ANALYSIS = "sentiment_analysis"
    CLAIM_VERIFICATION = "claim_verification"


class JSONSchema(BaseModel):
    """JSON Schema for output validation"""
    schema_type: str = Field(..., description="Type of output (e.g., 'answer', 'report')")
    required_fields: List[str] = Field(default_factory=list, description="Required fields")
    properties: Dict[str, Any] = Field(default_factory=dict, description="Field definitions")
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "type": "object",
            "properties": self.properties,
            "required": self.required_fields
        }


class PromptTemplate:
    """Template for LLM prompts with variables"""
    
    def __init__(
        self,
        name: str,
        prompt_type: PromptType,
        template: str,
        variables: List[str],
        json_schema: Optional[JSONSchema] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ):
        self.name = name
        self.prompt_type = prompt_type
        self.template = template
        self.variables = variables
        self.json_schema = json_schema
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def format(self, **kwargs) -> str:
        """Format template with variables"""
        try:
            return self.template.format(**kwargs)
        except KeyError as e:
            logger.error(f"Missing variable in template: {e}")
            raise ValueError(f"Missing required variable: {e}")
    
    def get_full_prompt(self, **kwargs) -> Dict[str, Any]:
        """Get complete prompt with system message"""
        return {
            "system": self.system_prompt or "You are a helpful financial analysis AI assistant.",
            "user": self.format(**kwargs),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "json_schema": self.json_schema.to_dict() if self.json_schema else None
        }


class PromptTemplateManager:
    """Manages all prompt templates"""
    
    def __init__(self):
        self.templates: Dict[str, PromptTemplate] = {}
        self._register_default_templates()
        logger.info("✅ PromptTemplateManager initialized")
    
    def _register_default_templates(self):
        """Register all default prompt templates"""
        
        # ============= ANSWER GENERATION =============
        answer_schema = JSONSchema(
            schema_type="answer",
            required_fields=["answer", "confidence", "sources"],
            properties={
                "answer": {"type": "string", "description": "The generated answer"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "sources": {"type": "array", "items": {"type": "string"}},
                "key_points": {"type": "array", "items": {"type": "string"}}
            }
        )
        
        answer_template = PromptTemplate(
            name="answer_generation",
            prompt_type=PromptType.ANSWER_GENERATION,
            system_prompt="""You are an expert financial analyst. Provide accurate, well-structured answers based on the provided context. 
Always cite your sources and indicate your confidence level.""",
            template="""
Based on the following context and query, provide a comprehensive answer.

QUERY: {query}

CONTEXT:
{context}

Provide your answer in the following format:
1. Clear, direct answer
2. Key supporting points
3. Sources used
4. Confidence level (0.0-1.0)

Remember to be specific about numbers, dates, and facts.""",
            variables=["query", "context"],
            json_schema=answer_schema,
            temperature=0.3,  # Lower temperature for consistency
            max_tokens=1000
        )
        self.register_template(answer_template)
        
        # ============= QUERY EXPANSION =============
        expansion_schema = JSONSchema(
            schema_type="query_expansion",
            required_fields=["expanded_queries", "related_terms"],
            properties={
                "expanded_queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Variations of the query"
                },
                "related_terms": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Related financial terms"
                }
            }
        )
        
        expansion_template = PromptTemplate(
            name="query_expansion",
            prompt_type=PromptType.QUERY_EXPANSION,
            system_prompt="You are a financial terminology expert. Help expand queries with synonyms and related concepts.",
            template="""
Expand this query with related variations and synonyms:

QUERY: {query}

Generate:
1. 3 variations of the query
2. Related financial terms
3. Broader/narrower versions

Focus on financial domain terminology.""",
            variables=["query"],
            json_schema=expansion_schema,
            temperature=0.8,  # Higher for creativity
            max_tokens=300
        )
        self.register_template(expansion_template)
        
        # ============= SUMMARIZATION =============
        summary_schema = JSONSchema(
            schema_type="summary",
            required_fields=["summary", "key_points", "word_count"],
            properties={
                "summary": {"type": "string", "description": "Concise summary"},
                "key_points": {"type": "array", "items": {"type": "string"}},
                "word_count": {"type": "integer"}
            }
        )
        
        summary_template = PromptTemplate(
            name="summarization",
            prompt_type=PromptType.SUMMARIZATION,
            system_prompt="You are an expert at creating concise, accurate summaries of financial documents.",
            template="""
Summarize the following text in {max_length} words or less.

TEXT:
{text}

Provide:
1. Brief summary
2. 3-5 key points
3. Important figures/dates""",
            variables=["text", "max_length"],
            json_schema=summary_schema,
            temperature=0.5,
            max_tokens=500
        )
        self.register_template(summary_template)
        
        # ============= REPORT GENERATION =============
        report_schema = JSONSchema(
            schema_type="report",
            required_fields=["title", "executive_summary", "sections", "recommendation"],
            properties={
                "title": {"type": "string"},
                "executive_summary": {"type": "string"},
                "sections": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "heading": {"type": "string"},
                            "content": {"type": "string"}
                        }
                    }
                },
                "recommendation": {"type": "string"}
            }
        )
        
        report_template = PromptTemplate(
            name="report_generation",
            prompt_type=PromptType.REPORT_GENERATION,
            system_prompt="You are an investment analyst. Generate professional, structured investment reports.",
            template="""
Create a structured investment report based on:

QUERY: {query}
ANALYSIS: {analysis}
DATA: {data}

Structure:
1. Executive Summary (2-3 sentences)
2. Key Findings (3-5 sections)
3. Risk Assessment
4. Investment Recommendation""",
            variables=["query", "analysis", "data"],
            json_schema=report_schema,
            temperature=0.4,
            max_tokens=2000
        )
        self.register_template(report_template)
        
        # ============= VALIDATION/FACT-CHECKING =============
        validation_schema = JSONSchema(
            schema_type="validation",
            required_fields=["is_valid", "issues", "suggestions"],
            properties={
                "is_valid": {"type": "boolean"},
                "issues": {"type": "array", "items": {"type": "string"}},
                "suggestions": {"type": "array", "items": {"type": "string"}}
            }
        )
        
        validation_template = PromptTemplate(
            name="validation",
            prompt_type=PromptType.VALIDATION,
            system_prompt="You are a fact-checker. Verify claims against evidence.",
            template="""
Validate this answer against the provided context:

ANSWER: {answer}

CONTEXT: {context}

Check for:
1. Factual accuracy
2. Logical consistency
3. Missing information""",
            variables=["answer", "context"],
            json_schema=validation_schema,
            temperature=0.2,  # Very low for accuracy
            max_tokens=400
        )
        self.register_template(validation_template)
        
        # ============= ENTITY EXTRACTION =============
        entity_schema = JSONSchema(
            schema_type="entities",
            required_fields=["companies", "people", "dates", "financial_metrics"],
            properties={
                "companies": {"type": "array", "items": {"type": "string"}},
                "people": {"type": "array", "items": {"type": "string"}},
                "dates": {"type": "array", "items": {"type": "string"}},
                "financial_metrics": {"type": "array", "items": {"type": "string"}}
            }
        )
        
        entity_template = PromptTemplate(
            name="entity_extraction",
            prompt_type=PromptType.ENTITY_EXTRACTION,
            system_prompt="You are an NLP expert. Extract financial entities precisely.",
            template="""
Extract all entities from this text:

TEXT: {text}

Identify:
1. Company/Organization names
2. People names
3. Dates/Time periods
4. Financial metrics (revenue, profit, etc.)""",
            variables=["text"],
            json_schema=entity_schema,
            temperature=0.1,
            max_tokens=300
        )
        self.register_template(entity_template)
        
        logger.info("✅ Default templates registered")
    
    def register_template(self, template: PromptTemplate) -> None:
        """Register a new prompt template"""
        self.templates[template.name] = template
        logger.info(f"📝 Registered prompt template: {template.name}")
    
    def get_template(self, name: str) -> Optional[PromptTemplate]:
        """Get template by name"""
        return self.templates.get(name)
    
    def get_templates_by_type(self, prompt_type: PromptType) -> List[PromptTemplate]:
        """Get all templates of a specific type"""
        return [t for t in self.templates.values() if t.prompt_type == prompt_type]
    
    def list_all_templates(self) -> Dict[str, Dict[str, Any]]:
        """List all templates with metadata"""
        return {
            name: {
                "type": template.prompt_type.value,
                "variables": template.variables,
                "has_json_schema": template.json_schema is not None,
                "temperature": template.temperature,
                "max_tokens": template.max_tokens
            }
            for name, template in self.templates.items()
        }


def get_prompt_template_manager() -> PromptTemplateManager:
    """Get or create prompt template manager"""
    if not hasattr(get_prompt_template_manager, '_instance'):
        get_prompt_template_manager._instance = PromptTemplateManager()
    return get_prompt_template_manager._instance
