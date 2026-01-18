"""Custom Report Templates - Dynamic template creation and management"""
import logging
from typing import List, Dict, Optional, Any
from datetime import datetime
import json

logger = logging.getLogger(__name__)


class ReportTemplate:
    """Represents a report template"""
    
    def __init__(self, template_id: str, name: str, description: str,
                 sections: List[Dict[str, Any]], instructions: str = ""):
        self.template_id = template_id
        self.name = name
        self.description = description
        self.sections = sections  # List of section definitions
        self.instructions = instructions  # LLM instructions for generation
        self.created_at = datetime.now()
        self.is_custom = True
        self.usage_count = 0
    
    def get_section_names(self) -> List[str]:
        """Get names of all sections"""
        return [s["name"] for s in self.sections if "name" in s]
    
    def get_section_by_name(self, name: str) -> Optional[Dict]:
        """Get section by name"""
        for section in self.sections:
            if section.get("name") == name:
                return section
        return None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "template_id": self.template_id,
            "name": self.name,
            "description": self.description,
            "sections": self.sections,
            "instructions": self.instructions,
            "created_at": self.created_at.isoformat(),
            "is_custom": self.is_custom,
            "usage_count": self.usage_count
        }


class TemplateBuilder:
    """Builder for creating custom templates"""
    
    def __init__(self):
        """Initialize builder"""
        self.current_template: Optional[ReportTemplate] = None
        logger.info("✅ TemplateBuilder initialized")
    
    def create_new_template(self, template_id: str, name: str, 
                           description: str = "") -> bool:
        """Start creating a new template"""
        try:
            self.current_template = ReportTemplate(template_id, name, description, [])
            logger.info(f"📋 Started new template: {name}")
            return True
        except Exception as e:
            logger.error(f"Template creation error: {e}")
            return False
    
    def add_section(self, section_name: str, section_type: str = "text",
                   prompt: str = "", required: bool = True) -> bool:
        """Add a section to current template"""
        try:
            if self.current_template is None:
                logger.error("No template in progress")
                return False
            
            section = {
                "name": section_name,
                "type": section_type,  # text, bullet_points, table, chart
                "prompt": prompt,
                "required": required,
                "order": len(self.current_template.sections)
            }
            
            self.current_template.sections.append(section)
            logger.info(f"➕ Added section: {section_name}")
            return True
        except Exception as e:
            logger.error(f"Section addition error: {e}")
            return False
    
    def set_instructions(self, instructions: str) -> bool:
        """Set LLM instructions"""
        try:
            if self.current_template is None:
                return False
            
            self.current_template.instructions = instructions
            return True
        except Exception as e:
            logger.error(f"Instructions error: {e}")
            return False
    
    def build(self) -> Optional[ReportTemplate]:
        """Build and return the template"""
        try:
            if self.current_template is None:
                return None
            
            if len(self.current_template.sections) == 0:
                logger.warning("Template has no sections")
            
            template = self.current_template
            self.current_template = None
            logger.info(f"✅ Built template: {template.name}")
            return template
        except Exception as e:
            logger.error(f"Build error: {e}")
            return None


class TemplateManager:
    """Manages report templates"""
    
    def __init__(self):
        """Initialize manager"""
        self.templates: Dict[str, ReportTemplate] = {}
        self._setup_default_templates()
        logger.info("✅ TemplateManager initialized")
    
    def _setup_default_templates(self):
        """Setup default templates"""
        try:
            # Investment Memo Template
            memo_sections = [
                {"name": "Executive Summary", "type": "text", "required": True},
                {"name": "Company Overview", "type": "text", "required": True},
                {"name": "Financial Analysis", "type": "bullet_points", "required": True},
                {"name": "Key Risks", "type": "bullet_points", "required": True},
                {"name": "Upside Catalysts", "type": "bullet_points", "required": False},
                {"name": "Valuation", "type": "text", "required": False},
                {"name": "Conclusion & Recommendation", "type": "text", "required": True},
            ]
            
            memo = ReportTemplate(
                "investment_memo",
                "Investment Memo",
                "Comprehensive investment analysis and recommendation",
                memo_sections,
                "Generate a professional investment memo with analysis"
            )
            memo.is_custom = False
            self.templates["investment_memo"] = memo
            
            # Market Research Template
            research_sections = [
                {"name": "Market Overview", "type": "text", "required": True},
                {"name": "Key Trends", "type": "bullet_points", "required": True},
                {"name": "Competitive Landscape", "type": "text", "required": True},
                {"name": "Market Size & Growth", "type": "text", "required": False},
                {"name": "Opportunities", "type": "bullet_points", "required": True},
                {"name": "Risks & Challenges", "type": "bullet_points", "required": True},
            ]
            
            research = ReportTemplate(
                "market_research",
                "Market Research Report",
                "Detailed market analysis and research",
                research_sections,
                "Generate a comprehensive market research report"
            )
            research.is_custom = False
            self.templates["market_research"] = research
            
            logger.info("✅ Default templates loaded")
        except Exception as e:
            logger.error(f"Default templates error: {e}")
    
    def add_template(self, template: ReportTemplate) -> bool:
        """Add a template"""
        try:
            if template.template_id in self.templates:
                logger.warning(f"Template already exists: {template.template_id}")
                return False
            
            self.templates[template.template_id] = template
            logger.info(f"✅ Added template: {template.name}")
            return True
        except Exception as e:
            logger.error(f"Addition error: {e}")
            return False
    
    def get_template(self, template_id: str) -> Optional[ReportTemplate]:
        """Get a template"""
        try:
            return self.templates.get(template_id)
        except Exception as e:
            logger.error(f"Retrieval error: {e}")
            return None
    
    def list_templates(self, custom_only: bool = False) -> List[Dict]:
        """List all templates"""
        try:
            templates = list(self.templates.values())
            
            if custom_only:
                templates = [t for t in templates if t.is_custom]
            
            return [t.to_dict() for t in templates]
        except Exception as e:
            logger.error(f"Listing error: {e}")
            return []
    
    def delete_template(self, template_id: str) -> bool:
        """Delete a custom template"""
        try:
            if template_id not in self.templates:
                return False
            
            template = self.templates[template_id]
            
            if not template.is_custom:
                logger.warning("Cannot delete default template")
                return False
            
            del self.templates[template_id]
            logger.info(f"✅ Deleted template: {template_id}")
            return True
        except Exception as e:
            logger.error(f"Deletion error: {e}")
            return False
    
    def update_template(self, template_id: str, **kwargs) -> bool:
        """Update a template"""
        try:
            if template_id not in self.templates:
                return False
            
            template = self.templates[template_id]
            
            if "name" in kwargs:
                template.name = kwargs["name"]
            if "description" in kwargs:
                template.description = kwargs["description"]
            if "sections" in kwargs:
                template.sections = kwargs["sections"]
            if "instructions" in kwargs:
                template.instructions = kwargs["instructions"]
            
            logger.info(f"✅ Updated template: {template_id}")
            return True
        except Exception as e:
            logger.error(f"Update error: {e}")
            return False
    
    def get_statistics(self) -> Dict:
        """Get template statistics"""
        try:
            total_templates = len(self.templates)
            custom_templates = sum(1 for t in self.templates.values() if t.is_custom)
            total_usage = sum(t.usage_count for t in self.templates.values())
            
            return {
                "total_templates": total_templates,
                "custom_templates": custom_templates,
                "default_templates": total_templates - custom_templates,
                "total_usage": total_usage
            }
        except Exception as e:
            logger.error(f"Statistics error: {e}")
            return {}


class ReportGenerator:
    """Generates reports from templates"""
    
    def __init__(self, template_manager: TemplateManager):
        """Initialize generator"""
        self.template_manager = template_manager
        logger.info("✅ ReportGenerator initialized")
    
    async def generate_report(self, template_id: str, context: Dict[str, Any],
                             llm_service) -> Optional[Dict]:
        """
        Generate a report from template
        
        Args:
            template_id: Template ID
            context: Context data for report generation
            llm_service: LLM service for content generation
            
        Returns:
            Generated report
        """
        try:
            template = self.template_manager.get_template(template_id)
            if not template:
                logger.error(f"Template not found: {template_id}")
                return None
            
            logger.info(f"📄 Generating report from template: {template.name}")
            
            report = {
                "template_id": template_id,
                "template_name": template.name,
                "generated_at": datetime.now().isoformat(),
                "sections": {}
            }
            
            # Generate each section
            for section in template.sections:
                section_name = section.get("name")
                section_type = section.get("type")
                
                # Build prompt for LLM
                prompt = f"""Generate a {section_type} section for a report titled '{section_name}'.
                Context: {json.dumps(context)}
                Instructions: {template.instructions}
                Provide only the {section_type} content, no headers."""
                
                # Call LLM
                try:
                    content = llm_service.generate(prompt)
                except Exception as e:
                    logger.warning(f"LLM generation error for section {section_name}: {e}")
                    content = f"[Unable to generate {section_name}]"
                
                report["sections"][section_name] = {
                    "type": section_type,
                    "content": content
                }
            
            # Update usage count
            template.usage_count += 1
            
            logger.info(f"✅ Report generated: {len(report['sections'])} sections")
            return report
        
        except Exception as e:
            logger.error(f"Report generation error: {e}")
            return None


# Global instances
_template_manager: Optional[TemplateManager] = None


def get_template_manager() -> TemplateManager:
    """Get or create template manager"""
    global _template_manager
    if _template_manager is None:
        _template_manager = TemplateManager()
    return _template_manager
