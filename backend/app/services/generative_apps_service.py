"""Generative AI Apps Service - Real LLM integration with customizable templates"""
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime
import json
import pickle
from pathlib import Path

from app.services.llm_service import get_llm_service

logger = logging.getLogger(__name__)


class TemplateManager:
    """Manages customizable report templates"""
    
    def __init__(self, model_dir: str = "./ml_models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        self.templates = self._initialize_default_templates()
        self.templates_path = self.model_dir / "report_templates.pkl"
        self._load_if_exists()
    
    def _initialize_default_templates(self) -> Dict:
        """Initialize default report templates"""
        return {
            "investment_memo": {
                "name": "Investment Memo",
                "sections": [
                    {
                        "id": "executive_summary",
                        "title": "Executive Summary",
                        "prompt_template": "Provide a concise executive summary of the investment opportunity for {company}. Include key thesis, investment amount recommended, and expected returns.",
                        "max_tokens": 400
                    },
                    {
                        "id": "investment_thesis",
                        "title": "Investment Thesis",
                        "prompt_template": "Detail the investment thesis for {company}. Explain the key drivers, competitive advantages, and market opportunity.",
                        "max_tokens": 600
                    },
                    {
                        "id": "financial_analysis",
                        "title": "Financial Analysis",
                        "prompt_template": "Analyze the financial metrics for {company}. Include revenue growth, profitability, cash flow analysis, and key ratios.",
                        "max_tokens": 500
                    },
                    {
                        "id": "risks_and_catalysts",
                        "title": "Risks & Catalysts",
                        "prompt_template": "Identify key risks and potential catalysts for {company}. Include market risks, operational risks, and positive catalysts.",
                        "max_tokens": 500
                    },
                    {
                        "id": "valuation_analysis",
                        "title": "Valuation Analysis",
                        "prompt_template": "Perform valuation analysis for {company}. Use DCF, comparable companies, and precedent transactions approaches.",
                        "max_tokens": 500
                    },
                    {
                        "id": "recommendation",
                        "title": "Recommendation",
                        "prompt_template": "Provide investment recommendation for {company}. Include rating (BUY/HOLD/SELL), target price, and key metrics to watch.",
                        "max_tokens": 300
                    }
                ]
            },
            "market_summary": {
                "name": "Daily Market Summary",
                "sections": [
                    {
                        "id": "market_overview",
                        "title": "Market Overview",
                        "prompt_template": "Provide a summary of today's market performance. Include major indices, sector performance, and overall market sentiment.",
                        "max_tokens": 400
                    },
                    {
                        "id": "key_movers",
                        "title": "Key Movers",
                        "prompt_template": "Highlight the top gainers and losers today. Explain why these stocks moved and what are the implications.",
                        "max_tokens": 500
                    },
                    {
                        "id": "economic_news",
                        "title": "Economic News & Data",
                        "prompt_template": "Summarize important economic news and data releases today. Include inflation, employment, GDP, and policy decisions.",
                        "max_tokens": 400
                    },
                    {
                        "id": "sector_analysis",
                        "title": "Sector Analysis",
                        "prompt_template": "Analyze sector performance and trends. Identify which sectors are outperforming and why.",
                        "max_tokens": 400
                    },
                    {
                        "id": "global_markets",
                        "title": "Global Markets",
                        "prompt_template": "Cover international market performance. Include major exchanges, currency movements, and geopolitical impacts.",
                        "max_tokens": 400
                    },
                    {
                        "id": "outlook",
                        "title": "Market Outlook",
                        "prompt_template": "Provide outlook for tomorrow's market. Include key events to watch, technical levels, and trading signals.",
                        "max_tokens": 300
                    }
                ]
            },
            "research_report": {
                "name": "Research Report",
                "sections": [
                    {
                        "id": "introduction",
                        "title": "Introduction",
                        "prompt_template": "Write an introduction for research report on {topic}. Include background, relevance, and report structure.",
                        "max_tokens": 300
                    },
                    {
                        "id": "literature_review",
                        "title": "Literature Review",
                        "prompt_template": "Provide literature review on {topic}. Summarize key studies, findings, and research gaps.",
                        "max_tokens": 600
                    },
                    {
                        "id": "methodology",
                        "title": "Methodology",
                        "prompt_template": "Describe research methodology for {topic}. Include data sources, analytical approach, and limitations.",
                        "max_tokens": 400
                    },
                    {
                        "id": "findings",
                        "title": "Key Findings",
                        "prompt_template": "Present key findings from research on {topic}. Use data and evidence to support conclusions.",
                        "max_tokens": 600
                    },
                    {
                        "id": "implications",
                        "title": "Implications & Recommendations",
                        "prompt_template": "Discuss implications and recommendations based on {topic} research. Include actionable insights.",
                        "max_tokens": 500
                    }
                ]
            },
            "equity_research": {
                "name": "Equity Research Note",
                "sections": [
                    {
                        "id": "rating_and_price",
                        "title": "Rating & Price Target",
                        "prompt_template": "Provide investment rating and price target for {company}. Include rationale and base/bull/bear cases.",
                        "max_tokens": 400
                    },
                    {
                        "id": "earnings_forecast",
                        "title": "Earnings Forecast",
                        "prompt_template": "Forecast earnings for {company}. Include revenue, EBITDA, net income projections for next 3 years.",
                        "max_tokens": 500
                    },
                    {
                        "id": "sum_of_parts",
                        "title": "Sum of Parts Valuation",
                        "prompt_template": "Perform sum of parts valuation for {company}. Break down by business segments and assign valuations.",
                        "max_tokens": 500
                    },
                    {
                        "id": "investment_highlights",
                        "title": "Investment Highlights",
                        "prompt_template": "List key investment highlights for {company}. Include positive catalysts and growth drivers.",
                        "max_tokens": 400
                    },
                    {
                        "id": "risks",
                        "title": "Risk Factors",
                        "prompt_template": "Outline risk factors for {company}. Include execution risks, market risks, and macroeconomic risks.",
                        "max_tokens": 400
                    }
                ]
            }
        }
    
    def get_template(self, template_name: str) -> Optional[Dict]:
        """Get template by name"""
        return self.templates.get(template_name)
    
    def list_templates(self) -> List[Dict]:
        """List all available templates"""
        return [
            {
                "id": name,
                "name": template["name"],
                "sections_count": len(template["sections"])
            }
            for name, template in self.templates.items()
        ]
    
    def create_custom_template(self, template_id: str, template_data: Dict) -> Dict:
        """Create a custom template"""
        self.templates[template_id] = template_data
        self._save_templates()
        
        logger.info(f"✅ Custom template created: {template_id}")
        return {"status": "success", "template_id": template_id}
    
    def update_template(self, template_id: str, template_data: Dict) -> Dict:
        """Update existing template"""
        if template_id not in self.templates:
            return {"status": "error", "message": "Template not found"}
        
        self.templates[template_id] = template_data
        self._save_templates()
        
        logger.info(f"✅ Template updated: {template_id}")
        return {"status": "success", "template_id": template_id}
    
    def _save_templates(self):
        """Save templates to disk"""
        try:
            with open(self.templates_path, 'wb') as f:
                pickle.dump(self.templates, f)
            logger.info(f"✅ Templates saved")
        except Exception as e:
            logger.error(f"❌ Save error: {e}")
    
    def _load_if_exists(self):
        """Load templates if they exist"""
        try:
            if self.templates_path.exists():
                with open(self.templates_path, 'rb') as f:
                    self.templates = pickle.load(f)
                logger.info(f"✅ Templates loaded")
        except Exception as e:
            logger.warning(f"⚠️ Could not load templates: {e}")


class GenerativeAppsService:
    """
    Service for generating AI-powered reports and documents
    Supports:
    - Investment memos
    - Market summaries
    - Research reports
    - Equity research notes
    """
    
    def __init__(self):
        self.llm_service = get_llm_service()
        self.template_manager = TemplateManager()
        self.generation_history = []
        self.generation_history_path = Path("./ml_models/generation_history.pkl")
    
    async def generate_report(self, report_type: str, context: Dict, 
                            template_id: Optional[str] = None) -> Dict:
        """
        Generate a report using LLM and template
        
        Args:
            report_type: Type of report to generate
            context: Context data (company name, analysis results, etc.)
            template_id: Optional custom template ID
            
        Returns:
            Generated report with all sections
        """
        try:
            logger.info(f"🔄 Generating {report_type} report...")
            
            # Get template
            if not template_id:
                template_id = self._map_report_type_to_template(report_type)
            
            template = self.template_manager.get_template(template_id)
            if not template:
                return {"status": "error", "message": f"Template '{template_id}' not found"}
            
            # Generate sections
            report_sections = {}
            for section in template["sections"]:
                section_id = section["id"]
                section_content = await self._generate_section(
                    section, context
                )
                report_sections[section_id] = section_content
            
            # Build final report
            report = {
                "id": f"report_{datetime.now().timestamp()}",
                "type": report_type,
                "template": template_id,
                "title": template["name"],
                "generated_at": datetime.now().isoformat(),
                "context": context,
                "sections": report_sections,
                "metadata": {
                    "total_sections": len(template["sections"]),
                    "total_words": self._count_words(report_sections),
                    "llm_model": self.llm_service.get_provider_info().get("provider", "unknown")
                }
            }
            
            # Save to history
            self._save_to_history(report)
            
            logger.info(f"✅ Report generated: {report['id']}")
            return {"status": "success", "report": report}
            
        except Exception as e:
            logger.error(f"❌ Report generation error: {e}")
            return {"status": "error", "message": str(e)}
    
    async def _generate_section(self, section: Dict, context: Dict) -> Dict:
        """Generate a single report section using LLM"""
        try:
            # Build prompt
            prompt_template = section["prompt_template"]
            
            # Replace placeholders with context values
            prompt = prompt_template
            for key, value in context.items():
                prompt = prompt.replace(f"{{{key}}}", str(value))
            
            # Call LLM
            max_tokens = section.get("max_tokens", 500)
            content = await self.llm_service.generate_async(
                prompt,
                max_tokens=max_tokens,
                temperature=0.7
            )
            
            return {
                "id": section["id"],
                "title": section["title"],
                "content": content,
                "word_count": len(content.split()),
                "generated_at": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.warning(f"⚠️ Section generation error: {e}")
            return {
                "id": section["id"],
                "title": section["title"],
                "content": f"Error generating content: {str(e)}",
                "error": True
            }
    
    async def generate_daily_market_summary(self) -> Dict:
        """Generate daily market summary automatically"""
        logger.info("📊 Generating daily market summary...")
        
        context = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "time": datetime.now().strftime("%H:%M:%S")
        }
        
        return await self.generate_report("market_summary", context)
    
    async def generate_investment_memo(self, company: str, analysis_data: Dict) -> Dict:
        """Generate investment memo for a company"""
        logger.info(f"💼 Generating investment memo for {company}...")
        
        context = {
            "company": company,
            **analysis_data
        }
        
        return await self.generate_report("investment_memo", context)
    
    async def batch_generate_reports(self, reports_config: List[Dict]) -> Dict:
        """
        Generate multiple reports in batch
        
        Args:
            reports_config: List of report configurations
                [
                    {
                        "type": "investment_memo",
                        "context": {...},
                        "template": "investment_memo"
                    },
                    ...
                ]
        """
        logger.info(f"🔄 Batch generating {len(reports_config)} reports...")
        
        results = []
        for config in reports_config:
            try:
                result = await self.generate_report(
                    config["type"],
                    config["context"],
                    config.get("template")
                )
                results.append(result)
            except Exception as e:
                logger.error(f"❌ Batch generation error: {e}")
                results.append({"status": "error", "message": str(e)})
        
        return {
            "status": "success",
            "total": len(reports_config),
            "generated": sum(1 for r in results if r.get("status") == "success"),
            "results": results
        }
    
    def get_generation_history(self, limit: int = 10) -> List[Dict]:
        """Get recent generation history"""
        self._load_history()
        
        history = self.generation_history[-limit:]
        return [
            {
                "id": r.get("id"),
                "type": r.get("type"),
                "generated_at": r.get("generated_at"),
                "word_count": r.get("metadata", {}).get("total_words", 0)
            }
            for r in history
        ]
    
    def export_report(self, report_id: str, format: str = "json") -> Dict:
        """Export report in various formats"""
        self._load_history()
        
        # Find report in history
        report = None
        for r in self.generation_history:
            if r.get("id") == report_id:
                report = r
                break
        
        if not report:
            return {"status": "error", "message": "Report not found"}
        
        if format == "json":
            return {"status": "success", "data": json.dumps(report, indent=2)}
        elif format == "text":
            return {"status": "success", "data": self._format_as_text(report)}
        elif format == "html":
            return {"status": "success", "data": self._format_as_html(report)}
        else:
            return {"status": "error", "message": f"Unknown format: {format}"}
    
    def _map_report_type_to_template(self, report_type: str) -> str:
        """Map report type to template ID"""
        mapping = {
            "memo": "investment_memo",
            "market": "market_summary",
            "research": "research_report",
            "equity": "equity_research"
        }
        return mapping.get(report_type, "investment_memo")
    
    def _count_words(self, sections: Dict) -> int:
        """Count total words in report"""
        total = 0
        for section in sections.values():
            if isinstance(section, dict) and "content" in section:
                total += len(section["content"].split())
        return total
    
    def _format_as_text(self, report: Dict) -> str:
        """Format report as plain text"""
        lines = []
        lines.append(f"{'='*60}")
        lines.append(report.get("title", "Report"))
        lines.append(f"Generated: {report.get('generated_at')}")
        lines.append(f"{'='*60}\n")
        
        for section in report.get("sections", {}).values():
            lines.append(f"\n## {section.get('title', 'Section')}")
            lines.append(f"{'-'*40}")
            lines.append(section.get("content", ""))
        
        return "\n".join(lines)
    
    def _format_as_html(self, report: Dict) -> str:
        """Format report as HTML"""
        html = f"""
        <html>
        <head>
            <title>{report.get('title', 'Report')}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                h1 {{ color: #333; border-bottom: 2px solid #0066cc; }}
                h2 {{ color: #0066cc; margin-top: 30px; }}
                .meta {{ color: #666; font-size: 0.9em; }}
                .section {{ background: #f5f5f5; padding: 15px; border-radius: 5px; margin: 15px 0; }}
            </style>
        </head>
        <body>
            <h1>{report.get('title', 'Report')}</h1>
            <div class='meta'>Generated: {report.get('generated_at')}</div>
        """
        
        for section in report.get("sections", {}).values():
            html += f"""
            <div class='section'>
                <h2>{section.get('title', 'Section')}</h2>
                <p>{section.get('content', '')}</p>
            </div>
            """
        
        html += "</body></html>"
        return html
    
    def _save_to_history(self, report: Dict):
        """Save report to history"""
        try:
            self._load_history()
            self.generation_history.append(report)
            
            with open(self.generation_history_path, 'wb') as f:
                pickle.dump(self.generation_history, f)
            
            logger.info(f"✅ Report saved to history: {report['id']}")
        except Exception as e:
            logger.warning(f"⚠️ Failed to save to history: {e}")
    
    def _load_history(self):
        """Load generation history"""
        try:
            if self.generation_history_path.exists():
                with open(self.generation_history_path, 'rb') as f:
                    self.generation_history = pickle.load(f)
        except Exception as e:
            logger.warning(f"⚠️ Could not load history: {e}")
            self.generation_history = []


# Singleton instance
_generative_apps_instance = None


def get_generative_apps_service() -> GenerativeAppsService:
    """Get singleton instance of generative apps service"""
    global _generative_apps_instance
    if _generative_apps_instance is None:
        _generative_apps_instance = GenerativeAppsService()
    return _generative_apps_instance
