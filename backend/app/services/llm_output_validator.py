"""LLM Output Validator - JSON schema enforcement and validation"""
import logging
import json
import re
from typing import Dict, Any, Optional, Tuple
from jsonschema import validate, ValidationError, Draft7Validator

logger = logging.getLogger(__name__)


class OutputValidator:
    """Validates LLM output against JSON schemas"""
    
    def __init__(self):
        self.validation_stats = {
            "total_validations": 0,
            "successful": 0,
            "failed": 0,
            "auto_corrected": 0
        }
    
    def validate_output(
        self,
        output: str,
        schema: Dict[str, Any],
        strict: bool = False
    ) -> Tuple[bool, Dict[str, Any], str]:
        """
        Validate LLM output against JSON schema
        
        Args:
            output: Raw LLM output (may be malformed JSON)
            schema: JSON schema to validate against
            strict: If True, don't attempt auto-correction
            
        Returns:
            (is_valid, parsed_data, error_message)
        """
        self.validation_stats["total_validations"] += 1
        
        try:
            # Step 1: Try to parse JSON
            parsed_data = self._extract_and_parse_json(output)
            
            if not parsed_data:
                if strict:
                    error = "No valid JSON found in output"
                    logger.warning(f"⚠️ Validation failed: {error}")
                    self.validation_stats["failed"] += 1
                    return False, {}, error
                
                # Attempt to auto-correct
                parsed_data = self._auto_correct_json(output)
                if not parsed_data:
                    error = "Could not auto-correct malformed JSON"
                    logger.error(f"❌ {error}")
                    self.validation_stats["failed"] += 1
                    return False, {}, error
                
                logger.info("🔧 Auto-corrected malformed JSON")
                self.validation_stats["auto_corrected"] += 1
            
            # Step 2: Validate against schema
            try:
                validate(instance=parsed_data, schema=schema)
                logger.info("✅ Output validation passed")
                self.validation_stats["successful"] += 1
                return True, parsed_data, ""
            
            except ValidationError as e:
                if strict:
                    error = f"Schema validation failed: {e.message}"
                    logger.error(f"❌ {error}")
                    self.validation_stats["failed"] += 1
                    return False, parsed_data, error
                
                # Try to auto-correct missing fields
                corrected_data = self._fill_missing_fields(parsed_data, schema)
                logger.info("🔧 Filled missing fields in output")
                self.validation_stats["auto_corrected"] += 1
                return True, corrected_data, "Auto-corrected missing fields"
        
        except Exception as e:
            error = f"Validation error: {str(e)}"
            logger.error(f"❌ {error}")
            self.validation_stats["failed"] += 1
            return False, {}, error
    
    def _extract_and_parse_json(self, output: str) -> Optional[Dict]:
        """Extract JSON from output and parse it"""
        try:
            # Try direct parsing first
            return json.loads(output)
        except json.JSONDecodeError:
            pass
        
        # Try to find JSON block (surrounded by ```json and ```)
        json_match = re.search(r'```json\s*(.*?)\s*```', output, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass
        
        # Try to find standalone JSON object
        json_match = re.search(r'\{.*\}', output, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass
        
        return None
    
    def _auto_correct_json(self, text: str) -> Optional[Dict]:
        """Attempt to auto-correct malformed JSON"""
        try:
            # Fix common issues
            corrected = text
            
            # Fix unquoted keys
            corrected = re.sub(r'(\w+):', r'"\1":', corrected)
            
            # Fix single quotes
            corrected = corrected.replace("'", '"')
            
            # Fix trailing commas
            corrected = re.sub(r',\s*}', '}', corrected)
            corrected = re.sub(r',\s*]', ']', corrected)
            
            # Try parsing
            return json.loads(corrected)
        except Exception as e:
            logger.debug(f"Auto-correction failed: {e}")
            return None
    
    def _fill_missing_fields(self, data: Dict, schema: Dict) -> Dict:
        """Fill missing required fields with defaults"""
        required_fields = schema.get("required", [])
        properties = schema.get("properties", {})
        
        for field in required_fields:
            if field not in data:
                # Get default based on type
                field_schema = properties.get(field, {})
                field_type = field_schema.get("type", "string")
                
                if field_type == "string":
                    data[field] = ""
                elif field_type == "number":
                    data[field] = 0.0
                elif field_type == "integer":
                    data[field] = 0
                elif field_type == "boolean":
                    data[field] = False
                elif field_type == "array":
                    data[field] = []
                elif field_type == "object":
                    data[field] = {}
                
                logger.warning(f"⚠️ Filled missing field: {field}")
        
        return data
    
    def get_validation_stats(self) -> Dict[str, Any]:
        """Get validation statistics"""
        total = self.validation_stats["total_validations"]
        if total == 0:
            return self.validation_stats
        
        return {
            **self.validation_stats,
            "success_rate": f"{(self.validation_stats['successful'] / total * 100):.1f}%",
            "auto_correction_rate": f"{(self.validation_stats['auto_corrected'] / total * 100):.1f}%"
        }
    
    def reset_stats(self):
        """Reset validation statistics"""
        self.validation_stats = {
            "total_validations": 0,
            "successful": 0,
            "failed": 0,
            "auto_corrected": 0
        }


class StructuredOutputProcessor:
    """Process and structure LLM outputs"""
    
    def __init__(self):
        self.validator = OutputValidator()
    
    def process_with_validation(
        self,
        raw_output: str,
        schema: Dict[str, Any],
        task_name: str = "output_processing"
    ) -> Tuple[bool, Dict[str, Any], str]:
        """
        Process raw LLM output with validation
        
        Returns:
            (success, processed_data, message)
        """
        logger.info(f"📋 Processing {task_name} with schema validation")
        
        is_valid, data, error = self.validator.validate_output(
            output=raw_output,
            schema=schema,
            strict=False  # Allow auto-correction
        )
        
        if not is_valid:
            logger.error(f"❌ {task_name} validation failed: {error}")
            return False, {}, error
        
        logger.info(f"✅ {task_name} processed successfully")
        return True, data, "Validation passed"
    
    def extract_structured_data(
        self,
        raw_output: str,
        schema: Dict[str, Any]
    ) -> Optional[Dict]:
        """Extract structured data from output, return None if invalid"""
        is_valid, data, _ = self.validator.validate_output(raw_output, schema)
        return data if is_valid else None


def get_output_validator() -> OutputValidator:
    """Get or create output validator"""
    if not hasattr(get_output_validator, '_instance'):
        get_output_validator._instance = OutputValidator()
    return get_output_validator._instance


def get_structured_processor() -> StructuredOutputProcessor:
    """Get or create structured processor"""
    if not hasattr(get_structured_processor, '_instance'):
        get_structured_processor._instance = StructuredOutputProcessor()
    return get_structured_processor._instance
