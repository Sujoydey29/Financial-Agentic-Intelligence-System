"""Tool Router Agent - Routes queries to appropriate agents and tools with ReAct prompting"""
import logging
from typing import Dict, List, Optional, Any, Callable
import json

logger = logging.getLogger(__name__)


class Tool:
    """Represents an agent tool"""
    
    def __init__(self, name: str, description: str, handler: Callable, required_params: List[str] = None):
        self.name = name
        self.description = description
        self.handler = handler
        self.required_params = required_params or []
    
    def __repr__(self) -> str:
        return f"Tool(name='{self.name}', description='{self.description}')"


class ToolRouterAgent:
    """
    Tool Router Agent - Routes queries to appropriate tools using ReAct prompting
    
    Uses Reason-Act paradigm:
    1. REASON: Analyze query and decide which tool(s) to use
    2. ACT: Execute the selected tool
    3. OBSERVE: Check result and decide next step
    
    Responsibilities:
    1. Tool selection based on query intent and entities
    2. Parameter extraction and validation
    3. Tool execution orchestration
    4. Result interpretation
    5. Error handling and fallback
    """
    
    def __init__(self):
        self.tools: Dict[str, Tool] = {}
        self.tool_chain: List[str] = []  # Ordered execution chain
        self.conversation_history: List[Dict] = []
        
        logger.info("✅ ToolRouterAgent initialized")
    
    def register_tool(self, tool: Tool) -> None:
        """Register a new tool"""
        self.tools[tool.name] = tool
        logger.info(f"🔧 Registered tool: {tool.name}")
    
    def register_agent_as_tool(self, agent_name: str, agent_func: Callable, description: str) -> None:
        """Register an entire agent as a tool"""
        tool = Tool(
            name=agent_name,
            description=description,
            handler=agent_func,
            required_params=["query", "context"]
        )
        self.register_tool(tool)
    
    async def route_and_execute(
        self,
        query: str,
        context: Dict[str, Any],
        max_steps: int = 5
    ) -> Dict[str, Any]:
        """
        Route query to appropriate tools and execute
        
        Args:
            query: User query
            context: Current context (entities, analysis, etc.)
            max_steps: Maximum reasoning steps
            
        Returns:
            Tool execution results
        """
        try:
            logger.info(f"🎯 ToolRouterAgent: Routing query - {query[:60]}...")
            
            execution_result = {
                "query": query,
                "reasoning_steps": [],
                "tool_executions": [],
                "final_result": None,
                "status": "in_progress"
            }
            
            # Step 1: REASON - Analyze query and select tools
            reasoning = await self._reason_about_tools(query, context)
            execution_result["reasoning_steps"].append(reasoning)
            
            logger.info(f"💭 Reasoning: {reasoning.get('thought', '')}")
            
            selected_tools = reasoning.get("selected_tools", [])
            
            if not selected_tools:
                logger.warning("⚠️ No suitable tools found")
                execution_result["status"] = "no_tools_selected"
                return execution_result
            
            # Step 2-N: ACT & OBSERVE loop
            for step in range(min(len(selected_tools), max_steps)):
                tool_name = selected_tools[step]
                
                if tool_name not in self.tools:
                    logger.error(f"❌ Tool not found: {tool_name}")
                    continue
                
                tool = self.tools[tool_name]
                
                # Execute tool
                execution = await self._execute_tool(
                    tool=tool,
                    query=query,
                    context=context,
                    step=step
                )
                
                execution_result["tool_executions"].append(execution)
                
                logger.info(f"✅ Tool executed: {tool_name}")
                
                # Update context with results
                if execution.get("status") == "success":
                    context.update(execution.get("result", {}))
                    execution_result["final_result"] = execution.get("result")
                
                # Check if we should continue
                if execution.get("is_final", False):
                    logger.info("🏁 Final tool executed, stopping")
                    break
            
            execution_result["status"] = "completed"
            return execution_result
            
        except Exception as e:
            logger.error(f"❌ ToolRouterAgent error: {e}")
            return {
                "query": query,
                "status": "failed",
                "error": str(e),
                "tool_executions": []
            }
    
    async def _reason_about_tools(
        self,
        query: str,
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        REASON step: Analyze query and select appropriate tools
        
        Uses ReAct-style reasoning:
        - Thought: What should I do?
        - Action: Which tool to use?
        - Justification: Why?
        """
        try:
            reasoning = {
                "step": "reason",
                "thought": f"Analyzing query: '{query}'",
                "observations": [],
                "selected_tools": [],
                "tool_justifications": {}
            }
            
            query_lower = query.lower()
            
            # Analyze query intent and entities
            entities = context.get("entities", {})
            intent = context.get("intent", "search")
            
            reasoning["observations"].append(f"Query intent: {intent}")
            reasoning["observations"].append(f"Extracted entities: {entities}")
            
            # Tool selection logic
            tool_scores = {}
            
            for tool_name, tool in self.tools.items():
                score = 0
                justification = []
                
                # Check tool applicability
                if "retrieval" in tool_name.lower() and ("search" in intent or "find" in query_lower):
                    score += 3
                    justification.append("Query requires document retrieval")
                
                if "timeseries" in tool_name.lower() and ("price" in query_lower or "forecast" in query_lower):
                    score += 3
                    justification.append("Query involves financial forecasting")
                
                if "answer" in tool_name.lower() and score > 0:
                    score += 2
                    justification.append("Always needed for answer generation")
                
                if "validation" in tool_name.lower() and score > 0:
                    score += 1
                    justification.append("Ensures answer quality")
                
                if "ingestion" in tool_name.lower() and ("fetch" in query_lower or "get" in query_lower):
                    score += 3
                    justification.append("Query requires document fetching")
                
                if score > 0:
                    tool_scores[tool_name] = score
                    reasoning["tool_justifications"][tool_name] = justification
            
            # Sort tools by score
            sorted_tools = sorted(tool_scores.items(), key=lambda x: x[1], reverse=True)
            reasoning["selected_tools"] = [tool[0] for tool in sorted_tools[:3]]  # Top 3 tools
            
            reasoning["action"] = f"Will execute tools in order: {reasoning['selected_tools']}"
            
            logger.info(f"💭 Reasoning complete - Selected {len(reasoning['selected_tools'])} tools")
            
            return reasoning
            
        except Exception as e:
            logger.error(f"❌ Reasoning error: {e}")
            return {
                "step": "reason",
                "status": "error",
                "error": str(e),
                "selected_tools": []
            }
    
    async def _execute_tool(
        self,
        tool: Tool,
        query: str,
        context: Dict[str, Any],
        step: int
    ) -> Dict[str, Any]:
        """
        ACT step: Execute the selected tool
        
        Handles:
        - Parameter extraction and validation
        - Tool invocation
        - Error handling
        - Result formatting
        """
        try:
            logger.info(f"🔨 Executing tool: {tool.name} (step {step + 1})")
            
            execution = {
                "step": step,
                "tool_name": tool.name,
                "tool_description": tool.description,
                "status": "pending",
                "parameters": {},
                "result": None,
                "error": None,
                "execution_time": 0,
                "is_final": False
            }
            
            # Extract parameters for this tool
            parameters = self._extract_tool_parameters(tool, query, context)
            execution["parameters"] = parameters
            
            # Validate parameters
            if not self._validate_parameters(tool, parameters):
                execution["status"] = "failed"
                execution["error"] = f"Missing required parameters: {tool.required_params}"
                return execution
            
            # Execute tool
            import time
            start_time = time.time()
            
            result = await tool.handler(
                query=query,
                context=context,
                **parameters
            )
            
            execution["execution_time"] = time.time() - start_time
            
            if result:
                execution["status"] = "success"
                execution["result"] = result
                
                # Check if this is a final tool
                if tool.name in ["answer_generation", "report_writer"]:
                    execution["is_final"] = True
            else:
                execution["status"] = "no_result"
            
            logger.info(f"✅ Tool execution completed in {execution['execution_time']:.2f}s")
            
            return execution
            
        except Exception as e:
            logger.error(f"❌ Tool execution error: {e}")
            return {
                "step": step,
                "tool_name": tool.name,
                "status": "error",
                "error": str(e),
                "execution_time": 0,
                "result": None
            }
    
    def _extract_tool_parameters(
        self,
        tool: Tool,
        query: str,
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Extract parameters for tool execution"""
        parameters = {}
        
        for param in tool.required_params:
            if param == "query":
                parameters["query"] = query
            elif param == "context":
                parameters["context"] = context
            elif param in context:
                parameters[param] = context[param]
            else:
                # Attempt to extract from query or context
                if param == "entities":
                    parameters[param] = context.get("entities", {})
                elif param == "strategy":
                    parameters[param] = context.get("retrieval_strategy", {})
                elif param == "documents":
                    parameters[param] = context.get("documents", [])
        
        return parameters
    
    def _validate_parameters(self, tool: Tool, parameters: Dict[str, Any]) -> bool:
        """Validate tool parameters"""
        for required_param in tool.required_params:
            if required_param not in parameters:
                return False
        return True
    
    def get_tools_summary(self) -> List[Dict[str, str]]:
        """Get summary of available tools"""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.required_params
            }
            for tool in self.tools.values()
        ]
