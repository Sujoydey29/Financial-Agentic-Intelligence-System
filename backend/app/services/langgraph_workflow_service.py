"""Full LangGraph Workflow Integration - Complete graph orchestration with cycle detection"""
import logging
import asyncio
from typing import Dict, List, Optional, Any, Callable
from datetime import datetime
from enum import Enum

logger = logging.getLogger(__name__)


class NodeStatus(Enum):
    """Node execution status"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class WorkflowNode:
    """Represents a workflow node (agent/function)"""
    
    def __init__(self, node_id: str, node_name: str, handler: Callable,
                 node_type: str = "agent", timeout: float = 300.0):
        self.node_id = node_id
        self.node_name = node_name
        self.handler = handler
        self.node_type = node_type  # agent, decision, function
        self.timeout = timeout
        self.status = NodeStatus.PENDING
        self.result: Optional[Any] = None
        self.error: Optional[str] = None
        self.execution_time = 0.0
    
    async def execute(self, state: Dict) -> Dict:
        """Execute node with timeout"""
        try:
            self.status = NodeStatus.RUNNING
            start_time = asyncio.get_event_loop().time()
            
            # Run with timeout
            result = await asyncio.wait_for(
                self.handler(state),
                timeout=self.timeout
            )
            
            self.execution_time = asyncio.get_event_loop().time() - start_time
            self.result = result
            self.status = NodeStatus.COMPLETED
            
            logger.info(f"✅ Node completed: {self.node_name} ({self.execution_time:.2f}s)")
            return result
        
        except asyncio.TimeoutError:
            self.status = NodeStatus.FAILED
            self.error = f"Timeout after {self.timeout}s"
            logger.error(f"❌ Node timeout: {self.node_name}")
            return {"error": self.error}
        
        except Exception as e:
            self.status = NodeStatus.FAILED
            self.error = str(e)
            logger.error(f"❌ Node error: {self.node_name} - {e}")
            return {"error": self.error}


class Edge:
    """Represents workflow edge with optional condition"""
    
    def __init__(self, from_node: str, to_node: str, 
                condition: Optional[Callable] = None, label: str = ""):
        self.from_node = from_node
        self.to_node = to_node
        self.condition = condition  # Optional condition function
        self.label = label
        self.is_conditional = condition is not None
    
    def should_traverse(self, state: Dict) -> bool:
        """Check if edge should be traversed"""
        try:
            if not self.is_conditional or self.condition is None:
                return True
            
            return self.condition(state)
        except Exception as e:
            logger.error(f"Condition evaluation error: {e}")
            return False


class CycleDetector:
    """Detects and prevents infinite loops in workflow"""
    
    def __init__(self, max_iterations: int = 10):
        self.max_iterations = max_iterations
        self.node_visit_counts: Dict[str, int] = {}
    
    def record_visit(self, node_id: str) -> bool:
        """
        Record node visit
        
        Returns:
            False if max iterations exceeded for this node
        """
        self.node_visit_counts[node_id] = self.node_visit_counts.get(node_id, 0) + 1
        
        if self.node_visit_counts[node_id] > self.max_iterations:
            logger.warning(f"⚠️ Node {node_id} exceeded max iterations ({self.max_iterations})")
            return False
        
        return True
    
    def reset(self):
        """Reset visit counts"""
        self.node_visit_counts.clear()
    
    def is_cycle_detected(self) -> bool:
        """Check if cycle detected"""
        return any(count > self.max_iterations 
                  for count in self.node_visit_counts.values())


class LangGraphWorkflow:
    """Complete LangGraph workflow orchestration"""
    
    def __init__(self, workflow_id: str, name: str):
        self.workflow_id = workflow_id
        self.name = name
        self.nodes: Dict[str, WorkflowNode] = {}
        self.edges: List[Edge] = []
        self.entry_node: Optional[str] = None
        self.exit_nodes: List[str] = []
        self.cycle_detector = CycleDetector()
        self.execution_history: List[Dict] = []
        logger.info(f"✅ Created workflow: {name}")
    
    def add_node(self, node_id: str, node_name: str, handler: Callable,
                node_type: str = "agent") -> bool:
        """Add a node to workflow"""
        try:
            if node_id in self.nodes:
                logger.warning(f"Node already exists: {node_id}")
                return False
            
            node = WorkflowNode(node_id, node_name, handler, node_type)
            self.nodes[node_id] = node
            logger.info(f"➕ Added node: {node_name}")
            return True
        except Exception as e:
            logger.error(f"Node addition error: {e}")
            return False
    
    def add_edge(self, from_node: str, to_node: str,
                condition: Optional[Callable] = None, label: str = "") -> bool:
        """Add edge between nodes"""
        try:
            if from_node not in self.nodes or to_node not in self.nodes:
                logger.error(f"Invalid nodes for edge: {from_node} -> {to_node}")
                return False
            
            edge = Edge(from_node, to_node, condition, label)
            self.edges.append(edge)
            logger.info(f"➡️ Added edge: {from_node} -> {to_node}")
            return True
        except Exception as e:
            logger.error(f"Edge addition error: {e}")
            return False
    
    def set_entry_point(self, node_id: str) -> bool:
        """Set workflow entry point"""
        try:
            if node_id not in self.nodes:
                return False
            
            self.entry_node = node_id
            logger.info(f"🚪 Entry point set: {node_id}")
            return True
        except Exception as e:
            logger.error(f"Entry point error: {e}")
            return False
    
    def add_exit_point(self, node_id: str) -> bool:
        """Add workflow exit point"""
        try:
            if node_id not in self.nodes:
                return False
            
            if node_id not in self.exit_nodes:
                self.exit_nodes.append(node_id)
            
            logger.info(f"🚪 Exit point added: {node_id}")
            return True
        except Exception as e:
            logger.error(f"Exit point error: {e}")
            return False
    
    def _get_next_nodes(self, current_node: str, state: Dict) -> List[str]:
        """Get next nodes based on edges and conditions"""
        try:
            next_nodes = []
            
            for edge in self.edges:
                if edge.from_node == current_node:
                    if edge.should_traverse(state):
                        next_nodes.append(edge.to_node)
            
            return next_nodes
        except Exception as e:
            logger.error(f"Next nodes error: {e}")
            return []
    
    async def execute(self, initial_state: Dict) -> Dict:
        """
        Execute workflow with state management
        
        Args:
            initial_state: Initial workflow state
            
        Returns:
            Final workflow state
        """
        try:
            logger.info(f"🚀 Starting workflow: {self.name}")
            
            if not self.entry_node:
                logger.error("Entry point not set")
                return {"error": "Entry point not set"}
            
            # Initialize
            self.cycle_detector.reset()
            state = initial_state.copy()
            state["_workflow_id"] = self.workflow_id
            state["_execution_path"] = []
            state["_start_time"] = datetime.now()
            
            # Execute nodes
            current_node = self.entry_node
            max_steps = 100
            steps = 0
            
            while steps < max_steps:
                steps += 1
                
                # Check cycle detection
                if not self.cycle_detector.record_visit(current_node):
                    logger.error(f"Cycle detected at node: {current_node}")
                    state["_error"] = "Cycle detected"
                    break
                
                # Execute node
                node = self.nodes[current_node]
                state["_current_node"] = current_node
                state["_execution_path"].append(current_node)
                
                result = await node.execute(state)
                state.update(result if isinstance(result, dict) else {})
                
                # Check if exit node
                if current_node in self.exit_nodes:
                    logger.info(f"✅ Workflow completed at exit node: {current_node}")
                    break
                
                # Get next node
                next_nodes = self._get_next_nodes(current_node, state)
                
                if not next_nodes:
                    logger.info(f"⏹️ Workflow ended (no next nodes from {current_node})")
                    break
                
                # Follow first matching edge (can be enhanced for multiple paths)
                current_node = next_nodes[0]
            
            if steps >= max_steps:
                logger.error(f"Workflow exceeded max steps ({max_steps})")
                state["_error"] = "Max steps exceeded"
            
            # Record execution
            state["_end_time"] = datetime.now()
            state["_execution_steps"] = steps
            self.execution_history.append(state)
            
            logger.info(f"✅ Workflow completed: {steps} steps")
            return state
        
        except Exception as e:
            logger.error(f"Workflow execution error: {e}")
            return {"error": str(e), "_workflow_id": self.workflow_id}
    
    def get_execution_history(self, limit: int = 10) -> List[Dict]:
        """Get execution history"""
        return self.execution_history[-limit:]
    
    def get_statistics(self) -> Dict:
        """Get workflow statistics"""
        try:
            if not self.execution_history:
                return {"total_executions": 0}
            
            total_steps = sum(e.get("_execution_steps", 0) for e in self.execution_history)
            avg_steps = total_steps / len(self.execution_history)
            
            return {
                "total_executions": len(self.execution_history),
                "total_nodes": len(self.nodes),
                "total_edges": len(self.edges),
                "avg_execution_steps": avg_steps,
                "cycles_detected": sum(1 for e in self.execution_history if "_error" in e)
            }
        except Exception as e:
            logger.error(f"Statistics error: {e}")
            return {}


# Global instances
_workflows: Dict[str, LangGraphWorkflow] = {}


def create_workflow(workflow_id: str, name: str) -> LangGraphWorkflow:
    """Create a new workflow"""
    workflow = LangGraphWorkflow(workflow_id, name)
    _workflows[workflow_id] = workflow
    return workflow


def get_workflow(workflow_id: str) -> Optional[LangGraphWorkflow]:
    """Get existing workflow"""
    return _workflows.get(workflow_id)
