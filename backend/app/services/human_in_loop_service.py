"""Human-in-the-Loop Workflows - Approval, Intervention, and Manual Review"""
import logging
from typing import List, Dict, Optional, Callable
from datetime import datetime
from enum import Enum

logger = logging.getLogger(__name__)


class ApprovalStatus(Enum):
    """Approval status enumeration"""
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    NEEDS_REVISION = "needs_revision"


class HumanApprovalRequest:
    """Represents a request for human approval"""
    
    def __init__(self, request_id: str, content: str, context: Dict, 
                 request_type: str = "answer_generation"):
        self.request_id = request_id
        self.content = content
        self.context = context
        self.request_type = request_type  # answer_generation, report_writing, data_modification
        self.created_at = datetime.now()
        self.status = ApprovalStatus.PENDING
        self.approver_id: Optional[str] = None
        self.approval_timestamp: Optional[datetime] = None
        self.feedback: str = ""
    
    def approve(self, approver_id: str, feedback: str = "") -> bool:
        """Approve the request"""
        try:
            self.status = ApprovalStatus.APPROVED
            self.approver_id = approver_id
            self.approval_timestamp = datetime.now()
            self.feedback = feedback
            logger.info(f"✅ Approved: {self.request_id}")
            return True
        except Exception as e:
            logger.error(f"Approval error: {e}")
            return False
    
    def reject(self, approver_id: str, feedback: str) -> bool:
        """Reject the request"""
        try:
            self.status = ApprovalStatus.REJECTED
            self.approver_id = approver_id
            self.approval_timestamp = datetime.now()
            self.feedback = feedback
            logger.info(f"❌ Rejected: {self.request_id}")
            return True
        except Exception as e:
            logger.error(f"Rejection error: {e}")
            return False
    
    def request_revision(self, approver_id: str, feedback: str) -> bool:
        """Request revision"""
        try:
            self.status = ApprovalStatus.NEEDS_REVISION
            self.approver_id = approver_id
            self.feedback = feedback
            logger.info(f"🔄 Revision requested: {self.request_id}")
            return True
        except Exception as e:
            logger.error(f"Revision request error: {e}")
            return False
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "request_id": self.request_id,
            "request_type": self.request_type,
            "content": self.content,
            "context": self.context,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "approver_id": self.approver_id,
            "approval_timestamp": self.approval_timestamp.isoformat() if self.approval_timestamp else None,
            "feedback": self.feedback
        }


class HumanInTheLoopOrchestrator:
    """Manages human-in-the-loop workflows"""
    
    def __init__(self):
        """Initialize orchestrator"""
        self.pending_requests: Dict[str, HumanApprovalRequest] = {}
        self.approval_history: List[HumanApprovalRequest] = []
        self.approval_handlers: Dict[str, Callable] = {}
        logger.info("✅ HumanInTheLoopOrchestrator initialized")
    
    def register_approval_handler(self, request_type: str, handler: Callable) -> bool:
        """Register a handler for approval type"""
        try:
            self.approval_handlers[request_type] = handler
            logger.info(f"✅ Registered handler: {request_type}")
            return True
        except Exception as e:
            logger.error(f"Handler registration error: {e}")
            return False
    
    def create_approval_request(self, request_type: str, content: str, 
                               context: Dict, request_id: Optional[str] = None) -> str:
        """
        Create an approval request
        
        Args:
            request_type: Type of approval request
            content: Content to review
            context: Additional context
            request_id: Optional custom ID
            
        Returns:
            Request ID
        """
        try:
            if request_id is None:
                import uuid
                request_id = str(uuid.uuid4())
            
            request = HumanApprovalRequest(request_id, content, context, request_type)
            self.pending_requests[request_id] = request
            
            logger.info(f"📋 Created approval request: {request_id}")
            return request_id
        
        except Exception as e:
            logger.error(f"Request creation error: {e}")
            return ""
    
    async def process_approval(self, request_id: str, approved: bool, 
                              approver_id: str, feedback: str = "") -> bool:
        """
        Process an approval decision
        
        Args:
            request_id: Request ID
            approved: Whether approved
            approver_id: ID of approver
            feedback: Optional feedback
            
        Returns:
            True if processed successfully
        """
        try:
            if request_id not in self.pending_requests:
                logger.error(f"Request not found: {request_id}")
                return False
            
            request = self.pending_requests[request_id]
            
            if approved:
                request.approve(approver_id, feedback)
            else:
                request.reject(approver_id, feedback)
            
            # Move to history
            del self.pending_requests[request_id]
            self.approval_history.append(request)
            
            # Call handler if registered
            if request.request_type in self.approval_handlers:
                handler = self.approval_handlers[request.request_type]
                await handler(request)
            
            return True
        
        except Exception as e:
            logger.error(f"Approval processing error: {e}")
            return False
    
    def get_pending_requests(self, approver_id: Optional[str] = None) -> List[Dict]:
        """Get pending requests"""
        try:
            requests = list(self.pending_requests.values())
            return [r.to_dict() for r in requests]
        except Exception as e:
            logger.error(f"Error getting requests: {e}")
            return []
    
    def get_request_status(self, request_id: str) -> Optional[Dict]:
        """Get status of a specific request"""
        try:
            if request_id in self.pending_requests:
                return self.pending_requests[request_id].to_dict()
            
            # Check history
            for req in self.approval_history:
                if req.request_id == request_id:
                    return req.to_dict()
            
            return None
        except Exception as e:
            logger.error(f"Status check error: {e}")
            return None
    
    def get_statistics(self) -> Dict:
        """Get workflow statistics"""
        try:
            total_processed = len(self.approval_history)
            approved = sum(1 for r in self.approval_history if r.status == ApprovalStatus.APPROVED)
            rejected = sum(1 for r in self.approval_history if r.status == ApprovalStatus.REJECTED)
            
            approval_rate = (approved / total_processed * 100) if total_processed > 0 else 0
            
            return {
                "total_pending": len(self.pending_requests),
                "total_processed": total_processed,
                "approved_count": approved,
                "rejected_count": rejected,
                "approval_rate": approval_rate
            }
        except Exception as e:
            logger.error(f"Statistics error: {e}")
            return {}


class InterventionPoint:
    """Represents a point where human intervention is needed"""
    
    def __init__(self, stage_name: str, condition_check: Callable, 
                 required_approval: bool = True):
        self.stage_name = stage_name
        self.condition_check = condition_check  # Function that returns bool
        self.required_approval = required_approval
    
    def should_pause(self, context: Dict) -> bool:
        """Check if workflow should pause at this point"""
        try:
            return self.condition_check(context)
        except Exception as e:
            logger.error(f"Intervention check error: {e}")
            return False


class WorkflowInterventionManager:
    """Manages workflow intervention points"""
    
    def __init__(self):
        """Initialize manager"""
        self.intervention_points: List[InterventionPoint] = []
        logger.info("✅ WorkflowInterventionManager initialized")
    
    def register_intervention_point(self, stage_name: str, 
                                   condition_check: Callable,
                                   required_approval: bool = True):
        """Register an intervention point"""
        try:
            point = InterventionPoint(stage_name, condition_check, required_approval)
            self.intervention_points.append(point)
            logger.info(f"📍 Registered intervention point: {stage_name}")
        except Exception as e:
            logger.error(f"Registration error: {e}")
    
    def check_interventions(self, workflow_stage: str, context: Dict) -> List[Dict]:
        """
        Check if any intervention points should trigger
        
        Args:
            workflow_stage: Current stage in workflow
            context: Workflow context
            
        Returns:
            List of triggered intervention points
        """
        try:
            triggered = []
            
            for point in self.intervention_points:
                if point.should_pause(context):
                    triggered.append({
                        "stage": point.stage_name,
                        "requires_approval": point.required_approval,
                        "context": context
                    })
            
            if triggered:
                logger.info(f"🚨 {len(triggered)} intervention points triggered at {workflow_stage}")
            
            return triggered
        
        except Exception as e:
            logger.error(f"Intervention check error: {e}")
            return []


# Global instances
_orchestrator: Optional[HumanInTheLoopOrchestrator] = None
_intervention_manager: Optional[WorkflowInterventionManager] = None


def get_hitl_orchestrator() -> HumanInTheLoopOrchestrator:
    """Get or create orchestrator"""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = HumanInTheLoopOrchestrator()
    return _orchestrator


def get_intervention_manager() -> WorkflowInterventionManager:
    """Get or create intervention manager"""
    global _intervention_manager
    if _intervention_manager is None:
        _intervention_manager = WorkflowInterventionManager()
    return _intervention_manager
