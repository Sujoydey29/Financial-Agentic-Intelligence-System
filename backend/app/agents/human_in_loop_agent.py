"""Human-in-the-Loop Agent - Pauses workflow for critical decisions"""
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime
from enum import Enum

logger = logging.getLogger(__name__)


class ApprovalStatus(str, Enum):
    """Approval status enum"""
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    TIMEOUT = "timeout"


class HumanInLoopDecision:
    """Represents a decision awaiting human approval"""
    
    def __init__(
        self,
        decision_id: str,
        decision_type: str,
        description: str,
        context: Dict[str, Any],
        required_action: str,
        timeout_seconds: int = 300
    ):
        self.decision_id = decision_id
        self.decision_type = decision_type
        self.description = description
        self.context = context
        self.required_action = required_action
        self.status = ApprovalStatus.PENDING
        self.created_at = datetime.now()
        self.timeout_seconds = timeout_seconds
        self.approved_by: Optional[str] = None
        self.approval_reason: Optional[str] = None
        self.approved_at: Optional[datetime] = None
    
    def approve(self, user_id: str, reason: str = "") -> None:
        """Approve the decision"""
        self.status = ApprovalStatus.APPROVED
        self.approved_by = user_id
        self.approval_reason = reason
        self.approved_at = datetime.now()
        logger.info(f"✅ Decision approved: {self.decision_id} by user {user_id}")
    
    def reject(self, user_id: str, reason: str = "") -> None:
        """Reject the decision"""
        self.status = ApprovalStatus.REJECTED
        self.approved_by = user_id
        self.approval_reason = reason
        self.approved_at = datetime.now()
        logger.warning(f"❌ Decision rejected: {self.decision_id} by user {user_id}")
    
    def is_timed_out(self) -> bool:
        """Check if decision has timed out"""
        elapsed = (datetime.now() - self.created_at).total_seconds()
        if elapsed > self.timeout_seconds:
            self.status = ApprovalStatus.TIMEOUT
            return True
        return False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "decision_id": self.decision_id,
            "decision_type": self.decision_type,
            "description": self.description,
            "context": self.context,
            "required_action": self.required_action,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "approved_by": self.approved_by,
            "approval_reason": self.approval_reason,
            "approved_at": self.approved_at.isoformat() if self.approved_at else None,
            "timeout_seconds": self.timeout_seconds
        }


class HumanInLoopAgent:
    """
    Human-in-the-Loop Agent - Pauses workflow for critical decisions
    
    Responsibilities:
    1. Identify decision points in workflow
    2. Create approval requests
    3. Wait for human feedback
    4. Process approvals/rejections
    5. Continue or abort workflow
    
    Decision Types:
    - HIGH_CONFIDENCE_THRESHOLD: Answer confidence too low
    - SIGNIFICANT_COST: Expensive operation
    - CONFLICTING_SOURCES: Conflicting information detected
    - SENSITIVE_OPERATION: Accessing sensitive data
    - HALLUCINATION_RISK: Potential hallucination detected
    """
    
    def __init__(self):
        self.pending_decisions: Dict[str, HumanInLoopDecision] = {}
        self.decision_history: List[HumanInLoopDecision] = []
        self.auto_approve_threshold = 0.85  # Auto-approve if confidence > 85%
        
        logger.info("✅ HumanInLoopAgent initialized")
    
    async def check_answer_quality(
        self,
        answer: str,
        confidence: float,
        context: Dict[str, Any],
        require_approval_threshold: float = 0.6
    ) -> Dict[str, Any]:
        """
        Check answer quality and create approval request if needed
        
        Args:
            answer: Generated answer
            confidence: Confidence score (0-1)
            context: Answer context
            require_approval_threshold: Confidence threshold below which approval is required
            
        Returns:
            Decision result
        """
        try:
            logger.info(f"🔍 Checking answer quality - Confidence: {confidence:.2%}")
            
            result = {
                "needs_approval": False,
                "decision_id": None,
                "reason": None,
                "can_proceed": True
            }
            
            # Check if auto-approval is appropriate
            if confidence >= self.auto_approve_threshold:
                result["reason"] = f"High confidence score: {confidence:.2%}"
                logger.info(f"✅ Auto-approved - {result['reason']}")
                return result
            
            # Check if approval is required
            if confidence < require_approval_threshold:
                result["needs_approval"] = True
                decision = await self._create_approval_request(
                    decision_type="HIGH_CONFIDENCE_THRESHOLD",
                    description=f"Answer confidence ({confidence:.2%}) is below threshold ({require_approval_threshold:.2%})",
                    context={
                        "answer": answer[:200],
                        "confidence": confidence,
                        "context": str(context)[:500]
                    },
                    required_action="REVIEW_AND_APPROVE"
                )
                result["decision_id"] = decision.decision_id
                result["reason"] = "Low confidence - human review required"
                result["can_proceed"] = False
                
                logger.warning(f"⚠️ Approval required: {result['reason']}")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Quality check error: {e}")
            return {
                "needs_approval": False,
                "error": str(e),
                "can_proceed": False
            }
    
    async def check_hallucination_risk(
        self,
        validation_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Check hallucination risk and create approval if needed
        
        Args:
            validation_result: Result from ValidationAgent
            
        Returns:
            Decision result
        """
        try:
            hallucination_score = validation_result.get("hallucination_score", 0.0)
            
            logger.info(f"🔍 Checking hallucination risk - Score: {hallucination_score:.2%}")
            
            result = {
                "needs_approval": False,
                "decision_id": None,
                "reason": None,
                "can_proceed": True
            }
            
            # High hallucination risk requires approval
            if hallucination_score > 0.5:
                result["needs_approval"] = True
                decision = await self._create_approval_request(
                    decision_type="HALLUCINATION_RISK",
                    description=f"Potential hallucination detected (score: {hallucination_score:.2%})",
                    context={
                        "hallucination_score": hallucination_score,
                        "validation_issues": validation_result.get("issues", []),
                        "unsupported_claims": validation_result.get("unsupported_claims", [])
                    },
                    required_action="REVIEW_ANSWER"
                )
                result["decision_id"] = decision.decision_id
                result["reason"] = "Potential hallucination - human verification needed"
                result["can_proceed"] = False
                
                logger.warning(f"⚠️ Hallucination risk detected: {result['reason']}")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Hallucination check error: {e}")
            return {
                "needs_approval": False,
                "error": str(e),
                "can_proceed": True
            }
    
    async def check_operation_cost(
        self,
        operation: str,
        estimated_cost: float,
        cost_threshold: float = 10.0
    ) -> Dict[str, Any]:
        """
        Check if operation cost exceeds threshold
        
        Args:
            operation: Operation description
            estimated_cost: Estimated cost in dollars
            cost_threshold: Cost threshold requiring approval
            
        Returns:
            Decision result
        """
        try:
            logger.info(f"💰 Checking operation cost - Estimated: ${estimated_cost:.2f}")
            
            result = {
                "needs_approval": False,
                "decision_id": None,
                "reason": None,
                "can_proceed": True
            }
            
            if estimated_cost > cost_threshold:
                result["needs_approval"] = True
                decision = await self._create_approval_request(
                    decision_type="SIGNIFICANT_COST",
                    description=f"Operation cost (${estimated_cost:.2f}) exceeds threshold (${cost_threshold:.2f})",
                    context={
                        "operation": operation,
                        "estimated_cost": estimated_cost,
                        "cost_threshold": cost_threshold
                    },
                    required_action="APPROVE_COST"
                )
                result["decision_id"] = decision.decision_id
                result["reason"] = f"High cost operation - approval required"
                result["can_proceed"] = False
                
                logger.warning(f"⚠️ {result['reason']}")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Cost check error: {e}")
            return {
                "needs_approval": False,
                "error": str(e),
                "can_proceed": True
            }
    
    async def check_sensitive_operation(
        self,
        operation_type: str,
        affected_data: Dict[str, Any],
        sensitivity_level: str = "medium"  # low, medium, high, critical
    ) -> Dict[str, Any]:
        """Check if sensitive operation requires approval"""
        try:
            logger.info(f"🔐 Checking sensitive operation: {operation_type} ({sensitivity_level})")
            
            result = {
                "needs_approval": False,
                "decision_id": None,
                "reason": None,
                "can_proceed": True
            }
            
            # Only high/critical sensitivity requires approval
            if sensitivity_level in ["high", "critical"]:
                result["needs_approval"] = True
                decision = await self._create_approval_request(
                    decision_type="SENSITIVE_OPERATION",
                    description=f"Sensitive operation: {operation_type} ({sensitivity_level})",
                    context={
                        "operation_type": operation_type,
                        "sensitivity_level": sensitivity_level,
                        "affected_data_keys": list(affected_data.keys())
                    },
                    required_action="APPROVE_OPERATION"
                )
                result["decision_id"] = decision.decision_id
                result["reason"] = f"Sensitive operation - approval required"
                result["can_proceed"] = False
                
                logger.warning(f"⚠️ {result['reason']}")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Sensitive operation check error: {e}")
            return {
                "needs_approval": False,
                "error": str(e),
                "can_proceed": True
            }
    
    async def _create_approval_request(
        self,
        decision_type: str,
        description: str,
        context: Dict[str, Any],
        required_action: str
    ) -> HumanInLoopDecision:
        """Create a new approval request"""
        try:
            import uuid
            decision_id = f"decision_{decision_type}_{uuid.uuid4().hex[:8]}"
            
            decision = HumanInLoopDecision(
                decision_id=decision_id,
                decision_type=decision_type,
                description=description,
                context=context,
                required_action=required_action
            )
            
            self.pending_decisions[decision_id] = decision
            
            logger.info(f"📋 Created approval request: {decision_id}")
            
            return decision
            
        except Exception as e:
            logger.error(f"❌ Error creating approval request: {e}")
            raise
    
    async def get_decision_status(self, decision_id: str) -> Optional[Dict[str, Any]]:
        """Get status of a decision"""
        decision = self.pending_decisions.get(decision_id)
        
        if not decision:
            return None
        
        if decision.is_timed_out():
            logger.warning(f"⏱️ Decision timed out: {decision_id}")
        
        return decision.to_dict()
    
    async def approve_decision(
        self,
        decision_id: str,
        user_id: str,
        reason: str = ""
    ) -> Dict[str, Any]:
        """Approve a pending decision"""
        try:
            decision = self.pending_decisions.get(decision_id)
            
            if not decision:
                return {"error": f"Decision not found: {decision_id}"}
            
            decision.approve(user_id, reason)
            self.decision_history.append(decision)
            
            return {
                "status": "approved",
                "decision_id": decision_id,
                "approved_by": user_id,
                "approval_reason": reason
            }
            
        except Exception as e:
            logger.error(f"❌ Error approving decision: {e}")
            return {"error": str(e)}
    
    async def reject_decision(
        self,
        decision_id: str,
        user_id: str,
        reason: str = ""
    ) -> Dict[str, Any]:
        """Reject a pending decision"""
        try:
            decision = self.pending_decisions.get(decision_id)
            
            if not decision:
                return {"error": f"Decision not found: {decision_id}"}
            
            decision.reject(user_id, reason)
            self.decision_history.append(decision)
            
            return {
                "status": "rejected",
                "decision_id": decision_id,
                "rejected_by": user_id,
                "rejection_reason": reason
            }
            
        except Exception as e:
            logger.error(f"❌ Error rejecting decision: {e}")
            return {"error": str(e)}
    
    async def get_pending_decisions(self) -> List[Dict[str, Any]]:
        """Get all pending decisions"""
        pending = [
            decision.to_dict()
            for decision in self.pending_decisions.values()
            if decision.status == ApprovalStatus.PENDING and not decision.is_timed_out()
        ]
        
        return pending
    
    def cleanup_expired_decisions(self) -> int:
        """Remove expired decisions"""
        expired_ids = [
            decision_id
            for decision_id, decision in self.pending_decisions.items()
            if decision.is_timed_out()
        ]
        
        for decision_id in expired_ids:
            del self.pending_decisions[decision_id]
        
        logger.info(f"🧹 Cleaned up {len(expired_ids)} expired decisions")
        
        return len(expired_ids)
