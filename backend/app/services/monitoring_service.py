"""Production Monitoring - Distributed Tracing, Alerting, and Performance Dashboards"""
import logging
from typing import List, Dict, Optional, Any
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
import time
import json

logger = logging.getLogger(__name__)


class AlertSeverity(Enum):
    """Alert severity levels"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class Span:
    """Represents a distributed trace span"""
    span_id: str
    trace_id: str
    operation_name: str
    start_time: float
    end_time: float = 0.0
    duration: float = 0.0
    status: str = "success"
    error_message: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "operation_name": self.operation_name,
            "duration": self.duration,
            "status": self.status,
            "error_message": self.error_message,
            "metadata": self.metadata
        }


class DistributedTracing:
    """Distributed tracing system"""
    
    def __init__(self):
        """Initialize tracing"""
        self.traces: Dict[str, List[Span]] = {}
        self.active_spans: Dict[str, Span] = {}
        logger.info("✅ DistributedTracing initialized")
    
    def start_span(self, trace_id: str, span_id: str, operation_name: str) -> Optional[Span]:
        """Start a new span"""
        try:
            span = Span(
                span_id=span_id,
                trace_id=trace_id,
                operation_name=operation_name,
                start_time=time.time()
            )
            
            self.active_spans[span_id] = span
            
            if trace_id not in self.traces:
                self.traces[trace_id] = []
            
            logger.debug(f"📊 Started span: {operation_name}")
            return span
        except Exception as e:
            logger.error(f"Span start error: {e}")
            return None
    
    def end_span(self, span_id: str, status: str = "success", 
                error_message: Optional[str] = None) -> bool:
        """End a span"""
        try:
            if span_id not in self.active_spans:
                logger.error(f"Span not found: {span_id}")
                return False
            
            span = self.active_spans[span_id]
            span.end_time = time.time()
            span.duration = (span.end_time - span.start_time) * 1000  # ms
            span.status = status
            span.error_message = error_message
            
            # Add to trace
            if span.trace_id in self.traces:
                self.traces[span.trace_id].append(span)
            
            # Remove from active
            del self.active_spans[span_id]
            
            logger.debug(f"✅ Ended span: {span.operation_name} ({span.duration:.2f}ms)")
            return True
        except Exception as e:
            logger.error(f"Span end error: {e}")
            return False
    
    def get_trace(self, trace_id: str) -> Optional[Dict]:
        """Get a trace"""
        try:
            if trace_id not in self.traces:
                return None
            
            spans = self.traces[trace_id]
            
            return {
                "trace_id": trace_id,
                "span_count": len(spans),
                "start_time": spans[0].start_time if spans else None,
                "end_time": spans[-1].end_time if spans else None,
                "total_duration": sum(s.duration for s in spans),
                "spans": [s.to_dict() for s in spans]
            }
        except Exception as e:
            logger.error(f"Trace retrieval error: {e}")
            return None


@dataclass
class Alert:
    """Represents a system alert"""
    alert_id: str
    title: str
    message: str
    severity: AlertSeverity
    source: str
    created_at: datetime
    resolved_at: Optional[datetime] = None
    metadata: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def resolve(self):
        """Mark alert as resolved"""
        self.resolved_at = datetime.now()
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "alert_id": self.alert_id,
            "title": self.title,
            "message": self.message,
            "severity": self.severity.value,
            "source": self.source,
            "created_at": self.created_at.isoformat(),
            "resolved_at": self.resolved_at.isoformat() if self.resolved_at else None,
            "is_resolved": self.resolved_at is not None,
            "metadata": self.metadata
        }


class AlertManager:
    """Manages system alerts"""
    
    def __init__(self):
        """Initialize alert manager"""
        self.alerts: Dict[str, Alert] = {}
        self.alert_history: List[Alert] = []
        self.alert_thresholds: Dict[str, float] = {
            "error_rate": 0.05,  # 5% error rate
            "response_time": 5000,  # 5 seconds
            "hallucination_rate": 0.3,  # 30%
            "query_queue_size": 100
        }
        logger.info("✅ AlertManager initialized")
    
    def create_alert(self, title: str, message: str, severity: AlertSeverity,
                    source: str, metadata: Optional[Dict] = None) -> str:
        """Create an alert"""
        try:
            import uuid
            alert_id = str(uuid.uuid4())
            
            alert = Alert(
                alert_id=alert_id,
                title=title,
                message=message,
                severity=severity,
                source=source,
                created_at=datetime.now(),
                metadata=metadata or {}
            )
            
            self.alerts[alert_id] = alert
            
            # Log based on severity
            if severity == AlertSeverity.CRITICAL:
                logger.critical(f"🚨 {title}: {message}")
            elif severity == AlertSeverity.ERROR:
                logger.error(f"❌ {title}: {message}")
            elif severity == AlertSeverity.WARNING:
                logger.warning(f"⚠️ {title}: {message}")
            else:
                logger.info(f"ℹ️ {title}: {message}")
            
            return alert_id
        except Exception as e:
            logger.error(f"Alert creation error: {e}")
            return ""
    
    def resolve_alert(self, alert_id: str) -> bool:
        """Resolve an alert"""
        try:
            if alert_id not in self.alerts:
                return False
            
            alert = self.alerts[alert_id]
            alert.resolve()
            
            # Move to history
            self.alert_history.append(alert)
            del self.alerts[alert_id]
            
            logger.info(f"✅ Resolved alert: {alert.title}")
            return True
        except Exception as e:
            logger.error(f"Alert resolution error: {e}")
            return False
    
    def get_active_alerts(self, severity: Optional[AlertSeverity] = None) -> List[Dict]:
        """Get active alerts"""
        try:
            alerts = list(self.alerts.values())
            
            if severity:
                alerts = [a for a in alerts if a.severity == severity]
            
            return [a.to_dict() for a in alerts]
        except Exception as e:
            logger.error(f"Retrieval error: {e}")
            return []
    
    def get_alert_statistics(self) -> Dict:
        """Get alert statistics"""
        try:
            all_alerts = list(self.alerts.values()) + self.alert_history
            
            by_severity = {}
            for severity in AlertSeverity:
                count = sum(1 for a in all_alerts if a.severity == severity)
                by_severity[severity.value] = count
            
            return {
                "active_alerts": len(self.alerts),
                "total_alerts_all_time": len(all_alerts),
                "by_severity": by_severity,
                "recent_alerts": [a.to_dict() for a in self.alert_history[-10:]]
            }
        except Exception as e:
            logger.error(f"Statistics error: {e}")
            return {}


class PerformanceMetricsCollector:
    """Collects performance metrics"""
    
    def __init__(self):
        """Initialize collector"""
        self.metrics_history: List[Dict[str, Any]] = []
        logger.info("✅ PerformanceMetricsCollector initialized")
    
    def record_metric(self, metric_name: str, value: float, tags: Optional[Dict] = None):
        """Record a performance metric"""
        try:
            metric = {
                "name": metric_name,
                "value": value,
                "timestamp": datetime.now().isoformat(),
                "tags": tags or {}
            }
            
            self.metrics_history.append(metric)
            logger.debug(f"📈 Recorded metric: {metric_name}={value}")
        except Exception as e:
            logger.error(f"Metric recording error: {e}")
    
    def get_metrics_summary(self, minutes: int = 60) -> Dict:
        """Get metrics summary for last N minutes"""
        try:
            cutoff_time = datetime.now() - timedelta(minutes=minutes)
            recent_metrics = [m for m in self.metrics_history 
                            if datetime.fromisoformat(m["timestamp"]) > cutoff_time]
            
            # Group by metric name
            grouped = {}
            for metric in recent_metrics:
                name = metric["name"]
                if name not in grouped:
                    grouped[name] = []
                grouped[name].append(metric["value"])
            
            # Calculate statistics
            summary = {}
            for name, values in grouped.items():
                import numpy as np
                summary[name] = {
                    "avg": float(np.mean(values)) if values else 0,
                    "min": float(np.min(values)) if values else 0,
                    "max": float(np.max(values)) if values else 0,
                    "count": len(values)
                }
            
            return summary
        except Exception as e:
            logger.error(f"Summary error: {e}")
            return {}


class MonitoringDashboard:
    """Unified monitoring dashboard"""
    
    def __init__(self):
        """Initialize dashboard"""
        self.tracing = DistributedTracing()
        self.alerts = AlertManager()
        self.metrics = PerformanceMetricsCollector()
        logger.info("✅ MonitoringDashboard initialized")
    
    def get_dashboard_data(self) -> Dict:
        """Get complete dashboard data"""
        try:
            return {
                "timestamp": datetime.now().isoformat(),
                "alerts": self.alerts.get_alert_statistics(),
                "metrics": self.metrics.get_metrics_summary(minutes=60),
                "active_traces": len(self.tracing.active_spans)
            }
        except Exception as e:
            logger.error(f"Dashboard data error: {e}")
            return {}


# Global instance
_dashboard: Optional[MonitoringDashboard] = None


def get_monitoring_dashboard() -> MonitoringDashboard:
    """Get or create monitoring dashboard"""
    global _dashboard
    if _dashboard is None:
        _dashboard = MonitoringDashboard()
    return _dashboard
