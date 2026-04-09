from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any
import uuid


@dataclass
class Feedback:
    """Feedback data structure for AI-to-ML system feedback"""

    # Basic identification
    feedback_id: str = field(default_factory=lambda: f"FB{uuid.uuid4().hex[:8].upper()}")
    tenant_id: str = ""
    company_id: Optional[str] = None

    # Subject identification
    entity_type: str = ""  # pr_proposal, agent, model, data, workflow
    entity_id: str = ""

    # Feedback details
    author: str = ""
    feedback_type: str = ""  # suggestion, bug_report, feature_request, improvement
    description: str = ""
    severity: str = ""  # critical, high, medium, low, minor
    priority: int = 1  # 1-5, higher is more important

    # Analysis results
    suggested_solution: str = ""
    related_code: str = ""
    lines_affected: int = 0
    affected_files: List[str] = field(default_factory=list)

    # AI evaluation
    ai_assessed: bool = False
    ai_assessment: str = ""
    ai_suggested_score: Optional[float] = None

    # Validation results
    syntax_valid: bool = True

    # Status
    status: str = "pending"  # pending, acknowledged, resolved, rejected, duplicate

    # Resolution tracking
    resolved_at: Optional[str] = None
    resolver: str = ""
    resolution_notes: str = ""

    # Discussion messages
    messages: List[Dict[str, Any]] = field(default_factory=list)

    # Timing information
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    # Metadata
    source: str = ""  # api, agent, automated
    tags: List[str] = field(default_factory=list)

    @property
    def is_resolved(self) -> bool:
        """Check if feedback has been resolved"""
        return self.status in ["resolved", "rejected", "duplicate"]

    @property
    def is_critical(self) -> bool:
        """Check if feedback is critical/high severity"""
        return self.severity in ["critical", "high"]

    @property
    def urgency_score(self) -> int:
        """Calculate urgency score based on severity and priority"""
        severity_weights = {"critical": 4, "high": 3, "medium": 2, "low": 1, "minor": 0}
        return severity_weights.get(self.severity, 0) + self.priority

    def to_dict(self) -> Dict[str, Any]:
        """Convert feedback to dictionary for JSON serialization"""
        return {
            "feedback_id": self.feedback_id,
            "tenant_id": self.tenant_id,
            "company_id": self.company_id,
            "entity_type": self.entity_type,
            "entity_id": self.entity_id,
            "author": self.author,
            "feedback_type": self.feedback_type,
            "description": self.description,
            "severity": self.severity,
            "priority": self.priority,
            "suggested_solution": self.suggested_solution,
            "related_code": self.related_code,
            "lines_affected": self.lines_affected,
            "affected_files": self.affected_files,
            "ai_assessed": self.ai_assessed,
            "ai_assessment": self.ai_assessment,
            "ai_suggested_score": self.ai_suggested_score,
            "syntax_valid": self.syntax_valid,
            "status": self.status,
            "resolved_at": self.resolved_at,
            "resolver": self.resolver,
            "resolution_notes": self.resolution_notes,
            "messages": self.messages,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "source": self.source,
            "tags": self.tags,
            "is_resolved": self.is_resolved,
            "is_critical": self.is_critical,
            "urgency_score": self.urgency_score,
        }
