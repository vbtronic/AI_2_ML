from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any
import uuid


@dataclass
class PRProposal:
    """PR Proposal data structure for AI-to-ML retraining proposals"""

    # Basic identification
    proposal_id: str = field(default_factory=lambda: f"PR{uuid.uuid4().hex[:8].upper()}")
    tenant_id: str = ""
    company_id: Optional[str] = None

    # PR information
    pr: str = ""
    title: str = ""

    # Submission information
    author: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    # Commit and file information
    original_commit: str = ""
    patch: str = ""
    original_file_count: int = 0

    # Analysis results
    analysis: str = ""
    files: List[Dict[str, Any]] = field(default_factory=list)

    # Discussion messages
    messages: List[Dict[str, Any]] = field(default_factory=list)

    # Validation results
    syntax_valid: bool = True
    tests_pass: bool = True

    # AI evaluation scores
    quality_score: float = 0.0
    learning_contribution: float = 0.0
    scores: Dict[str, float] = field(default_factory=dict)

    # Status
    status: str = "pending"  # pending, approved, rejected, removed

    # Timing information
    timeout_at: Optional[str] = None

    # Learning balance data
    learning_balance: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_expired(self) -> bool:
        """Check if proposal has expired based on timeout"""
        if not self.timeout_at:
            return False
        from datetime import datetime as dt
        timeout = dt.fromisoformat(self.timeout_at)
        return datetime.now() > timeout

    @property
    def learning_balance_data(self) -> Dict[str, Any]:
        """Get learning balance data for this proposal"""
        return {
            "tenant_id": self.tenant_id,
            "quality_score": self.quality_score,
            "learning_contribution": self.learning_contribution,
            "status": self.status,
            "pr": self.pr
        }

    @staticmethod
    def generate_proposal_id() -> str:
        """Generate a unique proposal ID"""
        return f"PR{uuid.uuid4().hex[:8].upper()}"
