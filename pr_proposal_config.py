from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class PRProposalConfig:
    """Configuration for PR proposal system"""

    # Tenant and company identification
    tenant_id: str
    company_id: Optional[str] = None
    require_both: bool = True  # Require both tenant_id and company_id

    # Proposal settings
    proposal_timeout_days: int = 7  # Days until proposal expires
    auto_approve_timeout_seconds: int = 3600  # Auto-approve after timeout
    allow_auto_approve: bool = False
    require_user_review: bool = True

    # Validation settings
    strict_syntax_check: bool = True
    require_tests: bool = True
    require_type_hints: bool = False
    max_lines_changed: int = 500

    # AI evaluation settings
    min_quality_score: float = 0.7
    auto_reject_below: float = 0.5
    auto_approve_above: float = 0.9

    # Learning balance settings
    min_proposals_per_tenant_per_month: int = 1
    max_proposals_per_tenant_per_month: int = 10
    learning_balance_threshold: float = 0.6

    # Scoring criteria with weights
    criteria: List[Dict[str, Any]] = field(
        default_factory=lambda: [
            {"name": "syntax_valid", "type": "bool", "weight": 10.0},
            {"name": "tests_pass", "type": "bool", "weight": 15.0},
            {"name": "code_quality", "type": "float", "min": 0.0, "max": 1.0, "weight": 20.0},
            {"name": "test_coverage", "type": "float", "min": 0.0, "max": 1.0, "weight": 15.0},
            {"name": "documentation", "type": "float", "min": 0.0, "max": 1.0, "weight": 10.0},
            {"name": "change_impact", "type": "float", "min": 0.0, "max": 1.0, "weight": 10.0},
            {"name": "learning_contribution", "type": "float", "min": 0.0, "max": 1.0, "weight": 20.0},
        ]
    )

    def calculate_score(self, proposal: Any) -> float:
        """Calculate overall score for a proposal based on configured criteria"""
        if not self.criteria or not proposal.scores:
            return 0.0

        total_weight = 0.0
        weighted_score = 0.0

        for criterion in self.criteria:
            criterion_name = criterion["name"]
            weight = criterion.get("weight", 0.0)
            value = proposal.scores.get(criterion_name, 0.0)

            if criterion["type"] == "bool":
                value = float(value)  # Convert bool to 0.0 or 1.0
            elif criterion["type"] == "float":
                value = max(0.0, min(criterion.get("max", 1.0), value))

            weighted_score += value * weight
            total_weight += weight

        return weighted_score / total_weight if total_weight > 0 else 0.0

    def should_auto_approve(self, proposal: Any) -> bool:
        """Check if proposal should be auto-approved based on scores"""
        quality = proposal.scores.get("quality_score", 0.0)
        learning = proposal.scores.get("learning_contribution", 0.0)
        calculated = self.calculate_score(proposal)

        if self.allow_auto_approve and quality >= self.auto_approve_above:
            return True
        return calculated >= self.auto_approve_above

    def should_auto_reject(self, proposal: Any) -> bool:
        """Check if proposal should be auto-rejected based on scores"""
        quality = proposal.scores.get("quality_score", 0.0)
        tests = proposal.scores.get("tests_pass", 0.0)

        if not self.strict_syntax_check and not tests:
            return True
        return quality < self.auto_reject_below

    def check_learning_balance(self, tenant_id: str, company_id: Optional[str] = None) -> Dict[str, Any]:
        """Check if submitting a new proposal would exceed learning balance"""
        balance_data = self.get_balance(tenant_id, company_id)

        current_count = balance_data.get("count", 0)
        total_proposals = balance_data.get("total_proposals", 0)

        proposed_tenant = company_id if company_id else tenant_id

        if (
            current_count >= self.min_proposals_per_tenant_per_month
            and total_proposals >= self.max_proposals_per_tenant_per_month
        ):
            return {
                "allowed": False,
                "reason": "learning_balance_exceeded",
                "current_count": current_count,
                "max_proposals": self.max_proposals_per_tenant_per_month,
            }

        new_count = current_count + 1

        if new_count > self.max_proposals_per_tenant_per_month:
            return {
                "allowed": False,
                "reason": "learning_balance_exceeded",
                "current_count": current_count,
                "max_proposals": self.max_proposals_per_tenant_per_month,
            }

        proposed_ratio = (
            balance_data.get("quality", 0.0) + balance_data.get("learning", 0.0)
        ) / max(balance_data.get("total_proposals", 1), 1)

        if proposed_ratio > self.learning_balance_threshold:
            return {
                "allowed": False,
                "reason": "learning_balance_threshold",
                "proposed_ratio": proposed_ratio,
                "threshold": self.learning_balance_threshold,
            }

        return {
            "allowed": True,
            "new_count": new_count,
            "proposed_ratio": proposed_ratio,
        }

    def get_balance(self, tenant_id: str, company_id: Optional[str] = None) -> Dict[str, Any]:
        """Get learning balance for a tenant"""
        return {
            "tenant_id": tenant_id,
            "company_id": company_id,
            "count": 0,
            "total_proposals": 0,
            "quality": 0.0,
            "learning": 0.0,
            "rejected": 0,
            "approved": 0,
        }
