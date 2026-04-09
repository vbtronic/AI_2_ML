"""Configuration utilities for the AI2ML runtime."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Type


DEFAULT_EVENT_TYPES = [
    "classification",
    "routing",
    "filtering",
    "cache_lookup",
    "generation",
]


@dataclass
class MonitorConfig:
    """Configuration for the MonitorAgent."""

    event_types: List[str] = field(default_factory=lambda: DEFAULT_EVENT_TYPES.copy())
    event_weights: List[float] = field(default_factory=lambda: [0.32, 0.24, 0.20, 0.14, 0.10])
    default_behavior_type: str = "user_engagement"
    default_event_count: int = 120
    sampling_rate: float = 1.0
    user_pool_size: int = 24
    seed: int = 42


@dataclass
class CollectorConfig:
    """Configuration for the CollectorAgent."""

    required_fields: List[str] = field(
        default_factory=lambda: [
            "id",
            "timestamp",
            "source",
            "type",
            "user_id",
            "payload",
            "metadata",
        ]
    )
    allowed_event_types: List[str] = field(default_factory=lambda: DEFAULT_EVENT_TYPES.copy())
    max_event_age_days: int = 365
    batch_size: int = 100


@dataclass
class AggregatorConfig:
    """Configuration for the AggregatorAgent."""

    aggregation_window: str = "1d"
    min_repeat_score_for_ml: float = 0.25
    export_format: str = "csv"


@dataclass
class TrainerConfig:
    """Configuration for the TrainerAgent."""

    default_model_name: str = "delegation-router"
    model_family: str = "heuristic-lightweight-model"
    min_samples: int = 3
    min_repeat_score: float = 0.25
    min_estimated_savings: float = 0.05


@dataclass
class ProviderConfig:
    """Configuration for the ProviderAgent."""

    default_model_name: str = "delegation-router"
    prediction_batch_size: int = 100
    endpoint_url: str = "/api/models/predict"
    auto_deploy_threshold: float = 0.05
    confidence_floor: float = 0.25
    cleanup_policy: str = "keep_best"


@dataclass
class AppConfig:
    """Top-level AI2ML runtime configuration."""

    api_key: str = "local-development"
    base_url: str = "http://localhost:5000"
    ml_framework: str = "lightweight-python"
    data_retention_days: int = 30
    auto_retrain: bool = True
    retraining_schedule: str = "0 3 * * *"
    timeout: int = 30
    max_retries: int = 3
    retry_delay: float = 1.0
    storage_dir: str = "./data"
    storage_path: Optional[str] = None
    agent_parameters: Dict[str, Any] = field(default_factory=dict)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    collector: CollectorConfig = field(default_factory=CollectorConfig)
    aggregator: AggregatorConfig = field(default_factory=AggregatorConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    provider: ProviderConfig = field(default_factory=ProviderConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppConfig":
        payload = data.copy()
        return cls(
            api_key=payload.get("api_key", "local-development"),
            base_url=payload.get("base_url", "http://localhost:5000"),
            ml_framework=payload.get("ml_framework", "lightweight-python"),
            data_retention_days=payload.get("data_retention_days", 30),
            auto_retrain=payload.get("auto_retrain", True),
            retraining_schedule=payload.get("retraining_schedule", "0 3 * * *"),
            timeout=payload.get("timeout", 30),
            max_retries=payload.get("max_retries", 3),
            retry_delay=payload.get("retry_delay", 1.0),
            storage_dir=payload.get("storage_dir", "./data"),
            storage_path=payload.get("storage_path"),
            agent_parameters=payload.get("agent_parameters", {}),
            monitor=MonitorConfig(**payload.get("monitor", {})),
            collector=CollectorConfig(**payload.get("collector", {})),
            aggregator=AggregatorConfig(**payload.get("aggregator", {})),
            trainer=TrainerConfig(**payload.get("trainer", {})),
            provider=ProviderConfig(**payload.get("provider", {})),
        )

    @classmethod
    def from_json(cls, json_str: str) -> "AppConfig":
        return cls.from_dict(json.loads(json_str))


AgentConfig = AppConfig


def create_default_config() -> AppConfig:
    """Create a complete default application configuration."""
    return AppConfig()


def load_config_from_file(config_path: str) -> AppConfig:
    """Load configuration from a JSON file."""
    with open(config_path, "r", encoding="utf-8") as handle:
        return AppConfig.from_dict(json.load(handle))


def save_config_to_file(config: AppConfig, config_path: str) -> None:
    """Persist configuration to a JSON file."""
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(config.to_json())


def get_config_class_for_agent(agent_type: str) -> Type[Any]:
    """Return the config dataclass for a given agent type."""
    normalized = (agent_type or "").strip().lower()
    mapping: Dict[str, Type[Any]] = {
        "monitor": MonitorConfig,
        "collector": CollectorConfig,
        "aggregator": AggregatorConfig,
        "trainer": TrainerConfig,
        "provider": ProviderConfig,
    }
    if normalized not in mapping:
        raise KeyError(f"Unknown agent type: {agent_type}")
    return mapping[normalized]


@dataclass
class PRProposalConfig:
    """Configuration for PR proposal system - supports individual tenants and corporate products."""

    # Tenant/Company identification (IMPORTANT: supports both individual customers and corporate products)
    tenant_id: Optional[str] = None  # ID of individual customer/tenant
    company_id: Optional[str] = None  # ID of corporate product (company level)
    require_both: bool = False  # If True, both tenant_id and company_id must be provided

    # PR proposal settings
    proposal_timeout_days: int = 7  # Maximum time to accept proposal before auto-rejection
    allow_auto_approve: bool = True  # Whether AI auto-approval is enabled
    require_user_review: bool = False  # Force manual review by user before PR creation

    # Validation settings
    strict_syntax_check: bool = True  # Run py_compile (fail on any syntax error)
    require_tests: bool = True  # Require tests to pass
    require_type_hints: bool = False  # Require type hints
    max_lines_changed: int = 500  # Maximum lines changed in a PR

    # AI evaluation settings
    min_quality_score: float = 0.3  # Minimum score to accept (0-1)
    auto_reject_below: float = 0.1  # Auto-reject if score below this
    auto_approve_above: float = 0.9  # Auto-approve if score above this
    max_evaluation_time_seconds: int = 300  # Maximum time for AI evaluation

    # Learning balance settings (IMPORTANT: ensures learning is distributed across all tenants)
    min_proposals_per_tenant_per_month: int = 2  # Minimum proposals each tenant should submit
    max_proposals_per_tenant_per_month: int = 10  # Maximum to prevent monopoly
    learning_balance_threshold: float = 0.8  # Alert if balance deviates more than 20%
    balance_check_frequency_days: int = 7  # How often to check balance

    # Scoring criteria and weights
    scoring_criteria: dict = field(default_factory=lambda: {
        "syntax_valid": {"weight": 1.0, "threshold": 1.0},  # Must pass
        "tests_pass": {"weight": 1.0, "threshold": 0.8},  # High importance
        "code_quality": {"weight": 0.8, "threshold": 0.5},
        "test_coverage": {"weight": 0.6, "threshold": 0.3},
        "documentation": {"weight": 0.4, "threshold": 0.4},
        "change_impact": {"weight": 0.7, "threshold": 0.6},
        "learning_contribution": {"weight": 0.9, "threshold": 0.5}  # Important for learning balance
    })

    # Storage settings
    storage_dir: str = "./data/pr_proposals"
    export_proposals: bool = True  # Export evaluated proposals to files
    export_format: str = "json"  # Options: "json", "md", "both"

    def to_dict(self) -> dict:
        """Convert config to dictionary for serialization."""
        return self.__dict__.copy()

    def to_json(self, indent: int = 2) -> str:
        """Convert config to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict) -> 'PRProposalConfig':
        """Create config from dictionary."""
        data = data.copy()
        config = cls(
            tenant_id=data.get('tenant_id', None),
            company_id=data.get('company_id', None),
            require_both=data.get('require_both', False),
            proposal_timeout_days=data.get('proposal_timeout_days', 7),
            allow_auto_approve=data.get('allow_auto_approve', True),
            require_user_review=data.get('require_user_review', False),
            strict_syntax_check=data.get('strict_syntax_check', True),
            require_tests=data.get('require_tests', True),
            require_type_hints=data.get('require_type_hints', False),
            max_lines_changed=data.get('max_lines_changed', 500),
            min_quality_score=data.get('min_quality_score', 0.3),
            auto_reject_below=data.get('auto_reject_below', 0.1),
            auto_approve_above=data.get('auto_approve_above', 0.9),
            max_evaluation_time_seconds=data.get('max_evaluation_time_seconds', 300),
            min_proposals_per_tenant_per_month=data.get('min_proposals_per_tenant_per_month', 2),
            max_proposals_per_tenant_per_month=data.get('max_proposals_per_tenant_per_month', 10),
            learning_balance_threshold=data.get('learning_balance_threshold', 0.8),
            balance_check_frequency_days=data.get('balance_check_frequency_days', 7),
            scoring_criteria=data.get('scoring_criteria', None),
            storage_dir=data.get('storage_dir', './data/pr_proposals'),
            export_proposals=data.get('export_proposals', True),
            export_format=data.get('export_format', 'json')
        )
        # Merge scoring criteria with defaults if not provided
        if config.scoring_criteria is None:
            config.scoring_criteria = cls.default_scoring_criteria()
        return config

    @classmethod
    def from_json(cls, json_str: str) -> 'PRProposalConfig':
        """Create config from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)

    @staticmethod
    def default_scoring_criteria() -> dict:
        """Return default scoring criteria."""
        return {
            "syntax_valid": {"weight": 1.0, "threshold": 1.0},
            "tests_pass": {"weight": 1.0, "threshold": 0.8},
            "code_quality": {"weight": 0.8, "threshold": 0.5},
            "test_coverage": {"weight": 0.6, "threshold": 0.3},
            "documentation": {"weight": 0.4, "threshold": 0.4},
            "change_impact": {"weight": 0.7, "threshold": 0.6},
            "learning_contribution": {"weight": 0.9, "threshold": 0.5}
        }
