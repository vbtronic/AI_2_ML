"""
Configuration module for the AI-to-ML retraining system.
"""
import json
from dataclasses import dataclass, field
from typing import Optional, List
from pathlib import Path


@dataclass
class AgentConfig:
    """Configuration for all agents in the system."""

    api_key: str
    base_url: str = "http://localhost:5000"
    ml_framework: str = "nutrichat"  # Options: "nutrichat", "optimal_lang"
    data_retention_days: int = 30
    auto_retrain: bool = True
    retraining_schedule: str = "0 3 * * *"  # Cron expression for daily retraining at 3am

    # Client settings
    timeout: int = 30  # Default API timeout in seconds
    max_retries: int = 3
    retry_delay: float = 1.0  # Initial delay for retries in seconds

    # Storage settings
    storage_dir: str = "./data"
    storage_path: Optional[str] = None

    # Optional: Additional parameters passed to specific agents
    agent_parameters: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert config to dictionary for serialization."""
        result = self.__dict__.copy()
        if hasattr(self, 'agent_parameters'):
            result['agent_parameters'] = self.agent_parameters
        return result

    def to_json(self, indent=2) -> str:
        """Convert config to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict) -> 'AgentConfig':
        """Create config from dictionary."""
        data = data.copy()
        if 'agent_parameters' in data:
            config = cls(
                api_key=data.get('api_key', ''),
                base_url=data.get('base_url', 'http://localhost:5000'),
                ml_framework=data.get('ml_framework', 'nutrichat'),
                data_retention_days=data.get('data_retention_days', 30),
                auto_retrain=data.get('auto_retrain', True),
                retraining_schedule=data.get('retraining_schedule', '0 3 * * *'),
                timeout=data.get('timeout', 30),
                max_retries=data.get('max_retries', 3),
                retry_delay=data.get('retry_delay', 1.0),
                storage_dir=data.get('storage_dir', './data'),
                storage_path=data.get('storage_path'),
                agent_parameters=data.get('agent_parameters', {})
            )
        else:
            config = cls(
                api_key=data.get('api_key', ''),
                base_url=data.get('base_url', 'http://localhost:5000'),
                ml_framework=data.get('ml_framework', 'nutrichat'),
                data_retention_days=data.get('data_retention_days', 30),
                auto_retrain=data.get('auto_retrain', True),
                retraining_schedule=data.get('retraining_schedule', '0 3 * * *'),
                timeout=data.get('timeout', 30),
                max_retries=data.get('max_retries', 3),
                retry_delay=data.get('retry_delay', 1.0),
                storage_dir=data.get('storage_dir', './data'),
                storage_path=data.get('storage_path'),
                agent_parameters={}
            )
        return config

    @classmethod
    def from_json(cls, json_str: str) -> 'AgentConfig':
        """Create config from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)


@dataclass
class MonitorConfig:
    """Configuration for MonitorAgent."""

    behavior_types: List[str] = field(default_factory=lambda: [
        "user_engagement",
        "user_conversion",
        "user_retention"
    ])
    sampling_rate: float = 1.0  # 1.0 = record all, <1.0 = sample
    event_thresholds: dict = field(default_factory=lambda: {
        "min_events": 10,
        "max_events": 1000,
        "time_window_min": 60,
        "time_window_max": 86400  # 24 hours in seconds
    })

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class CollectorConfig:
    """Configuration for DataCollectorAgent."""

    max_events: int = 10000
    validation_enabled: bool = True
    validation_rules: dict = field(default_factory=lambda: {
        "required_fields": ["type", "timestamp", "user_id"],
        "max_timestamp_age_days": 365,
        "allowed_event_types": ["click", "purchase", "view", "scroll", "time_spent"]
    })
    storage_path: Optional[str] = None
    batch_size: int = 100

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class AggregatorConfig:
    """Configuration for DataAggregatorAgent."""

    aggregation_window: str = "24h"  # Options: "1h", "6h", "12h", "24h", "1d", "7d"
    feature_types: List[str] = field(default_factory=lambda: [
        "count",  # Total count of events
        "mean_time",  # Mean time between events
        "std_time",  # Standard deviation of time between events
        "conversion_rate",  # Ratio of positive events
        "max_value",  # Maximum value observed
        "min_value"  # Minimum value observed
    ])
    export_format: str = "csv"  # Options: "csv", "parquet", "json"
    export_path: Optional[str] = None

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class TrainerConfig:
    """Configuration for ModelTrainerAgent."""

    models: List[str] = field(default_factory=lambda: [
        "regression",
        "classification",
        "xgboost"
    ])
    min_samples: int = 50
    max_models: int = 3
    performance_threshold: float = 0.7
    retraining_threshold: float = 0.05  # Retrain if improvement > 5%
    hyperparameters: dict = field(default_factory=dict)
    validation_split: float = 0.2

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class ProviderConfig:
    """Configuration for ModelProviderAgent."""

    max_versions: int = 10
    prediction_batch_size: int = 100
    endpoint_url: Optional[str] = None
    auto_deploy: bool = True
    compare_enabled: bool = True
    cleanup_policy: str = "keep_best"  # Options: "keep_best", "keep_latest", "keep_none"

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def create_default_config() -> AgentConfig:
    """Create a complete default configuration."""
    return AgentConfig(
        api_key="your-api-key-here",
        base_url="http://localhost:5000",
        ml_framework="nutrichat",
        data_retention_days=30,
        auto_retrain=True,
        retraining_schedule="0 3 * * *",
        timeout=30,
        max_retries=3,
        retry_delay=1.0,
        storage_dir="./data",
        storage_path=None,
        agent_parameters={}
    )


def load_config_from_file(config_path: str) -> AgentConfig:
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        data = json.load(f)
        return AgentConfig.from_dict(data)


def save_config_to_file(config: AgentConfig, config_path: str) -> None:
    """Save configuration to JSON file."""
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        f.write(config.to_json())
