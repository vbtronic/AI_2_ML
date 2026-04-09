"""Convenience entry points for the AI2ML pipeline."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from agents import (
    AggregatorAgent,
    CollectorAgent,
    MonitorAgent,
    ProviderAgent,
    TrainerAgent,
)
from config import AppConfig, create_default_config
from storage import DataStorage


def build_runtime(config: Optional[AppConfig] = None) -> Dict[str, Any]:
    """Create storage and all runtime agents for AI2ML."""
    runtime_config = config or create_default_config()
    storage = DataStorage(runtime_config.storage_dir)
    agents = {
        "monitor": MonitorAgent("monitor", runtime_config.monitor, storage),
        "collector": CollectorAgent("collector", runtime_config.collector, storage),
        "aggregator": AggregatorAgent("aggregator", runtime_config.aggregator, storage),
        "trainer": TrainerAgent("trainer", runtime_config.trainer, storage),
        "provider": ProviderAgent("provider", runtime_config.provider, storage),
    }
    return {
        "config": runtime_config,
        "storage": storage,
        "agents": agents,
    }


def run_full_pipeline(
    behavior_type: str = "user_engagement",
    duration_hours: int = 24,
    event_count: Optional[int] = None,
    time_window: Optional[str] = None,
    model_name: Optional[str] = None,
    runtime: Optional[Dict[str, Any]] = None,
    config: Optional[AppConfig] = None,
) -> Dict[str, Any]:
    """Run the full AI2ML loop from monitoring to deployment."""
    active_runtime = runtime or build_runtime(config)
    agents = active_runtime["agents"]

    monitor_result = agents["monitor"].monitor_behavior(
        behavior_type=behavior_type,
        duration_hours=duration_hours,
        event_count=event_count,
    )
    collector_result = agents["collector"].submit_events(monitor_result["events"])
    aggregate_result = agents["aggregator"].aggregate_raw_data(time_window=time_window)
    train_result = agents["trainer"].train_model(
        model_name=model_name or active_runtime["config"].provider.default_model_name,
        run_id=aggregate_result.get("run_id"),
    )
    if train_result.get("model"):
        deploy_result = agents["provider"].deploy_model_endpoint(
            model_name=(train_result.get("model") or {}).get("model_name"),
            model_id=(train_result.get("model") or {}).get("model_id"),
        )
    else:
        deploy_result = {
            "agent": "provider",
            "skipped": True,
            "reason": "no_model_trained",
        }

    return {
        "monitor": monitor_result,
        "collector": collector_result,
        "aggregator": aggregate_result,
        "trainer": train_result,
        "provider": deploy_result,
        "storage": active_runtime["storage"].stats(),
    }


if __name__ == "__main__":
    print(json.dumps(run_full_pipeline(), indent=2))
