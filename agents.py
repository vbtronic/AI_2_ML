"""Core AI2ML agent implementations."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime, timedelta
from random import Random
from statistics import mean
from typing import Any, Dict, Iterable, Optional
import uuid

from config import (
    AggregatorConfig,
    CollectorConfig,
    MonitorConfig,
    ProviderConfig,
    TrainerConfig,
)
from storage import DataStorage


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _isoformat(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _serialize_config(config: Any) -> Dict[str, Any]:
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, dict):
        return config.copy()
    return {"value": str(config)}


def _bucket_bounds(timestamp: str, window: str) -> tuple[datetime, datetime]:
    dt = _parse_timestamp(timestamp)

    if window in {"24h", "1d"}:
        start = dt.replace(hour=0, minute=0, second=0, microsecond=0)
        return start, start + timedelta(days=1)

    if window == "7d":
        start_of_day = dt.replace(hour=0, minute=0, second=0, microsecond=0)
        start = start_of_day - timedelta(days=start_of_day.weekday())
        return start, start + timedelta(days=7)

    if window.endswith("h"):
        hours = max(1, int(window[:-1]))
        bucket_hour = (dt.hour // hours) * hours
        start = dt.replace(hour=bucket_hour, minute=0, second=0, microsecond=0)
        return start, start + timedelta(hours=hours)

    start = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    return start, start + timedelta(days=1)


class BaseAgent:
    """Shared base class for all AI2ML agents."""

    kind = "base"

    def __init__(self, name: str, config: Any, storage: DataStorage):
        self.name = name
        self.config = config
        self.storage = storage
        self.status = "idle"
        self.last_error: Optional[str] = None
        self.last_run_at: Optional[str] = None
        self.last_result: Dict[str, Any] = {}
        self.events_processed = 0
        self.created_at = _isoformat(_utcnow())
        self._persist_snapshot()

    def _set_status(self, status: str, result: Optional[Dict[str, Any]] = None) -> None:
        self.status = status
        self.last_run_at = _isoformat(_utcnow())
        if result is not None:
            self.last_result = result
        self._persist_snapshot()

    def _set_failure(self, error: Exception) -> None:
        self.last_error = str(error)
        self._set_status("failed", {"error": str(error)})

    def _persist_snapshot(self) -> None:
        self.storage.update_agent_snapshot(self.snapshot())

    def health(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "status": self.status,
            "last_error": self.last_error,
            "last_run_at": self.last_run_at,
            "events_processed": self.events_processed,
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "status": self.status,
            "created_at": self.created_at,
            "last_run_at": self.last_run_at,
            "last_error": self.last_error,
            "events_processed": self.events_processed,
            "config": _serialize_config(self.config),
            "last_result": self.last_result,
        }

    def run(self, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError


class MonitorAgent(BaseAgent):
    """Monitors live behavior and emits AI2ML workload events."""

    kind = "monitor"

    def monitor_behavior(
        self,
        behavior_type: Optional[str] = None,
        duration_hours: int = 24,
        user_ids: Optional[list[str]] = None,
        event_count: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        self._set_status("running")

        try:
            event_count = event_count or self.config.default_event_count
            rng = Random(self.config.seed if seed is None else seed)
            users = user_ids or [f"user_{index:03d}" for index in range(1, self.config.user_pool_size + 1)]
            start_time = _utcnow() - timedelta(hours=max(duration_hours, 1))
            step_seconds = max(1, int((duration_hours * 3600) / max(event_count, 1)))

            events = []
            for index in range(event_count):
                timestamp = start_time + timedelta(seconds=index * step_seconds)
                event_type = rng.choices(self.config.event_types, weights=self.config.event_weights, k=1)[0]
                input_tokens = rng.randint(24, 160)
                output_tokens = rng.randint(6, 96)
                latency_ms = rng.randint(50, 1200)
                llm_used = event_type == "generation" or rng.random() < 0.72
                payload = {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "latency_ms": latency_ms,
                    "cache_hit": event_type == "cache_lookup" and rng.random() < 0.55,
                    "confidence": round(rng.uniform(0.45, 0.99), 3),
                    "resolution": rng.choices(
                        ["accepted", "edited", "rejected"],
                        weights=[0.68, 0.24, 0.08],
                        k=1,
                    )[0],
                }
                event = {
                    "id": f"evt_{uuid.uuid4().hex[:12]}",
                    "timestamp": _isoformat(timestamp),
                    "source": self.name,
                    "type": event_type,
                    "behavior_type": behavior_type or self.config.default_behavior_type,
                    "user_id": users[index % len(users)],
                    "payload": payload,
                    "metadata": {
                        "llm_used": llm_used,
                        "sampled": self.config.sampling_rate < 1.0,
                        "duration_hours": duration_hours,
                        "observation_index": index + 1,
                    },
                }
                events.append(event)

            self.events_processed += len(events)
            result = {
                "agent": self.name,
                "behavior_type": behavior_type or self.config.default_behavior_type,
                "duration_hours": duration_hours,
                "event_count": len(events),
                "events": events,
                "event_types": sorted({event["type"] for event in events}),
                "time_range": {
                    "start": events[0]["timestamp"] if events else None,
                    "end": events[-1]["timestamp"] if events else None,
                },
            }
            self._set_status("completed", result)
            return result
        except Exception as error:  # pragma: no cover - defensive branch
            self._set_failure(error)
            raise

    def run(self, **kwargs: Any) -> Dict[str, Any]:
        return self.monitor_behavior(**kwargs)


class CollectorAgent(BaseAgent):
    """Validates and stores monitored events."""

    kind = "collector"

    def _validate_event(self, event: Dict[str, Any]) -> Optional[str]:
        for field_name in self.config.required_fields:
            if field_name not in event:
                return f"missing_{field_name}"

        event_type = event.get("type")
        if self.config.allowed_event_types and event_type not in self.config.allowed_event_types:
            return "unsupported_type"

        timestamp = event.get("timestamp")
        try:
            event_time = _parse_timestamp(timestamp)
        except (TypeError, ValueError):
            return "invalid_timestamp"

        max_age = timedelta(days=self.config.max_event_age_days)
        if _utcnow() - event_time > max_age:
            return "timestamp_too_old"

        payload = event.get("payload")
        metadata = event.get("metadata")
        if not isinstance(payload, dict) or not isinstance(metadata, dict):
            return "invalid_payload_shape"

        return None

    def submit_events(self, events: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
        self._set_status("running")

        try:
            accepted = []
            rejected_reasons: Dict[str, int] = defaultdict(int)
            for event in events:
                reason = self._validate_event(event)
                if reason:
                    rejected_reasons[reason] += 1
                    continue
                accepted.append(event)

            stored_count = self.storage.append_events(accepted)
            self.events_processed += stored_count
            result = {
                "agent": self.name,
                "accepted": stored_count,
                "rejected": sum(rejected_reasons.values()),
                "rejected_reasons": dict(sorted(rejected_reasons.items())),
                "total_events": self.storage.event_count,
            }
            self._set_status("completed", result)
            return result
        except Exception as error:  # pragma: no cover - defensive branch
            self._set_failure(error)
            raise

    def get_statistics(self) -> Dict[str, Any]:
        stats = self.storage.get_event_stats()
        self.last_result = stats
        self._persist_snapshot()
        return stats

    def run(self, **kwargs: Any) -> Dict[str, Any]:
        events = kwargs.get("events", [])
        return self.submit_events(events)


class AggregatorAgent(BaseAgent):
    """Transforms raw events into training-ready feature rows."""

    kind = "aggregator"

    def aggregate_raw_data(
        self,
        time_window: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._set_status("running")

        try:
            window = time_window or self.config.aggregation_window
            events = self.storage.list_events(
                start_date=start_date,
                end_date=end_date,
                limit=None,
            )
            if not events:
                result = {
                    "agent": self.name,
                    "rows_written": 0,
                    "run_id": None,
                    "time_window": window,
                    "summary": {"ml_candidates": 0, "windows": 0},
                }
                self._set_status("completed", result)
                return result

            grouped: Dict[tuple[str, str, str, str], list[Dict[str, Any]]] = defaultdict(list)
            totals: Dict[tuple[str, str, str], Dict[str, Any]] = defaultdict(
                lambda: {"count": 0, "users": set()}
            )

            for event in events:
                window_start, window_end = _bucket_bounds(event["timestamp"], window)
                source = event.get("source", "unknown")
                event_type = event.get("type", "unknown")
                group_key = (_isoformat(window_start), _isoformat(window_end), source, event_type)
                total_key = (_isoformat(window_start), _isoformat(window_end), source)
                grouped[group_key].append(event)
                totals[total_key]["count"] += 1
                totals[total_key]["users"].add(event.get("user_id", "anonymous"))

            run_id = f"agg_{uuid.uuid4().hex[:10]}"
            rows = []
            for key, bucket_events in grouped.items():
                window_start, window_end, source, event_type = key
                total_key = (window_start, window_end, source)
                total_count = totals[total_key]["count"]
                total_users = max(1, len(totals[total_key]["users"]))
                unique_users = len({event.get("user_id", "anonymous") for event in bucket_events})
                input_tokens = [event["payload"].get("input_tokens", 0) for event in bucket_events]
                output_tokens = [event["payload"].get("output_tokens", 0) for event in bucket_events]
                llm_usage = [1.0 if event["metadata"].get("llm_used") else 0.0 for event in bucket_events]
                frequency_ratio = len(bucket_events) / max(total_count, 1)
                user_ratio = unique_users / total_users
                llm_pressure = mean(llm_usage) if llm_usage else 0.0
                repeat_score = min(1.0, (0.6 * frequency_ratio) + (0.25 * user_ratio) + (0.15 * llm_pressure))
                suggested_tier = "ml" if repeat_score >= self.config.min_repeat_score_for_ml else "llm"

                rows.append(
                    {
                        "run_id": run_id,
                        "window": window,
                        "window_start": window_start,
                        "window_end": window_end,
                        "source": source,
                        "event_type": event_type,
                        "event_count": len(bucket_events),
                        "unique_users": unique_users,
                        "avg_input_tokens": round(mean(input_tokens), 2) if input_tokens else 0.0,
                        "avg_output_tokens": round(mean(output_tokens), 2) if output_tokens else 0.0,
                        "llm_usage_rate": round(llm_pressure, 4),
                        "repeat_score": round(repeat_score, 4),
                        "suggested_tier": suggested_tier,
                        "created_at": _isoformat(_utcnow()),
                    }
                )

            self.storage.append_aggregates(rows)
            self.events_processed += len(rows)
            result = {
                "agent": self.name,
                "run_id": run_id,
                "rows_written": len(rows),
                "time_window": window,
                "summary": {
                    "windows": len({row["window_start"] for row in rows}),
                    "ml_candidates": sum(1 for row in rows if row["suggested_tier"] == "ml"),
                    "event_types": sorted({row["event_type"] for row in rows}),
                },
                "rows": rows,
            }
            self._set_status("completed", result)
            return result
        except Exception as error:  # pragma: no cover - defensive branch
            self._set_failure(error)
            raise

    def get_training_dataset(self) -> Dict[str, Any]:
        rows = self.storage.list_aggregates(limit=None)
        dataset = {
            "filename": self.storage.aggregated_data_file.name,
            "records_count": len(rows),
            "records": rows,
        }
        self.last_result = dataset
        self._persist_snapshot()
        return dataset

    def run(self, **kwargs: Any) -> Dict[str, Any]:
        return self.aggregate_raw_data(**kwargs)


class TrainerAgent(BaseAgent):
    """Builds a lightweight routing model from aggregated workload patterns."""

    kind = "trainer"

    def select_model(self) -> str:
        return self.config.model_family

    def evaluate_model(self, model_record: Dict[str, Any]) -> Dict[str, Any]:
        metrics = model_record.get("metrics", {})
        estimated_savings = _safe_float(metrics.get("estimated_cost_savings"))
        deployment_ready = estimated_savings >= self.config.min_estimated_savings
        return {
            "deployment_ready": deployment_ready,
            "estimated_cost_savings": estimated_savings,
            "coverage": _safe_float(metrics.get("delegatable_event_ratio")),
        }

    def train_model(
        self,
        model_name: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._set_status("running")

        try:
            rows = self.storage.list_aggregates(run_id=run_id, limit=None)
            if not rows:
                result = {
                    "agent": self.name,
                    "status": "no_data",
                    "model": None,
                }
                self._set_status("completed", result)
                return result

            grouped: Dict[str, list[Dict[str, Any]]] = defaultdict(list)
            for row in rows:
                grouped[row["event_type"]].append(row)

            total_events = 0
            delegatable_events = 0
            rules: Dict[str, Dict[str, Any]] = {}
            for event_type, type_rows in grouped.items():
                observed_events = sum(_safe_int(row.get("event_count")) for row in type_rows)
                total_events += observed_events
                avg_repeat_score = mean(_safe_float(row.get("repeat_score")) for row in type_rows)
                avg_llm_usage = mean(_safe_float(row.get("llm_usage_rate")) for row in type_rows)
                ml_vote_ratio = mean(1.0 if row.get("suggested_tier") == "ml" else 0.0 for row in type_rows)
                should_delegate = (
                    observed_events >= self.config.min_samples
                    and avg_repeat_score >= self.config.min_repeat_score
                )
                confidence = min(
                    0.99,
                    (0.45 * avg_repeat_score)
                    + (0.35 * ml_vote_ratio)
                    + (0.20 * min(observed_events / max(self.config.min_samples, 1), 1.0)),
                )
                route_to = "ml" if should_delegate else "llm"
                if route_to == "ml":
                    delegatable_events += observed_events
                rules[event_type] = {
                    "route_to": route_to,
                    "confidence": round(confidence, 4),
                    "observed_events": observed_events,
                    "avg_repeat_score": round(avg_repeat_score, 4),
                    "avg_llm_usage_rate": round(avg_llm_usage, 4),
                    "estimated_cost_saving": round(avg_repeat_score * ml_vote_ratio, 4),
                }

            model_id = f"model_{uuid.uuid4().hex[:12]}"
            version = _utcnow().strftime("%Y%m%d%H%M%S")
            metrics = {
                "training_rows": len(rows),
                "event_types_covered": len(rules),
                "delegatable_event_ratio": round(delegatable_events / max(total_events, 1), 4),
                "estimated_cost_savings": round(delegatable_events / max(total_events, 1), 4),
            }
            model_record = {
                "model_id": model_id,
                "model_name": model_name or self.config.default_model_name,
                "version": version,
                "framework": self.select_model(),
                "status": "trained",
                "created_at": _isoformat(_utcnow()),
                "trained_from_run_id": run_id,
                "rules": rules,
                "metrics": metrics,
            }
            evaluation = self.evaluate_model(model_record)
            model_record["metrics"].update(evaluation)
            self.storage.register_model(model_record)
            self.events_processed += len(rows)
            result = {
                "agent": self.name,
                "model": model_record,
                "evaluation": evaluation,
            }
            self._set_status("completed", result)
            return result
        except Exception as error:  # pragma: no cover - defensive branch
            self._set_failure(error)
            raise

    def run(self, **kwargs: Any) -> Dict[str, Any]:
        return self.train_model(**kwargs)


class ProviderAgent(BaseAgent):
    """Manages deployment and prediction for lightweight AI2ML models."""

    kind = "provider"

    def register_model(self, model_record: Dict[str, Any]) -> Dict[str, Any]:
        stored = self.storage.register_model(model_record)
        self.last_result = stored
        self._persist_snapshot()
        return stored

    def deploy_model_endpoint(
        self,
        model_name: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._set_status("running")

        try:
            candidate = self.storage.get_model(model_name=model_name, model_id=model_id)
            if not candidate:
                raise ValueError("No trained model is available for deployment.")

            estimated_savings = _safe_float(candidate.get("metrics", {}).get("estimated_cost_savings"))
            deployment_ready = candidate.get("metrics", {}).get("deployment_ready", False)
            if not deployment_ready and estimated_savings < self.config.auto_deploy_threshold:
                raise ValueError("Model does not meet the deployment threshold.")

            deployed_model = self.storage.activate_model(candidate["model_name"], candidate["model_id"])
            result = {
                "agent": self.name,
                "deployment": {
                    "model_id": deployed_model["model_id"],
                    "model_name": deployed_model["model_name"],
                    "version": deployed_model["version"],
                    "endpoint": self.config.endpoint_url,
                    "status": deployed_model["status"],
                },
            }
            self._set_status("completed", result)
            return result
        except Exception as error:  # pragma: no cover - defensive branch
            self._set_failure(error)
            raise

    def predict(self, input_data: Dict[str, Any], model_name: Optional[str] = None) -> Dict[str, Any]:
        event_type = input_data.get("event_type") or input_data.get("type")
        if not event_type:
            raise ValueError("input_data must include 'event_type' or 'type'.")

        model = self.storage.get_active_model(model_name or self.config.default_model_name)
        if not model:
            raise ValueError("No deployed model is available.")

        rule = model.get("rules", {}).get(event_type)
        if rule:
            route_to = rule.get("route_to", "llm")
            confidence = max(self.config.confidence_floor, _safe_float(rule.get("confidence")))
            reason = "learned repetitive pattern"
            estimated_saving = _safe_float(rule.get("estimated_cost_saving"))
        else:
            route_to = "llm"
            confidence = self.config.confidence_floor
            reason = "unseen event type"
            estimated_saving = 0.0

        decision = {
            "route_to": route_to,
            "should_delegate": route_to == "ml",
            "confidence": round(confidence, 4),
            "estimated_cost_saving": round(estimated_saving, 4),
            "reason": reason,
        }
        result = {
            "agent": self.name,
            "model_id": model["model_id"],
            "model_name": model["model_name"],
            "model_version": model["version"],
            "decision": decision,
            "input": input_data,
        }
        self.last_result = result
        self._persist_snapshot()
        return result

    def compare_models(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        comparison = self.storage.compare_models(model_name or self.config.default_model_name)
        self.last_result = comparison
        self._persist_snapshot()
        return comparison

    def archive_model(self, model_name: str, model_id: str) -> Dict[str, Any]:
        archived = self.storage.archive_model(model_name, model_id)
        self.last_result = archived
        self._persist_snapshot()
        return archived

    def run(self, **kwargs: Any) -> Dict[str, Any]:
        return self.deploy_model_endpoint(**kwargs)


__all__ = [
    "BaseAgent",
    "MonitorAgent",
    "CollectorAgent",
    "AggregatorAgent",
    "TrainerAgent",
    "ProviderAgent",
]
