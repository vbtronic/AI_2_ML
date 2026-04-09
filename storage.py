"""Persistent storage for the AI2ML runtime."""

from __future__ import annotations

import csv
import json
import pickle
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _parse_timestamp(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def _isoformat(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


class DataStorage:
    """Central storage for agent snapshots, events, aggregates, and models."""

    def __init__(self, storage_dir: str = "./data"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.agent_data_file = self.storage_dir / "agent_data.pkl"
        self.collected_events_file = self.storage_dir / "collected_events.json"
        self.aggregated_data_file = self.storage_dir / "aggregated_data.csv"
        self.model_versions_file = self.storage_dir / "model_versions.json"

        self.agent_data = self._load_pkl(self.agent_data_file)
        self.collected_events = self._normalize_events(self._load_json(self.collected_events_file))
        self.aggregated_data = self._load_csv(self.aggregated_data_file)
        self.model_versions = self._normalize_models(self._load_json(self.model_versions_file))
        self.save()

    @property
    def event_count(self) -> int:
        return len(self.collected_events["events"])

    def _load_pkl(self, filepath: Path) -> Dict[str, Any]:
        if filepath.exists():
            try:
                with open(filepath, "rb") as handle:
                    data = pickle.load(handle)
                    return data if isinstance(data, dict) else {}
            except Exception:
                return {}
        return {}

    def _load_json(self, filepath: Path) -> Any:
        if filepath.exists():
            try:
                with open(filepath, "r", encoding="utf-8") as handle:
                    return json.load(handle)
            except Exception:
                return {}
        return {}

    def _load_csv(self, filepath: Path) -> List[Dict[str, Any]]:
        if filepath.exists() and filepath.stat().st_size > 0:
            try:
                with open(filepath, "r", encoding="utf-8", newline="") as handle:
                    return list(csv.DictReader(handle))
            except Exception:
                return []
        return []

    def _save_pkl(self, data: Dict[str, Any], filepath: Path) -> None:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as handle:
            pickle.dump(data, handle)

    def _save_json(self, data: Dict[str, Any], filepath: Path) -> None:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, default=str)

    def _save_csv(self, rows: List[Dict[str, Any]], filepath: Path) -> None:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        if not rows:
            filepath.write_text("", encoding="utf-8")
            return

        fieldnames = list(rows[0].keys())
        with open(filepath, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def _normalize_events(self, raw: Any) -> Dict[str, Any]:
        if isinstance(raw, list):
            raw = {"events": raw, "metadata": {}}

        if not isinstance(raw, dict):
            raw = {}

        events = raw.get("events", [])
        if not isinstance(events, list):
            events = []

        metadata = raw.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}

        metadata.setdefault("total_events", len(events))
        metadata.setdefault("last_updated", _isoformat(_utcnow()))
        if "sources" not in metadata:
            metadata["sources"] = dict(Counter(event.get("source", "unknown") for event in events))
        return {"events": events, "metadata": metadata}

    def _normalize_models(self, raw: Any) -> Dict[str, Any]:
        if not isinstance(raw, dict):
            raw = {}
        raw.setdefault("models", {})
        raw.setdefault("active_models", {})
        raw.setdefault("training_jobs", [])
        return raw

    def save(self) -> None:
        self._save_pkl(self.agent_data, self.agent_data_file)
        self._save_json(self.collected_events, self.collected_events_file)
        self._save_csv(self.aggregated_data, self.aggregated_data_file)
        self._save_json(self.model_versions, self.model_versions_file)

    def update_agent_snapshot(self, snapshot: Dict[str, Any]) -> None:
        name = snapshot.get("name")
        if not name:
            raise ValueError("Agent snapshot must include a name.")
        self.agent_data[name] = snapshot
        self._save_pkl(self.agent_data, self.agent_data_file)

    def get_agent(self, name: str) -> Optional[Dict[str, Any]]:
        return self.agent_data.get(name)

    def get_all_agents(self) -> Dict[str, Dict[str, Any]]:
        return self.agent_data.copy()

    def append_events(self, events: List[Dict[str, Any]]) -> int:
        existing_ids = {event.get("id") for event in self.collected_events["events"] if event.get("id")}
        new_events = [event for event in events if event.get("id") not in existing_ids]
        if not new_events:
            return 0

        self.collected_events["events"].extend(new_events)
        metadata = self.collected_events["metadata"]
        metadata["total_events"] = len(self.collected_events["events"])
        metadata["last_updated"] = _isoformat(_utcnow())
        metadata["sources"] = dict(
            Counter(event.get("source", "unknown") for event in self.collected_events["events"])
        )
        self._save_json(self.collected_events, self.collected_events_file)
        return len(new_events)

    def list_events(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        source: Optional[str] = None,
        event_type: Optional[str] = None,
        limit: Optional[int] = 100,
    ) -> List[Dict[str, Any]]:
        events = list(self.collected_events["events"])
        start = _parse_timestamp(start_date)
        end = _parse_timestamp(end_date)

        filtered = []
        for event in events:
            timestamp = _parse_timestamp(event.get("timestamp"))
            if start and timestamp and timestamp < start:
                continue
            if end and timestamp and timestamp > end:
                continue
            if source and event.get("source") != source:
                continue
            if event_type and event.get("type") != event_type:
                continue
            filtered.append(event)

        if limit is None:
            return filtered
        return filtered[:limit]

    def get_event_stats(self) -> Dict[str, Any]:
        events = self.collected_events["events"]
        by_type = Counter(event.get("type", "unknown") for event in events)
        by_source = Counter(event.get("source", "unknown") for event in events)
        return {
            "total_events": len(events),
            "by_type": dict(by_type),
            "by_source": dict(by_source),
            "time_range": {
                "start": events[0].get("timestamp") if events else None,
                "end": events[-1].get("timestamp") if events else None,
            },
        }

    def append_aggregates(self, rows: List[Dict[str, Any]]) -> int:
        if not rows:
            return 0
        self.aggregated_data.extend(rows)
        self._save_csv(self.aggregated_data, self.aggregated_data_file)
        return len(rows)

    def list_aggregates(
        self,
        run_id: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: Optional[int] = 100,
    ) -> List[Dict[str, Any]]:
        start = _parse_timestamp(start_date)
        end = _parse_timestamp(end_date)
        filtered = []
        for row in self.aggregated_data:
            if run_id and row.get("run_id") != run_id:
                continue
            created_at = _parse_timestamp(row.get("created_at"))
            if start and created_at and created_at < start:
                continue
            if end and created_at and created_at > end:
                continue
            filtered.append(row)

        if limit is None:
            return filtered
        return filtered[:limit]

    def get_aggregate_stats(self) -> Dict[str, Any]:
        rows = self.aggregated_data
        by_tier = Counter(row.get("suggested_tier", "unknown") for row in rows)
        return {
            "total_rows": len(rows),
            "by_suggested_tier": dict(by_tier),
            "latest_run_id": rows[-1].get("run_id") if rows else None,
        }

    def register_model(self, model_record: Dict[str, Any]) -> Dict[str, Any]:
        model_name = model_record["model_name"]
        versions = self.model_versions["models"].setdefault(model_name, [])

        for index, version in enumerate(versions):
            if version.get("model_id") == model_record.get("model_id"):
                versions[index] = model_record
                break
        else:
            versions.append(model_record)

        self._save_json(self.model_versions, self.model_versions_file)
        return model_record

    def list_models(self, model_name: Optional[str] = None) -> List[Dict[str, Any]]:
        if model_name:
            return list(self.model_versions["models"].get(model_name, []))

        models: List[Dict[str, Any]] = []
        for versions in self.model_versions["models"].values():
            models.extend(versions)
        return models

    def get_model(
        self,
        model_name: Optional[str] = None,
        model_id: Optional[str] = None,
        version: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        candidates = self.list_models(model_name)
        for candidate in candidates:
            if model_id and candidate.get("model_id") != model_id:
                continue
            if version and candidate.get("version") != version:
                continue
            return candidate
        return None

    def activate_model(self, model_name: str, model_id: str) -> Dict[str, Any]:
        model = self.get_model(model_name=model_name, model_id=model_id)
        if not model:
            raise ValueError(f"Model {model_name} with id {model_id} was not found.")

        for candidate in self.model_versions["models"].get(model_name, []):
            if candidate.get("model_id") == model_id:
                candidate["status"] = "deployed"
                candidate["deployed_at"] = _isoformat(_utcnow())
            elif candidate.get("status") == "deployed":
                candidate["status"] = "trained"

        self.model_versions["active_models"][model_name] = model_id
        self._save_json(self.model_versions, self.model_versions_file)
        return model

    def get_active_model(self, model_name: str) -> Optional[Dict[str, Any]]:
        active_id = self.model_versions["active_models"].get(model_name)
        if active_id:
            return self.get_model(model_name=model_name, model_id=active_id)
        versions = self.list_models(model_name)
        for candidate in versions:
            if candidate.get("status") == "deployed":
                return candidate
        return versions[-1] if versions else None

    def archive_model(self, model_name: str, model_id: str) -> Dict[str, Any]:
        model = self.get_model(model_name=model_name, model_id=model_id)
        if not model:
            raise ValueError(f"Model {model_name} with id {model_id} was not found.")
        model["status"] = "archived"
        self._save_json(self.model_versions, self.model_versions_file)
        return model

    def compare_models(self, model_name: str) -> Dict[str, Any]:
        versions = list(self.list_models(model_name))
        versions.sort(
            key=lambda model: float(model.get("metrics", {}).get("estimated_cost_savings", 0.0)),
            reverse=True,
        )
        return {
            "model_name": model_name,
            "versions": versions,
            "best_model_id": versions[0]["model_id"] if versions else None,
        }

    def stats(self) -> Dict[str, Any]:
        return {
            "agents": len(self.agent_data),
            "events": self.event_count,
            "aggregates": len(self.aggregated_data),
            "models": sum(len(versions) for versions in self.model_versions["models"].values()),
            "active_models": self.model_versions["active_models"],
        }
