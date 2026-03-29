"""
Data storage module for AI2ML system.
Handles persistent storage of events, aggregated data, and model versions.
"""
import json
import csv
import pickle
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import os


class DataStorage:
    """Central storage for all agent data and model versions."""

    def __init__(self, storage_dir: str = "./data"):
        """Initialize storage with default directory structure."""
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        # Initialize data files
        self.agent_data_file = self.storage_dir / "agent_data.pkl"
        self.collected_events_file = self.storage_dir / "collected_events.json"
        self.aggregated_data_file = self.storage_dir / "aggregated_data.csv"
        self.model_versions_file = self.storage_dir / "model_versions.json"

        # Preload data
        self._load_all_data()

    def _load_all_data(self):
        """Load all data from files if they exist."""
        self.agent_data = self._load_pkl(self.agent_data_file)
        self.collected_events = self._load_json(self.collected_events_file)
        self.aggregated_data = self._load_csv(self.aggregated_data_file)
        self.model_versions = self._load_json(self.model_versions_file)

    def _load_pkl(self, filepath: Path) -> Dict:
        """Load data from pickle file."""
        if filepath.exists():
            try:
                with open(filepath, 'rb') as f:
                    return pickle.load(f)
            except:
                return {}
        return {}

    def _load_json(self, filepath: Path) -> Dict:
        """Load data from JSON file."""
        if filepath.exists():
            try:
                with open(filepath, 'r') as f:
                    return json.load(f)
            except:
                return {"events": [], "metadata": {}}
        return {"events": [], "metadata": {}}

    def _load_csv(self, filepath: Path) -> List[Dict]:
        """Load data from CSV file."""
        if filepath.exists():
            try:
                data = []
                with open(filepath, 'r') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        data.append(row)
                return data
            except:
                return []
        return []

    def save(self):
        """Save all data to files."""
        self._save_pkl(self.agent_data, self.agent_data_file)
        self._save_json(self.collected_events, self.collected_events_file)
        self._save_csv(self.aggregated_data, self.aggregated_data_file)
        self._save_json(self.model_versions, self.model_versions_file)

    def _save_pkl(self, data: Any, filepath: Path):
        """Save data to pickle file."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

    def _save_json(self, data: Dict, filepath: Path):
        """Save data to JSON file."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def _save_csv(self, data: List[Dict], filepath: Path):
        """Save data to CSV file."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        if not data:
            filepath.write_bytes(b'')
            return
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)


class EventStorage(DataStorage):
    """Specialized storage for behavioral events."""

    def __init__(self, storage_dir: str = "./data"):
        super().__init__(storage_dir)
        self.events = self.collected_events.get("events", [])

    def add_event(self, event: Dict) -> bool:
        """Add a new event to storage."""
        # Validate event structure
        if not self._validate_event(event):
            return False

        self.events.append(event)
        self._save_events()

        # Check if we should trigger aggregation
        if len(self.events) % 100 == 0:  # Trigger aggregation every 100 events
            self._check_aggregation_threshold()

        return True

    def _validate_event(self, event: Dict) -> bool:
        """Validate event structure and required fields."""
        required_fields = [
            "type",
            "timestamp",
            "user_id"
        ]

        # Check required fields exist
        for field in required_fields:
            if field not in event:
                return False

        # Validate timestamp age
        try:
            timestamp = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00"))
            now = datetime.now()
            age = (now - timestamp).total_seconds() / 3600  # hours

            max_age_hours = 24 * 365  # 1 year
            if age > max_age_hours:
                return False
        except:
            return False

        return True

    def _save_events(self):
        """Save events to JSON file."""
        data = {"events": self.events, "metadata": {"total": len(self.events)}}
        self._save_json(data, self.collected_events_file)

    def _check_aggregation_threshold(self):
        """Check if enough events have been collected for aggregation."""
        # Default: aggregate every 100 events or daily
        self.aggregated_data_file.touch()  # Create file if it doesn't exist

    def get_events(self, filters: Dict = None, limit: int = None) -> List[Dict]:
        """Get events with optional filters and limit."""
        events = self.events.copy()

        # Apply filters
        if filters:
            if "types" in filters:
                types = filters["types"]
                events = [e for e in events if e["type"] in types]

            if "user_ids" in filters:
                user_ids = filters["user_ids"]
                events = [e for e in events if e["user_id"] in user_ids]

            if "start_time" in filters:
                start = filters["start_time"]
                events = [
                    e for e in events
                    if datetime.fromisoformat(e["timestamp"].replace("Z", "+00:00")) > start
                ]

            if "end_time" in filters:
                end = filters["end_time"]
                events = [
                    e for e in events
                    if datetime.fromisoformat(e["timestamp"].replace("Z", "+00:00")) < end
                ]

        # Apply limit
        if limit:
            events = events[:limit]

        return events

    def get_statistics(self) -> Dict:
        """Get statistics about collected events."""
        if not self.events:
            return {
                "total": 0,
                "by_type": {},
                "by_user": {},
                "time_range": None
            }

        # Count by type
        by_type = {}
        for event in self.events:
            by_type[event["type"]] = by_type.get(event["type"], 0) + 1

        # Count by user
        by_user = {}
        for event in self.events:
            by_user[event["user_id"]] = by_user.get(event["user_id"], 0) + 1

        # Time range
        timestamps = [
            datetime.fromisoformat(e["timestamp"].replace("Z", "+00:00"))
            for e in self.events
        ]
        start = min(timestamps)
        end = max(timestamps)

        return {
            "total": len(self.events),
            "by_type": by_type,
            "by_user": by_user,
            "time_range": {
                "start": start.isoformat(),
                "end": end.isoformat()
            }
        }


class AggregatedDataStorage(DataStorage):
    """Specialized storage for aggregated training data."""

    def __init__(self, storage_dir: str = "./data"):
        super().__init__(storage_dir)
        self.aggregated_data = self.aggregated_data_file_content()

    def aggregated_data_file_content(self):
        """Load data from aggregated CSV file."""
        return self.aggregated_data

    def add_aggregation(
        self,
        behavior_type: str,
        features: Dict[str, Any],
        time_window: str = "24h",
        user_id: str = None,
        timestamp: str = None
    ):
        """Add new aggregated data."""
        data_point = {
            "behavior_type": behavior_type,
            "features": features,
            "time_window": time_window,
            "user_id": user_id,
            "timestamp": timestamp or datetime.now().isoformat()
        }

        # Convert to list format for CSV
        self.aggregated_data.append(data_point)
        self._save_aggregated()

        return data_point

    def _save_aggregated(self):
        """Save aggregated data to CSV file."""
        self._save_csv(self.aggregated_data, self.aggregated_data_file)

    def get_aggregations(
        self,
        behavior_type: str = None,
        time_window: str = None,
        user_id: str = None,
        filters: Dict = None
    ) -> List[Dict]:
        """Get aggregated data with optional filters."""
        data = self.aggregated_data.copy()

        if behavior_type:
            data = [d for d in data if d["behavior_type"] == behavior_type]

        if time_window:
            data = [d for d in data if d["time_window"] == time_window]

        if user_id:
            data = [d for d in data if d["user_id"] == user_id]

        return data

    def export_for_ml(self, format: str = "csv") -> str:
        """Export aggregated data in ML framework format."""
        if format == "parquet":
            # TODO: Implement parquet export
            return ""

        # Prepare data for ML
        rows = []
        for data_point in self.aggregated_data:
            row = {
                "behavior_type": data_point["behavior_type"],
                "features": data_point["features"]
            }
            rows.append(row)

        # Save to CSV
        filepath = self.aggregated_data_file.with_suffix(".ml_data.csv")
        if filepath.exists():
            filepath.unlink()

        with open(filepath, 'w', newline='') as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

        return str(filepath)


class ModelStorage(DataStorage):
    """Specialized storage for model versions and metadata."""

    def __init__(self, storage_dir: str = "./data"):
        super().__init__(storage_dir)
        self.model_versions = self.model_versions_file_content()

    def model_versions_file_content(self):
        """Load data from model versions JSON file."""
        return self.model_versions

    def register_model(
        self,
        model_name: str,
        model_data: bytes,
        model_type: str,
        framework: str,
        metrics: Dict = None,
        trained_by: str = None,
        timestamp: str = None
    ) -> Dict:
        """Register a new model version."""
        version = len(self.model_versions) + 1

        model_info = {
            "version": version,
            "name": model_name,
            "model_data": model_data,
            "model_type": model_type,
            "framework": framework,
            "metrics": metrics or {},
            "trained_by": trained_by,
            "timestamp": timestamp or datetime.now().isoformat(),
            "status": "trained"
        }

        self.model_versions.append(model_info)
        self._save_model_versions()

        # Set as current model if no current model exists
        if not self.model_versions[-1].get("status") == "current":
            for mv in self.model_versions:
                if mv.get("status") == "current":
                    mv["status"] = "archived"
                    break

        self.model_versions[-1]["status"] = "current"

        return model_info

    def _save_model_versions(self):
        """Save model versions to JSON file."""
        self._save_json(self.model_versions, self.model_versions_file)

    def get_model(self, model_id: str) -> Optional[Dict]:
        """Get model by version ID."""
        for mv in self.model_versions:
            if mv["version"] == model_id:
                return mv
        return None

    def get_current_model(self) -> Optional[Dict]:
        """Get current (active) model."""
        for mv in reversed(self.model_versions):
            if mv.get("status") == "current":
                return mv
        return None

    def deploy_model(self, model_id: str, endpoint_path: str = "/api/model/{version}") -> Dict:
        """Deploy a model version."""
        model = self.get_model(model_id)
        if not model:
            return {"error": "Model not found"}

        model["status"] = "deployed"
        model["endpoint"] = endpoint_path.format(version=model_id)
        model["deployment_time"] = datetime.now().isoformat()

        self._save_model_versions()

        return model

    def compare_models(
        self,
        model_ids: List[str],
        test_data: List[Dict]
    ) -> Dict:
        """Compare multiple model versions."""
        results = []

        for model_id in model_ids:
            model = self.get_model(model_id)
            if not model:
                continue

            # Run predictions
            predictions = self._run_predictions(model, test_data)

            # Calculate metrics
            metrics = self._calculate_metrics(
                model.get("metrics", {}),
                predictions
            )

            results.append({
                "model_id": model_id,
                "metrics": metrics,
                "predictions_sample": predictions[:5]  # First 5 predictions
            })

        return results

    def _run_predictions(self, model: Dict, test_data: List[Dict]) -> List[Any]:
        """Run predictions using model data."""
        # TODO: Implement actual model prediction
        # This is a placeholder - real implementation would use the ML framework
        predictions = []
        for data_point in test_data[:10]:  # Limit for demo
            predictions.append({"prediction": f"pred_{data_point['feature']}", "confidence": 0.5})
        return predictions

    def _calculate_metrics(self, original_metrics: Dict, predictions: List[Dict]) -> Dict:
        """Calculate combined metrics."""
        # TODO: Implement actual metric calculation
        # This is a placeholder
        return {
            "accuracy": original_metrics.get("accuracy", 0.5),
            "precision": original_metrics.get("precision", 0.5),
            "recall": original_metrics.get("recall", 0.5)
        }

    def archive_model(self, model_id: str):
        """Archive a model version."""
        model = self.get_model(model_id)
        if model:
            model["status"] = "archived"
            self._save_model_versions()

    def cleanup_old_models(self, max_versions: int = 10):
        """Remove old model versions beyond max_versions."""
        current_models = [mv for mv in self.model_versions if mv["status"] != "archived"]

        if len(current_models) > max_versions:
            models_to_archive = current_models[max_versions:]

            for model in models_to_archive:
                model["status"] = "archived"
                self._save_model_versions()


# Global storage instances
storage = None
event_storage = None
aggregated_storage = None
model_storage = None


def initialize_storage(data_dir: str = "./data"):
    """Initialize all storage instances."""
    global storage, event_storage, aggregated_storage, model_storage

    storage = DataStorage(data_dir)
    event_storage = EventStorage(data_dir)
    aggregated_storage = AggregatedDataStorage(data_dir)
    model_storage = ModelStorage(data_dir)

    return storage, event_storage, aggregated_storage, model_storage
