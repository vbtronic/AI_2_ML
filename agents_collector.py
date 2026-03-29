"""CollectorAgent - Receives and stores behavioral data from agents."""

import json
import time
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any
import os


class CollectorAgent:
    """
    CollectorAgent receives behavioral data from other agents and stores it.
    It acts as a data collection hub for the AI2ML system.

    Communication Pattern: Trigger (synchronous API call with timeout)
    """

    def __init__(self, agent_name: str, config: dict):
        self.agent_name = agent_name
        self.config = config
        self.agent_type = "Collector"
        self.status = "idle"  # idle, waiting, receiving, processing, completed
        self.port = None
        self.api_endpoint = None
        self.status_endpoint = None
        self.timeout = config.get('timeout', 60)
        self.storage_file = config.get('storage_file', 'collected_events.json')
        self.batch_size = config.get('batch_size', 50)
        self.data = []
        self.receive_count = 0
        self.error_count = 0
        self.start_time = None
        self.end_time = None
        self.received_sources = set()

    def initialize(self) -> dict:
        """Initialize the CollectorAgent - sets up to receive data."""
        self.status = "waiting"
        self.data = []
        self.receive_count = 0
        self.error_count = 0
        self.received_sources = set()
        self.start_time = time.time()

        # Ensure storage directory exists
        storage_dir = os.path.dirname(self.storage_file)
        if storage_dir and not os.path.exists(storage_dir):
            os.makedirs(storage_dir)

        # Clear existing data file if it exists
        if os.path.exists(self.storage_file):
            try:
                with open(self.storage_file, 'r') as f:
                    f.read()
            except:
                pass
            os.remove(self.storage_file)

        print(f"[CollectorAgent] Initialized: {self.agent_name}")
        print(f"[CollectorAgent] Status: waiting to receive data")

        return self._create_result()

    def execute(self) -> dict:
        """
        Execute - wait and collect incoming data from agents.
        In production, this would listen for webhook calls or polling.
        """
        if self.status != "waiting":
            raise Exception("CollectorAgent not in waiting state. Call initialize() first.")

        self.status = "receiving"
        self.end_time = time.time() + self.timeout

        # Simulate receiving data from MonitorAgent
        # In real implementation, this would:
        # - Listen for webhook POST requests
        # - Poll for data availability via HTTP
        # - Use message queue (Redis, RabbitMQ)

        print(f"[CollectorAgent] Waiting to receive data... (timeout: {self.timeout}s)")

        # Simulate receiving data batches
        collection_start = time.time()
        batch_interval = self.timeout / 4  # 4 batches

        batch_num = 0
        while time.time() < self.end_time:
            batch_data = self._receive_batch(batch_num)
            if batch_data:
                self.data.extend(batch_data)
                self.receive_count += len(batch_data)
                self.received_sources.update([b.get('source_agent', 'unknown') for b in batch_data])

                # Save data to file periodically
                self._save_to_storage()

                # Report progress
                elapsed = time.time() - collection_start
                progress = min(100, int((elapsed / batch_interval) * 100))
                print(f"[CollectorAgent] Received {self.receive_count} events... {progress}%")

            batch_num += 1
            if batch_num >= 4:
                break
            time.sleep(batch_interval / 2)

        # Final save
        self._save_to_storage()

        # Compute statistics
        stats = self._compute_statistics()

        print(f"[CollectorAgent] Completed: collected {self.receive_count} events")

        result = {
            "agent_name": self.agent_name,
            "agent_type": "Collector",
            "status": "completed",
            "collected_events": self.receive_count,
            "error_count": self.error_count,
            "unique_sources": len(self.received_sources),
            "received_sources": list(self.received_sources),
            "elapsed_time": self.end_time - self.start_time,
            "statistics": stats,
            "storage_file": self.storage_file,
        }

        self.status = "completed"
        return result

    def health_check(self) -> dict:
        """Perform health check on the CollectorAgent."""
        uptime = time.time() - self.start_time if self.start_time else 0

        # Check if storage file exists
        storage_exists = os.path.exists(self.storage_file)

        return {
            "agent": self.agent_name,
            "status": self.status,
            "uptime_seconds": uptime,
            "events_collected": self.receive_count,
            "events_storage": {
                "file": self.storage_file,
                "exists": storage_exists,
                "record_count": self._get_record_count() if storage_exists else 0,
            },
            "health": self.status in ["waiting", "receiving", "processing", "completed"],
            "metrics": {
                "receive_rate": self.receive_count / max(1, (self.end_time - self.start_time)) if self.end_time else 0,
                "error_rate": self.error_count / max(1, self.receive_count),
            },
        }

    def call(self, target_agent: str, message: dict) -> dict:
        """Call another agent via API (synchronous)."""
        print(f"[CollectorAgent] Calling {target_agent}")
        return message

    def trigger(self, target_agent: str, message: dict) -> dict:
        """Trigger an agent action via API."""
        print(f"[CollectorAgent] Triggering {target_agent}")
        return {"status": "triggered", "target": target_agent, "message": message}

    def receive_notification(self, sender_agent: str, notification: dict) -> dict:
        """Receive notification from another agent."""
        print(f"[CollectorAgent] Received notification from {sender_agent}")

        # Record the notification as an event
        event = {
            "timestamp": datetime.now().isoformat(),
            "agent_name": self.agent_name,
            "type": "notification_received",
            "data": {
                "sender": sender_agent,
                "payload": notification,
            },
        }
        self.data.append(event)
        self.receive_count += 1

        return {"status": "received", "event": event, "total_received": self.receive_count}

    def send_notification(self, target_agent: str, notification: dict) -> dict:
        """Send notification to another agent."""
        print(f"[CollectorAgent] Sending notification to {target_agent}")

        return {"status": "sent", "target": target_agent, "notification": notification}

    def _receive_batch(self, batch_num: int) -> list:
        """
        Simulate receiving a batch of events.
        In production, this would receive from:
        - Webhook POST /agents/monitor/execute
        - Polling GET /agents/monitor/status
        - Message queue consumer
        """
        # For testing, generate simulated data
        # In production, this would be actual incoming data
        return self._generate_simulation_data(batch_num)

    def _generate_simulation_data(self, batch_num: int) -> list:
        """Generate simulated behavioral events for testing."""
        events = []
        num_events = 10 + batch_num * 5

        for i in range(num_events):
            event_type = ["click", "scroll", "navigate", "form", "duration", "hover"]
            event = {
                "timestamp": datetime.now().isoformat(),
                "agent_name": self.agent_name,
                "source_agent": "MonitorAgent",
                "type": event_type[i % len(event_type)],
                "data": self._generate_event_data(event_type[i % len(event_type)]),
                "metadata": {
                    "batch": batch_num,
                    "sequence": i,
                    "observation_id": (batch_num * 10) + i,
                },
            }
            events.append(event)

        return events

    def _generate_event_data(self, event_type: str) -> dict:
        """Generate event data based on type."""
        if event_type == "click":
            return {
                "element": f"element_{hash(datetime.now().microsecond) % 1000}",
                "coordinates": {
                    "x": 100 + (hash(datetime.now().microsecond) % 1900),
                    "y": 100 + (hash(datetime.now().microsecond) % 1000),
                },
                "duration_ms": 50 + abs(hash(datetime.now().microsecond)) % 500,
            }
        elif event_type == "scroll":
            return {
                "direction": ["up", "down", "left", "right"],
                "distance_px": 50 + abs(hash(datetime.now().microsecond)) % 500,
                "duration_ms": 300 + abs(hash(datetime.now().microsecond)) % 1200,
            }
        elif event_type == "navigate":
            return {
                "from_page": f"page_{abs(hash(datetime.now().microsecond)) % 50}",
                "to_page": f"page_{abs(hash(datetime.now().microsecond)) % 50}",
                "referrer": "direct",
            }
        elif event_type == "form":
            return {
                "field": f"field_{abs(hash(datetime.now().microsecond)) % 30}",
                "action": ["text_input", "checkbox", "select", "button", "submit"],
                "value": "sample_value",
            }
        elif event_type == "duration":
            return {
                "page": f"page_{abs(hash(datetime.now().microsecond)) % 30}",
                "seconds": 10 + abs(hash(datetime.now().microsecond)) % 300,
            }
        elif event_type == "hover":
            return {
                "element": f"element_{hash(datetime.now().microsecond) % 1000}",
                "duration_ms": 100 + abs(hash(datetime.now().microsecond)) % 1000,
            }
        return {"type": event_type}

    def _compute_statistics(self) -> dict:
        """Compute statistics from collected events."""
        if not self.data:
            return {"count": 0, "by_type": {}, "by_source": {}}

        type_counts = {}
        source_counts = {}
        for event in self.data:
            etype = event.get("type", "unknown")
            type_counts[etype] = type_counts.get(etype, 0) + 1

            if "metadata" in event and "source_agent" in event["metadata"]:
                source = event["metadata"]["source_agent"]
                source_counts[source] = source_counts.get(source, 0) + 1
            elif "source_agent" in event:
                source_counts[event["source_agent"]] = source_counts.get(event["source_agent"], 0) + 1

        total = len(self.data)
        return {
            "count": total,
            "by_type": type_counts,
            "by_source": source_counts,
            "unique_sources": len(source_counts),
            "per_second": total / max(1, (self.end_time - self.start_time)),
        }

    def _save_to_storage(self) -> None:
        """Save collected data to storage file."""
        os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)

        with open(self.storage_file, 'w') as f:
            json.dump(self.data, f, indent=2, default=str)

    def _get_record_count(self) -> int:
        """Get the number of records in the storage file."""
        if not os.path.exists(self.storage_file):
            return 0

        try:
            with open(self.storage_file, 'r') as f:
                content = f.read()
                if not content.strip():
                    return 0
                data = json.loads(content)
                return len(data) if isinstance(data, list) else 1
        except json.JSONDecodeError:
            return 0

    def _create_result(self) -> dict:
        """Create initial agent result."""
        return {
            "agent_name": self.agent_name,
            "agent_type": "Collector",
            "status": "initialized",
            "storage_file": self.storage_file,
            "batch_size": self.batch_size,
            "timeout": self.timeout,
            "config": self.config,
        }

    def get_collected_data(self) -> list:
        """Get all collected data."""
        return self._load_from_storage()

    def get_events_by_type(self, event_type: str) -> list:
        """Filter events by type."""
        return [e for e in self.data if e.get("type") == event_type]

    def get_events_by_source(self, source_agent: str) -> list:
        """Filter events by source agent."""
        return [
            e for e in self.data
            if "metadata" in e and e["metadata"].get("source_agent") == source_agent
        ]

    def get_events_by_time_range(self, start_time: str, end_time: str) -> list:
        """Filter events by time range."""
        result = []
        for event in self.data:
            ts = event.get("timestamp", "")
            if start_time <= ts <= end_time:
                result.append(event)
        return result

    def _load_from_storage(self) -> list:
        """Load data from storage file."""
        if not os.path.exists(self.storage_file):
            return []

        with open(self.storage_file, 'r') as f:
            return json.load(f)
