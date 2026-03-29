"""MonitorAgent - Observes and records user behavior through passive monitoring."""

import time
from abc import ABC, abstractmethod
import json
from datetime import datetime


class MonitorAgent:
    """
    MonitorAgent observes and records user behavior through passive monitoring.
    It continuously monitors user interactions and creates events for downstream
    agents (CollectorAgent) to collect.

    Communication Pattern: Call (agent calls other agents via API)
    """

    def __init__(self, agent_name: str, config: dict):
        self.agent_name = agent_name
        self.config = config
        self.agent_type = "Monitor"
        self.status = "idle"  # idle, running, paused, completed, failed
        self.port = None
        self.api_endpoint = None
        self.status_endpoint = None
        self.timeout = config.get('timeout', 60)  # seconds
        self.observation_interval = config.get('observation_interval', 30)  # seconds
        self.max_events = config.get('max_events', 1000)
        self.events = []
        self.start_time = None
        self.observation_count = 0
        self.monitoring_context = None

    def initialize(self):
        """Initialize the MonitorAgent - starts observation period."""
        self.status = "running"
        self.start_time = time.time()
        self.events = []
        self.observation_count = 0
        self.monitoring_context = {
            "agent_name": self.agent_name,
            "start_time": datetime.now().isoformat(),
            "config": self.config,
        }
        print(f"[MonitorAgent] Initialized: {self.agent_name}")
        return self._create_result()

    def execute(self):
        """Execute the monitoring - observe user behavior for configured interval."""
        if self.status != "running":
            raise Exception("MonitorAgent not running. Call initialize() first.")

        start = time.time()
        interval = self.observation_interval

        # Simulate observing user behavior
        while (time.time() - start) < self.timeout:
            # Simulate collecting behavioral events
            # In real implementation, this would:
            # - Capture keyboard/mouse events
            # - Track screen interactions
            # - Record page navigation
            # - Monitor application state changes
            event = self._generate_behavior_event()
            self.events.append(event)

            self.observation_count += 1

            if len(self.events) > self.max_events:
                break

            if time.time() - start > self.timeout:
                break

            # Continue monitoring at intervals
            if self.observation_count % 10 == 0:
                # Send periodic updates via API call to CollectorAgent
                update_data = {
                    "agent_name": self.agent_name,
                    "event_count": len(self.events),
                    "elapsed_time": time.time() - start,
                    "events": self.events[-10:],  # Last 10 events
                    "progress": (time.time() - start) / self.timeout,
                }
                self._call_agent("CollectorAgent", update_data)

            time.sleep(max(1, interval / 10))

        # Send final results
        final_result = {
            "agent_name": self.agent_name,
            "status": "completed",
            "total_events": len(self.events),
            "elapsed_time": time.time() - start,
            "events": self.events,
            "statistics": self._compute_statistics(),
        }

        self.status = "completed"
        return self._call_agent("CollectorAgent", final_result)

    def health_check(self) -> dict:
        """Perform health check on the MonitorAgent."""
        if self.status == "running":
            uptime = time.time() - self.start_time if self.start_time else 0
            return {
                "agent": self.agent_name,
                "status": self.status,
                "uptime_seconds": uptime,
                "events_collected": len(self.events),
                "healthy": self.status in ["running", "completed"],
            }
        return {
            "agent": self.agent_name,
            "status": self.status,
            "healthy": self.status in ["idle", "completed"],
        }

    def call(self, target_agent: str, message: dict) -> dict:
        """Call another agent via API (synchronous)."""
        # In real implementation, this would make HTTP request to target agent
        # For now, return the message for demonstration
        print(f"[MonitorAgent] Calling {target_agent}")
        return message

    def trigger(self, target_agent: str, message: dict) -> dict:
        """Trigger another agent via API (asynchronous)."""
        print(f"[MonitorAgent] Triggering {target_agent}")
        return {"status": "triggered", "target": target_agent, "message": message}

    def receive_notification(self, sender_agent: str, notification: dict) -> dict:
        """Receive notification from another agent."""
        print(f"[MonitorAgent] Received notification from {sender_agent}")
        return {"status": "received", "sender": sender_agent}

    def send_notification(self, target_agent: str, notification: dict) -> dict:
        """Send notification to another agent."""
        print(f"[MonitorAgent] Sending notification to {target_agent}")
        return {"status": "sent", "target": target_agent, "notification": notification}

    def observe_time_interval(self, interval_seconds: int = 5) -> list:
        """Observe user behavior for a specific time interval."""
        start = time.time()
        interval = interval_seconds
        events = []

        while (time.time() - start) < interval:
            event = self._generate_behavior_event()
            events.append(event)
            time.sleep(max(0.1, interval / 10))

        return events

    def record_event(self, event_data: dict) -> dict:
        """Record a specific behavioral event."""
        event = {
            "timestamp": datetime.now().isoformat(),
            "agent_name": self.agent_name,
            "event_type": event_data.get("type", "unknown"),
            "event_data": event_data.get("data", {}),
            "metadata": {
                "observation_id": self.observation_count,
                "elapsed_time": time.time() - self.start_time if self.start_time else 0,
                "context": self.monitoring_context,
            }
        }
        self.events.append(event)
        return event

    def _generate_behavior_event(self) -> dict:
        """Generate a simulated behavioral event."""
        event_types = ["click", "scroll", "navigate", "form_interaction", "page_view", "duration", "hover"]
        event_type = event_types[self.observation_count % len(event_types)]

        return {
            "type": event_type,
            "data": self._generate_event_data(event_type),
            "context": self.monitoring_context,
        }

    def _generate_event_data(self, event_type: str) -> dict:
        """Generate event data based on event type."""
        if event_type == "click":
            return {
                "element": f"element_{self.observation_count % 100}",
                "coordinates": {"x": self.observation_count % 1920, "y": self.observation_count % 1080},
                "duration_ms": 100 + (self.observation_count % 500),
            }
        elif event_type == "scroll":
            return {
                "direction": ["up", "down", "left", "right"][self.observation_count % 4],
                "distance_px": 50 + (self.observation_count % 500),
                "duration_ms": 500 + (self.observation_count % 1500),
            }
        elif event_type == "navigate":
            return {
                "from_page": f"page_{self.observation_count % 20}",
                "to_page": f"page_{(self.observation_count % 20) + 1}",
                "timestamp": time.time(),
            }
        elif event_type == "form_interaction":
            return {
                "field": f"field_{self.observation_count % 20}",
                "action": ["text_input", "checkbox", "select", "button"][self.observation_count % 4],
                "value": f"value_{self.observation_count}",
            }
        elif event_type == "duration":
            return {
                "page": f"page_{self.observation_count % 20}",
                "seconds": 10 + (self.observation_count % 300),
            }
        elif event_type == "hover":
            return {
                "element": f"element_{self.observation_count % 100}",
                "duration_ms": 200 + (self.observation_count % 800),
            }
        return {"type": event_type}

    def _compute_statistics(self) -> dict:
        """Compute statistics from collected events."""
        if not self.events:
            return {"count": 0, "by_type": {}}

        type_counts = {}
        for event in self.events:
            etype = event.get("type", "unknown")
            type_counts[etype] = type_counts.get(etype, 0) + 1

        return {
            "count": len(self.events),
            "by_type": type_counts,
            "per_second": len(self.events) / max(1, self.timeout),
        }

    def _call_agent(self, agent_name: str, data: dict) -> dict:
        """
        Call another agent via HTTP POST request.
        In real implementation, this would make actual HTTP request.
        """
        # Placeholder - in real implementation:
        # url = f"{agent_api_base}/agents/{agent_name}/call"
        # response = requests.post(url, json=data, timeout=30)
        # return response.json()

        print(f"[MonitorAgent] Calling API: {agent_name} with data")
        return {"status": "success", "agent": agent_name, "data": data, "timestamp": datetime.now().isoformat()}

    def _create_result(self) -> dict:
        """Create initial agent result."""
        return {
            "agent_name": self.agent_name,
            "agent_type": "Monitor",
            "status": "initialized",
            "observation_interval": self.observation_interval,
            "max_events": self.max_events,
            "config": self.config,
        }
