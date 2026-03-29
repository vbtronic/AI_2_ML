#!/usr/bin/env python3
"""
AI2ML - AggregatorAgent

This script implements the AggregatorAgent, responsible for aggregating raw
events into structured training data for ML model retraining.

Author: Viktor Brunclík
Co-author: Viktor Brunclík
"""

import json
import os
from datetime import datetime
from typing import Optional
from config import AggregatorConfig


class AggregatorAgent:
    """
    AggregatorAgent aggregates raw events from the system into structured
    training datasets for ML model retraining.

    Responsibilities:
    - Receive and process events from MonitorAgent and CollectorAgent
    - Aggregate events into structured training samples
    - Store aggregated data in CSV format
    - Prepare data for model training
    """

    def __init__(self, config: Optional[AggregatorConfig] = None):
        """Initialize the AggregatorAgent with configuration."""
        self.config = config or AggregatorConfig()
        self.agent_name = self.config.agent_name
        self.agent_type = self.config.agent_type
        self.port = self.config.port
        self.api_endpoint = self.config.api_endpoint
        self.status_endpoint = self.config.status_endpoint
        self.status = "initializing"
        self.aggregated_data = []
        self.aggregation_type = self.config.aggregation_type
        self.creation_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Mock ML framework placeholder
        self.ml_framework = os.environ.get("ML_FRAMEWORK", "nutrichat")

    def initialize(self):
        """
        Initialize the agent.
        Clears aggregated data and ensures data directory exists.
        """
        print(f"[{self.agent_name}] Initializing AggregatorAgent...")

        # Set status to initializing
        self.status = "initializing"

        # Ensure aggregated data directory exists
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
        os.makedirs(data_dir, exist_ok=True)

        print(f"[{self.agent_name}] AggregatorAgent initialized successfully.")
        self.log_event("initialized", "Agent initialized")

    def execute(self):
        """
        Execute the agent's main functionality.
        Waits for events from MonitorAgent and CollectorAgent,
        then aggregates them into training data.
        """
        print(f"[{self.agent_name}] Executing AggregatorAgent...")
        self.status = "running"

        self._process_collected_data()
        self._save_aggregated_data()
        self._generate_sample_aggregation()

        self.status = "completed"
        print(f"[{self.agent_name}] AggregatorAgent completed successfully.")
        self.log_event("completed", "Aggregation completed")

    def health_check(self):
        """
        Perform a health check on the agent.
        Verifies agent is operational and data directory is accessible.
        """
        print(f"[{self.agent_name}] Performing health check...")

        health_status = "healthy"
        issues = []

        # Check if data directory exists
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
        if not os.path.exists(data_dir):
            health_status = "warning"
            issues.append("Data directory does not exist")
        else:
            # Check if we can access the directory
            if not os.access(data_dir, os.R_OK | os.W_OK):
                health_status = "unhealthy"
                issues.append("Data directory is not accessible")

        health_data = {
            "agent_name": self.agent_name,
            "status": health_status,
            "issues": issues,
            "agent_type": self.agent_type,
            "data_count": len(self.aggregated_data),
            "agent_status": self.status
        }

        print(f"[{self.agent_name}] Health check: {health_status}")

        # Also check storage file if it exists
        storage_file = os.path.join(data_dir, "collected_events.json")
        if os.path.exists(storage_file):
            try:
                with open(storage_file, "r") as f:
                    data = json.load(f)
                    health_data["storage_events"] = len(data.get("events", []))
            except (json.JSONDecodeError, IOError):
                health_data["storage_issues"] = "Cannot read collected events"

        return health_data

    def call(self):
        """
        Call pattern: Send request via API call to trigger data processing.
        Simulates receiving data from other agents.
        """
        print(f"[{self.agent_name}] Sending call request to {self.agent_name}...")

        payload = {
            "message": "Execute aggregation",
            "timestamp": datetime.now().isoformat(),
            "source": self.agent_name
        }

        return {
            "status": "success",
            "message": "Aggregation request processed",
            "data": payload
        }

    def trigger(self):
        """
        Trigger pattern: Send request and receive immediate result.
        Simulates triggering aggregation process.
        """
        print(f"[{self.agent_name}] Sending trigger request to {self.agent_name}...")

        payload = {
            "message": "Trigger aggregation",
            "timestamp": datetime.now().isoformat(),
            "source": self.agent_name
        }

        result = {
            "status": "success",
            "message": "Aggregation triggered",
            "data": payload,
            "result": {
                "aggregated_count": len(self.aggregated_data),
                "processing_complete": True
            }
        }

        return result

    def receive_notification(self, notification_data: dict) -> dict:
        """
        Receive notification from another agent.
        Adds received data to aggregation queue.
        """
        print(f"[{self.agent_name}] Receiving notification...")

        # Add to aggregated data
        timestamp = notification_data.get("timestamp", datetime.now().isoformat())
        event_type = notification_data.get("event_type", "unknown")
        event_data = notification_data.get("event_data", {})

        # Create a normalized aggregation record
        agg_record = {
            "timestamp": timestamp,
            "event_type": event_type,
            "event_data": event_data,
            "source_agent": notification_data.get("source_agent", self.agent_name),
            "aggregation_type": self.aggregation_type
        }

        self.aggregated_data.append(agg_record)

        response = {
            "status": "success",
            "message": "Notification received and processed",
            "record_count": len(self.aggregated_data),
            "updated_records": 1
        }

        return response

    def send_notification(self, notification_data: dict) -> dict:
        """
        Send notification with aggregation results.
        """
        print(f"[{self.agent_name}] Sending notification...")

        aggregation_result = self._compute_aggregation_summary()

        response = {
            "status": "success",
            "message": "Aggregation notification sent",
            "data": {
                "aggregation_summary": aggregation_result,
                "notification": notification_data
            }
        }

        return response

    def add_to_aggregation(self, event_data: dict) -> dict:
        """
        Add event data to the aggregation queue.
        """
        print(f"[{self.agent_name}] Adding event to aggregation...")

        timestamp = event_data.get("timestamp", datetime.now().isoformat())
        event_type = event_data.get("event_type", "unknown")
        event_data_normalized = event_data.get("event_data", {})

        # Validate event
        if not event_type:
            return {
                "status": "error",
                "message": "Event type is required",
                "success": False
            }

        # Create aggregation record
        agg_record = {
            "timestamp": timestamp,
            "event_type": event_type,
            "event_data": event_data_normalized,
            "source_agent": event_data.get("source", self.agent_name),
            "aggregation_type": self.aggregation_type
        }

        self.aggregated_data.append(agg_record)

        return {
            "status": "success",
            "message": "Event added to aggregation",
            "success": True,
            "record_count": len(self.aggregated_data)
        }

    def aggregate_data(self, events: list) -> dict:
        """
        Aggregate a list of events into structured training data.
        Supports multiple aggregation strategies based on config.
        """
        print(f"[{self.agent_name}] Aggregating {len(events)} events...")

        if not events:
            return {
                "status": "error",
                "message": "No events to aggregate",
                "success": False
            }

        aggregated_samples = []

        # Group events by type
        events_by_type = {}
        for event in events:
            event_type = event.get("event_type", "unknown")
            if event_type not in events_by_type:
                events_by_type[event_type] = []
            events_by_type[event_type].append(event)

        # Process each event type
        for event_type, type_events in events_by_type.items():
            # Apply aggregation strategy
            strategy = self.aggregation_type
            type_samples = self._apply_strategy(event_type, type_events, strategy)
            aggregated_samples.extend(type_samples)

        return {
            "status": "success",
            "message": f"Successfully aggregated {len(events)} events",
            "success": True,
            "aggregated_samples": aggregated_samples,
            "samples_count": len(aggregated_samples)
        }

    def get_aggregated_data(self) -> list:
        """
        Get all aggregated data.
        """
        return self.aggregated_data.copy()

    def get_training_dataset(self) -> dict:
        """
        Get training dataset in a format ready for ML model training.
        """
        if not self.aggregated_data:
            return {
                "status": "error",
                "message": "No aggregated data available",
                "success": False
            }

        dataset = {
            "filename": f"aggregated_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "samples": self.aggregated_data,
            "records_count": len(self.aggregated_data),
            "aggregation_type": self.aggregation_type,
            "created_at": datetime.now().isoformat(),
            "ml_framework": self.ml_framework
        }

        return dataset

    def _apply_strategy(self, event_type: str, events: list, strategy: str) -> list:
        """
        Apply the specified aggregation strategy to events.
        """
        samples = []

        if strategy == "statistical":
            samples = self._statistical_aggregation(event_type, events)
        elif strategy == "sequential":
            samples = self._sequential_aggregation(event_type, events)
        elif strategy == "pattern":
            samples = self._pattern_aggregation(event_type, events)
        else:
            # Default to statistical
            samples = self._statistical_aggregation(event_type, events)

        return samples

    def _statistical_aggregation(self, event_type: str, events: list) -> list:
        """
        Statistical aggregation: compute statistics per event type.
        """
        samples = []

        # Extract relevant data from events
        durations = []
        click_count = 0
        scroll_count = 0
        scroll_dist = 0
        first_visit = None

        for event in events:
            event_data = event.get("event_data", {})

            if "duration" in event_data:
                durations.append(event_data["duration"])
            if event_type == "click":
                click_count += 1
            if event_type == "scroll":
                scroll_count += 1
                scroll_dist += event_data.get("scroll_distance", 0)
            if event_type == "navigate":
                if first_visit is None:
                    first_visit = event_data.get("visit_number", 1)

        # Compute statistics
        stat_sample = {
            "event_type": event_type,
            "event_count": len(events),
            "duration_mean": sum(durations) / len(durations) if durations else 0,
            "duration_std": 0,
            "duration_min": min(durations) if durations else 0,
            "duration_max": max(durations) if durations else 0,
            "click_count": click_count,
            "scroll_count": scroll_count,
            "scroll_distance": scroll_dist,
            "avg_scroll_distance": scroll_dist / scroll_count if scroll_count > 0 else 0
        }

        samples.append(stat_sample)

        return samples

    def _sequential_aggregation(self, event_type: str, events: list) -> list:
        """
        Sequential aggregation: create sessions based on event sequences.
        """
        samples = []
        sessions = []

        # Sort events by timestamp
        sorted_events = sorted(events, key=lambda e: e.get("timestamp", ""))

        # Create sessions
        current_session = {
            "session_id": 1,
            "events": [],
            "start_time": sorted_events[0].get("timestamp", "") if sorted_events else ""
        }

        session_threshold = 300  # 5 minutes in seconds

        for event in sorted_events:
            event_timestamp = event.get("timestamp", "")
            event_data = event.get("event_data", {})

            if "duration" in event_data:
                try:
                    duration = float(event_data["duration"])
                except (ValueError, TypeError):
                    duration = 0
            else:
                duration = 0

            # Check if we should start a new session
            if len(current_session["events"]) >= 5 or duration > session_threshold:
                # Save current session
                if current_session["events"]:
                    sessions.append(current_session)

                # Start new session
                current_session = {
                    "session_id": len(sessions) + 1,
                    "events": [],
                    "start_time": event_timestamp
                }

            current_session["events"].append({
                "event_type": event_type,
                "timestamp": event_timestamp,
                "duration": event_data.get("duration", 0)
            })

        # Don't forget the last session
        if current_session["events"]:
            sessions.append(current_session)

        # Convert sessions to samples
        for session in sessions:
            sample = {
                "session_id": session["session_id"],
                "start_time": session["start_time"],
                "event_count": len(session["events"]),
                "event_types": list(set(e["event_type"] for e in session["events"]))
            }
            samples.append(sample)

        return samples

    def _pattern_aggregation(self, event_type: str, events: list) -> list:
        """
        Pattern aggregation: detect behavioral patterns from event sequences.
        """
        samples = []

        if len(events) < 2:
            return samples

        # Sort by timestamp
        sorted_events = sorted(events, key=lambda e: e.get("timestamp", ""))

        # Detect patterns
        patterns = {
            "rapid_actions": [],
            "long_sessions": [],
            "user_journey": []
        }

        # Detect rapid actions (multiple events in short time)
        time_threshold = 60  # 1 minute
        rapid_sequence = []

        for event in sorted_events:
            event_timestamp = event.get("timestamp", "")
            if rapid_sequence:
                # Check time since last event
                if len(event_timestamp) >= 10 and len(rapid_sequence[-1].get("timestamp", "")) >= 10:
                    last_time = rapid_sequence[-1].get("timestamp", "")
                    # Simple time difference check (not robust for datetime strings)
                    if not (event_timestamp[:10] == last_time[:10] if len(event_timestamp) >= 10 else True):
                        rapid_sequence.append(event)
                        if len(rapid_sequence) >= 3:
                            pattern_sample = {
                                "pattern_type": "rapid_actions",
                                "event_count": len(rapid_sequence),
                                "time_span": 60,
                                "events": [{"type": e.get("event_type"), "timestamp": e.get("timestamp")} for e in rapid_sequence]
                            }
                            patterns["rapid_actions"].append(pattern_sample)
                            rapid_sequence = [event]
            else:
                rapid_sequence.append(event)

        # Detect long sessions
        for event in sorted_events:
            event_data = event.get("event_data", {})
            duration = event_data.get("duration", 0)
            if duration > 60:  # More than 1 minute
                patterns["long_sessions"].append({
                    "event_type": event.get("event_type"),
                    "duration": duration
                })

        # Build user journey
        journey_events = []
        for event in sorted_events[:10]:  # First 10 events
            journey_events.append(event.get("event_type", "unknown"))

        if journey_events:
            patterns["user_journey"] = {
                "events": journey_events,
                "unique_events": len(set(journey_events))
            }

        samples = list(patterns.values())

        return samples

    def _process_collected_data(self):
        """
        Process data from collected_events.json file.
        """
        data_file = os.path.join("data", "collected_events.json")

        if os.path.exists(data_file):
            try:
                with open(data_file, "r") as f:
                    data = json.load(f)

                events = data.get("events", [])
                if events:
                    self.aggregate_data(events)
                    print(f"[{self.agent_name}] Processed {len(events)} events from collected data")

            except (json.JSONDecodeError, IOError) as e:
                print(f"[{self.agent_name}] Warning: Could not load collected events: {e}")

    def _save_aggregated_data(self):
        """
        Save aggregated data to CSV file.
        """
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
        data_file = os.path.join(data_dir, "aggregated_data.csv")

        if self.aggregated_data:
            import csv

            try:
                with open(data_file, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=["timestamp", "event_type", "event_data", "source_agent", "aggregation_type"])
                    writer.writeheader()

                    for record in self.aggregated_data:
                        writer.writerow(record)

                print(f"[{self.agent_name}] Aggregated data saved to {data_file}")

            except IOError as e:
                print(f"[{self.agent_name}] Warning: Could not save aggregated data: {e}")

    def _generate_sample_aggregation(self):
        """
        Generate sample aggregated data for testing.
        """
        print(f"[{self.agent_name}] Generating sample aggregation data...")

        sample_types = [
            {"event_type": "click", "event_data": {"x": 100, "y": 200}},
            {"event_type": "scroll", "event_data": {"scroll_distance": 50}},
            {"event_type": "navigate", "event_data": {"page": "home", "visit_number": 1}},
            {"event_type": "form_interaction", "event_data": {"field": "email", "action": "submit"}},
            {"event_type": "duration", "event_data": {"duration": 120.5}}
        ]

        for sample in sample_types:
            agg_record = {
                "timestamp": datetime.now().isoformat(),
                "event_type": sample["event_type"],
                "event_data": sample["event_data"],
                "source_agent": self.agent_name,
                "aggregation_type": self.aggregation_type
            }
            self.aggregated_data.append(agg_record)

        print(f"[{self.agent_name}] Generated {len(self.aggregated_data)} sample records")

    def _compute_aggregation_summary(self) -> dict:
        """
        Compute summary statistics for the aggregation.
        """
        if not self.aggregated_data:
            return {"record_count": 0, "event_types": []}

        # Count by event type
        event_types_count = {}
        for record in self.aggregated_data:
            et = record.get("event_type", "unknown")
            event_types_count[et] = event_types_count.get(et, 0) + 1

        return {
            "record_count": len(self.aggregated_data),
            "event_types": event_types_count,
            "unique_agents": len(set(r.get("source_agent", "unknown") for r in self.aggregated_data)),
            "aggregation_type": self.aggregation_type
        }

    def log_event(self, event_type: str, message: str):
        """
        Log an event for the agent.
        """
        self.status = "completed" if event_type == "completed" else self.status
        print(f"[{self.agent_name}] {event_type.upper()}: {message}")
