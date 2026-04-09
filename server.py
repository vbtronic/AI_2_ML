#!/usr/bin/env python3
"""Flask API server for the AI2ML pipeline."""

from __future__ import annotations

import logging
from datetime import datetime, UTC
from typing import Any, Dict, Optional

from flask import Flask, jsonify, request
from flask_cors import CORS

from config import AppConfig, create_default_config, load_config_from_file, save_config_to_file
from main import build_runtime, run_full_pipeline


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

APP_NAME = "AI2ML"
API_VERSION = "0.2.0"
DEBUG = False

app = Flask(__name__)
CORS(app)

runtime: Optional[Dict[str, Any]] = None


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def init_runtime(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Initialize or reload the runtime."""
    global runtime
    config = load_config_from_file(config_path) if config_path else create_default_config()
    runtime = build_runtime(config)
    return runtime


def get_runtime() -> Dict[str, Any]:
    """Get the active runtime, creating it on first use."""
    global runtime
    if runtime is None:
        runtime = build_runtime(create_default_config())
    return runtime


def _error(message: str, status: int = 400):
    return jsonify({"success": False, "error": message}), status


@app.get("/health")
def health() -> Any:
    active_runtime = get_runtime()
    return jsonify(
        {
            "success": True,
            "app": APP_NAME,
            "version": API_VERSION,
            "timestamp": _now(),
            "storage": active_runtime["storage"].stats(),
        }
    )


@app.get("/api/status")
def status() -> Any:
    active_runtime = get_runtime()
    agents = active_runtime["agents"]
    return jsonify(
        {
            "success": True,
            "app": APP_NAME,
            "version": API_VERSION,
            "timestamp": _now(),
            "config": active_runtime["config"].to_dict(),
            "storage": active_runtime["storage"].stats(),
            "agents": {name: agent.health() for name, agent in agents.items()},
        }
    )


@app.get("/api/agents")
def list_agents() -> Any:
    active_runtime = get_runtime()
    return jsonify(
        {
            "success": True,
            "agents": {
                name: agent.snapshot() for name, agent in active_runtime["agents"].items()
            },
        }
    )


@app.post("/api/pipeline/monitor")
def monitor() -> Any:
    active_runtime = get_runtime()
    data = request.get_json(silent=True) or {}
    auto_collect = data.get("auto_collect", True)

    try:
        monitor_result = active_runtime["agents"]["monitor"].monitor_behavior(
            behavior_type=data.get("behavior_type"),
            duration_hours=int(data.get("duration_hours", 24)),
            user_ids=data.get("user_ids"),
            event_count=data.get("event_count"),
            seed=data.get("seed"),
        )
        response: Dict[str, Any] = {"monitor": monitor_result}
        if auto_collect:
            response["collector"] = active_runtime["agents"]["collector"].submit_events(
                monitor_result["events"]
            )
        return jsonify({"success": True, **response})
    except Exception as error:
        logger.error("Monitor pipeline failed: %s", error)
        return _error(str(error))


@app.post("/api/pipeline/collect")
def collect() -> Any:
    active_runtime = get_runtime()
    data = request.get_json(silent=True) or {}
    events = data.get("events")
    if not isinstance(events, list):
        return _error("Body must include an 'events' array.")

    try:
        result = active_runtime["agents"]["collector"].submit_events(events)
        return jsonify({"success": True, "collector": result})
    except Exception as error:
        logger.error("Collector pipeline failed: %s", error)
        return _error(str(error))


@app.post("/api/pipeline/aggregate")
def aggregate() -> Any:
    active_runtime = get_runtime()
    data = request.get_json(silent=True) or {}
    try:
        result = active_runtime["agents"]["aggregator"].aggregate_raw_data(
            time_window=data.get("time_window"),
            start_date=data.get("start_date"),
            end_date=data.get("end_date"),
        )
        return jsonify({"success": True, "aggregator": result})
    except Exception as error:
        logger.error("Aggregation failed: %s", error)
        return _error(str(error))


@app.post("/api/pipeline/train")
def train() -> Any:
    active_runtime = get_runtime()
    data = request.get_json(silent=True) or {}
    try:
        result = active_runtime["agents"]["trainer"].train_model(
            model_name=data.get("model_name"),
            run_id=data.get("run_id"),
        )
        return jsonify({"success": True, "trainer": result})
    except Exception as error:
        logger.error("Training failed: %s", error)
        return _error(str(error))


@app.post("/api/pipeline/deploy")
def deploy() -> Any:
    active_runtime = get_runtime()
    data = request.get_json(silent=True) or {}
    try:
        result = active_runtime["agents"]["provider"].deploy_model_endpoint(
            model_name=data.get("model_name"),
            model_id=data.get("model_id"),
        )
        return jsonify({"success": True, "provider": result})
    except Exception as error:
        logger.error("Deployment failed: %s", error)
        return _error(str(error))


@app.post("/api/pipeline/run")
def run_pipeline() -> Any:
    active_runtime = get_runtime()
    data = request.get_json(silent=True) or {}
    try:
        result = run_full_pipeline(
            behavior_type=data.get("behavior_type", "user_engagement"),
            duration_hours=int(data.get("duration_hours", 24)),
            event_count=data.get("event_count"),
            time_window=data.get("time_window"),
            model_name=data.get("model_name"),
            runtime=active_runtime,
        )
        return jsonify({"success": True, "pipeline": result})
    except Exception as error:
        logger.error("Full pipeline failed: %s", error)
        return _error(str(error))


@app.get("/api/data/events")
def events() -> Any:
    active_runtime = get_runtime()
    limit_raw = request.args.get("limit")
    limit = int(limit_raw) if limit_raw else 100
    data = active_runtime["storage"].list_events(
        start_date=request.args.get("start_date"),
        end_date=request.args.get("end_date"),
        source=request.args.get("source"),
        event_type=request.args.get("event_type"),
        limit=None if request.args.get("limit") == "all" else limit,
    )
    return jsonify(
        {
            "success": True,
            "total_count": len(data),
            "stats": active_runtime["storage"].get_event_stats(),
            "events": data,
        }
    )


@app.get("/api/data/aggregates")
def aggregates() -> Any:
    active_runtime = get_runtime()
    limit_raw = request.args.get("limit")
    limit = int(limit_raw) if limit_raw else 100
    data = active_runtime["storage"].list_aggregates(
        run_id=request.args.get("run_id"),
        start_date=request.args.get("start_date"),
        end_date=request.args.get("end_date"),
        limit=None if request.args.get("limit") == "all" else limit,
    )
    return jsonify(
        {
            "success": True,
            "total_count": len(data),
            "stats": active_runtime["storage"].get_aggregate_stats(),
            "aggregates": data,
        }
    )


@app.get("/api/models")
def models() -> Any:
    active_runtime = get_runtime()
    model_name = request.args.get("model_name")
    data = active_runtime["storage"].list_models(model_name=model_name)
    return jsonify(
        {
            "success": True,
            "total_count": len(data),
            "models": data,
            "active_models": active_runtime["storage"].model_versions["active_models"],
        }
    )


@app.post("/api/models/predict")
def predict() -> Any:
    active_runtime = get_runtime()
    data = request.get_json(silent=True) or {}
    input_data = data.get("input_data") or data.get("event")
    if not isinstance(input_data, dict):
        return _error("Body must include 'input_data' or 'event'.")

    try:
        result = active_runtime["agents"]["provider"].predict(
            input_data=input_data,
            model_name=data.get("model_name"),
        )
        return jsonify({"success": True, "prediction": result})
    except Exception as error:
        logger.error("Prediction failed: %s", error)
        return _error(str(error))


@app.post("/api/models/compare")
def compare_models() -> Any:
    active_runtime = get_runtime()
    data = request.get_json(silent=True) or {}
    model_name = data.get("model_name") or active_runtime["config"].provider.default_model_name
    try:
        comparison = active_runtime["agents"]["provider"].compare_models(model_name)
        return jsonify({"success": True, "comparison": comparison})
    except Exception as error:
        logger.error("Model comparison failed: %s", error)
        return _error(str(error))


@app.route("/api/system/config", methods=["GET", "POST"])
def manage_config() -> Any:
    active_runtime = get_runtime()
    if request.method == "GET":
        return jsonify({"success": True, "config": active_runtime["config"].to_dict()})

    data = request.get_json(silent=True) or {}
    path = data.get("path", "config.local.json")
    settings = data.get("settings", {})
    merged = active_runtime["config"].to_dict()
    merged.update(settings)
    try:
        config = AppConfig.from_dict(merged)
        save_config_to_file(config, path)
        return jsonify({"success": True, "message": "Configuration saved.", "path": path})
    except Exception as error:
        logger.error("Config save failed: %s", error)
        return _error(str(error))


@app.errorhandler(404)
def not_found(_error_obj):
    return _error("Endpoint not found.", 404)


@app.errorhandler(405)
def method_not_allowed(_error_obj):
    return _error("Method not allowed.", 405)


@app.errorhandler(500)
def internal_server_error(error_obj):
    logger.error("Unhandled server error: %s", error_obj)
    return _error("Internal server error.", 500)


def create_app(config_path: Optional[str] = None) -> Flask:
    """Return the configured Flask app instance."""
    init_runtime(config_path)
    return app


if __name__ == "__main__":
    init_runtime()
    app.run(host="0.0.0.0", port=5000, debug=DEBUG, threaded=True)
