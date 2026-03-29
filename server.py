#!/usr/bin/env python3
"""
AI2ML API Server - Flask-based REST API for agent communication and lifecycle management.

Author: Viktor Brunclík
Co-author: Viktor Brunclík (web interface)
License: MIT
"""

import json
import logging
from datetime import datetime
from flask import Flask, request, jsonify, g
from flask_cors import CORS
from werkzeug.exceptions import BadRequestError, NotFound

# Import local modules
from config import (
    create_default_config,
    load_config_from_file,
    save_config_to_file,
    get_config_class_for_agent,
)
from storage import DataStorage
from agents import (
    MonitorAgent,
    CollectorAgent,
    AggregatorAgent,
    TrainerAgent,
    ProviderAgent,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Global storage instance
storage = None

# Configuration
APP_NAME = "AI2ML"
API_VERSION = "1.0"
DEBUG = False


class StorageManager:
    """Manages storage lifecycle and initialization."""

    def __init__(self, app):
        self.app = app
        self.storage = None

    def load(self, path=None):
        """Load storage from file or initialize in-memory."""
        if path:
            storage.load(path)
        else:
            storage = DataStorage()
        return storage

    def save(self, path=None):
        """Save storage to file."""
        if not storage:
            return None
        if path:
            storage.save(path)
        else:
            # Save to default location
            storage.save()
        return True


storage_manager = StorageManager(app)


# ============================================
# Agent Management Endpoints
# ============================================

@app.route('/api/agents', methods=['POST'])
def register_agent():
    """Register a new agent with the system."""
    try:
        data = request.get_json()

        if not data:
            raise BadRequestError("No JSON data provided")

        name = data.get('name')
        if not name:
            raise BadRequestError("Agent name is required")

        agent_type = data.get('type')
        if not agent_type:
            raise BadRequestError("Agent type is required")

        config_data = data.get('config')
        description = data.get('description', '')
        capabilities = data.get('capabilities', [])

        # Create agent
        agent_class = get_config_class_for_agent(agent_type)
        config = create_default_config()

        # Agent-specific configuration
        agent_config = agent_class(
            agent_name=name,
            agent_type=agent_type,
            port=config.get('port'),
            api_endpoint=f"/api/agents/{name}/",
            status_endpoint=f"/api/agents/{name}/status/",
        )

        if config_data:
            config.update(config_data)
            agent_config = agent_class(
                agent_name=name,
                agent_type=agent_type,
                port=config.get('port'),
                api_endpoint=f"/api/agents/{name}/",
                status_endpoint=f"/api/agents/{name}/status/",
                sample_interval=config_data.get('sample_interval'),
                threshold=config_data.get('threshold'),
                api_key=config_data.get('api_key'),
                webhook_url=config_data.get('webhook_url'),
            )

        agent = agent_class.__new__(agent_class)
        agent.initialize(
            agent_name=name,
            config=agent_config,
            description=description,
            capabilities=capabilities,
        )

        # Register agent
        agent_id = storage.register_agent(agent)

        return jsonify({
            'success': True,
            'agent_id': agent_id,
            'name': name,
            'type': agent_type,
            'status': 'active'
        }), 201

    except Exception as e:
        logger.error(f"Error registering agent: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/agents/<agent_name>/status/<agent_id>', methods=['GET'])
def get_agent_status(agent_name, agent_id):
    """Get agent status and information."""
    try:
        # Validate agent exists
        agent = storage.get_agent(agent_name, agent_id)
        if not agent:
            raise NotFound(f"Agent {agent_name} not found")

        return jsonify({
            'agent_id': agent_id,
            'name': agent_name,
            'status': agent.status,
            'capabilities': agent.capabilities,
            'uptime': agent.start_time,
            'last_event': agent.last_event_timestamp,
            'events_processed': len(agent.events_processed) if hasattr(agent, 'events_processed') else 0,
            'memory_usage': agent.memory_usage,
            'cpu_usage': agent.cpu_usage,
        })

    except Exception as e:
        logger.error(f"Error getting agent status: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/agents/<agent_name>/health', methods=['GET'])
def check_agent_health(agent_name):
    """Health check for an agent."""
    try:
        agent = storage.get_agent(agent_name, None)
        if not agent:
            raise NotFound(f"Agent {agent_name} not found")

        health = agent.health_check()

        return jsonify({
            'agent_name': agent_name,
            'healthy': health['status'] == 'healthy',
            'checks': health['checks'],
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Error checking agent health: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


# ============================================
# Agent Call Endpoints
# ============================================

@app.route('/api/agents/<agent_name>/call', methods=['POST'])
def call_agent(agent_name):
    """Call an agent with a message or request."""
    try:
        data = request.get_json()

        if not data:
            raise BadRequestError("No JSON data provided")

        agent = storage.get_agent(agent_name, None)
        if not agent:
            raise NotFound(f"Agent {agent_name} not found")

        # Determine communication method
        comm_method = data.get('method', 'adaptive')

        # Handle adaptive communication
        if comm_method == 'adaptive':
            comm_method = agent.determine_communication_method()

        # Prepare message
        message = data.get('message', '')
        context = data.get('context', {})

        # Call agent based on method
        response = None
        result = None

        if comm_method == 'call':
            response = agent.call(message, context)
            result = response

        elif comm_method == 'trigger':
            # Trigger-based call
            trigger_id = data.get('trigger_id')
            if not trigger_id:
                raise BadRequestError("trigger_id is required for trigger-based communication")

            result = agent.trigger(trigger_id, message, context)
            agent_id = storage.register_agent_response(agent, result)

        elif comm_method == 'webhook':
            # Async webhook notification
            webhook_url = data.get('webhook_url')
            if webhook_url:
                result = agent.send_notification(message, context, webhook_url)
            else:
                result = agent.receive_notification(message, context)
            agent_id = storage.register_agent_response(agent, result)

        else:
            raise BadRequestError(f"Unknown communication method: {comm_method}")

        return jsonify({
            'success': True,
            'agent_id': agent.agent_id,
            'agent_name': agent_name,
            'result': result,
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Error calling agent {agent_name}: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


# ============================================
# Agent Trigger Endpoints
# ============================================

@app.route('/api/agents/<agent_name>/trigger', methods=['POST'])
def trigger_agent(agent_name):
    """Trigger an agent with a specific trigger ID."""
    try:
        data = request.get_json()

        if not data:
            raise BadRequestError("No JSON data provided")

        agent = storage.get_agent(agent_name, None)
        if not agent:
            raise NotFound(f"Agent {agent_name} not found")

        trigger_id = data.get('trigger_id')
        if not trigger_id:
            raise BadRequestError("trigger_id is required")

        message = data.get('message', '')
        context = data.get('context', {})

        result = agent.trigger(trigger_id, message, context)
        agent_id = storage.register_agent_response(agent, result)

        return jsonify({
            'success': True,
            'agent_id': agent_id,
            'agent_name': agent_name,
            'trigger_id': trigger_id,
            'result': result,
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Error triggering agent {agent_name}: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


# ============================================
# Agent Webhook Endpoints
# ============================================

@app.route('/api/agents/<agent_name>/webhook', methods=['POST'])
def agent_webhook(agent_name):
    """Send webhook notification to an agent."""
    try:
        data = request.get_json()

        if not data:
            raise BadRequestError("No JSON data provided")

        agent = storage.get_agent(agent_name, None)
        if not agent:
            raise NotFound(f"Agent {agent_name} not found")

        webhook_url = data.get('webhook_url')
        if not webhook_url:
            raise BadRequestError("webhook_url is required")

        message = data.get('message', '')
        context = data.get('context', {})

        result = agent.send_notification(message, context, webhook_url)

        return jsonify({
            'success': True,
            'agent_id': agent.agent_id,
            'agent_name': agent_name,
            'webhook_url': webhook_url,
            'result': result,
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Error sending webhook to agent {agent_name}: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


# ============================================
# Data Collection Endpoints
# ============================================

@app.route('/api/agents/monitor/<agent_name>/execute', methods=['POST'])
def execute_monitor(agent_name):
    """Execute monitoring for an agent."""
    try:
        agent = storage.get_agent(agent_name, None)
        if not agent:
            raise NotFound(f"Agent {agent_name} not found")

        message = request.form.get('message', '')
        context = dict(request.form) if request.form else {}
        duration = request.form.get('duration', '30')  # seconds

        result = agent.execute_monitoring(message, context, duration)

        return jsonify({
            'success': True,
            'agent_name': agent_name,
            'result': {
                'events': result['events'],
                'duration': result['duration'],
                'timestamp': datetime.now().isoformat()
            }
        })

    except Exception as e:
        logger.error(f"Error executing monitor: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/agents/collector/<agent_name>/submit', methods=['POST'])
def submit_data(agent_name):
    """Submit behavioral data to collector."""
    try:
        agent = storage.get_agent(agent_name, None)
        if not agent:
            raise NotFound(f"Agent {agent_name} not found")

        data = request.get_json()

        observation = data.get('observation')
        timestamp = data.get('timestamp')
        context = data.get('context', {})
        metadata = data.get('metadata', {})

        # Validate data
        if observation is None:
            raise BadRequestError("Observation data is required")

        result = agent.submit_data(observation, timestamp, context, metadata)

        return jsonify({
            'success': True,
            'agent_name': agent_name,
            'event_id': result.get('event_id'),
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Error submitting data: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


# ============================================
# Aggregation Endpoints
# ============================================

@app.route('/api/data/aggregation/check', methods=['GET'])
def check_aggregation():
    """Check if data should be aggregated."""
    try:
        storage.check_aggregation_threshold()

        return jsonify({
            'should_aggregate': True,
            'aggregation_count': storage.aggregation_count,
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Error checking aggregation: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/data/aggregation/execute', methods=['POST'])
def execute_aggregation():
    """Execute data aggregation."""
    try:
        storage.check_aggregation_threshold()

        # Trigger aggregation
        aggregated_data = storage.trigger_aggregation()

        return jsonify({
            'success': True,
            'aggregated_data': aggregated_data,
            'output_format': storage.aggregated_data.output_format,
            'output_path': storage.aggregated_data.output_path,
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Error executing aggregation: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


# ============================================
# Model Management Endpoints
# ============================================

@app.route('/api/models/register', methods=['POST'])
def register_model():
    """Register a new trained model."""
    try:
        data = request.get_json()

        if not data:
            raise BadRequestError("No JSON data provided")

        model_data = data.get('model_data')
        model_name = data.get('model_name')
        version = data.get('version')
        metadata = data.get('metadata', {})
        input_schema = data.get('input_schema')
        output_schema = data.get('output_schema')

        if not model_name:
            raise BadRequestError("model_name is required")

        if not version:
            raise BadRequestError("version is required")

        registered_model = storage.register_model(
            model_data,
            model_name,
            version,
            metadata,
            input_schema,
            output_schema
        )

        return jsonify({
            'success': True,
            'model_id': registered_model['model_id'],
            'model_name': model_name,
            'version': version,
            'input_schema': input_schema,
            'output_schema': output_schema,
            'metadata': metadata
        })

    except Exception as e:
        logger.error(f"Error registering model: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/models/deploy', methods=['POST'])
def deploy_model():
    """Deploy a trained model."""
    try:
        data = request.get_json()

        model_id = data.get('model_id')
        model_name = data.get('model_name')

        if not model_name:
            raise BadRequestError("model_name is required")

        # Check if model exists
        registered_model = storage.get_registered_model(model_name)
        if not registered_model:
            raise NotFound(f"Model {model_name} not found")

        deployed_model = storage.deploy_model(
            model_id=registered_model['model_id'],
            model_name=model_name,
            metadata=data.get('metadata', {})
        )

        return jsonify({
            'success': True,
            'deployed_model': deployed_model,
            'model_id': model_id or deployed_model['model_id'],
            'model_name': model_name
        })

    except Exception as e:
        logger.error(f"Error deploying model: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/models/<model_name>/predict', methods=['POST'])
def predict(model_name):
    """Make prediction using a deployed model."""
    try:
        # Check if model exists
        registered_model = storage.get_registered_model(model_name)
        if not registered_model:
            raise NotFound(f"Model {model_name} not found or not deployed")

        deployed_model = storage.get_deployed_model(model_name)
        if not deployed_model:
            raise NotFound(f"Model {model_name} is not deployed")

        data = request.get_json()
        input_data = data.get('input_data')
        parameters = data.get('parameters', {})

        prediction = deployed_model.predict(input_data, parameters)

        return jsonify({
            'success': True,
            'model_name': model_name,
            'model_version': deployed_model['version'],
            'input': input_data,
            'output': prediction[0],
            'confidence': prediction[1],
            'parameters': parameters
        })

    except Exception as e:
        logger.error(f"Error making prediction: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/models/compare', methods=['POST'])
def compare_models():
    """Compare multiple model versions."""
    try:
        data = request.get_json()

        if not data:
            raise BadRequestError("No JSON data provided")

        model_names = data.get('model_names', [])
        test_data = data.get('test_data', [])
        metrics = data.get('metrics', ['accuracy', 'f1_score'])

        if not model_names:
            raise BadRequestError("model_names is required")

        # Check if all models exist
        for model_name in model_names:
            registered_model = storage.get_registered_model(model_name)
            if not registered_model:
                raise NotFound(f"Model {model_name} not found")

        # Compare models
        comparison = storage.compare_models(
            model_names=model_names,
            test_data=test_data,
            metrics=metrics
        )

        return jsonify({
            'success': True,
            'comparison': comparison
        })

    except Exception as e:
        logger.error(f"Error comparing models: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


# ============================================
# Data Management Endpoints
# ============================================

@app.route('/api/data/events', methods=['GET'])
def get_events():
    """Get collected behavioral events."""
    try:
        start_date = request.args.get('start_date')
        end_date = request.args.get('end_date')
        agent_name = request.args.get('agent_name')
        limit = int(request.args.get('limit', 100))

        events = storage.get_events(
            start_date=start_date,
            end_date=end_date,
            agent_name=agent_name,
            limit=limit
        )

        return jsonify({
            'success': True,
            'total_count': len(events),
            'events': events
        })

    except Exception as e:
        logger.error(f"Error getting events: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/data/aggregated', methods=['GET', 'POST'])
def manage_aggregated_data():
    """Manage aggregated training data."""
    try:
        if request.method == 'GET':
            # Get aggregated data
            start_date = request.args.get('start_date')
            end_date = request.args.get('end_date')

            aggregated_data = storage.get_aggregated_data(
                start_date=start_date,
                end_date=end_date
            )

            return jsonify({
                'success': True,
                'data': aggregated_data
            })
        else:
            # Add data to aggregation queue
            data = request.get_json()
            observations = data.get('observations', [])

            storage.add_to_aggregation(observations)

            return jsonify({
                'success': True,
                'queued_count': storage.aggregation_count
            })

    except Exception as e:
        logger.error(f"Error managing aggregated data: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


# ============================================
# System Endpoints
# ============================================

@app.route('/api/system/status', methods=['GET'])
def get_system_status():
    """Get overall system status."""
    try:
        # Check all agents
        agents = storage.get_all_agents()

        healthy_count = sum(1 for agent in agents.values() if agent and agent.is_healthy())

        return jsonify({
            'success': True,
            'version': API_VERSION,
            'timestamp': datetime.now().isoformat(),
            'agents': {
                'total': len(agents),
                'healthy': healthy_count,
                'agents_list': list(agents.keys())
            },
            'storage': {
                'events_file': storage.events_file if storage.events_file else None,
                'aggregated_file': storage.aggregated_data.output_path if storage.aggregated_data else None
            }
        })

    except Exception as e:
        logger.error(f"Error getting system status: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/system/config', methods=['GET', 'POST'])
def manage_config():
    """Manage application configuration."""
    try:
        if request.method == 'GET':
            # Get current configuration
            config = create_default_config()

            return jsonify({
                'success': True,
                'config': {
                    'ml_framework': config.get('ml_framework'),
                    'output_path': config.get('output_path'),
                    'aggregation_threshold': config.get('aggregation_threshold'),
                    'agent_config': {
                        'agent': agent_config.__name__
                        for agent_config in [
                            MonitorConfig,
                            CollectorConfig,
                            AggregatorConfig,
                            TrainerConfig,
                            ProviderConfig
                        ]
                    }
                }
            })
        else:
            # Save new configuration
            data = request.get_json()
            path = data.get('path')

            config = create_default_config()
            config.update(data.get('settings', {}))
            save_config_to_file(config, path)

            return jsonify({
                'success': True,
                'message': 'Configuration saved successfully'
            })

    except Exception as e:
        logger.error(f"Error managing config: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


# ============================================
# CORS Setup
# ============================================

@app.after_request
def cors_headers_after_request(response):
    """Add CORS headers to all responses."""
    # CORS is configured globally, but add custom headers here if needed
    return response


# ============================================
# Error Handlers
# ============================================

@app.errorhandler(404)
def not_found(e):
    return jsonify({
        'success': False,
        'error': 'Endpoint not found'
    }), 404


@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({
        'success': False,
        'error': 'Method not allowed'
    }), 405


@app.errorhandler(500)
def internal_server_error(e):
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500


# ============================================
# Main Entry Point
# ============================================

def create_app(config_path=None):
    """Create and configure the application."""
    global storage

    app = Flask(__name__)
    CORS(app)

    # Initialize storage
    if config_path:
        storage = load_config_from_file(config_path)
    else:
        storage = DataStorage()

    # Initialize agents if storage loaded
    if storage and storage.agents_file:
        # Agents will be loaded from storage file
        pass

    return app


if __name__ == '__main__':
    storage = DataStorage()

    # Load any existing agents
    if storage.agents_file:
        storage.load(storage.agents_file)

    app.run(
        host='0.0.0.0',
        port=5000,
        debug=DEBUG,
        threaded=True
    )
