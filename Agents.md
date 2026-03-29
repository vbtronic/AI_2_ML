# AI Agent System Architecture

## Overview

This document describes the architecture and behavior of AI agents in the AI-to-ML retraining system.

## Core Agents

### 1. Monitor Agent (`MonitorAgent`)

**Responsibility**: Monitors specified behavior continuously and collects data in real-time.

**Entry Point**:
- `POST /agents/monitor/execute` - Execute monitoring for a specific behavior and time range
- `GET /agents/monitor/status/{agent_id}` - Get current monitoring status
- `GET /agents/monitor/history/{agent_id}` - Get monitoring history

**Methods**:
- `monitor_behavior()` - Observes and records user/product behavior
- `collect_event()` - Captures individual behavioral events
- `aggregate_data()` - Periodically aggregates collected data (default: every 24 hours)

**Communication**: Uses POST requests to send events to the central `DataCollector` API

---

### 2. Data Collector Agent (`DataCollectorAgent`)

**Responsibility**: Receives, validates, and stores behavioral data from other agents.

**Entry Point**:
- `POST /agents/collector/submit` - Submit data from any agent
- `GET /agents/collector/query?filters=...` - Query collected data
- `GET /agents/collector/stats` - Get collection statistics

**Methods**:
- `validate_data()` - Ensures data meets required schema before storage
- `store_event()` - Persists validated data to storage
- `get_statistics()` - Returns metadata about collected data

**Communication**:
- Receives POST requests from agents with behavioral events
- Can call `DataAggregator` API when data is ready for processing

---

### 3. Data Aggregator Agent (`DataAggregatorAgent`)

**Responsibility**: Periodically aggregates raw events into structured training data suitable for ML models.

**Entry Point**:
- `POST /agents/aggregator/execute` - Execute aggregation with parameters
- `GET /agents/aggregator/history` - Get past aggregations
- `POST /agents/aggregator/webhook` - Receive aggregated datasets (webhook callback)

**Methods**:
- `aggregate_raw_data()` - Combines individual events into time-windowed features
- `feature_engineer()` - Creates ML-ready features from raw data
- `export_dataset()` - Exports aggregated data in ML framework format (CSV/Parquet)

**Communication**: Uses POST requests to:
- Trigger retraining in `ModelTrainer` API
- Send aggregated data to ML framework via `/agents/{agent_name}/call`

---

### 4. Model Trainer Agent (`ModelTrainerAgent`)

**Responsibility**: Retrains ML models using aggregated data and deploys new models.

**Entry Point**:
- `POST /agents/trainer/train` - Start training session with configuration
- `GET /agents/trainer/status/{session_id}` - Check training progress
- `POST /agents/trainer/webhook` - Receive webhook notification when training complete

**Methods**:
- `preprocess_data()` - Applies feature transformations for ML framework
- `select_model()` - Chooses appropriate ML algorithm based on task
- `train_model()` - Executes training via connected ML framework
- `evaluate_model()` - Validates model performance against thresholds
- `deploy_model()` - Deploys trained model to model registry and API

**Communication**:
- Uses API calls to external ML frameworks (Nutrichat, OptimalLang, etc.)
- Calls `ModelProvider` API to access and use deployed models

---

### 5. Model Provider Agent (`ModelProviderAgent`)

**Responsibility**: Manages model lifecycle - retrieval, execution, and versioning.

**Entry Point**:
- `GET /agents/provider/get_model/{model_id}` - Get specific model
- `POST /agents/provider/predict` - Get predictions from model
- `POST /agents/provider/compare` - Compare multiple model versions
- `POST /agents/provider/webhook` - Receive model update notifications

**Methods**:
- `register_model()` - Registers new model with version metadata
- `deploy_model_endpoint()` - Creates API endpoint for model access
- `predict()` - Executes model on input data
- `compare_models()` - Compares multiple model versions and selects best
- `archive_model()` - Archives old model versions

**Communication**:
- Receives requests from `ModelTrainer` to deploy new models
- Returns predictions to requesting agents via API responses

---

## Agent Communication Protocol

### How Agents Communicate

The system uses an **adaptive communication pattern**:

1. **Automatic Pattern Detection**: The central orchestrator analyzes agent capabilities and automatically determines the most efficient communication method:
   - `POST /api/agents/{agent_name}/trigger` - For synchronous trigger-based calls
   - `webhook` - For async notifications (training complete, data ready)
   - Direct API calls - For critical, time-sensitive operations

2. **Communication Methods**:

   ```python
   # Method 1: Agent-to-Agent API Call
   async def call_agent(agent_name: str, parameters: dict):
       """Call another agent via the unified agent API"""
       url = f"{BASE_URL}/agents/{agent_name}/call"
       response = requests.post(url, json=parameters)
       return response.json()

   # Method 2: Trigger-based
   async def trigger_agent(agent_name: str, parameters: dict):
       """Trigger an agent and wait for completion"""
       response = requests.post(
           f"{BASE_URL}/agents/{agent_name}/trigger",
           json=parameters
       )
       # Wait for completion
       while not response.completed:
           await asyncio.sleep(1)
       return response.result

   # Method 3: Webhook (fire-and-forget)
   async def send_webhook(agent_name: str, data: dict):
       """Send data via webhook for async processing"""
       requests.post(
           f"{BASE_URL}/agents/{agent_name}/webhook",
           json=data
       )
   ```

3. **Data Flow**:
   - Monitor → Collector (POST events)
   - Collector → Aggregator (POST aggregated data when threshold reached)
   - Aggregator → Trainer (POST training job)
   - Trainer → Provider (POST deploy request)
   - Provider → Monitor/Collector (webhook notifications)

---

## Agent Initialization

Each agent is initialized through the `AgentConfig` class with parameters:

```python
from agents.monitor_agent import MonitorAgent
from agents.collector_agent import DataCollectorAgent
from agents.aggregator_agent import DataAggregatorAgent
from agents.trainer_agent import ModelTrainerAgent
from agents.provider_agent import ModelProviderAgent

config = AgentConfig(
    api_key="your-api-key",
    base_url="http://localhost:5000",
    ml_framework="nutrichat",  # or "optimal_lang"
    retraining_schedule="0 3 * * *"  # Cron expression
)

# Initialize agents
monitor_agent = MonitorAgent(config)
collector_agent = DataCollectorAgent(config)
aggregator_agent = DataAggregatorAgent(config)
trainer_agent = ModelTrainerAgent(config)
provider_agent = ModelProviderAgent(config)
```

---

## Agent Lifecycle

### 1. Initialization
- Agent receives configuration from `AgentConfig`
- Establishes connection to central API server
- Validates required dependencies

### 2. Execution
- Agent runs its primary method (`monitor_behavior`, `collect_event`, etc.)
- Uses adaptive communication to interact with other agents
- Logs all operations to `AgentLogger`

### 3. Completion
- Agent sends result to central API
- Emits completion events to event bus
- Releases resources

---

## Data Storage

### agent_data.pkl
Stores agent state and execution history.

### collected_events.json
Individual behavioral events collected by agents.

### aggregated_data.csv
Processed training data ready for ML models.

### model_versions.json
History of trained model versions with performance metrics.

---

## Usage Examples

### Start Monitoring Agent

```python
from agents.monitor_agent import MonitorAgent

monitor_agent = MonitorAgent(config)

# Start monitoring user engagement behavior
result = monitor_agent.monitor_behavior(
    behavior_type="user_engagement",
    duration_hours=24,
    user_ids=["user_123", "user_456"]
)
```

### Collect Events from Agent

```python
# Submit behavioral events to the collector
result = collector_agent.submit_events(
    user_id="user_123",
    events=[
        {"type": "click", "timestamp": "2024-01-01T10:00:00Z", "feature": "button_a"},
        {"type": "purchase", "timestamp": "2024-01-01T10:05:00Z", "amount": 50}
    ]
)
```

### Run Full Retraining Pipeline

```python
# Execute full pipeline automatically
from main import run_full_pipeline

result = run_full_pipeline(
    behavior_type="user_engagement",
    time_window_days=7,
    ml_framework="nutrichat"
)
```

---

## Configuration Options

### Global Configuration

```python
config = AgentConfig(
    api_key="your-api-key",
    base_url="http://localhost:5000",
    ml_framework="nutrichat",  # Options: "nutrichat", "optimal_lang"
    data_retention_days=30,
    auto_retrain=True,
    retraining_schedule="0 3 * * *"  # Daily at 3am
)
```

### Agent-Specific Configuration

- **MonitorAgent**: `behavior_types`, `sampling_rate`, `thresholds`
- **CollectorAgent**: `max_events`, `validation_rules`, `storage_path`
- **DataAggregatorAgent**: `aggregation_window`, `feature_types`, `export_format`
- **ModelTrainerAgent**: `models`, `thresholds`, `hyperparameters`
- **ModelProviderAgent**: `max_versions`, `prediction_batch_size`, `endpoint_url`

---

## Error Handling

The system implements comprehensive error handling:

1. **Retry Logic**: Exponential backoff for API failures
2. **Fallback Models**: Automatic fallback to previous working model
3. **Graceful Degradation**: Continue with limited functionality on errors
4. **Logging**: All errors logged to `AgentLogger` with full context

---

## License

This software is licensed under the MIT License. See LICENSE.md for details.

**Important**: This software cannot be resold or sold directly.
