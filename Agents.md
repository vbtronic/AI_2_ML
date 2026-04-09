# AI2ML Agent Architecture

## Overview

AI2ML uses a five-stage agent pipeline to turn repeated AI traffic into a
cheaper delegated ML layer.

The runtime implemented in this repository is deliberately practical:

- one shared local runtime built in [main.py](file:///Users/viki/src/AI_2_ML/main.py)
- concrete agents implemented in [agents.py](file:///Users/viki/src/AI_2_ML/agents.py)
- persistence handled by [storage.py](file:///Users/viki/src/AI_2_ML/storage.py)
- HTTP API exposed by [server.py](file:///Users/viki/src/AI_2_ML/server.py)

## Agents

### MonitorAgent

Responsibility:

- generate or capture workload events
- represent repeated AI traffic as structured observations

Primary method:

- `monitor_behavior()`

### CollectorAgent

Responsibility:

- validate incoming events
- reject malformed or unsupported payloads
- persist accepted events to storage

Primary method:

- `submit_events()`

### AggregatorAgent

Responsibility:

- group raw events into time buckets
- compute repeat score and LLM pressure indicators
- produce ML-ready aggregate rows

Primary method:

- `aggregate_raw_data()`

### TrainerAgent

Responsibility:

- learn a lightweight delegation model from aggregate rows
- evaluate whether the model is deployable
- version the resulting model artifact

Primary methods:

- `select_model()`
- `train_model()`
- `evaluate_model()`

### ProviderAgent

Responsibility:

- activate the latest model
- serve routing predictions
- compare or archive model versions

Primary methods:

- `deploy_model_endpoint()`
- `predict()`
- `compare_models()`
- `archive_model()`

## Runtime Data Flow

The normal loop is:

1. `MonitorAgent` creates event records.
2. `CollectorAgent` validates and stores them.
3. `AggregatorAgent` converts stored events into aggregate rows.
4. `TrainerAgent` builds a delegation model.
5. `ProviderAgent` deploys that model for prediction.

High-level outcome:

`LLM traffic -> monitoring -> collection -> aggregation -> training -> deployment -> lower future LLM load`

## Event Schema

Collected events use this shape:

```json
{
  "id": "evt_1234abcd5678",
  "timestamp": "2026-04-01T12:00:00Z",
  "source": "monitor",
  "type": "classification",
  "behavior_type": "user_engagement",
  "user_id": "user_001",
  "payload": {
    "input_tokens": 92,
    "output_tokens": 17,
    "latency_ms": 240,
    "cache_hit": false,
    "confidence": 0.88,
    "resolution": "accepted"
  },
  "metadata": {
    "llm_used": true,
    "sampled": false,
    "duration_hours": 24,
    "observation_index": 1
  }
}
```

## Aggregate Schema

Aggregated rows are stored in `aggregated_data.csv` with fields such as:

- `run_id`
- `window`
- `window_start`
- `window_end`
- `source`
- `event_type`
- `event_count`
- `unique_users`
- `avg_input_tokens`
- `avg_output_tokens`
- `llm_usage_rate`
- `repeat_score`
- `suggested_tier`
- `created_at`

`repeat_score` is the key signal that estimates whether a workload is repetitive
enough to be delegated from the expensive LLM layer toward a smaller ML layer.

## Model Schema

Trained model records are stored in `model_versions.json` and include:

- `model_id`
- `model_name`
- `version`
- `framework`
- `status`
- `created_at`
- `trained_from_run_id`
- `rules`
- `metrics`

The current baseline trainer produces a lightweight heuristic model. It is still
useful because it closes the AI2ML loop end-to-end without requiring external ML
dependencies.

## API Surface

### Status And Runtime

- `GET /health`
- `GET /api/status`
- `GET /api/agents`

### Pipeline Control

- `POST /api/pipeline/monitor`
- `POST /api/pipeline/collect`
- `POST /api/pipeline/aggregate`
- `POST /api/pipeline/train`
- `POST /api/pipeline/deploy`
- `POST /api/pipeline/run`

### Data Access

- `GET /api/data/events`
- `GET /api/data/aggregates`

### Model Access

- `GET /api/models`
- `POST /api/models/predict`
- `POST /api/models/compare`

### Config

- `GET /api/system/config`
- `POST /api/system/config`

## Storage Files

- `agent_data.pkl` stores agent snapshots.
- `collected_events.json` stores accepted raw events.
- `aggregated_data.csv` stores aggregate rows for training.
- `model_versions.json` stores model versions and active deployment state.

## Runtime Notes

- The Flask server depends on `Flask` and `flask-cors` from [requirements.txt](file:///Users/viki/src/AI_2_ML/requirements.txt).
- The local demo path is `python3 main.py`.
- The deployed model predicts whether a request should stay on `llm` or be delegated to `ml`.

## License

AI2ML is licensed under the custom terms in [LICENSE](file:///Users/viki/src/AI_2_ML/LICENSE), not under pure MIT.

Commercial use is allowed, but attribution is required and standalone resale or false authorship is not allowed.
