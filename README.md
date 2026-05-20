# 🤖 AutonomousAgent

A multi-agent AI workflow automation engine that orchestrates complex pipelines through coordinated specialized agents, DAG-based execution, and intelligent error recovery.

## Overview

AutonomousAgent is a production-ready framework for defining and executing multi-step AI workflows. It uses a **6-agent architecture** where specialized agents handle parsing, scheduling, coordination, state management, error recovery, and analytics — all coordinated through an event-driven orchestration layer.

## Architecture

```
┌─────────────────────────────────────────────────┐
│                   Orchestrator                    │
│  (coordinates all agents, manages lifecycle)      │
├──────────┬──────────┬──────────┬────────┬────────┤
│ Workflow │  Task    │  Agent   │ State  │ Error  │Analytics│
│ Parser   │Scheduler │Coordinat.│Manager │Recovery│ Engine  │
├──────────┴──────────┴──────────┴────────┴────────┤
│              Core Infrastructure                   │
│    (DAG Engine · Event Bus · Shared Memory · LLM)  │
└─────────────────────────────────────────────────┘
```

### Agents

| Agent | Responsibility |
|-------|---------------|
| **WorkflowParser** | Parses YAML workflow definitions into executable DAGs |
| **TaskScheduler** | Priority-based scheduling with dependency resolution |
| **AgentCoordinator** | Parallel task execution via sub-agent pools |
| **StateManager** | Checkpointing, rollback, and persistent state |
| **ErrorRecovery** | Retry with backoff, circuit breaker, fallbacks |
| **AnalyticsEngine** | Token tracking, bottleneck analysis, reporting |

## Installation

```bash
# Clone the repository
git clone https://github.com/your-org/autonomous-agent.git
cd autonomous-agent

# Install dependencies
pip install -r requirements.txt

# Or install in development mode
pip install -e ".[dev]"
```

## Quick Start

### 1. Define a Workflow (YAML)

```yaml
metadata:
  name: Research Pipeline
  version: "1.0.0"
  description: Automated research and summarization
steps:
  - id: gather_sources
    name: Gather Sources
    step_type: tool_call
    tool_name: web_search

  - id: summarize
    name: Summarize Findings
    step_type: llm_call
    prompt: "Summarize the following sources: {{gather_sources.output}}"
    dependencies:
      - gather_sources

  - id: generate_report
    name: Generate Report
    step_type: llm_call
    prompt: "Write a report based on: {{summarize.output}}"
    dependencies:
      - summarize
```

### 2. Run via CLI

```bash
# Execute a workflow
python -m src.main run workflows/research_pipeline.yaml

# With variables
python -m src.main run workflows/research_pipeline.yaml --var topic="AI safety"

# Dry run (parse only)
python -m src.main run workflows/research_pipeline.yaml --dry-run

# Inspect a workflow
python -m src.main inspect <workflow-id>

# View execution history
python -m src.main history

# Show system stats
python -m src.main stats
```

### 3. Run Programmatically

```python
import asyncio
from src.orchestrator import Orchestrator

async def main():
    orch = Orchestrator(max_parallel=5)
    await orch.initialize()

    result = await orch.run_workflow(
        workflow_path="workflows/research_pipeline.yaml",
        variables={"topic": "AI safety"},
    )

    print(f"Status: {result['status']}")
    print(f"Duration: {result['duration_seconds']:.2f}s")

    await orch.shutdown()

asyncio.run(main())
```

## Configuration

Configuration is loaded from environment variables (prefix `AA_`) or `.env` files:

```bash
cp .env.example .env
# Edit .env with your settings
```

Key settings:
- `AA_LLM_API_KEY` — LLM provider API key
- `AA_LLM_MODEL` — Default model (default: gpt-4)
- `AA_MAX_PARALLEL_STEPS` — Max concurrent steps (default: 5)
- `AA_LOG_LEVEL` — Logging level (default: INFO)

## Project Structure

```
autonomous-agent/
├── src/
│   ├── agents/           # 6 specialized agents
│   │   ├── base.py       # BaseAgent abstract class
│   │   ├── workflow_parser.py
│   │   ├── task_scheduler.py
│   │   ├── agent_coordinator.py
│   │   ├── state_manager.py
│   │   ├── error_recovery.py
│   │   └── analytics_engine.py
│   ├── core/             # Core infrastructure
│   │   ├── dag.py        # DAG execution engine
│   │   ├── events.py     # Event bus
│   │   ├── memory.py     # Shared memory store
│   │   └── llm.py        # LLM client
│   ├── models/           # Pydantic data models
│   │   ├── workflow.py
│   │   ├── task.py
│   │   ├── agent.py
│   │   └── metrics.py
│   ├── utils/            # Utilities
│   │   ├── logger.py
│   │   └── serialization.py
│   ├── config.py         # Configuration management
│   ├── orchestrator.py   # Main orchestrator
│   └── main.py           # CLI entry point
├── tests/                # Test suite
├── workflows/            # Example workflow definitions
├── docs/                 # Documentation
├── requirements.txt
├── setup.py
└── README.md
```

## Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ -v --tb=short
```

## Workflow YAML Reference

### Metadata
- `name` — Workflow display name
- `version` — Semantic version
- `description` — Description
- `author` — Creator
- `tags` — Categorization tags

### Step Types
- `llm_call` — LLM generation with prompt
- `tool_call` — External tool invocation
- `transform` — Data transformation
- `condition` — Conditional branching
- `aggregate` — Result aggregation
- `parallel` — Parallel execution group

### Retry Policy
```yaml
retry_policy:
  max_retries: 3
  base_delay: 1.0
  max_delay: 60.0
  backoff_multiplier: 2.0
```

## License

MIT License — see [LICENSE](LICENSE) for details.
