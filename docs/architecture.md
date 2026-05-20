# Architecture Documentation

## System Overview

AutonomousAgent is a multi-agent workflow automation engine built on an event-driven architecture with DAG-based execution ordering.

## Core Components

### 1. DAG Engine (`src/core/dag.py`)

The Directed Acyclic Graph engine is the backbone of workflow execution ordering. It provides:
- Topological sorting for dependency resolution
- Cycle detection using Kahn's algorithm
- Critical path analysis for optimization
- Parallel execution layer grouping
- Validation of graph integrity

### 2. Event Bus (`src/core/events.py`)

A publish-subscribe event system enabling loose coupling between agents:
- Typed events (workflow lifecycle, task lifecycle, agent lifecycle)
- Async handler support with error isolation
- Event history for debugging and replay
- Wildcard subscriptions

### 3. Shared Memory (`src/core/memory.py`)

Thread-safe key-value store for inter-agent data exchange:
- Namespaced storage
- Version tracking per key
- TTL-based expiration
- Change notification subscriptions
- Snapshot support for checkpointing

### 4. LLM Client (`src/core/llm.py`)

Abstraction layer for LLM API interactions:
- Rate limiting via token bucket algorithm
- Automatic retries with exponential backoff
- Token usage tracking and statistics
- Pluggable model configuration

## Agent Architecture

All agents inherit from `BaseAgent` which provides:
- Lifecycle management (initialize, start, stop)
- Event publishing
- Shared memory access
- Task execution wrapper with timeout and error handling
- Health monitoring via heartbeats
- Performance statistics

### WorkflowParserAgent
Reads YAML definitions, validates structure, resolves variables, and builds execution DAGs. Caches parsed workflows and DAGs for reuse.

### TaskSchedulerAgent
Manages task execution ordering using a priority queue. Respects dependency constraints and concurrency limits. Transitions tasks through lifecycle states.

### AgentCoordinatorAgent
Handles parallel task execution via sub-agent pools. Uses semaphores for concurrency control and collects results from completed tasks.

### StateManagerAgent
Provides transactional state management with:
- Checkpoint creation at critical points
- State rollback to any checkpoint
- Export/import for debugging
- Configurable checkpoint limits

### ErrorRecoveryAgent
Implements multiple recovery strategies:
- Exponential backoff with jitter
- Circuit breaker pattern (closed → open → half-open)
- Fallback handler registration
- Error classification and routing

### AnalyticsEngineAgent
Tracks and analyzes execution metrics:
- Per-step timing and success rates
- Token consumption and cost estimation
- Bottleneck identification
- Optimization recommendations

## Execution Flow

1. **Parse**: WorkflowParser loads YAML, validates, builds DAG
2. **Plan**: Orchestrator analyzes DAG layers for execution order
3. **Execute**: For each layer:
   - Single steps execute directly
   - Parallel steps delegate to AgentCoordinator
   - Each step records analytics via AnalyticsEngine
4. **Recover**: Failed steps trigger ErrorRecovery (retry/fallback)
5. **Checkpoint**: StateManager saves state between layers
6. **Report**: AnalyticsEngine generates final metrics

## Data Flow

```
YAML File → WorkflowParser → WorkflowDefinition → DAG
                                                       ↓
                                              Orchestrator._execute_dag()
                                                       ↓
                                        ┌──────────────┼──────────────┐
                                        ↓              ↓              ↓
                                   Layer 0        Layer 1        Layer 2
                                   (roots)        (middle)       (leaves)
                                        ↓              ↓              ↓
                                  AgentCoordinator  AgentCoordinator
                                        ↓              ↓
                                  ErrorRecovery    ErrorRecovery
                                        ↓              ↓
                                  AnalyticsEngine  AnalyticsEngine
                                        ↓              ↓
                                        └──────────────┘
                                                 ↓
                                          Final Results
```
