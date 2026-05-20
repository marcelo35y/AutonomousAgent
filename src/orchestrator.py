"""Main orchestrator that coordinates all 6 agents for workflow execution.

The Orchestrator is the top-level controller that manages the full lifecycle
of workflow executions: parsing, scheduling, coordination, state management,
error recovery, and analytics.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from src.agents.analytics_engine import AnalyticsEngineAgent
from src.agents.agent_coordinator import AgentCoordinatorAgent
from src.agents.error_recovery import ErrorRecoveryAgent
from src.agents.state_manager import StateManagerAgent
from src.agents.task_scheduler import TaskSchedulerAgent
from src.agents.workflow_parser import WorkflowParserAgent
from src.core.dag import DAG
from src.core.events import Event, EventBus, EventType
from src.core.memory import SharedMemory
from src.models.task import Task, TaskPriority, TaskStatus
from src.models.workflow import WorkflowDefinition


class OrchestratorError(Exception):
    """Raised when orchestrator encounters an unrecoverable error."""
    pass


class Orchestrator:
    """Main orchestrator coordinating all agents for workflow execution.

    Manages the full lifecycle:
    1. Parse workflow YAML → WorkflowDefinition + DAG
    2. Create tasks from workflow steps
    3. Schedule tasks respecting dependencies and priorities
    4. Coordinate parallel task execution via sub-agents
    5. Track state with checkpointing for recovery
    6. Handle errors with retry, fallback, circuit breaker
    7. Collect metrics and generate analytics reports

    Attributes:
        event_bus: Shared event bus for inter-agent communication.
        memory: Shared memory store for data exchange.
        parser: WorkflowParser agent instance.
        scheduler: TaskScheduler agent instance.
        coordinator: AgentCoordinator agent instance.
        state_manager: StateManager agent instance.
        error_recovery: ErrorRecovery agent instance.
        analytics: AnalyticsEngine agent instance.
        _execution_history: History of workflow executions.
    """

    def __init__(
        self,
        max_parallel: int = 5,
        max_retries: int = 3,
        enable_checkpoints: bool = True,
    ) -> None:
        """Initialize the orchestrator and all sub-agents.

        Args:
            max_parallel: Maximum concurrent step executions.
            max_retries: Default retry count for failed tasks.
            enable_checkpoints: Whether to enable state checkpointing.
        """
        self.logger = logging.getLogger("orchestrator")
        self.max_parallel = max_parallel
        self.max_retries = max_retries
        self.enable_checkpoints = enable_checkpoints

        # Core infrastructure
        self.event_bus = EventBus()
        self.memory = SharedMemory()

        # Initialize all 6 agents
        self.parser = WorkflowParserAgent(self.event_bus, self.memory)
        self.scheduler = TaskSchedulerAgent(self.event_bus, self.memory)
        self.coordinator = AgentCoordinatorAgent(self.event_bus, self.memory)
        self.state_manager = StateManagerAgent(self.event_bus, self.memory)
        self.error_recovery = ErrorRecoveryAgent(self.event_bus, self.memory)
        self.analytics = AnalyticsEngineAgent(self.event_bus, self.memory)

        # Execution tracking
        self._execution_history: list[dict[str, Any]] = []
        self._active_workflows: dict[str, dict[str, Any]] = {}

    async def initialize(self) -> None:
        """Initialize all agents and prepare for workflow execution."""
        self.logger.info("Initializing orchestrator and all agents")
        agents = [
            self.parser,
            self.scheduler,
            self.coordinator,
            self.state_manager,
            self.error_recovery,
            self.analytics,
        ]
        for agent in agents:
            await agent.initialize()
            await agent.start()
        self.logger.info("All agents initialized and started")

    async def shutdown(self) -> None:
        """Gracefully shut down all agents."""
        self.logger.info("Shutting down orchestrator")
        agents = [
            self.analytics,
            self.error_recovery,
            self.state_manager,
            self.coordinator,
            self.scheduler,
            self.parser,
        ]
        for agent in agents:
            await agent.stop()
        self.logger.info("Orchestrator shut down complete")

    async def run_workflow(
        self,
        workflow_path: Optional[str] = None,
        yaml_content: Optional[str] = None,
        variables: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Execute a complete workflow from YAML definition.

        Args:
            workflow_path: Path to a YAML workflow file.
            yaml_content: Raw YAML content (alternative to file path).
            variables: Runtime variable overrides.

        Returns:
            Dictionary with execution results, metrics, and status.
        """
        start_time = time.time()

        # Step 1: Parse workflow
        self.logger.info("Parsing workflow")
        parse_result = await self.parser.execute({
            "file_path": workflow_path,
            "yaml_content": yaml_content,
            "validate": True,
        })

        if not parse_result.get("workflow_id"):
            raise OrchestratorError("Failed to parse workflow")

        workflow_id = parse_result["workflow_id"]
        dag = self.parser.get_dag(workflow_id)
        workflow = self.parser.get_parsed_workflow(workflow_id)

        if dag is None or workflow is None:
            raise OrchestratorError("Workflow parsing produced no DAG or definition")

        # Check validation errors
        validation_errors = parse_result.get("validation_errors", [])
        if validation_errors:
            self.logger.warning(f"Workflow validation warnings: {validation_errors}")

        # Track workflow
        self._active_workflows[workflow_id] = {
            "workflow_id": workflow_id,
            "name": workflow.metadata.name,
            "status": "running",
            "started_at": datetime.utcnow().isoformat(),
            "step_count": len(workflow.steps),
        }

        # Step 2: Initialize analytics tracking
        await self.analytics.execute({
            "action": "start_workflow",
            "workflow_id": workflow_id,
            "workflow_name": workflow.metadata.name,
            "steps_total": len(workflow.steps),
        })

        # Step 3: Create checkpoint if enabled
        if self.enable_checkpoints:
            await self.state_manager.execute({
                "action": "checkpoint",
                "workflow_id": workflow_id,
                "description": "Initial state before execution",
            })

        # Step 4: Execute workflow steps via DAG-driven scheduling
        try:
            results = await self._execute_dag(workflow, dag, workflow_id, variables or {})
        except Exception as e:
            self.logger.error(f"Workflow execution failed: {e}")
            results = {"success": False, "error": str(e), "completed_steps": 0, "failed_steps": 0}

        # Step 5: Finalize analytics
        status = "completed" if results.get("success", False) else "failed"
        duration = time.time() - start_time

        await self.analytics.execute({
            "action": "end_workflow",
            "workflow_id": workflow_id,
            "status": status,
        })

        # Update tracking
        self._active_workflows[workflow_id]["status"] = status
        self._active_workflows[workflow_id]["duration"] = duration

        # Build execution summary
        summary = await self.analytics.execute({
            "action": "get_summary",
            "workflow_id": workflow_id,
        })

        execution_record = {
            "workflow_id": workflow_id,
            "workflow_name": workflow.metadata.name,
            "status": status,
            "duration_seconds": duration,
            "step_count": len(workflow.steps),
            "results": results,
            "summary": summary,
        }
        self._execution_history.append(execution_record)

        return execution_record

    async def _execute_dag(
        self,
        workflow: WorkflowDefinition,
        dag: DAG,
        workflow_id: str,
        variables: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute workflow steps following DAG dependency order.

        Args:
            workflow: The parsed workflow definition.
            dag: The execution DAG.
            workflow_id: The workflow execution ID.
            variables: Runtime variables.

        Returns:
            Dictionary with execution results.
        """
        completed_steps: set[str] = set()
        failed_steps: set[str] = set()
        step_results: dict[str, Any] = {}
        total_steps = len(workflow.steps)

        layers = dag.get_execution_layers()
        self.logger.info(f"Workflow has {len(layers)} execution layers, {total_steps} steps")

        for layer_idx, layer in enumerate(layers):
            self.logger.info(f"Executing layer {layer_idx} with {len(layer)} steps")

            if len(layer) == 1:
                # Single step — execute directly
                step_id = layer[0]
                result = await self._execute_step(
                    workflow, step_id, workflow_id, step_results, variables
                )
                if result.get("success", False):
                    completed_steps.add(step_id)
                    step_results[step_id] = result
                else:
                    failed_steps.add(step_id)
                    if workflow.on_failure == "abort":
                        return {
                            "success": False,
                            "completed_steps": len(completed_steps),
                            "failed_steps": len(failed_steps),
                            "error": f"Step {step_id} failed, aborting workflow",
                        }
            else:
                # Parallel execution of independent steps
                tasks_data = []
                for step_id in layer:
                    step = workflow.get_step_by_id(step_id)
                    if step is None:
                        continue

                    input_data = self._build_step_input(
                        step, step_results, variables, workflow_id
                    )
                    tasks_data.append({
                        "task_id": step_id,
                        "task_type": step.step_type.value,
                        "step_id": step_id,
                        "workflow_id": workflow_id,
                        **input_data,
                    })

                coord_result = await self.coordinator.execute({
                    "tasks": tasks_data,
                    "max_parallel": self.max_parallel,
                })

                for result in coord_result.get("results", []):
                    task_id = result.get("task_id", "")
                    if result.get("success", False):
                        completed_steps.add(task_id)
                        step_results[task_id] = result
                    else:
                        failed_steps.add(task_id)

                if failed_steps and workflow.on_failure == "abort":
                    return {
                        "success": False,
                        "completed_steps": len(completed_steps),
                        "failed_steps": len(failed_steps),
                        "error": "Step failures in parallel layer, aborting",
                    }

        all_done = len(completed_steps) + len(failed_steps) >= total_steps
        return {
            "success": len(failed_steps) == 0 and all_done,
            "completed_steps": len(completed_steps),
            "failed_steps": len(failed_steps),
            "step_results": step_results,
        }

    async def _execute_step(
        self,
        workflow: WorkflowDefinition,
        step_id: str,
        workflow_id: str,
        step_results: dict[str, Any],
        variables: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute a single workflow step with error handling and retries.

        Args:
            workflow: The workflow definition.
            step_id: The step to execute.
            workflow_id: The workflow execution ID.
            step_results: Results from previously completed steps.
            variables: Runtime variables.

        Returns:
            Step execution result dictionary.
        """
        step = workflow.get_step_by_id(step_id)
        if step is None:
            return {"success": False, "error": f"Step {step_id} not found"}

        # Record step start in analytics
        await self.analytics.execute({
            "action": "record_step_start",
            "workflow_id": workflow_id,
            "step_id": step_id,
            "step_name": step.name,
            "step_type": step.step_type.value,
        })

        # Build input from dependencies
        input_data = self._build_step_input(step, step_results, variables, workflow_id)

        # Execute with retries
        max_attempts = step.retry_policy.max_retries + 1
        last_error = None

        for attempt in range(max_attempts):
            if attempt > 0:
                delay = step.retry_policy.base_delay * (
                    step.retry_policy.backoff_multiplier ** (attempt - 1)
                )
                delay = min(delay, step.retry_policy.max_delay)
                self.logger.info(f"Retrying step {step_id} (attempt {attempt + 1}) after {delay}s")
                await asyncio.sleep(delay)

                await self.event_bus.emit(
                    EventType.STEP_RETRYING, source="orchestrator",
                    data={"step_id": step_id, "attempt": attempt},
                )

            # Use coordinator for actual execution
            result = await self.coordinator.execute({
                "tasks": [{
                    "task_id": step_id,
                    "task_type": step.step_type.value,
                    **input_data,
                }],
                "max_parallel": 1,
            })

            task_results = result.get("results", [{}])
            task_result = task_results[0] if task_results else {}

            if task_result.get("success", False):
                # Record success
                await self.analytics.execute({
                    "action": "record_step_end",
                    "workflow_id": workflow_id,
                    "step_id": step_id,
                    "step_type": step.step_type.value,
                    "status": "completed",
                    "retry_count": attempt,
                })

                await self.event_bus.emit(
                    EventType.STEP_COMPLETED, source="orchestrator",
                    data={"step_id": step_id, "workflow_id": workflow_id},
                )

                return task_result

            last_error = task_result.get("error", "Unknown error")

            # Check with error recovery agent
            recovery = await self.error_recovery.execute({
                "action": "handle_error",
                "error": last_error,
                "error_type": task_result.get("error_type", "UnknownError"),
                "task_id": step_id,
                "task_type": step.step_type.value,
                "attempt": attempt,
            })

            if recovery.get("action") == "circuit_open":
                break

        # All retries exhausted
        await self.analytics.execute({
            "action": "record_step_end",
            "workflow_id": workflow_id,
            "step_id": step_id,
            "step_type": step.step_type.value,
            "status": "failed",
            "error_message": str(last_error),
            "retry_count": max_attempts - 1,
        })

        await self.event_bus.emit(
            EventType.STEP_FAILED, source="orchestrator",
            data={"step_id": step_id, "error": str(last_error)},
        )

        return {"success": False, "error": str(last_error), "task_id": step_id}

    def _build_step_input(
        self,
        step: Any,
        step_results: dict[str, Any],
        variables: dict[str, Any],
        workflow_id: str,
    ) -> dict[str, Any]:
        """Build input data for a step from dependencies and variables.

        Args:
            step: The workflow step.
            step_results: Results from completed steps.
            variables: Runtime variables.
            workflow_id: The workflow execution ID.

        Returns:
            Dictionary of input data for the step.
        """
        input_data: dict[str, Any] = {
            "step_id": step.id,
            "workflow_id": workflow_id,
            "step_type": step.step_type.value,
            "config": step.config,
            "variables": variables,
        }

        # Gather outputs from dependencies
        dep_outputs = {}
        for dep_id in step.dependencies:
            if dep_id in step_results:
                dep_outputs[dep_id] = step_results[dep_id].get("output", step_results[dep_id])

        input_data["dependency_outputs"] = dep_outputs

        if step.prompt:
            input_data["prompt"] = step.prompt
        if step.tool_name:
            input_data["tool_name"] = step.tool_name
        if step.transform_expression:
            input_data["transform_expression"] = step.transform_expression

        return input_data

    async def inspect_workflow(self, workflow_id: str) -> dict[str, Any]:
        """Inspect a workflow execution's current state.

        Args:
            workflow_id: The workflow to inspect.

        Returns:
            Dictionary with workflow state, checkpoints, and metrics.
        """
        state_result = await self.state_manager.execute({
            "action": "get",
            "workflow_id": workflow_id,
        })

        checkpoints = await self.state_manager.execute({
            "action": "list_checkpoints",
            "workflow_id": workflow_id,
        })

        metrics = await self.analytics.execute({
            "action": "get_metrics",
            "workflow_id": workflow_id,
        })

        workflow_info = self._active_workflows.get(workflow_id, {})

        return {
            "workflow_id": workflow_id,
            "info": workflow_info,
            "state": state_result,
            "checkpoints": checkpoints,
            "metrics": metrics,
        }

    def get_execution_history(self) -> list[dict[str, Any]]:
        """Get the history of all workflow executions.

        Returns:
            List of execution record dictionaries.
        """
        return self._execution_history

    def get_stats(self) -> dict[str, Any]:
        """Get aggregated orchestrator statistics.

        Returns:
            Dictionary with agent stats, execution counts, and system health.
        """
        agents = [
            self.parser, self.scheduler, self.coordinator,
            self.state_manager, self.error_recovery, self.analytics,
        ]

        agent_stats = {}
        for agent in agents:
            stats = agent.get_stats()
            agent_stats[agent.config.name] = stats

        total_executions = len(self._execution_history)
        successful = sum(
            1 for e in self._execution_history if e.get("status") == "completed"
        )

        return {
            "total_executions": total_executions,
            "successful_executions": successful,
            "failed_executions": total_executions - successful,
            "active_workflows": len(self._active_workflows),
            "agent_stats": agent_stats,
            "event_counts": self.event_bus.get_event_counts(),
        }
