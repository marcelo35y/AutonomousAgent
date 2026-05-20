"""Base agent abstract class providing the foundation for all agents.

This module defines the BaseAgent ABC that all specialized agents inherit from.
It provides common functionality including lifecycle management, event publishing,
shared memory access, logging, health checks, and task execution wrappers.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Optional

from src.core.events import Event, EventBus, EventType
from src.core.memory import SharedMemory
from src.models.agent import AgentConfig, AgentState, AgentType


class BaseAgent(ABC):
    """Abstract base class for all agents in the AutonomousAgent system.

    Provides common infrastructure including:
    - Lifecycle management (initialize, start, stop)
    - Event publishing and subscription
    - Shared memory access
    - Structured logging with agent context
    - Health monitoring and heartbeat
    - Task execution wrapper with error handling and metrics

    Subclasses must implement the `execute` method with their specific logic.

    Attributes:
        config: Agent configuration parameters.
        state: Runtime state tracking.
        event_bus: Shared event bus for publishing events.
        memory: Shared memory store for inter-agent communication.
        logger: Logger instance with agent context.
    """

    def __init__(
        self,
        config: AgentConfig,
        event_bus: EventBus,
        memory: SharedMemory,
    ) -> None:
        """Initialize the base agent.

        Args:
            config: Configuration for this agent instance.
            event_bus: Shared event bus for inter-agent communication.
            memory: Shared memory store for data exchange.
        """
        self.config = config
        self.event_bus = event_bus
        self.memory = memory
        self.state = AgentState(
            agent_type=config.agent_type,
            name=config.name,
        )
        self.logger = logging.getLogger(f"agent.{config.name}")
        self._running = False
        self._task_queue: asyncio.Queue = asyncio.Queue()
        self._active_tasks: dict[str, asyncio.Task] = {}

    @property
    def agent_id(self) -> str:
        """Get the unique agent instance identifier.

        Returns:
            The agent's unique ID string.
        """
        return self.state.agent_id

    @property
    def is_running(self) -> bool:
        """Check if the agent is currently running.

        Returns:
            True if the agent has been started and not yet stopped.
        """
        return self._running

    async def initialize(self) -> None:
        """Initialize the agent and prepare for operation.

        Called once before the agent starts processing tasks. Subclasses
        should override this to perform setup operations.
        """
        self.logger.info(f"Initializing agent: {self.config.name} ({self.config.agent_type.value})")
        await self.event_bus.emit(
            EventType.AGENT_SPAWNED,
            source=self.agent_id,
            data={"agent_type": self.config.agent_type.value, "name": self.config.name},
        )

    async def start(self) -> None:
        """Start the agent's main processing loop."""
        self._running = True
        self.state.status = "running"
        self.logger.info(f"Agent {self.config.name} started")

    async def stop(self) -> None:
        """Stop the agent and cancel any active tasks."""
        self._running = False
        self.state.status = "stopping"
        for task_id, task in self._active_tasks.items():
            task.cancel()
        self._active_tasks.clear()
        self.state.status = "stopped"
        self.logger.info(f"Agent {self.config.name} stopped")

    @abstractmethod
    async def execute(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Execute the agent's primary operation.

        This method must be implemented by each specialized agent to define
        its specific behavior.

        Args:
            input_data: Input parameters for the agent's operation.

        Returns:
            Dictionary containing the agent's output/results.
        """
        ...

    async def run_task(self, task_id: str, input_data: dict[str, Any]) -> dict[str, Any]:
        """Execute a task with full lifecycle management.

        Wraps the execute method with error handling, metrics collection,
        event publishing, and state updates.

        Args:
            task_id: Unique identifier for this task execution.
            input_data: Input parameters for the task.

        Returns:
            Dictionary containing task results.
        """
        start_time = time.time()
        self.state.tasks_running += 1
        self.state.status = "busy"

        try:
            self.logger.info(f"Starting task {task_id}")
            result = await asyncio.wait_for(
                self.execute(input_data),
                timeout=self.config.timeout,
            )

            duration = time.time() - start_time
            tokens = result.get("_tokens_consumed", 0)
            self.state.record_completion(duration, tokens)

            self.logger.info(f"Task {task_id} completed in {duration:.2f}s")
            return {"success": True, "result": result, "duration": duration}

        except asyncio.TimeoutError:
            self.state.record_failure()
            self.logger.error(f"Task {task_id} timed out after {self.config.timeout}s")
            return {"success": False, "error": "Task timed out", "duration": time.time() - start_time}

        except Exception as e:
            self.state.record_failure()
            self.logger.error(f"Task {task_id} failed: {type(e).__name__}: {e}")
            return {"success": False, "error": str(e), "error_type": type(e).__name__, "duration": time.time() - start_time}

        finally:
            self.state.tasks_running -= 1
            if self.state.tasks_running == 0:
                self.state.status = "idle"
            await self.event_bus.emit(
                EventType.METRICS_UPDATED,
                source=self.agent_id,
                data={"tasks_completed": self.state.tasks_completed, "tasks_failed": self.state.tasks_failed},
            )

    async def publish_event(self, event_type: EventType, data: Optional[dict[str, Any]] = None) -> int:
        """Publish an event from this agent.

        Args:
            event_type: The type of event to publish.
            data: Optional event payload.

        Returns:
            Number of handlers notified.
        """
        return await self.event_bus.emit(event_type, source=self.agent_id, data=data or {})

    def is_healthy(self) -> bool:
        """Check if the agent is in a healthy state.

        Returns:
            True if the agent is running and has a recent heartbeat.
        """
        return self._running and self.state.is_healthy()

    def get_stats(self) -> dict[str, Any]:
        """Get agent performance statistics.

        Returns:
            Dictionary with task counts, error rate, and token usage.
        """
        return {
            "agent_id": self.agent_id,
            "name": self.config.name,
            "type": self.config.agent_type.value,
            "status": self.state.status,
            "tasks_completed": self.state.tasks_completed,
            "tasks_failed": self.state.tasks_failed,
            "error_rate": self.state.error_rate,
            "average_task_duration": self.state.average_task_duration,
            "total_tokens_consumed": self.state.total_tokens_consumed,
        }
