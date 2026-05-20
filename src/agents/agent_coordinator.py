"""AgentCoordinator for spawning and managing sub-agent execution.

This agent handles the parallel execution of tasks by coordinating multiple
sub-agents. It manages agent pools, load balancing, task delegation, and
collects results from completed sub-agents.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, Coroutine, Optional

from src.agents.base import BaseAgent
from src.core.events import EventBus, EventType
from src.core.memory import SharedMemory
from src.models.agent import AgentConfig, AgentState, AgentType
from src.models.task import Task, TaskStatus


class SubAgent:
    """A lightweight sub-agent wrapper for executing individual tasks.

    Attributes:
        id: Unique sub-agent identifier.
        name: Display name.
        task_handler: Async callable that performs the actual task work.
        state: Current operational state.
    """

    def __init__(self, agent_id: str, name: str,
                 task_handler: Callable[[dict[str, Any]], Coroutine[Any, Any, dict[str, Any]]]) -> None:
        """Initialize a sub-agent.

        Args:
            agent_id: Unique identifier for this sub-agent.
            name: Display name for logging.
            task_handler: Async callable to execute tasks.
        """
        self.id = agent_id
        self.name = name
        self.task_handler = task_handler
        self.state = "idle"
        self.current_task: Optional[str] = None
        self.tasks_completed: int = 0
        self.start_time: float = time.time()

    async def execute_task(self, task_data: dict[str, Any]) -> dict[str, Any]:
        """Execute a task using the configured handler.

        Args:
            task_data: Input data for the task.

        Returns:
            Dictionary containing the task result.
        """
        self.state = "busy"
        self.current_task = task_data.get("task_id", "unknown")
        try:
            result = await self.task_handler(task_data)
            self.tasks_completed += 1
            return result
        finally:
            self.state = "idle"
            self.current_task = None


class AgentCoordinatorAgent(BaseAgent):
    """Agent that coordinates parallel task execution across sub-agents.

    Manages a pool of sub-agents, distributes tasks based on availability,
    handles concurrent execution with proper synchronization, and collects
    results as tasks complete.

    Attributes:
        _sub_agents: Pool of available sub-agents.
        _active_futures: Map of task IDs to their asyncio futures.
        _results_cache: Cache of completed task results.
        _task_handlers: Registry of task type to handler functions.
    """

    def __init__(self, event_bus: EventBus, memory: SharedMemory) -> None:
        """Initialize the AgentCoordinator.

        Args:
            event_bus: Shared event bus for coordination events.
            memory: Shared memory for result storage.
        """
        config = AgentConfig(
            agent_type=AgentType.AGENT_COORDINATOR,
            name="AgentCoordinator",
            description="Spawns and coordinates sub-agents for parallel task execution",
            max_concurrent_tasks=20,
        )
        super().__init__(config, event_bus, memory)
        self._sub_agents: dict[str, SubAgent] = {}
        self._active_futures: dict[str, asyncio.Task] = {}
        self._results_cache: dict[str, dict[str, Any]] = {}
        self._task_handlers: dict[str, Callable] = {}
        self._execution_log: list[dict[str, Any]] = []
        self._semaphore: asyncio.Semaphore = asyncio.Semaphore(10)

    async def execute(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Coordinate execution of a batch of tasks.

        Args:
            input_data: Must contain 'tasks' (list of task dicts), optionally
                'max_parallel' (int) and 'handlers' (dict of type->handler).

        Returns:
            Dictionary with 'results' (list), 'completed' (int), 'failed' (int).
        """
        tasks_data = input_data.get("tasks", [])
        max_parallel = input_data.get("max_parallel", 10)
        self._semaphore = asyncio.Semaphore(max_parallel)

        # Register any provided handlers
        handlers = input_data.get("handlers", {})
        self._task_handlers.update(handlers)

        # Spawn sub-agents for tasks
        execution_tasks = []
        for task_data in tasks_data:
            task_id = task_data.get("task_id", str(len(execution_tasks)))
            coro = self._execute_with_coordination(task_data)
            execution_tasks.append((task_id, coro))

        # Execute all tasks concurrently with semaphore limiting
        results = []
        completed = 0
        failed = 0

        async_tasks = []
        for task_id, coro in execution_tasks:
            at = asyncio.create_task(self._run_subtask(task_id, coro))
            async_tasks.append(at)

        # Wait for all tasks to complete
        done, _ = await asyncio.wait(async_tasks, return_when=asyncio.ALL_COMPLETED)

        for task in done:
            try:
                result = task.result()
                results.append(result)
                if result.get("success", False):
                    completed += 1
                else:
                    failed += 1
            except Exception as e:
                results.append({"success": False, "error": str(e)})
                failed += 1

        # Store results in shared memory
        await self.memory.set(
            "coordination_results",
            {"completed": completed, "failed": failed, "total": len(tasks_data)},
            namespace="coordinator",
        )

        return {
            "results": results,
            "completed": completed,
            "failed": failed,
            "total": len(tasks_data),
            "_tokens_consumed": 0,
        }

    async def _run_subtask(self, task_id: str, coro: Coroutine) -> dict[str, Any]:
        """Run a subtask with semaphore-controlled concurrency.

        Args:
            task_id: The task identifier.
            coro: The coroutine to execute.

        Returns:
            Task execution result dictionary.
        """
        async with self._semaphore:
            start = time.time()
            try:
                result = await coro
                duration = time.time() - start

                self._execution_log.append({
                    "task_id": task_id,
                    "success": True,
                    "duration": duration,
                    "timestamp": start,
                })
                return result
            except Exception as e:
                duration = time.time() - start
                self._execution_log.append({
                    "task_id": task_id,
                    "success": False,
                    "error": str(e),
                    "duration": duration,
                    "timestamp": start,
                })
                return {"success": False, "task_id": task_id, "error": str(e)}

    async def _execute_with_coordination(self, task_data: dict[str, Any]) -> dict[str, Any]:
        """Execute a single task with coordination tracking.

        Args:
            task_data: Task input data including task_id and task-specific params.

        Returns:
            Dictionary with task execution results.
        """
        task_id = task_data.get("task_id", "unknown")
        task_type = task_data.get("task_type", "default")

        # Find or create a sub-agent for this task type
        handler = self._task_handlers.get(task_type, self._default_handler)
        sub_agent = SubAgent(
            agent_id=f"sub-{task_id}",
            name=f"SubAgent-{task_id}",
            task_handler=handler,
        )

        self._sub_agents[sub_agent.id] = sub_agent

        await self.publish_event(EventType.AGENT_SPAWNED, {
            "sub_agent_id": sub_agent.id,
            "task_id": task_id,
            "task_type": task_type,
        })

        try:
            result = await sub_agent.execute_task(task_data)
            result["task_id"] = task_id
            result["sub_agent_id"] = sub_agent.id
            return result
        except Exception as e:
            return {"success": False, "task_id": task_id, "error": str(e)}

    async def _default_handler(self, task_data: dict[str, Any]) -> dict[str, Any]:
        """Default task handler that simulates task execution.

        Args:
            task_data: Task input data.

        Returns:
            Simulated task result.
        """
        await asyncio.sleep(0.01)  # Simulate work
        return {
            "success": True,
            "output": f"Processed task: {task_data.get('task_id', 'unknown')}",
        }

    def get_coordination_stats(self) -> dict[str, Any]:
        """Get coordination performance statistics.

        Returns:
            Dictionary with sub-agent counts, execution log, and timing stats.
        """
        total_executions = len(self._execution_log)
        successful = sum(1 for e in self._execution_log if e.get("success"))
        avg_duration = 0.0
        if total_executions > 0:
            avg_duration = sum(e["duration"] for e in self._execution_log) / total_executions

        return {
            "total_sub_agents_spawned": len(self._sub_agents),
            "total_executions": total_executions,
            "successful": successful,
            "failed": total_executions - successful,
            "average_duration": avg_duration,
        }

    def register_handler(self, task_type: str, handler: Callable) -> None:
        """Register a custom task handler for a specific task type.

        Args:
            task_type: The task type string to handle.
            handler: Async callable that processes tasks of this type.
        """
        self._task_handlers[task_type] = handler

    def get_sub_agent_states(self) -> list[dict[str, Any]]:
        """Get the current state of all sub-agents.

        Returns:
            List of dictionaries with sub-agent state information.
        """
        return [
            {
                "id": sa.id,
                "name": sa.name,
                "state": sa.state,
                "current_task": sa.current_task,
                "tasks_completed": sa.tasks_completed,
            }
            for sa in self._sub_agents.values()
        ]
