"""TaskScheduler agent for priority-based task scheduling with dependency resolution.

This agent manages the execution order of tasks by maintaining a priority queue,
respecting dependency constraints, and coordinating with the DAG to determine
which tasks are ready for execution.
"""
from __future__ import annotations

import asyncio
import heapq
import time
from collections import defaultdict
from typing import Any, Optional

from src.agents.base import BaseAgent
from src.core.dag import DAG
from src.core.events import EventBus, EventType
from src.core.memory import SharedMemory
from src.models.agent import AgentConfig, AgentType
from src.models.task import Task, TaskPriority, TaskStatus


class TaskSchedulerAgent(BaseAgent):
    """Agent that schedules tasks based on priority and dependency constraints.

    Maintains a priority queue of ready tasks and coordinates with the DAG
    to determine when tasks become ready as their dependencies complete.

    Attributes:
        _task_queue: Min-heap priority queue of ready tasks.
        _all_tasks: Registry of all tasks by ID.
        _dag: The execution DAG for dependency tracking.
        _completed_tasks: Set of completed task IDs.
        _running_tasks: Set of currently running task IDs.
        _max_concurrent: Maximum tasks that can run simultaneously.
    """

    def __init__(self, event_bus: EventBus, memory: SharedMemory) -> None:
        """Initialize the TaskScheduler agent.

        Args:
            event_bus: Shared event bus for publishing scheduling events.
            memory: Shared memory for task state coordination.
        """
        config = AgentConfig(
            agent_type=AgentType.TASK_SCHEDULER,
            name="TaskScheduler",
            description="Priority-based task scheduling with dependency resolution",
            max_concurrent_tasks=1,
        )
        super().__init__(config, event_bus, memory)
        self._task_queue: list[tuple[int, int, str]] = []  # (priority, seq, task_id)
        self._all_tasks: dict[str, Task] = {}
        self._dag: Optional[DAG] = None
        self._completed_tasks: set[str] = set()
        self._running_tasks: set[str] = set()
        self._max_concurrent: int = 10
        self._sequence_counter: int = 0
        self._schedule_history: list[dict[str, Any]] = []

    async def execute(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Schedule tasks and return the next batch ready for execution.

        Args:
            input_data: Must contain 'tasks' (list of Task dicts) and optionally
                'dag' (DAG object), 'max_concurrent' (int), 'completed' (set).

        Returns:
            Dictionary with 'ready_tasks' (list), 'pending_count' (int),
            'running_count' (int), 'completed_count' (int).
        """
        tasks_data = input_data.get("tasks", [])
        self._max_concurrent = input_data.get("max_concurrent", 10)
        self._dag = input_data.get("dag")
        new_completed = input_data.get("completed", set())

        # Update completed tasks
        self._completed_tasks.update(new_completed)

        # Process new tasks
        for task_data in tasks_data:
            if isinstance(task_data, dict):
                task = Task.model_validate(task_data)
            else:
                task = task_data
            if task.id not in self._all_tasks:
                self._add_task(task)

        # Mark completed tasks in registry
        for task_id in new_completed:
            if task_id in self._all_tasks:
                self._all_tasks[task_id].status = TaskStatus.COMPLETED
                self._running_tasks.discard(task_id)

        # Find newly ready tasks
        ready = self._get_ready_tasks()

        # Schedule ready tasks up to concurrency limit
        available_slots = self._max_concurrent - len(self._running_tasks)
        to_schedule = ready[:max(0, available_slots)]

        scheduled_tasks = []
        for task_id in to_schedule:
            task = self._all_tasks[task_id]
            task.mark_scheduled()
            self._running_tasks.add(task_id)
            scheduled_tasks.append(task.model_dump())

            await self.publish_event(EventType.TASK_SCHEDULED, {
                "task_id": task.id,
                "task_name": task.name,
                "priority": task.priority.value,
            })

        return {
            "ready_tasks": scheduled_tasks,
            "pending_count": len(self._task_queue),
            "running_count": len(self._running_tasks),
            "completed_count": len(self._completed_tasks),
            "total_tasks": len(self._all_tasks),
            "_tokens_consumed": 0,
        }

    def _add_task(self, task: Task) -> None:
        """Add a task to the scheduler's internal registry and queue.

        Args:
            task: The task to add.
        """
        self._all_tasks[task.id] = task
        self._sequence_counter += 1

        # Check if task is immediately ready (no dependencies)
        if self._is_ready(task):
            heapq.heappush(
                self._task_queue,
                (task.priority.value, self._sequence_counter, task.id),
            )
            task.status = TaskStatus.SCHEDULED

        self._schedule_history.append({
            "action": "add",
            "task_id": task.id,
            "priority": task.priority.value,
            "timestamp": time.time(),
        })

    def _is_ready(self, task: Task) -> bool:
        """Check if a task's dependencies are all satisfied.

        Args:
            task: The task to check readiness for.

        Returns:
            True if all dependencies are completed.
        """
        if not task.dependencies:
            return True
        return all(dep_id in self._completed_tasks for dep_id in task.dependencies)

    def _get_ready_tasks(self) -> list[str]:
        """Extract ready tasks from the priority queue and check for newly ready tasks.

        Returns:
            List of task IDs that are ready to execute, in priority order.
        """
        # Check for tasks that became ready due to dependency completion
        for task_id, task in self._all_tasks.items():
            if task.status == TaskStatus.PENDING and self._is_ready(task):
                self._sequence_counter += 1
                heapq.heappush(
                    self._task_queue,
                    (task.priority.value, self._sequence_counter, task_id),
                )

        # Pop ready tasks from the queue
        ready: list[str] = []
        while self._task_queue:
            priority, seq, task_id = self._task_queue[0]
            task = self._all_tasks.get(task_id)

            if task is None or task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED):
                heapq.heappop(self._task_queue)
                continue

            if task.status == TaskStatus.SCHEDULED and task_id not in self._running_tasks:
                heapq.heappop(self._task_queue)
                ready.append(task_id)
            else:
                break

        return ready

    def mark_task_completed(self, task_id: str) -> None:
        """Mark a task as completed and update dependency tracking.

        Args:
            task_id: The ID of the completed task.
        """
        self._completed_tasks.add(task_id)
        self._running_tasks.discard(task_id)
        if task_id in self._all_tasks:
            self._all_tasks[task_id].status = TaskStatus.COMPLETED

    def mark_task_failed(self, task_id: str) -> None:
        """Mark a task as failed.

        Args:
            task_id: The ID of the failed task.
        """
        self._running_tasks.discard(task_id)
        if task_id in self._all_tasks:
            self._all_tasks[task_id].status = TaskStatus.FAILED

    def get_schedule_status(self) -> dict[str, Any]:
        """Get the current scheduling status overview.

        Returns:
            Dictionary with task counts by status and queue depth.
        """
        status_counts: dict[str, int] = defaultdict(int)
        for task in self._all_tasks.values():
            status_counts[task.status.value] += 1

        return {
            "total_tasks": len(self._all_tasks),
            "queue_depth": len(self._task_queue),
            "running_count": len(self._running_tasks),
            "completed_count": len(self._completed_tasks),
            "status_distribution": dict(status_counts),
        }

    def reset(self) -> None:
        """Reset the scheduler to a clean state."""
        self._task_queue.clear()
        self._all_tasks.clear()
        self._completed_tasks.clear()
        self._running_tasks.clear()
        self._sequence_counter = 0
        self._schedule_history.clear()
