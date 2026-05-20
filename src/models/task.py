"""Task models for representing executable units within the workflow engine.

Tasks are the runtime representation of workflow steps. While WorkflowStep
defines what should happen, Task tracks the actual execution state, timing,
results, and error information during a workflow run.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class TaskStatus(str, Enum):
    """Lifecycle status of a task during execution.

    Tasks transition through these states: PENDING -> SCHEDULED -> RUNNING ->
    COMPLETED/FAILED/CANCELLED. Retried tasks go from FAILED back to SCHEDULED.
    """

    PENDING = "pending"
    SCHEDULED = "scheduled"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"
    RETRYING = "retrying"


class TaskPriority(int, Enum):
    """Priority levels for task scheduling.

    Higher priority tasks are dequeued first by the TaskScheduler.
    CRITICAL tasks can preempt lower-priority running tasks.
    """

    CRITICAL = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3
    BACKGROUND = 4


class TaskResult(BaseModel):
    """Outcome of a task execution.

    Captures the output data, any error information, timing data, and
    token usage statistics from the execution.

    Attributes:
        success: Whether the task completed successfully.
        output: The output data produced by the task.
        error: Error message if the task failed.
        error_type: Class name of the exception that caused failure.
        started_at: When execution began.
        completed_at: When execution finished.
        duration_seconds: Total execution time in seconds.
        tokens_consumed: Number of LLM tokens used during execution.
        retry_count: Number of retries attempted before final result.
    """

    success: bool = Field(description="Whether execution succeeded")
    output: Any = Field(default=None, description="Task output data")
    error: Optional[str] = Field(default=None, description="Error message if failed")
    error_type: Optional[str] = Field(default=None, description="Exception class name")
    started_at: Optional[datetime] = Field(default=None, description="Execution start time")
    completed_at: Optional[datetime] = Field(default=None, description="Execution end time")
    duration_seconds: Optional[float] = Field(default=None, description="Total execution time")
    tokens_consumed: int = Field(default=0, description="LLM tokens used")
    retry_count: int = Field(default=0, description="Number of retries attempted")


class Task(BaseModel):
    """Runtime representation of an executing workflow step.

    Tracks the full lifecycle of a step execution including scheduling,
    running, completion or failure, retries, and result storage.

    Attributes:
        id: Unique task execution identifier.
        step_id: Reference to the WorkflowStep this task implements.
        workflow_id: ID of the parent workflow execution.
        name: Human-readable task name.
        status: Current lifecycle status.
        priority: Scheduling priority.
        dependencies: Task IDs that must complete before this can run.
        input_data: Input data for the task, often outputs from dependencies.
        result: Execution result (set after completion or failure).
        created_at: When the task was created.
        scheduled_at: When the task was scheduled for execution.
        max_retries: Maximum retry attempts allowed.
        current_retry: Current retry attempt number.
        timeout: Maximum execution time in seconds.
        metadata: Additional metadata for tracking and debugging.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique task ID")
    step_id: str = Field(description="Source workflow step ID")
    workflow_id: str = Field(description="Parent workflow execution ID")
    name: str = Field(description="Human-readable task name")
    status: TaskStatus = Field(default=TaskStatus.PENDING, description="Current status")
    priority: TaskPriority = Field(default=TaskPriority.NORMAL, description="Scheduling priority")
    dependencies: list[str] = Field(default_factory=list, description="Dependent task IDs")
    input_data: dict[str, Any] = Field(default_factory=dict, description="Task input data")
    result: Optional[TaskResult] = Field(default=None, description="Execution result")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Creation time")
    scheduled_at: Optional[datetime] = Field(default=None, description="Scheduling time")
    max_retries: int = Field(default=3, ge=0, description="Maximum retry attempts")
    current_retry: int = Field(default=0, ge=0, description="Current retry count")
    timeout: int = Field(default=300, ge=1, description="Execution timeout in seconds")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

    def mark_scheduled(self) -> None:
        """Transition task to SCHEDULED status and record the timestamp."""
        self.status = TaskStatus.SCHEDULED
        self.scheduled_at = datetime.utcnow()

    def mark_running(self) -> None:
        """Transition task to RUNNING status."""
        self.status = TaskStatus.RUNNING

    def mark_completed(self, output: Any, tokens: int = 0) -> None:
        """Mark task as successfully completed with its output.

        Args:
            output: The result data produced by the task.
            tokens: Number of LLM tokens consumed during execution.
        """
        now = datetime.utcnow()
        self.status = TaskStatus.COMPLETED
        self.result = TaskResult(
            success=True,
            output=output,
            started_at=self.scheduled_at,
            completed_at=now,
            duration_seconds=(now - self.scheduled_at).total_seconds() if self.scheduled_at else 0,
            tokens_consumed=tokens,
            retry_count=self.current_retry,
        )

    def mark_failed(self, error: str, error_type: str = "UnknownError") -> None:
        """Mark task as failed with error information.

        Args:
            error: Human-readable error message.
            error_type: Class name of the exception that caused the failure.
        """
        now = datetime.utcnow()
        self.status = TaskStatus.FAILED
        self.result = TaskResult(
            success=False,
            error=error,
            error_type=error_type,
            started_at=self.scheduled_at,
            completed_at=now,
            duration_seconds=(now - self.scheduled_at).total_seconds() if self.scheduled_at else 0,
            retry_count=self.current_retry,
        )

    def can_retry(self) -> bool:
        """Check whether the task is eligible for another retry attempt.

        Returns:
            True if current_retry is below max_retries, False otherwise.
        """
        return self.current_retry < self.max_retries

    def increment_retry(self) -> None:
        """Increment the retry counter and set status to RETRYING."""
        self.current_retry += 1
        self.status = TaskStatus.RETRYING
        self.result = None
