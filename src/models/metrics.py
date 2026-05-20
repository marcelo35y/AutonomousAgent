"""Metrics and analytics models for tracking workflow execution performance.

This module provides data structures for capturing detailed execution metrics,
token usage statistics, and bottleneck analysis results. These models are used
by the AnalyticsEngine to aggregate, analyze, and report on workflow performance.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class TokenUsage(BaseModel):
    """Detailed token consumption tracking for a single operation.

    Attributes:
        prompt_tokens: Number of tokens in the input prompt.
        completion_tokens: Number of tokens in the generated response.
        total_tokens: Sum of prompt and completion tokens.
        model: The LLM model used for this operation.
        cost_estimate: Estimated cost in USD for this operation.
    """

    prompt_tokens: int = Field(default=0, ge=0, description="Input prompt tokens")
    completion_tokens: int = Field(default=0, ge=0, description="Output completion tokens")
    total_tokens: int = Field(default=0, ge=0, description="Total tokens consumed")
    model: str = Field(default="unknown", description="LLM model used")
    cost_estimate: float = Field(default=0.0, ge=0, description="Estimated cost in USD")


class StepMetrics(BaseModel):
    """Metrics for a single workflow step execution.

    Attributes:
        step_id: The step identifier.
        step_name: Human-readable step name.
        step_type: Type of the step (llm_call, tool_call, etc.).
        started_at: When execution started.
        completed_at: When execution finished.
        duration_seconds: Total execution time.
        status: Final execution status.
        tokens: Token usage for this step.
        retry_count: Number of retries attempted.
        error_message: Error message if the step failed.
    """

    step_id: str = Field(description="Step identifier")
    step_name: str = Field(description="Step name")
    step_type: str = Field(description="Step type")
    started_at: datetime = Field(default_factory=datetime.utcnow, description="Start time")
    completed_at: Optional[datetime] = Field(default=None, description="End time")
    duration_seconds: float = Field(default=0.0, ge=0, description="Execution duration")
    status: str = Field(default="pending", description="Execution status")
    tokens: TokenUsage = Field(default_factory=TokenUsage, description="Token usage")
    retry_count: int = Field(default=0, ge=0, description="Retry attempts")
    error_message: Optional[str] = Field(default=None, description="Error if failed")


class ExecutionMetrics(BaseModel):
    """Aggregated metrics for an entire workflow execution.

    Attributes:
        workflow_id: The workflow execution identifier.
        workflow_name: Human-readable workflow name.
        started_at: When the workflow execution started.
        completed_at: When the workflow execution finished.
        total_duration_seconds: Total wall-clock execution time.
        status: Final workflow status.
        steps_total: Total number of steps in the workflow.
        steps_completed: Number of successfully completed steps.
        steps_failed: Number of failed steps.
        steps_skipped: Number of skipped steps.
        total_tokens: Aggregate token consumption across all steps.
        total_cost_estimate: Estimated total cost in USD.
        step_metrics: Per-step detailed metrics.
        peak_parallelism: Maximum number of steps running concurrently.
    """

    workflow_id: str = Field(description="Workflow execution ID")
    workflow_name: str = Field(description="Workflow name")
    started_at: datetime = Field(default_factory=datetime.utcnow, description="Start time")
    completed_at: Optional[datetime] = Field(default=None, description="End time")
    total_duration_seconds: float = Field(default=0.0, ge=0, description="Total duration")
    status: str = Field(default="running", description="Workflow status")
    steps_total: int = Field(default=0, ge=0, description="Total step count")
    steps_completed: int = Field(default=0, ge=0, description="Completed steps")
    steps_failed: int = Field(default=0, ge=0, description="Failed steps")
    steps_skipped: int = Field(default=0, ge=0, description="Skipped steps")
    total_tokens: int = Field(default=0, ge=0, description="Total tokens used")
    total_cost_estimate: float = Field(default=0.0, ge=0, description="Total estimated cost")
    step_metrics: list[StepMetrics] = Field(default_factory=list, description="Per-step metrics")
    peak_parallelism: int = Field(default=1, ge=1, description="Peak concurrent steps")

    @property
    def completion_rate(self) -> float:
        """Calculate the step completion rate as a percentage.

        Returns:
            Percentage of steps that completed successfully (0.0-100.0).
        """
        if self.steps_total == 0:
            return 0.0
        return (self.steps_completed / self.steps_total) * 100.0

    @property
    def failure_rate(self) -> float:
        """Calculate the step failure rate as a percentage.

        Returns:
            Percentage of steps that failed (0.0-100.0).
        """
        if self.steps_total == 0:
            return 0.0
        return (self.steps_failed / self.steps_total) * 100.0


class BottleneckReport(BaseModel):
    """Analysis report identifying performance bottlenecks in a workflow.

    Attributes:
        workflow_id: The analyzed workflow execution ID.
        generated_at: When this report was generated.
        slowest_steps: Steps ranked by execution time (descending).
        most_retried_steps: Steps ranked by retry count (descending).
        highest_token_steps: Steps ranked by token consumption (descending).
        critical_path: Ordered list of step IDs forming the critical path.
        critical_path_duration: Total duration of the critical path.
        recommendations: List of actionable optimization recommendations.
        parallelism_efficiency: Ratio of actual to theoretical minimum duration.
    """

    workflow_id: str = Field(description="Analyzed workflow ID")
    generated_at: datetime = Field(default_factory=datetime.utcnow, description="Report timestamp")
    slowest_steps: list[dict[str, Any]] = Field(default_factory=list, description="Steps by duration")
    most_retried_steps: list[dict[str, Any]] = Field(default_factory=list, description="Steps by retries")
    highest_token_steps: list[dict[str, Any]] = Field(default_factory=list, description="Steps by tokens")
    critical_path: list[str] = Field(default_factory=list, description="Critical path step IDs")
    critical_path_duration: float = Field(default=0.0, ge=0, description="Critical path duration")
    recommendations: list[str] = Field(default_factory=list, description="Optimization recommendations")
    parallelism_efficiency: float = Field(default=1.0, ge=0, le=1, description="Parallelism efficiency")
