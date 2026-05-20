"""Workflow Pydantic models for defining multi-step AI pipelines.

This module provides the data structures used to define workflows as YAML files,
which are then parsed into executable DAGs by the WorkflowParser agent. Each
workflow contains metadata, a list of steps with dependencies, configuration
overrides, and optional error-handling policies.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class RetryPolicy(BaseModel):
    """Configuration for retry behavior on failed steps.

    Attributes:
        max_retries: Maximum number of retry attempts before marking the step as failed.
        base_delay: Initial delay in seconds between retries (exponential backoff base).
        max_delay: Maximum delay cap in seconds to prevent unbounded waits.
        backoff_multiplier: Factor by which delay increases on each retry.
        retryable_errors: List of error type strings that should trigger a retry.
    """

    max_retries: int = Field(default=3, ge=0, description="Maximum retry attempts")
    base_delay: float = Field(default=1.0, ge=0, description="Base delay between retries in seconds")
    max_delay: float = Field(default=60.0, ge=0, description="Maximum delay cap in seconds")
    backoff_multiplier: float = Field(default=2.0, ge=1.0, description="Exponential backoff multiplier")
    retryable_errors: list[str] = Field(
        default_factory=lambda: ["TimeoutError", "ConnectionError", "RateLimitError"],
        description="Error types eligible for retry",
    )


class StepType(str, Enum):
    """Enumeration of supported workflow step types.

    Each step type corresponds to a different kind of operation that can be
    performed within a workflow pipeline. The WorkflowParser uses these types
    to determine how to execute each step.
    """

    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    TRANSFORM = "transform"
    CONDITION = "condition"
    AGGREGATE = "aggregate"
    PARALLEL = "parallel"
    SUBWORKFLOW = "subworkflow"
    HUMAN_REVIEW = "human_review"


class WorkflowStep(BaseModel):
    """A single step within a workflow definition.

    Each step has a unique identifier, a type indicating what kind of operation
    it performs, a list of dependencies (other step IDs that must complete first),
    and configuration parameters specific to its type.

    Attributes:
        id: Unique identifier for this step within the workflow.
        name: Human-readable name for display and logging purposes.
        description: Detailed description of what this step does.
        step_type: The type of operation this step performs.
        dependencies: List of step IDs that must complete before this step can start.
        config: Type-specific configuration parameters.
        prompt: LLM prompt template (for llm_call steps).
        tool_name: Name of the tool to invoke (for tool_call steps).
        transform_expression: Expression for data transformation (for transform steps).
        condition_expression: Boolean expression for conditional branching.
        timeout: Maximum execution time in seconds for this step.
        retry_policy: Retry configuration for handling transient failures.
        output_key: Key under which this step's output is stored in shared memory.
        priority: Execution priority (lower number = higher priority).
    """

    id: str = Field(description="Unique step identifier")
    name: str = Field(description="Human-readable step name")
    description: str = Field(default="", description="Step description")
    step_type: StepType = Field(description="Type of operation")
    dependencies: list[str] = Field(default_factory=list, description="Step IDs this depends on")
    config: dict[str, Any] = Field(default_factory=dict, description="Step-specific configuration")
    prompt: Optional[str] = Field(default=None, description="LLM prompt template")
    tool_name: Optional[str] = Field(default=None, description="Tool to invoke")
    transform_expression: Optional[str] = Field(default=None, description="Transform expression")
    condition_expression: Optional[str] = Field(default=None, description="Condition expression")
    timeout: int = Field(default=300, ge=1, description="Step timeout in seconds")
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy, description="Retry configuration")
    output_key: str = Field(default="", description="Shared memory output key")
    priority: int = Field(default=0, description="Execution priority")

    @field_validator("id")
    @classmethod
    def validate_step_id(cls, v: str) -> str:
        """Validate that step ID contains only alphanumeric characters and underscores."""
        if not v.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"Step ID '{v}' must be alphanumeric (with underscores/hyphens)")
        return v


class WorkflowMetadata(BaseModel):
    """Metadata describing a workflow's purpose and authorship.

    Attributes:
        name: The workflow's display name.
        version: Semantic version string.
        description: Detailed description of the workflow's purpose.
        author: Creator of the workflow definition.
        tags: Categorization tags for filtering and discovery.
        created_at: Timestamp when the workflow was defined.
        estimated_duration: Estimated total execution time in seconds.
    """

    name: str = Field(description="Workflow display name")
    version: str = Field(default="1.0.0", description="Semantic version")
    description: str = Field(default="", description="Workflow description")
    author: str = Field(default="anonymous", description="Workflow author")
    tags: list[str] = Field(default_factory=list, description="Categorization tags")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Creation timestamp")
    estimated_duration: Optional[int] = Field(default=None, description="Estimated duration in seconds")


class WorkflowDefinition(BaseModel):
    """Complete workflow definition parsed from YAML.

    This is the top-level model representing an entire workflow. It contains
    metadata, all steps, global configuration, and default policies.

    Attributes:
        metadata: Workflow metadata (name, version, description, etc.).
        steps: Ordered list of workflow steps to execute.
        variables: Global variables accessible by all steps.
        defaults: Default configuration applied to all steps.
        max_parallel: Maximum number of steps that can run concurrently.
        on_failure: Global failure handling strategy (abort, skip, retry).
        id: Auto-generated unique workflow execution ID.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique workflow ID")
    metadata: WorkflowMetadata = Field(description="Workflow metadata")
    steps: list[WorkflowStep] = Field(description="Workflow steps", min_length=1)
    variables: dict[str, Any] = Field(default_factory=dict, description="Global workflow variables")
    defaults: dict[str, Any] = Field(default_factory=dict, description="Default step configuration")
    max_parallel: int = Field(default=5, ge=1, description="Max concurrent steps")
    on_failure: str = Field(default="abort", description="Global failure strategy")

    @field_validator("on_failure")
    @classmethod
    def validate_on_failure(cls, v: str) -> str:
        """Validate the on_failure strategy is one of the allowed values."""
        allowed = {"abort", "skip", "retry", "rollback"}
        if v not in allowed:
            raise ValueError(f"on_failure must be one of {allowed}, got '{v}'")
        return v

    def get_step_by_id(self, step_id: str) -> Optional[WorkflowStep]:
        """Retrieve a step by its unique identifier.

        Args:
            step_id: The ID of the step to find.

        Returns:
            The WorkflowStep if found, None otherwise.
        """
        for step in self.steps:
            if step.id == step_id:
                return step
        return None

    def get_root_steps(self) -> list[WorkflowStep]:
        """Get steps with no dependencies (entry points of the DAG).

        Returns:
            List of WorkflowStep objects that have no dependencies.
        """
        return [s for s in self.steps if not s.dependencies]

    def get_dependent_steps(self, step_id: str) -> list[WorkflowStep]:
        """Get all steps that depend on the given step.

        Args:
            step_id: The ID of the step to find dependents for.

        Returns:
            List of WorkflowStep objects that depend on the given step.
        """
        return [s for s in self.steps if step_id in s.dependencies]
