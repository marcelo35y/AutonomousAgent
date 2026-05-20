"""Agent configuration and state models.

This module defines the configuration and runtime state tracking for agents
within the AutonomousAgent system. Agents are long-lived entities that process
tasks, and this module models their configuration, capabilities, and health.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class AgentType(str, Enum):
    """Classification of agent roles within the system.

    Each agent type corresponds to a specific responsibility in the
    workflow execution pipeline.
    """

    WORKFLOW_PARSER = "workflow_parser"
    TASK_SCHEDULER = "task_scheduler"
    AGENT_COORDINATOR = "agent_coordinator"
    STATE_MANAGER = "state_manager"
    ERROR_RECOVERY = "error_recovery"
    ANALYTICS_ENGINE = "analytics_engine"
    LLM_AGENT = "llm_agent"
    TOOL_AGENT = "tool_agent"
    TRANSFORM_AGENT = "transform_agent"


class AgentConfig(BaseModel):
    """Configuration for spawning and managing an agent instance.

    Attributes:
        agent_type: The type/role of the agent.
        name: Human-readable agent name.
        description: What this agent is responsible for.
        max_concurrent_tasks: Maximum tasks this agent can handle simultaneously.
        timeout: Default timeout for operations performed by this agent.
        model_override: LLM model to use (overrides global config for LLM agents).
        temperature: LLM temperature parameter (for LLM agents).
        max_tokens: Maximum tokens per LLM response (for LLM agents).
        tools: List of tool names this agent is allowed to use.
        custom_config: Agent-type-specific configuration parameters.
    """

    agent_type: AgentType = Field(description="Agent type/role")
    name: str = Field(description="Agent display name")
    description: str = Field(default="", description="Agent description")
    max_concurrent_tasks: int = Field(default=1, ge=1, description="Max concurrent tasks")
    timeout: int = Field(default=300, ge=1, description="Operation timeout in seconds")
    model_override: Optional[str] = Field(default=None, description="LLM model override")
    temperature: float = Field(default=0.7, ge=0, le=2, description="LLM temperature")
    max_tokens: int = Field(default=4096, ge=1, description="Max LLM tokens per response")
    tools: list[str] = Field(default_factory=list, description="Allowed tool names")
    custom_config: dict[str, Any] = Field(default_factory=dict, description="Custom agent config")


class AgentState(BaseModel):
    """Runtime state tracking for an active agent.

    Monitors agent health, task processing statistics, and resource usage
    to enable intelligent load balancing and failure detection.

    Attributes:
        agent_id: Unique identifier for this agent instance.
        agent_type: The type of this agent.
        name: Agent display name.
        status: Current operational status.
        created_at: When this agent was instantiated.
        last_heartbeat: Timestamp of the last health check signal.
        tasks_completed: Total number of tasks successfully completed.
        tasks_failed: Total number of tasks that failed.
        tasks_running: Number of tasks currently being processed.
        total_tokens_consumed: Cumulative LLM token usage.
        average_task_duration: Rolling average task execution time in seconds.
        error_rate: Ratio of failed tasks to total tasks processed.
    """

    agent_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique agent ID")
    agent_type: AgentType = Field(description="Agent type")
    name: str = Field(description="Agent name")
    status: str = Field(default="idle", description="Current status")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Creation time")
    last_heartbeat: datetime = Field(default_factory=datetime.utcnow, description="Last heartbeat")
    tasks_completed: int = Field(default=0, ge=0, description="Completed task count")
    tasks_failed: int = Field(default=0, ge=0, description="Failed task count")
    tasks_running: int = Field(default=0, ge=0, description="Currently running tasks")
    total_tokens_consumed: int = Field(default=0, ge=0, description="Total tokens used")
    average_task_duration: float = Field(default=0.0, ge=0, description="Avg task duration")
    error_rate: float = Field(default=0.0, ge=0, le=1, description="Failure ratio")

    def record_completion(self, duration: float, tokens: int = 0) -> None:
        """Record a successfully completed task.

        Updates counters, recalculates average duration and error rate.

        Args:
            duration: Task execution time in seconds.
            tokens: Number of LLM tokens consumed.
        """
        self.tasks_completed += 1
        total = self.tasks_completed + self.tasks_failed
        self.average_task_duration = (
            (self.average_task_duration * (total - 1) + duration) / total
        )
        self.total_tokens_consumed += tokens
        self.error_rate = self.tasks_failed / total if total > 0 else 0.0
        self.last_heartbeat = datetime.utcnow()

    def record_failure(self) -> None:
        """Record a failed task and update error rate statistics."""
        self.tasks_failed += 1
        total = self.tasks_completed + self.tasks_failed
        self.error_rate = self.tasks_failed / total if total > 0 else 0.0
        self.last_heartbeat = datetime.utcnow()

    def is_healthy(self, heartbeat_timeout: int = 60) -> bool:
        """Check if the agent is healthy based on heartbeat recency.

        Args:
            heartbeat_timeout: Maximum seconds since last heartbeat to consider healthy.

        Returns:
            True if the agent has sent a heartbeat within the timeout window.
        """
        elapsed = (datetime.utcnow() - self.last_heartbeat).total_seconds()
        return elapsed < heartbeat_timeout
