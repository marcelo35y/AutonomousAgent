"""AnalyticsEngine agent for execution metrics, token tracking, and bottleneck analysis.

This agent collects, aggregates, and analyzes execution metrics from all
components of the workflow engine. It provides insights into performance
bottlenecks, token consumption patterns, and optimization opportunities.
"""
from __future__ import annotations

import asyncio
import statistics
import time
from collections import defaultdict
from datetime import datetime
from typing import Any, Optional

from src.agents.base import BaseAgent
from src.core.events import EventBus, EventType
from src.core.memory import SharedMemory
from src.models.agent import AgentConfig, AgentType
from src.models.metrics import BottleneckReport, ExecutionMetrics, StepMetrics, TokenUsage


class AnalyticsEngineAgent(BaseAgent):
    """Agent that tracks execution metrics and performs bottleneck analysis.

    Provides comprehensive analytics including:
    - Per-step execution timing and success rates
    - Token consumption tracking and cost estimation
    - Critical path analysis for workflow optimization
    - Bottleneck identification with actionable recommendations
    - Parallelism efficiency measurement
    - Historical trend analysis across workflow runs

    Attributes:
        _execution_metrics: Map of workflow IDs to their execution metrics.
        _step_timings: Historical step execution times by step type.
        _token_usage_log: Detailed token consumption records.
        _active_timers: Currently running step timers.
    """

    def __init__(self, event_bus: EventBus, memory: SharedMemory) -> None:
        """Initialize the AnalyticsEngine agent.

        Args:
            event_bus: Shared event bus for metrics events.
            memory: Shared memory for metrics storage.
        """
        config = AgentConfig(
            agent_type=AgentType.ANALYTICS_ENGINE,
            name="AnalyticsEngine",
            description="Execution metrics tracking, token usage analysis, and bottleneck detection",
            max_concurrent_tasks=1,
        )
        super().__init__(config, event_bus, memory)
        self._execution_metrics: dict[str, ExecutionMetrics] = {}
        self._step_timings: dict[str, list[float]] = defaultdict(list)
        self._token_usage_log: list[dict[str, Any]] = []
        self._active_timers: dict[str, float] = {}
        self._workflow_token_costs: dict[str, float] = {}

    async def execute(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Execute an analytics operation.

        Args:
            input_data: Must contain 'action' and action-specific parameters.
                Actions: 'record_step', 'get_metrics', 'analyze_bottlenecks',
                'record_tokens', 'get_summary', 'generate_report'.

        Returns:
            Analytics result dictionary.
        """
        action = input_data.get("action", "get_summary")

        action_map = {
            "record_step_start": self._record_step_start,
            "record_step_end": self._record_step_end,
            "record_tokens": self._record_tokens,
            "get_metrics": self._get_metrics,
            "analyze_bottlenecks": self._analyze_bottlenecks,
            "get_summary": self._get_summary,
            "generate_report": self._generate_report,
            "start_workflow": self._start_workflow,
            "end_workflow": self._end_workflow,
        }

        handler = action_map.get(action)
        if handler is None:
            return {"success": False, "error": f"Unknown action: {action}"}

        return await handler(input_data)

    async def _start_workflow(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Initialize metrics tracking for a new workflow execution.

        Args:
            input_data: Must contain 'workflow_id' and 'workflow_name'.

        Returns:
            Success status dictionary.
        """
        workflow_id = input_data["workflow_id"]
        workflow_name = input_data.get("workflow_name", "unnamed")
        steps_total = input_data.get("steps_total", 0)

        self._execution_metrics[workflow_id] = ExecutionMetrics(
            workflow_id=workflow_id,
            workflow_name=workflow_name,
            steps_total=steps_total,
            started_at=datetime.utcnow(),
        )

        return {"success": True, "workflow_id": workflow_id, "_tokens_consumed": 0}

    async def _end_workflow(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Finalize metrics tracking for a completed workflow.

        Args:
            input_data: Must contain 'workflow_id', optionally 'status'.

        Returns:
            Final metrics summary.
        """
        workflow_id = input_data["workflow_id"]
        status = input_data.get("status", "completed")

        metrics = self._execution_metrics.get(workflow_id)
        if metrics is None:
            return {"success": False, "error": f"No metrics for workflow {workflow_id}"}

        metrics.completed_at = datetime.utcnow()
        metrics.status = status
        if metrics.started_at:
            metrics.total_duration_seconds = (
                metrics.completed_at - metrics.started_at
            ).total_seconds()

        return {
            "success": True,
            "workflow_id": workflow_id,
            "duration": metrics.total_duration_seconds,
            "completion_rate": metrics.completion_rate,
            "total_tokens": metrics.total_tokens,
        }

    async def _record_step_start(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Record the start of a workflow step execution.

        Args:
            input_data: Must contain 'workflow_id', 'step_id', 'step_name', 'step_type'.

        Returns:
            Success status dictionary.
        """
        step_id = input_data["step_id"]
        self._active_timers[step_id] = time.time()

        workflow_id = input_data.get("workflow_id", "")
        metrics = self._execution_metrics.get(workflow_id)
        if metrics:
            step_metric = StepMetrics(
                step_id=step_id,
                step_name=input_data.get("step_name", step_id),
                step_type=input_data.get("step_type", "unknown"),
                started_at=datetime.utcnow(),
                status="running",
            )
            metrics.step_metrics.append(step_metric)

        return {"success": True, "step_id": step_id, "_tokens_consumed": 0}

    async def _record_step_end(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Record the completion of a workflow step execution.

        Args:
            input_data: Must contain 'step_id', 'workflow_id', 'status',
                optionally 'error_message' and 'retry_count'.

        Returns:
            Duration and success status.
        """
        step_id = input_data["step_id"]
        workflow_id = input_data.get("workflow_id", "")
        status = input_data.get("status", "completed")
        error_message = input_data.get("error_message")
        retry_count = input_data.get("retry_count", 0)

        duration = 0.0
        if step_id in self._active_timers:
            duration = time.time() - self._active_timers.pop(step_id)

        metrics = self._execution_metrics.get(workflow_id)
        if metrics:
            # Find and update the step metric
            for sm in metrics.step_metrics:
                if sm.step_id == step_id and sm.status == "running":
                    sm.completed_at = datetime.utcnow()
                    sm.duration_seconds = duration
                    sm.status = status
                    sm.error_message = error_message
                    sm.retry_count = retry_count
                    break

            if status == "completed":
                metrics.steps_completed += 1
            elif status == "failed":
                metrics.steps_failed += 1
            elif status == "skipped":
                metrics.steps_skipped += 1

        # Record timing for historical analysis
        step_type = input_data.get("step_type", "unknown")
        self._step_timings[step_type].append(duration)

        return {
            "success": True,
            "step_id": step_id,
            "duration": duration,
            "_tokens_consumed": 0,
        }

    async def _record_tokens(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Record token consumption for a step.

        Args:
            input_data: Must contain 'workflow_id', 'step_id', 'prompt_tokens',
                'completion_tokens', and optionally 'model'.

        Returns:
            Updated token totals.
        """
        workflow_id = input_data["workflow_id"]
        step_id = input_data["step_id"]
        prompt_tokens = input_data.get("prompt_tokens", 0)
        completion_tokens = input_data.get("completion_tokens", 0)
        model = input_data.get("model", "unknown")

        total = prompt_tokens + completion_tokens
        cost = self._estimate_cost(prompt_tokens, completion_tokens, model)

        self._token_usage_log.append({
            "workflow_id": workflow_id,
            "step_id": step_id,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total,
            "model": model,
            "cost": cost,
            "timestamp": time.time(),
        })

        metrics = self._execution_metrics.get(workflow_id)
        if metrics:
            metrics.total_tokens += total
            metrics.total_cost_estimate += cost

            for sm in metrics.step_metrics:
                if sm.step_id == step_id:
                    sm.tokens = TokenUsage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total,
                        model=model,
                        cost_estimate=cost,
                    )
                    break

        return {
            "success": True,
            "total_tokens": total,
            "cost_estimate": cost,
            "_tokens_consumed": 0,
        }

    async def _get_metrics(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Retrieve metrics for a specific workflow execution.

        Args:
            input_data: Must contain 'workflow_id'.

        Returns:
            Workflow execution metrics.
        """
        workflow_id = input_data["workflow_id"]
        metrics = self._execution_metrics.get(workflow_id)

        if metrics is None:
            return {"success": False, "error": f"No metrics for workflow {workflow_id}"}

        return {
            "success": True,
            "metrics": metrics.model_dump(),
            "_tokens_consumed": 0,
        }

    async def _analyze_bottlenecks(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Analyze a workflow execution for performance bottlenecks.

        Identifies the slowest steps, most-retried steps, highest-token steps,
        and computes the critical path.

        Args:
            input_data: Must contain 'workflow_id', optionally 'durations' (dict).

        Returns:
            Bottleneck analysis report.
        """
        workflow_id = input_data["workflow_id"]
        metrics = self._execution_metrics.get(workflow_id)

        if metrics is None:
            return {"success": False, "error": f"No metrics for workflow {workflow_id}"}

        # Rank steps by duration
        slowest = sorted(
            metrics.step_metrics,
            key=lambda s: s.duration_seconds,
            reverse=True,
        )[:5]

        # Rank steps by retries
        most_retried = sorted(
            [s for s in metrics.step_metrics if s.retry_count > 0],
            key=lambda s: s.retry_count,
            reverse=True,
        )[:5]

        # Rank steps by tokens
        highest_tokens = sorted(
            metrics.step_metrics,
            key=lambda s: s.tokens.total_tokens,
            reverse=True,
        )[:5]

        # Generate recommendations
        recommendations = self._generate_recommendations(metrics, slowest, most_retried)

        report = BottleneckReport(
            workflow_id=workflow_id,
            slowest_steps=[{"step_id": s.step_id, "duration": s.duration_seconds} for s in slowest],
            most_retried_steps=[{"step_id": s.step_id, "retries": s.retry_count} for s in most_retried],
            highest_token_steps=[{"step_id": s.step_id, "tokens": s.tokens.total_tokens} for s in highest_tokens],
            critical_path=input_data.get("critical_path", []),
            recommendations=recommendations,
        )

        return {
            "success": True,
            "report": report.model_dump(),
            "_tokens_consumed": 0,
        }

    async def _get_summary(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Get an aggregated summary of all tracked metrics.

        Args:
            input_data: Optional 'workflow_id' for specific workflow summary.

        Returns:
            Aggregated metrics summary.
        """
        workflow_id = input_data.get("workflow_id")

        if workflow_id:
            metrics = self._execution_metrics.get(workflow_id)
            if metrics:
                return {
                    "success": True,
                    "workflow_id": workflow_id,
                    "duration": metrics.total_duration_seconds,
                    "completion_rate": metrics.completion_rate,
                    "total_tokens": metrics.total_tokens,
                    "total_cost": metrics.total_cost_estimate,
                    "_tokens_consumed": 0,
                }
            return {"success": False, "error": f"No metrics for workflow {workflow_id}"}

        # Aggregate across all workflows
        total_workflows = len(self._execution_metrics)
        total_tokens = sum(m.total_tokens for m in self._execution_metrics.values())
        total_cost = sum(m.total_cost_estimate for m in self._execution_metrics.values())
        total_steps = sum(m.steps_total for m in self._execution_metrics.values())
        completed_steps = sum(m.steps_completed for m in self._execution_metrics.values())

        return {
            "success": True,
            "total_workflows": total_workflows,
            "total_tokens": total_tokens,
            "total_cost": total_cost,
            "total_steps": total_steps,
            "completed_steps": completed_steps,
            "global_completion_rate": completed_steps / total_steps * 100 if total_steps > 0 else 0,
            "_tokens_consumed": 0,
        }

    async def _generate_report(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Generate a comprehensive analytics report.

        Args:
            input_data: Optionally 'workflow_id'.

        Returns:
            Full analytics report with all available data.
        """
        summary = await self._get_summary(input_data)
        token_stats = self._get_token_statistics()

        return {
            "success": True,
            "summary": summary,
            "token_statistics": token_stats,
            "step_timing_stats": self._get_step_timing_stats(),
            "total_execution_metrics": len(self._execution_metrics),
            "total_token_records": len(self._token_usage_log),
            "_tokens_consumed": 0,
        }

    def _estimate_cost(self, prompt_tokens: int, completion_tokens: int, model: str) -> float:
        """Estimate the cost of an LLM API call.

        Args:
            prompt_tokens: Number of input tokens.
            completion_tokens: Number of output tokens.
            model: The model identifier.

        Returns:
            Estimated cost in USD.
        """
        rates = {
            "gpt-4": (0.03, 0.06),
            "gpt-4-turbo": (0.01, 0.03),
            "gpt-3.5-turbo": (0.0005, 0.0015),
        }
        input_rate, output_rate = rates.get(model, (0.01, 0.03))
        return (prompt_tokens * input_rate + completion_tokens * output_rate) / 1000

    def _generate_recommendations(
        self,
        metrics: ExecutionMetrics,
        slowest: list[StepMetrics],
        most_retried: list[StepMetrics],
    ) -> list[str]:
        """Generate optimization recommendations based on metrics analysis.

        Args:
            metrics: The workflow execution metrics.
            slowest: The slowest steps.
            most_retried: The most-retried steps.

        Returns:
            List of actionable recommendation strings.
        """
        recommendations: list[str] = []

        if slowest and slowest[0].duration_seconds > 60:
            recommendations.append(
                f"Step '{slowest[0].step_id}' takes {slowest[0].duration_seconds:.1f}s. "
                "Consider optimizing or parallelizing this step."
            )

        if metrics.failure_rate > 20:
            recommendations.append(
                f"High failure rate ({metrics.failure_rate:.1f}%). "
                "Review error patterns and increase retry limits."
            )

        if most_retried:
            recommendations.append(
                f"Step '{most_retried[0].step_id}' required {most_retried[0].retry_count} retries. "
                "Investigate root cause of failures."
            )

        if metrics.total_tokens > 100000:
            recommendations.append(
                f"High token usage ({metrics.total_tokens:,}). "
                "Consider prompt optimization or caching."
            )

        if not recommendations:
            recommendations.append("Workflow execution looks healthy. No critical issues detected.")

        return recommendations

    def _get_token_statistics(self) -> dict[str, Any]:
        """Calculate token usage statistics.

        Returns:
            Dictionary with total, average, and per-model token statistics.
        """
        if not self._token_usage_log:
            return {"total_records": 0}

        by_model: dict[str, int] = defaultdict(int)
        total_prompt = 0
        total_completion = 0
        total_cost = 0.0

        for record in self._token_usage_log:
            total_prompt += record["prompt_tokens"]
            total_completion += record["completion_tokens"]
            total_cost += record["cost"]
            by_model[record["model"]] += record["total_tokens"]

        return {
            "total_records": len(self._token_usage_log),
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_cost": total_cost,
            "by_model": dict(by_model),
        }

    def _get_step_timing_stats(self) -> dict[str, Any]:
        """Calculate step timing statistics by step type.

        Returns:
            Dictionary with timing stats (avg, p50, p95, p99) per step type.
        """
        stats: dict[str, Any] = {}
        for step_type, timings in self._step_timings.items():
            if not timings:
                continue
            sorted_timings = sorted(timings)
            n = len(sorted_timings)
            stats[step_type] = {
                "count": n,
                "mean": statistics.mean(sorted_timings),
                "median": statistics.median(sorted_timings),
                "min": sorted_timings[0],
                "max": sorted_timings[-1],
                "p95": sorted_timings[int(n * 0.95)] if n > 1 else sorted_timings[0],
                "p99": sorted_timings[int(n * 0.99)] if n > 1 else sorted_timings[0],
            }
        return stats
