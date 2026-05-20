"""ErrorRecovery agent for failure detection, retries, and fallback strategies.

This agent monitors workflow execution for failures and implements various
recovery strategies including exponential backoff retries, fallback execution
paths, circuit breaker patterns, and graceful degradation.
"""
from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from datetime import datetime
from typing import Any, Callable, Coroutine, Optional

from src.agents.base import BaseAgent
from src.core.events import EventBus, EventType
from src.core.memory import SharedMemory
from src.models.agent import AgentConfig, AgentType
from src.models.task import Task, TaskStatus


class RetryStrategy:
    """Implements various retry strategies with exponential backoff.

    Attributes:
        max_retries: Maximum number of retry attempts.
        base_delay: Initial delay between retries in seconds.
        max_delay: Maximum delay cap in seconds.
        backoff_multiplier: Factor by which delay increases each retry.
        jitter: Whether to add random jitter to prevent thundering herd.
    """

    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        backoff_multiplier: float = 2.0,
        jitter: bool = True,
    ) -> None:
        """Initialize the retry strategy.

        Args:
            max_retries: Maximum retry attempts.
            base_delay: Base delay in seconds.
            max_delay: Maximum delay cap.
            backoff_multiplier: Exponential backoff factor.
            jitter: Whether to add random jitter.
        """
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.backoff_multiplier = backoff_multiplier
        self.jitter = jitter

    def get_delay(self, attempt: int) -> float:
        """Calculate the delay before the next retry attempt.

        Args:
            attempt: The current attempt number (0-indexed).

        Returns:
            Delay in seconds before the next retry.
        """
        import random
        delay = self.base_delay * (self.backoff_multiplier ** attempt)
        delay = min(delay, self.max_delay)
        if self.jitter:
            delay *= (0.5 + random.random())
        return delay

    def should_retry(self, attempt: int, error_type: str) -> bool:
        """Determine if a retry should be attempted.

        Args:
            attempt: Current attempt number (0-indexed).
            error_type: The type of error that occurred.

        Returns:
            True if the operation should be retried.
        """
        if attempt >= self.max_retries:
            return False
        non_retryable = {"ValidationError", "PermissionError", "AuthenticationError"}
        return error_type not in non_retryable


class CircuitBreaker:
    """Circuit breaker pattern for preventing cascading failures.

    Tracks failure rates and transitions between closed (normal), open
    (failing fast), and half-open (testing recovery) states.

    Attributes:
        failure_threshold: Number of failures before opening the circuit.
        recovery_timeout: Seconds to wait before testing recovery.
        state: Current circuit state ('closed', 'open', 'half_open').
        failure_count: Number of consecutive failures.
        last_failure_time: Timestamp of the most recent failure.
        success_count: Number of successes in half-open state.
    """

    def __init__(self, failure_threshold: int = 5, recovery_timeout: float = 30.0) -> None:
        """Initialize the circuit breaker.

        Args:
            failure_threshold: Failures before opening the circuit.
            recovery_timeout: Seconds before attempting recovery.
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.state: str = "closed"
        self.failure_count: int = 0
        self.last_failure_time: float = 0.0
        self.success_count: int = 0

    def record_success(self) -> None:
        """Record a successful operation and potentially close the circuit."""
        if self.state == "half_open":
            self.success_count += 1
            if self.success_count >= 2:
                self._reset()
        elif self.state == "closed":
            self.failure_count = 0

    def record_failure(self) -> None:
        """Record a failed operation and potentially open the circuit."""
        self.failure_count += 1
        self.last_failure_time = time.time()

        if self.failure_count >= self.failure_threshold:
            self.state = "open"

    def allow_request(self) -> bool:
        """Check if a request should be allowed through the circuit.

        Returns:
            True if the request should proceed, False to fail fast.
        """
        if self.state == "closed":
            return True

        if self.state == "open":
            elapsed = time.time() - self.last_failure_time
            if elapsed >= self.recovery_timeout:
                self.state = "half_open"
                self.success_count = 0
                return True
            return False

        return True  # half_open: allow test requests

    def _reset(self) -> None:
        """Reset the circuit breaker to closed state."""
        self.state = "closed"
        self.failure_count = 0
        self.success_count = 0


class ErrorRecoveryAgent(BaseAgent):
    """Agent that detects failures and implements recovery strategies.

    Provides:
    - Retry with exponential backoff and jitter
    - Circuit breaker pattern for repeated failures
    - Fallback execution paths
    - Error classification and routing
    - Recovery history tracking

    Attributes:
        _retry_strategies: Map of task types to retry strategies.
        _circuit_breakers: Map of service/task types to circuit breakers.
        _error_history: Log of all errors encountered.
        _recovery_history: Log of recovery actions taken.
        _fallback_handlers: Map of task types to fallback handler functions.
    """

    def __init__(self, event_bus: EventBus, memory: SharedMemory) -> None:
        """Initialize the ErrorRecovery agent.

        Args:
            event_bus: Shared event bus for error/recovery events.
            memory: Shared memory for error state tracking.
        """
        config = AgentConfig(
            agent_type=AgentType.ERROR_RECOVERY,
            name="ErrorRecovery",
            description="Error detection, retry with backoff, and fallback strategies",
            max_concurrent_tasks=5,
        )
        super().__init__(config, event_bus, memory)
        self._retry_strategies: dict[str, RetryStrategy] = {
            "default": RetryStrategy(),
        }
        self._circuit_breakers: dict[str, CircuitBreaker] = {}
        self._error_history: list[dict[str, Any]] = []
        self._recovery_history: list[dict[str, Any]] = []
        self._fallback_handlers: dict[str, Callable] = {}

    async def execute(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Handle an error and attempt recovery.

        Args:
            input_data: Must contain 'action' and relevant parameters.
                Actions: 'handle_error', 'retry', 'check_circuit', 'register_fallback'.

        Returns:
            Recovery result dictionary.
        """
        action = input_data.get("action", "handle_error")

        if action == "handle_error":
            return await self._handle_error(input_data)
        elif action == "retry":
            return await self._retry_operation(input_data)
        elif action == "check_circuit":
            return self._check_circuit(input_data)
        elif action == "register_fallback":
            return self._register_fallback(input_data)
        elif action == "get_error_history":
            return self._get_error_history(input_data)
        else:
            return {"success": False, "error": f"Unknown action: {action}"}

    async def _handle_error(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Classify an error and determine the recovery strategy.

        Args:
            input_data: Must contain 'error', 'task_id', and optionally 'task_type'.

        Returns:
            Dictionary with recovery recommendation.
        """
        error = input_data.get("error", "Unknown error")
        error_type = input_data.get("error_type", "UnknownError")
        task_id = input_data.get("task_id", "unknown")
        task_type = input_data.get("task_type", "default")
        attempt = input_data.get("attempt", 0)

        # Log the error
        error_record = {
            "task_id": task_id,
            "error": str(error),
            "error_type": error_type,
            "attempt": attempt,
            "timestamp": time.time(),
            "task_type": task_type,
        }
        self._error_history.append(error_record)

        await self.publish_event(EventType.ERROR_DETECTED, {
            "task_id": task_id,
            "error_type": error_type,
            "error": str(error),
        })

        # Check circuit breaker
        circuit = self._get_or_create_circuit(task_type)
        if not circuit.allow_request():
            return {
                "action": "circuit_open",
                "success": False,
                "message": f"Circuit breaker open for {task_type}",
                "retry_after": circuit.recovery_timeout,
            }

        # Determine strategy
        strategy = self._retry_strategies.get(task_type, self._retry_strategies["default"])

        if strategy.should_retry(attempt, error_type):
            delay = strategy.get_delay(attempt)
            return {
                "action": "retry",
                "success": True,
                "delay": delay,
                "attempt": attempt + 1,
                "max_retries": strategy.max_retries,
            }
        else:
            # Try fallback
            fallback_result = await self._try_fallback(task_type, input_data)
            if fallback_result:
                return fallback_result

            circuit.record_failure()
            return {
                "action": "give_up",
                "success": False,
                "message": f"Max retries exhausted for task {task_id}",
                "total_attempts": attempt + 1,
            }

    async def _retry_operation(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Execute a retry of a failed operation.

        Args:
            input_data: Must contain 'operation' (async callable), 'args', 'attempt'.

        Returns:
            Dictionary with retry result.
        """
        operation = input_data.get("operation")
        args = input_data.get("args", {})
        attempt = input_data.get("attempt", 0)
        task_type = input_data.get("task_type", "default")

        strategy = self._retry_strategies.get(task_type, self._retry_strategies["default"])

        for attempt_num in range(attempt, strategy.max_retries):
            if attempt_num > attempt:
                delay = strategy.get_delay(attempt_num - 1)
                await asyncio.sleep(delay)

            try:
                if operation and callable(operation):
                    if asyncio.iscoroutinefunction(operation):
                        result = await operation(args)
                    else:
                        result = operation(args)
                else:
                    result = {"success": True, "output": "retry simulated"}

                circuit = self._get_or_create_circuit(task_type)
                circuit.record_success()

                self._recovery_history.append({
                    "task_type": task_type,
                    "action": "retry_success",
                    "attempt": attempt_num,
                    "timestamp": time.time(),
                })

                return {"success": True, "result": result, "attempts": attempt_num + 1}

            except Exception as e:
                error_type = type(e).__name__
                if not strategy.should_retry(attempt_num, error_type):
                    break

        circuit = self._get_or_create_circuit(task_type)
        circuit.record_failure()

        return {
            "success": False,
            "error": "All retry attempts exhausted",
            "attempts": strategy.max_retries,
        }

    async def _try_fallback(self, task_type: str, input_data: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Attempt to execute a fallback handler for a failed task type.

        Args:
            task_type: The type of task that failed.
            input_data: Original input data for context.

        Returns:
            Fallback result if available, None otherwise.
        """
        handler = self._fallback_handlers.get(task_type)
        if handler is None:
            return None

        try:
            if asyncio.iscoroutinefunction(handler):
                result = await handler(input_data)
            else:
                result = handler(input_data)

            self._recovery_history.append({
                "task_type": task_type,
                "action": "fallback_success",
                "timestamp": time.time(),
            })

            return {
                "action": "fallback",
                "success": True,
                "result": result,
            }
        except Exception:
            return None

    def _check_circuit(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Check the state of a circuit breaker.

        Args:
            input_data: Must contain 'task_type'.

        Returns:
            Dictionary with circuit breaker state.
        """
        task_type = input_data["task_type"]
        circuit = self._get_or_create_circuit(task_type)

        return {
            "success": True,
            "task_type": task_type,
            "circuit_state": circuit.state,
            "failure_count": circuit.failure_count,
            "allow_request": circuit.allow_request(),
        }

    def _register_fallback(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Register a fallback handler for a task type.

        Args:
            input_data: Must contain 'task_type' and 'handler' (callable).

        Returns:
            Success status dictionary.
        """
        task_type = input_data["task_type"]
        handler = input_data.get("handler")
        if handler:
            self._fallback_handlers[task_type] = handler
        return {"success": True, "task_type": task_type}

    def _get_error_history(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Retrieve error history with optional filtering.

        Args:
            input_data: Optionally 'task_type', 'limit'.

        Returns:
            Dictionary with error history entries.
        """
        task_type = input_data.get("task_type")
        limit = input_data.get("limit", 50)

        history = self._error_history
        if task_type:
            history = [e for e in history if e.get("task_type") == task_type]

        return {
            "success": True,
            "errors": history[-limit:],
            "total_errors": len(self._error_history),
        }

    def _get_or_create_circuit(self, task_type: str) -> CircuitBreaker:
        """Get or create a circuit breaker for a task type.

        Args:
            task_type: The task type to get/create a circuit for.

        Returns:
            The CircuitBreaker instance.
        """
        if task_type not in self._circuit_breakers:
            self._circuit_breakers[task_type] = CircuitBreaker()
        return self._circuit_breakers[task_type]

    def configure_retry_strategy(
        self,
        task_type: str,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        backoff_multiplier: float = 2.0,
    ) -> None:
        """Configure a custom retry strategy for a task type.

        Args:
            task_type: The task type to configure.
            max_retries: Maximum retry attempts.
            base_delay: Base delay in seconds.
            max_delay: Maximum delay cap.
            backoff_multiplier: Exponential backoff factor.
        """
        self._retry_strategies[task_type] = RetryStrategy(
            max_retries=max_retries,
            base_delay=base_delay,
            max_delay=max_delay,
            backoff_multiplier=backoff_multiplier,
        )

    def get_recovery_stats(self) -> dict[str, Any]:
        """Get error recovery statistics.

        Returns:
            Dictionary with error counts, recovery rates, and circuit states.
        """
        total_errors = len(self._error_history)
        total_recoveries = sum(
            1 for r in self._recovery_history if r.get("action", "").endswith("success")
        )

        return {
            "total_errors": total_errors,
            "total_recoveries": total_recoveries,
            "recovery_rate": total_recoveries / total_errors if total_errors > 0 else 0.0,
            "circuit_states": {
                k: v.state for k, v in self._circuit_breakers.items()
            },
            "error_types": dict(
                defaultdict(int, {
                    e["error_type"]: sum(1 for x in self._error_history if x["error_type"] == e["error_type"])
                    for e in self._error_history
                })
            ) if self._error_history else {},
        }
