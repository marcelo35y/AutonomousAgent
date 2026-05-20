"""Event bus for inter-agent communication and workflow lifecycle events.

This module implements a publish-subscribe event system that enables loose
coupling between agents. Agents publish events when significant state changes
occur, and other agents subscribe to events they need to react to.
"""
from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine, Optional


class EventType(str, Enum):
    """Types of events emitted during workflow execution.

    Events follow the workflow lifecycle and provide hooks for agents
    to coordinate their activities.
    """

    WORKFLOW_STARTED = "workflow_started"
    WORKFLOW_COMPLETED = "workflow_completed"
    WORKFLOW_FAILED = "workflow_failed"
    WORKFLOW_CANCELLED = "workflow_cancelled"
    STEP_STARTED = "step_started"
    STEP_COMPLETED = "step_completed"
    STEP_FAILED = "step_failed"
    STEP_RETRYING = "step_retrying"
    STEP_SKIPPED = "step_skipped"
    TASK_SCHEDULED = "task_scheduled"
    TASK_RUNNING = "task_running"
    TASK_COMPLETED = "task_completed"
    TASK_FAILED = "task_failed"
    AGENT_SPAWNED = "agent_spawned"
    AGENT_IDLE = "agent_idle"
    AGENT_ERROR = "agent_error"
    CHECKPOINT_CREATED = "checkpoint_created"
    CHECKPOINT_RESTORED = "checkpoint_restored"
    METRICS_UPDATED = "metrics_updated"
    ERROR_DETECTED = "error_detected"
    RECOVERY_STARTED = "recovery_started"
    RECOVERY_COMPLETED = "recovery_completed"
    CUSTOM = "custom"


@dataclass
class Event:
    """An event emitted during workflow execution.

    Attributes:
        event_type: The type of event.
        source: Identifier of the component that emitted the event.
        data: Event payload data.
        timestamp: Unix timestamp when the event was created.
        event_id: Unique event identifier for deduplication.
        correlation_id: ID linking related events in a workflow execution.
        priority: Event priority (lower = higher priority).
    """

    event_type: EventType
    source: str
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    event_id: str = ""
    correlation_id: str = ""
    priority: int = 0

    def __post_init__(self) -> None:
        """Generate event_id if not provided."""
        if not self.event_id:
            import uuid
            self.event_id = str(uuid.uuid4())

    def to_dict(self) -> dict[str, Any]:
        """Convert event to a serializable dictionary.

        Returns:
            Dictionary representation of the event.
        """
        return {
            "event_type": self.event_type.value,
            "source": self.source,
            "data": self.data,
            "timestamp": self.timestamp,
            "event_id": self.event_id,
            "correlation_id": self.correlation_id,
            "priority": self.priority,
        }


EventHandler = Callable[[Event], Coroutine[Any, Any, None]]


class EventBus:
    """Publish-subscribe event bus for inter-agent communication.

    Supports synchronous and asynchronous event handlers, wildcard
    subscriptions, event filtering, and event history tracking.

    Attributes:
        _handlers: Map of event types to handler lists.
        _wildcard_handlers: Handlers that listen to all events.
        _event_history: Recent event log for debugging and replay.
        _max_history: Maximum events to keep in history.
        _event_count: Counter for events by type.
    """

    def __init__(self, max_history: int = 1000) -> None:
        """Initialize the event bus.

        Args:
            max_history: Maximum number of events to keep in history.
        """
        self._handlers: dict[EventType, list[EventHandler]] = defaultdict(list)
        self._wildcard_handlers: list[EventHandler] = []
        self._event_history: list[Event] = []
        self._max_history = max_history
        self._event_count: dict[EventType, int] = defaultdict(int)
        self._lock = asyncio.Lock()

    async def publish(self, event: Event) -> int:
        """Publish an event to all matching subscribers.

        Args:
            event: The event to publish.

        Returns:
            Number of handlers that were notified.
        """
        async with self._lock:
            self._event_history.append(event)
            if len(self._event_history) > self._max_history:
                self._event_history = self._event_history[-self._max_history:]
            self._event_count[event.event_type] += 1

        handlers = list(self._handlers.get(event.event_type, []))
        handlers.extend(self._wildcard_handlers)

        notified = 0
        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(event)
                else:
                    handler(event)
                notified += 1
            except Exception:
                pass

        return notified

    def subscribe(self, event_type: EventType, handler: EventHandler) -> None:
        """Subscribe a handler to a specific event type.

        Args:
            event_type: The event type to listen for.
            handler: The callback function to invoke.
        """
        self._handlers[event_type].append(handler)

    def subscribe_all(self, handler: EventHandler) -> None:
        """Subscribe a handler to all events (wildcard).

        Args:
            handler: The callback function to invoke for any event.
        """
        self._wildcard_handlers.append(handler)

    def unsubscribe(self, event_type: EventType, handler: EventHandler) -> bool:
        """Remove a handler subscription.

        Args:
            event_type: The event type to unsubscribe from.
            handler: The handler to remove.

        Returns:
            True if the handler was found and removed, False otherwise.
        """
        if handler in self._handlers.get(event_type, []):
            self._handlers[event_type].remove(handler)
            return True
        return False

    def get_history(
        self,
        event_type: Optional[EventType] = None,
        source: Optional[str] = None,
        limit: int = 50,
    ) -> list[Event]:
        """Retrieve event history with optional filtering.

        Args:
            event_type: Filter by event type (None = all types).
            source: Filter by source (None = all sources).
            limit: Maximum events to return.

        Returns:
            List of matching events, most recent first.
        """
        events = self._event_history
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        if source:
            events = [e for e in events if e.source == source]
        return list(reversed(events[-limit:]))

    def get_event_counts(self) -> dict[str, int]:
        """Get event counts by type.

        Returns:
            Dictionary mapping event type names to their counts.
        """
        return {k.value: v for k, v in self._event_count.items()}

    def clear_history(self) -> int:
        """Clear the event history.

        Returns:
            Number of events that were cleared.
        """
        count = len(self._event_history)
        self._event_history.clear()
        return count

    async def emit(
        self,
        event_type: EventType,
        source: str,
        data: Optional[dict[str, Any]] = None,
        correlation_id: str = "",
    ) -> int:
        """Convenience method to create and publish an event.

        Args:
            event_type: The type of event.
            source: The source component identifier.
            data: Optional event data payload.
            correlation_id: Optional correlation ID for linking events.

        Returns:
            Number of handlers notified.
        """
        event = Event(
            event_type=event_type,
            source=source,
            data=data or {},
            correlation_id=correlation_id,
        )
        return await self.publish(event)
