"""StateManager agent for persistent state management, checkpointing, and rollback.

This agent provides comprehensive state management for workflow executions,
including creating checkpoints at key points, restoring from checkpoints
after failures, and managing state transitions with transaction-like semantics.
"""
from __future__ import annotations

import asyncio
import copy
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from src.agents.base import BaseAgent
from src.core.events import EventBus, EventType
from src.core.memory import SharedMemory
from src.models.agent import AgentConfig, AgentType


class Checkpoint:
    """Represents a point-in-time snapshot of workflow execution state.

    Attributes:
        checkpoint_id: Unique identifier for this checkpoint.
        workflow_id: The workflow this checkpoint belongs to.
        created_at: When the checkpoint was created.
        state_data: The full state snapshot.
        step_index: Index of the step that was about to execute.
        description: Human-readable description of the checkpoint.
        size_bytes: Approximate size of the state data in bytes.
    """

    def __init__(
        self,
        checkpoint_id: str,
        workflow_id: str,
        state_data: dict[str, Any],
        step_index: int = 0,
        description: str = "",
    ) -> None:
        """Initialize a checkpoint.

        Args:
            checkpoint_id: Unique checkpoint identifier.
            workflow_id: Parent workflow ID.
            state_data: State snapshot data.
            step_index: Step index at checkpoint time.
            description: Human-readable description.
        """
        self.checkpoint_id = checkpoint_id
        self.workflow_id = workflow_id
        self.created_at = datetime.utcnow()
        self.state_data = copy.deepcopy(state_data)
        self.step_index = step_index
        self.description = description
        self.size_bytes = len(json.dumps(state_data, default=str).encode())

    def to_dict(self) -> dict[str, Any]:
        """Serialize checkpoint to dictionary.

        Returns:
            Dictionary representation of the checkpoint.
        """
        return {
            "checkpoint_id": self.checkpoint_id,
            "workflow_id": self.workflow_id,
            "created_at": self.created_at.isoformat(),
            "step_index": self.step_index,
            "description": self.description,
            "size_bytes": self.size_bytes,
        }


class StateManagerAgent(BaseAgent):
    """Agent managing workflow state persistence, checkpointing, and rollback.

    Provides transactional state management with:
    - Automatic checkpointing at configurable intervals
    - Manual checkpoint creation at critical points
    - State rollback to any previous checkpoint
    - State export/import for debugging and replay
    - Concurrent state access with locking

    Attributes:
        _checkpoints: Map of checkpoint IDs to Checkpoint objects.
        _workflow_states: Current state for each active workflow.
        _checkpoint_order: Ordered list of checkpoint IDs per workflow.
        _max_checkpoints: Maximum checkpoints to retain per workflow.
        _persist_path: Optional file path for persisting checkpoints.
    """

    def __init__(self, event_bus: EventBus, memory: SharedMemory) -> None:
        """Initialize the StateManager agent.

        Args:
            event_bus: Shared event bus for state events.
            memory: Shared memory for state storage.
        """
        config = AgentConfig(
            agent_type=AgentType.STATE_MANAGER,
            name="StateManager",
            description="Persistent state management, checkpointing, and rollback",
            max_concurrent_tasks=1,
        )
        super().__init__(config, event_bus, memory)
        self._checkpoints: dict[str, Checkpoint] = {}
        self._workflow_states: dict[str, dict[str, Any]] = {}
        self._checkpoint_order: dict[str, list[str]] = {}
        self._max_checkpoints: int = 50
        self._persist_path: Optional[str] = None
        self._state_lock = asyncio.Lock()

    async def execute(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Execute a state management operation.

        Args:
            input_data: Must contain 'action' and action-specific parameters.
                Actions: 'checkpoint', 'restore', 'update', 'get', 'delete',
                'list_checkpoints', 'export', 'import_state'.

        Returns:
            Operation-specific result dictionary.
        """
        action = input_data.get("action", "get")

        action_map = {
            "checkpoint": self._create_checkpoint,
            "restore": self._restore_checkpoint,
            "update": self._update_state,
            "get": self._get_state,
            "delete": self._delete_state,
            "list_checkpoints": self._list_checkpoints,
            "export": self._export_state,
            "import_state": self._import_state,
            "rollback": self._rollback,
        }

        handler = action_map.get(action)
        if handler is None:
            return {"success": False, "error": f"Unknown action: {action}"}

        return await handler(input_data)

    async def _create_checkpoint(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Create a state checkpoint for a workflow.

        Args:
            input_data: Must contain 'workflow_id', optionally 'description'.

        Returns:
            Dictionary with 'checkpoint_id' and checkpoint metadata.
        """
        workflow_id = input_data["workflow_id"]
        description = input_data.get("description", "")

        async with self._state_lock:
            state = copy.deepcopy(
                self._workflow_states.get(workflow_id, {})
            )
            # Also capture shared memory state
            mem_snapshot = await self.memory.get_namespace_snapshot("default")
            state["_shared_memory"] = mem_snapshot

            checkpoint_id = f"cp-{workflow_id}-{int(time.time() * 1000)}"
            checkpoint = Checkpoint(
                checkpoint_id=checkpoint_id,
                workflow_id=workflow_id,
                state_data=state,
                step_index=input_data.get("step_index", 0),
                description=description,
            )

            self._checkpoints[checkpoint_id] = checkpoint
            if workflow_id not in self._checkpoint_order:
                self._checkpoint_order[workflow_id] = []
            self._checkpoint_order[workflow_id].append(checkpoint_id)

            # Enforce max checkpoints limit
            self._enforce_checkpoint_limit(workflow_id)

            await self.publish_event(EventType.CHECKPOINT_CREATED, {
                "checkpoint_id": checkpoint_id,
                "workflow_id": workflow_id,
                "description": description,
            })

            return {
                "success": True,
                "checkpoint_id": checkpoint_id,
                "workflow_id": workflow_id,
                "size_bytes": checkpoint.size_bytes,
                "_tokens_consumed": 0,
            }

    async def _restore_checkpoint(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Restore workflow state from a checkpoint.

        Args:
            input_data: Must contain 'checkpoint_id' or 'workflow_id' (restores latest).

        Returns:
            Dictionary with 'state' and checkpoint metadata.
        """
        checkpoint_id = input_data.get("checkpoint_id")
        workflow_id = input_data.get("workflow_id")

        async with self._state_lock:
            if checkpoint_id is None and workflow_id:
                # Restore to latest checkpoint for this workflow
                order = self._checkpoint_order.get(workflow_id, [])
                if not order:
                    return {"success": False, "error": f"No checkpoints for workflow {workflow_id}"}
                checkpoint_id = order[-1]

            checkpoint = self._checkpoints.get(checkpoint_id)
            if checkpoint is None:
                return {"success": False, "error": f"Checkpoint not found: {checkpoint_id}"}

            self._workflow_states[checkpoint.workflow_id] = copy.deepcopy(checkpoint.state_data)

            await self.publish_event(EventType.CHECKPOINT_RESTORED, {
                "checkpoint_id": checkpoint_id,
                "workflow_id": checkpoint.workflow_id,
            })

            return {
                "success": True,
                "checkpoint_id": checkpoint_id,
                "workflow_id": checkpoint.workflow_id,
                "step_index": checkpoint.step_index,
                "state": checkpoint.state_data,
                "_tokens_consumed": 0,
            }

    async def _update_state(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Update the current state for a workflow.

        Args:
            input_data: Must contain 'workflow_id' and 'state' (dict to merge).

        Returns:
            Dictionary with success status and updated state size.
        """
        workflow_id = input_data["workflow_id"]
        updates = input_data.get("state", {})

        async with self._state_lock:
            if workflow_id not in self._workflow_states:
                self._workflow_states[workflow_id] = {}

            self._workflow_states[workflow_id].update(updates)

            return {
                "success": True,
                "workflow_id": workflow_id,
                "state_size": len(self._workflow_states[workflow_id]),
                "_tokens_consumed": 0,
            }

    async def _get_state(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Retrieve the current state for a workflow.

        Args:
            input_data: Must contain 'workflow_id'.

        Returns:
            Dictionary with the current workflow state.
        """
        workflow_id = input_data["workflow_id"]

        state = self._workflow_states.get(workflow_id, {})
        return {
            "success": True,
            "workflow_id": workflow_id,
            "state": copy.deepcopy(state),
            "_tokens_consumed": 0,
        }

    async def _delete_state(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Delete state and checkpoints for a workflow.

        Args:
            input_data: Must contain 'workflow_id'.

        Returns:
            Dictionary with counts of deleted items.
        """
        workflow_id = input_data["workflow_id"]

        async with self._state_lock:
            state_deleted = workflow_id in self._workflow_states
            self._workflow_states.pop(workflow_id, None)

            checkpoint_ids = self._checkpoint_order.pop(workflow_id, [])
            for cid in checkpoint_ids:
                self._checkpoints.pop(cid, None)

            return {
                "success": True,
                "state_deleted": state_deleted,
                "checkpoints_deleted": len(checkpoint_ids),
                "_tokens_consumed": 0,
            }

    async def _list_checkpoints(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """List all checkpoints for a workflow.

        Args:
            input_data: Must contain 'workflow_id'.

        Returns:
            Dictionary with list of checkpoint metadata.
        """
        workflow_id = input_data["workflow_id"]

        order = self._checkpoint_order.get(workflow_id, [])
        checkpoints = []
        for cid in order:
            cp = self._checkpoints.get(cid)
            if cp:
                checkpoints.append(cp.to_dict())

        return {
            "success": True,
            "workflow_id": workflow_id,
            "checkpoints": checkpoints,
            "count": len(checkpoints),
            "_tokens_consumed": 0,
        }

    async def _export_state(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Export workflow state and checkpoints for debugging.

        Args:
            input_data: Must contain 'workflow_id', optionally 'format' (json).

        Returns:
            Dictionary with exported state and checkpoint data.
        """
        workflow_id = input_data["workflow_id"]

        state = self._workflow_states.get(workflow_id, {})
        checkpoints = [
            self._checkpoints[cid].state_data
            for cid in self._checkpoint_order.get(workflow_id, [])
            if cid in self._checkpoints
        ]

        return {
            "success": True,
            "workflow_id": workflow_id,
            "state": copy.deepcopy(state),
            "checkpoints": checkpoints,
            "_tokens_consumed": 0,
        }

    async def _import_state(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Import workflow state from exported data.

        Args:
            input_data: Must contain 'workflow_id' and 'state'.

        Returns:
            Dictionary with success status.
        """
        workflow_id = input_data["workflow_id"]
        state = input_data.get("state", {})

        async with self._state_lock:
            self._workflow_states[workflow_id] = copy.deepcopy(state)
            return {"success": True, "workflow_id": workflow_id, "_tokens_consumed": 0}

    async def _rollback(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Rollback to the previous checkpoint for a workflow.

        Args:
            input_data: Must contain 'workflow_id'.

        Returns:
            Dictionary with rollback result or error.
        """
        workflow_id = input_data["workflow_id"]

        order = self._checkpoint_order.get(workflow_id, [])
        if len(order) < 2:
            return {"success": False, "error": "Not enough checkpoints for rollback"}

        # Remove current checkpoint and restore to previous
        current_id = order.pop()
        self._checkpoints.pop(current_id, None)

        previous_id = order[-1]
        return await self._restore_checkpoint({"checkpoint_id": previous_id})

    def _enforce_checkpoint_limit(self, workflow_id: str) -> None:
        """Remove oldest checkpoints if the limit is exceeded.

        Args:
            workflow_id: The workflow to enforce limits on.
        """
        order = self._checkpoint_order.get(workflow_id, [])
        while len(order) > self._max_checkpoints:
            old_id = order.pop(0)
            self._checkpoints.pop(old_id, None)

    def get_stats(self) -> dict[str, Any]:
        """Get state manager statistics.

        Returns:
            Dictionary with checkpoint and state counts.
        """
        return {
            "total_checkpoints": len(self._checkpoints),
            "active_workflows": len(self._workflow_states),
            "total_state_size": sum(
                len(json.dumps(s, default=str).encode())
                for s in self._workflow_states.values()
            ),
        }
