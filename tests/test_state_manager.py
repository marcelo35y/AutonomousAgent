"""Tests for StateManager agent."""
import pytest

from src.agents.state_manager import StateManagerAgent
from src.core.events import EventBus
from src.core.memory import SharedMemory


@pytest.fixture
def event_bus():
    return EventBus()


@pytest.fixture
def memory():
    return SharedMemory()


@pytest.fixture
def state_manager(event_bus, memory):
    return StateManagerAgent(event_bus, memory)


@pytest.mark.asyncio
async def test_state_manager_update_and_get(state_manager):
    await state_manager.execute({
        "action": "update",
        "workflow_id": "wf1",
        "state": {"step": 1, "data": "hello"},
    })
    result = await state_manager.execute({
        "action": "get",
        "workflow_id": "wf1",
    })
    assert result["success"]
    assert result["state"]["step"] == 1


@pytest.mark.asyncio
async def test_state_manager_checkpoint_and_restore(state_manager):
    await state_manager.execute({
        "action": "update",
        "workflow_id": "wf2",
        "state": {"progress": 50},
    })
    cp_result = await state_manager.execute({
        "action": "checkpoint",
        "workflow_id": "wf2",
        "description": "midpoint",
    })
    assert cp_result["success"]
    cp_id = cp_result["checkpoint_id"]

    # Update state
    await state_manager.execute({
        "action": "update",
        "workflow_id": "wf2",
        "state": {"progress": 100},
    })

    # Restore
    restore = await state_manager.execute({
        "action": "restore",
        "checkpoint_id": cp_id,
    })
    assert restore["success"]
    assert restore["state"]["progress"] == 50


@pytest.mark.asyncio
async def test_state_manager_delete(state_manager):
    await state_manager.execute({
        "action": "update",
        "workflow_id": "wf3",
        "state": {"x": 1},
    })
    result = await state_manager.execute({
        "action": "delete",
        "workflow_id": "wf3",
    })
    assert result["success"]
    assert result["state_deleted"]
