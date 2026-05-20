"""Tests for AgentCoordinator agent."""
import pytest

from src.agents.agent_coordinator import AgentCoordinatorAgent, SubAgent
from src.core.events import EventBus
from src.core.memory import SharedMemory


@pytest.fixture
def event_bus():
    return EventBus()


@pytest.fixture
def memory():
    return SharedMemory()


@pytest.fixture
def coordinator(event_bus, memory):
    return AgentCoordinatorAgent(event_bus, memory)


@pytest.mark.asyncio
async def test_coordinator_executes_tasks(coordinator):
    tasks = [
        {"task_id": "t1", "task_type": "default", "data": "hello"},
        {"task_id": "t2", "task_type": "default", "data": "world"},
    ]
    result = await coordinator.execute({"tasks": tasks, "max_parallel": 5})
    assert result["total"] == 2
    assert result["completed"] + result["failed"] == 2


@pytest.mark.asyncio
async def test_coordinator_custom_handler(coordinator):
    async def custom_handler(data):
        return {"success": True, "output": f"custom: {data.get('data', '')}"}

    coordinator.register_handler("custom", custom_handler)
    tasks = [{"task_id": "c1", "task_type": "custom", "data": "test"}]
    result = await coordinator.execute({"tasks": tasks, "max_parallel": 5})
    assert result["completed"] == 1


def test_sub_agent():
    async def handler(data):
        return {"success": True}

    sa = SubAgent("id1", "TestAgent", handler)
    assert sa.state == "idle"
    assert sa.tasks_completed == 0


@pytest.mark.asyncio
async def test_coordinator_stats(coordinator):
    tasks = [{"task_id": "s1", "task_type": "default"}]
    await coordinator.execute({"tasks": tasks, "max_parallel": 5})
    stats = coordinator.get_coordination_stats()
    assert stats["total_executions"] >= 1
