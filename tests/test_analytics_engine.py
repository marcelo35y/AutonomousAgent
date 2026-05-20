"""Tests for AnalyticsEngine agent."""
import pytest

from src.agents.analytics_engine import AnalyticsEngineAgent
from src.core.events import EventBus
from src.core.memory import SharedMemory


@pytest.fixture
def event_bus():
    return EventBus()


@pytest.fixture
def memory():
    return SharedMemory()


@pytest.fixture
def analytics(event_bus, memory):
    return AnalyticsEngineAgent(event_bus, memory)


@pytest.mark.asyncio
async def test_analytics_workflow_lifecycle(analytics):
    # Start
    await analytics.execute({
        "action": "start_workflow",
        "workflow_id": "wf1",
        "workflow_name": "Test",
        "steps_total": 3,
    })
    # End
    result = await analytics.execute({
        "action": "end_workflow",
        "workflow_id": "wf1",
        "status": "completed",
    })
    assert result["success"]
    assert "duration" in result


@pytest.mark.asyncio
async def test_analytics_record_tokens(analytics):
    await analytics.execute({
        "action": "start_workflow",
        "workflow_id": "wf2",
        "workflow_name": "Token Test",
    })
    result = await analytics.execute({
        "action": "record_tokens",
        "workflow_id": "wf2",
        "step_id": "s1",
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "model": "gpt-4",
    })
    assert result["success"]
    assert result["total_tokens"] == 150


@pytest.mark.asyncio
async def test_analytics_get_summary(analytics):
    result = await analytics.execute({"action": "get_summary"})
    assert result["success"]
    assert "total_workflows" in result


@pytest.mark.asyncio
async def test_analytics_generate_report(analytics):
    await analytics.execute({
        "action": "start_workflow",
        "workflow_id": "wf3",
        "workflow_name": "Report Test",
        "steps_total": 2,
    })
    result = await analytics.execute({"action": "generate_report"})
    assert result["success"]
    assert "summary" in result
