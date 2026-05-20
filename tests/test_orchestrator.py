"""Tests for the Orchestrator."""
import pytest

from src.orchestrator import Orchestrator


SAMPLE_WORKFLOW = """
metadata:
  name: Orchestrator Test
  version: "1.0.0"
steps:
  - id: step_1
    name: First Step
    step_type: transform
    dependencies: []
  - id: step_2
    name: Second Step
    step_type: transform
    dependencies:
      - step_1
"""


@pytest.mark.asyncio
async def test_orchestrator_initialization():
    orch = Orchestrator(max_parallel=3)
    await orch.initialize()
    assert orch.parser.is_running
    assert orch.scheduler.is_running
    await orch.shutdown()


@pytest.mark.asyncio
async def test_orchestrator_run_workflow():
    orch = Orchestrator(max_parallel=3)
    await orch.initialize()
    try:
        result = await orch.run_workflow(yaml_content=SAMPLE_WORKFLOW)
        assert "workflow_id" in result
        assert "status" in result
        assert "duration_seconds" in result
    finally:
        await orch.shutdown()


@pytest.mark.asyncio
async def test_orchestrator_stats():
    orch = Orchestrator()
    await orch.initialize()
    try:
        stats = orch.get_stats()
        assert "total_executions" in stats
        assert "agent_stats" in stats
        assert len(stats["agent_stats"]) == 6
    finally:
        await orch.shutdown()


@pytest.mark.asyncio
async def test_orchestrator_execution_history():
    orch = Orchestrator(max_parallel=3)
    await orch.initialize()
    try:
        await orch.run_workflow(yaml_content=SAMPLE_WORKFLOW)
        history = orch.get_execution_history()
        assert len(history) >= 1
        assert history[0]["workflow_name"] == "Orchestrator Test"
    finally:
        await orch.shutdown()
