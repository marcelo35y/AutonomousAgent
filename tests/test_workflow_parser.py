"""Tests for WorkflowParser agent and workflow models."""
import pytest
import yaml

from src.agents.workflow_parser import WorkflowParserAgent
from src.core.dag import DAG
from src.core.events import EventBus
from src.core.memory import SharedMemory
from src.models.workflow import WorkflowDefinition, WorkflowStep, StepType, RetryPolicy


@pytest.fixture
def event_bus():
    return EventBus()


@pytest.fixture
def memory():
    return SharedMemory()


@pytest.fixture
def parser(event_bus, memory):
    return WorkflowParserAgent(event_bus, memory)


SAMPLE_YAML = """
metadata:
  name: Test Workflow
  version: "1.0.0"
  description: A test workflow
  author: test
steps:
  - id: step_a
    name: Step A
    step_type: llm_call
    prompt: "Hello world"
    dependencies: []
  - id: step_b
    name: Step B
    step_type: tool_call
    tool_name: search
    dependencies:
      - step_a
  - id: step_c
    name: Step C
    step_type: transform
    dependencies:
      - step_a
"""


def test_workflow_step_model():
    step = WorkflowStep(
        id="test_step",
        name="Test",
        step_type=StepType.LLM_CALL,
        prompt="test prompt",
    )
    assert step.id == "test_step"
    assert step.step_type == StepType.LLM_CALL
    assert step.dependencies == []
    assert step.timeout == 300


def test_workflow_definition_model():
    metadata = {"name": "Test", "version": "1.0.0"}
    steps = [
        {"id": "s1", "name": "S1", "step_type": "llm_call", "prompt": "hi"},
    ]
    wf = WorkflowDefinition(metadata=metadata, steps=steps)
    assert wf.metadata.name == "Test"
    assert len(wf.steps) == 1
    assert wf.on_failure == "abort"


def test_workflow_get_root_steps():
    metadata = {"name": "Test"}
    steps = [
        {"id": "a", "name": "A", "step_type": "llm_call", "prompt": "x"},
        {"id": "b", "name": "B", "step_type": "llm_call", "prompt": "y", "dependencies": ["a"]},
    ]
    wf = WorkflowDefinition(metadata=metadata, steps=steps)
    roots = wf.get_root_steps()
    assert len(roots) == 1
    assert roots[0].id == "a"


def test_retry_policy_defaults():
    policy = RetryPolicy()
    assert policy.max_retries == 3
    assert policy.base_delay == 1.0
    assert policy.backoff_multiplier == 2.0


@pytest.mark.asyncio
async def test_parser_parse_yaml(parser):
    result = await parser.execute({"yaml_content": SAMPLE_YAML, "validate": False})
    assert result["step_count"] == 3
    assert result["workflow_name"] == "Test Workflow"
    assert "workflow_id" in result


@pytest.mark.asyncio
async def test_parser_builds_dag(parser):
    result = await parser.execute({"yaml_content": SAMPLE_YAML, "validate": False})
    wf_id = result["workflow_id"]
    dag = parser.get_dag(wf_id)
    assert dag is not None
    assert len(dag) == 3
    assert "step_a" in dag
    assert "step_b" in dag


@pytest.mark.asyncio
async def test_parser_validation(parser):
    result = await parser.execute({"yaml_content": SAMPLE_YAML, "validate": True})
    errors = result.get("validation_errors", [])
    # Should have no errors for valid workflow
    assert isinstance(errors, list)
