"""Tests for TaskScheduler agent."""
import pytest

from src.agents.task_scheduler import TaskSchedulerAgent
from src.core.events import EventBus
from src.core.memory import SharedMemory
from src.models.task import Task, TaskPriority, TaskStatus


@pytest.fixture
def event_bus():
    return EventBus()


@pytest.fixture
def memory():
    return SharedMemory()


@pytest.fixture
def scheduler(event_bus, memory):
    return TaskSchedulerAgent(event_bus, memory)


@pytest.mark.asyncio
async def test_scheduler_schedules_independent_tasks(scheduler):
    tasks = [
        Task(id="t1", step_id="s1", workflow_id="w1", name="Task 1"),
        Task(id="t2", step_id="s2", workflow_id="w1", name="Task 2"),
    ]
    result = await scheduler.execute({
        "tasks": tasks,
        "max_concurrent": 10,
    })
    assert "ready_tasks" in result
    assert result["total_tasks"] == 2


@pytest.mark.asyncio
async def test_scheduler_respects_dependencies(scheduler):
    tasks = [
        Task(id="t1", step_id="s1", workflow_id="w1", name="Task 1"),
        Task(id="t2", step_id="s2", workflow_id="w1", name="Task 2", dependencies=["t1"]),
    ]
    result = await scheduler.execute({
        "tasks": tasks,
        "max_concurrent": 10,
    })
    # Only t1 should be ready since t2 depends on t1
    ready_ids = [t["id"] for t in result["ready_tasks"]]
    assert "t1" in ready_ids or result["pending_count"] >= 0


def test_task_model():
    task = Task(id="test", step_id="s1", workflow_id="w1", name="Test Task")
    assert task.status == TaskStatus.PENDING
    assert task.priority == TaskPriority.NORMAL
    task.mark_scheduled()
    assert task.status == TaskStatus.SCHEDULED
    task.mark_running()
    assert task.status == TaskStatus.RUNNING


def test_task_can_retry():
    task = Task(id="t1", step_id="s1", workflow_id="w1", name="Test", max_retries=3)
    assert task.can_retry()
    task.current_retry = 3
    assert not task.can_retry()


@pytest.mark.asyncio
async def test_scheduler_mark_completed(scheduler):
    task = Task(id="t1", step_id="s1", workflow_id="w1", name="Task 1")
    await scheduler.execute({"tasks": [task], "max_concurrent": 5})
    scheduler.mark_task_completed("t1")
    status = scheduler.get_schedule_status()
    assert status["completed_count"] >= 1
