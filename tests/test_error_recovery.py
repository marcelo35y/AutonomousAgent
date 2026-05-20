"""Tests for ErrorRecovery agent and circuit breaker."""
import pytest

from src.agents.error_recovery import ErrorRecoveryAgent, RetryStrategy, CircuitBreaker
from src.core.events import EventBus
from src.core.memory import SharedMemory


@pytest.fixture
def event_bus():
    return EventBus()


@pytest.fixture
def memory():
    return SharedMemory()


@pytest.fixture
def recovery(event_bus, memory):
    return ErrorRecoveryAgent(event_bus, memory)


def test_retry_strategy_delay():
    strategy = RetryStrategy(max_retries=3, base_delay=1.0, backoff_multiplier=2.0, jitter=False)
    assert strategy.get_delay(0) == 1.0
    assert strategy.get_delay(1) == 2.0
    assert strategy.get_delay(2) == 4.0


def test_retry_strategy_should_retry():
    strategy = RetryStrategy(max_retries=3)
    assert strategy.should_retry(0, "TimeoutError")
    assert not strategy.should_retry(3, "TimeoutError")
    assert not strategy.should_retry(0, "ValidationError")


def test_circuit_breaker():
    cb = CircuitBreaker(failure_threshold=3, recovery_timeout=1.0)
    assert cb.state == "closed"
    assert cb.allow_request()

    for _ in range(3):
        cb.record_failure()
    assert cb.state == "open"
    assert not cb.allow_request()


def test_circuit_breaker_recovery():
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.01)
    cb.record_failure()
    cb.record_failure()
    assert cb.state == "open"

    import time
    time.sleep(0.02)
    assert cb.allow_request()
    assert cb.state == "half_open"

    cb.record_success()
    cb.record_success()
    assert cb.state == "closed"


@pytest.mark.asyncio
async def test_error_recovery_handle(recovery):
    result = await recovery.execute({
        "action": "handle_error",
        "error": "Connection timeout",
        "error_type": "TimeoutError",
        "task_id": "t1",
        "task_type": "llm_call",
        "attempt": 0,
    })
    assert result["action"] == "retry"
    assert result["success"]
    assert result["attempt"] == 1
