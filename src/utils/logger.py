"""Structured logging configuration for AutonomousAgent.

Provides a centralized logging setup with structured output, log levels,
file rotation, and contextual information injection for debugging multi-agent
workflow executions.
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


class StructuredFormatter(logging.Formatter):
    """Custom log formatter that produces structured log messages.

    Includes timestamp, level, module, and optional context fields
    in a consistent format suitable for log aggregation systems.

    Attributes:
        include_context: Whether to include extra context fields.
    """

    def __init__(self, include_context: bool = True) -> None:
        """Initialize the structured formatter.

        Args:
            include_context: Whether to include extra context fields in output.
        """
        super().__init__()
        self.include_context = include_context

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record into a structured string.

        Args:
            record: The log record to format.

        Returns:
            Formatted log string with timestamp, level, module, and message.
        """
        timestamp = datetime.fromtimestamp(record.created).isoformat()
        level = record.levelname
        module = record.module
        func = record.funcName
        line = record.lineno

        base = f"[{timestamp}] [{level:8s}] [{module}.{func}:{line}]"

        context_parts = []
        if self.include_context:
            for attr in ["agent_id", "workflow_id", "task_id", "step_id"]:
                val = getattr(record, attr, None)
                if val is not None:
                    context_parts.append(f"{attr}={val}")

        context_str = ""
        if context_parts:
            context_str = " " + " ".join(context_parts)

        return f"{base}{context_str} {record.getMessage()}"


def setup_logger(
    name: str = "autonomous_agent",
    level: str = "INFO",
    log_file: Optional[str] = None,
    include_context: bool = True,
) -> logging.Logger:
    """Configure and return a logger instance.

    Creates a logger with both console and optional file handlers,
    using the structured formatter for consistent output.

    Args:
        name: Logger name (typically the module name).
        level: Log level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_file: Optional file path for log output.
        include_context: Whether to include context fields in log output.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    if logger.handlers:
        return logger

    formatter = StructuredFormatter(include_context=include_context)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


class LogContext:
    """Context manager for adding contextual fields to log messages.

    Temporarily attaches extra attributes to log records within its scope,
    making it easy to trace which agent/workflow/task a log message belongs to.

    Usage:
        with LogContext(logger, workflow_id="wf-123", task_id="task-456"):
            logger.info("Processing task")  # Includes workflow_id and task_id

    Attributes:
        logger: The logger to annotate.
        context: Dictionary of context field names to values.
    """

    def __init__(self, logger: logging.Logger, **context: str) -> None:
        """Initialize the log context.

        Args:
            logger: The logger instance to add context to.
            **context: Keyword arguments representing context fields.
        """
        self.logger = logger
        self.context = context
        self._old_factory = logging.getLogRecordFactory()

    def __enter__(self) -> "LogContext":
        """Enter the context and install the custom record factory."""
        old_factory = self._old_factory
        context = self.context

        def record_factory(*args, **kwargs):
            record = old_factory(*args, **kwargs)
            for key, value in context.items():
                setattr(record, key, value)
            return record

        logging.setLogRecordFactory(record_factory)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit the context and restore the original record factory."""
        logging.setLogRecordFactory(self._old_factory)
