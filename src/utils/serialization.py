"""Serialization utilities for converting models to/from various formats.

Provides helper functions for serializing Pydantic models and complex Python
objects to JSON, YAML, and dictionary formats, as well as deserialization
with validation and error handling.
"""
from __future__ import annotations

import json
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

import yaml
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class SerializationError(Exception):
    """Raised when serialization or deserialization fails."""
    pass


def model_to_dict(model: BaseModel, exclude_none: bool = True) -> dict[str, Any]:
    """Convert a Pydantic model to a plain dictionary.

    Handles nested models, enums, datetime objects, and None values
    appropriately for serialization.

    Args:
        model: The Pydantic model instance to convert.
        exclude_none: Whether to exclude None values from the output.

    Returns:
        Dictionary representation of the model.

    Raises:
        SerializationError: If the model cannot be serialized.
    """
    try:
        return model.model_dump(exclude_none=exclude_none)
    except Exception as e:
        raise SerializationError(f"Failed to serialize model: {e}") from e


def model_to_json(model: BaseModel, indent: int = 2, exclude_none: bool = True) -> str:
    """Convert a Pydantic model to a JSON string.

    Args:
        model: The Pydantic model instance to convert.
        indent: Number of spaces for JSON indentation.
        exclude_none: Whether to exclude None values from the output.

    Returns:
        JSON string representation of the model.

    Raises:
        SerializationError: If the model cannot be serialized.
    """
    try:
        return model.model_dump_json(indent=indent, exclude_none=exclude_none)
    except Exception as e:
        raise SerializationError(f"Failed to serialize model to JSON: {e}") from e


def dict_to_model(data: dict[str, Any], model_class: Type[T]) -> T:
    """Create a Pydantic model instance from a dictionary.

    Args:
        data: Dictionary with model field values.
        model_class: The Pydantic model class to instantiate.

    Returns:
        An instance of the specified model class.

    Raises:
        SerializationError: If the data doesn't match the model schema.
    """
    try:
        return model_class.model_validate(data)
    except Exception as e:
        raise SerializationError(f"Failed to deserialize to {model_class.__name__}: {e}") from e


def json_to_model(json_str: str, model_class: Type[T]) -> T:
    """Create a Pydantic model instance from a JSON string.

    Args:
        json_str: JSON string to parse.
        model_class: The Pydantic model class to instantiate.

    Returns:
        An instance of the specified model class.

    Raises:
        SerializationError: If the JSON is invalid or doesn't match the schema.
    """
    try:
        return model_class.model_validate_json(json_str)
    except Exception as e:
        raise SerializationError(f"Failed to deserialize JSON to {model_class.__name__}: {e}") from e


def model_to_yaml(model: BaseModel, exclude_none: bool = True) -> str:
    """Convert a Pydantic model to a YAML string.

    Args:
        model: The Pydantic model instance to convert.
        exclude_none: Whether to exclude None values from the output.

    Returns:
        YAML string representation of the model.

    Raises:
        SerializationError: If the model cannot be serialized.
    """
    try:
        data = model.model_dump(exclude_none=exclude_none)
        return yaml.dump(data, default_flow_style=False, sort_keys=False)
    except Exception as e:
        raise SerializationError(f"Failed to serialize model to YAML: {e}") from e


def yaml_to_model(yaml_str: str, model_class: Type[T]) -> T:
    """Create a Pydantic model instance from a YAML string.

    Args:
        yaml_str: YAML string to parse.
        model_class: The Pydantic model class to instantiate.

    Returns:
        An instance of the specified model class.

    Raises:
        SerializationError: If the YAML is invalid or doesn't match the schema.
    """
    try:
        data = yaml.safe_load(yaml_str)
        return model_class.model_validate(data)
    except Exception as e:
        raise SerializationError(f"Failed to deserialize YAML to {model_class.__name__}: {e}") from e


def save_model(model: BaseModel, path: str, format: str = "json") -> None:
    """Save a Pydantic model to a file.

    Args:
        model: The model to save.
        path: File path to save to.
        format: Output format ('json' or 'yaml').

    Raises:
        SerializationError: If the model cannot be saved.
        ValueError: If the format is not supported.
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        if format == "json":
            content = model_to_json(model)
        elif format == "yaml":
            content = model_to_yaml(model)
        else:
            raise ValueError(f"Unsupported format: {format}. Use 'json' or 'yaml'.")

        file_path.write_text(content)
    except SerializationError:
        raise
    except Exception as e:
        raise SerializationError(f"Failed to save model to {path}: {e}") from e


def load_model(path: str, model_class: Type[T], format: Optional[str] = None) -> T:
    """Load a Pydantic model from a file.

    Args:
        path: File path to load from.
        model_class: The Pydantic model class to instantiate.
        format: Input format ('json' or 'yaml'). Auto-detected from extension if None.

    Returns:
        An instance of the specified model class.

    Raises:
        SerializationError: If the file cannot be loaded.
        FileNotFoundError: If the file doesn't exist.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    content = file_path.read_text()

    if format is None:
        suffix = file_path.suffix.lower()
        if suffix in (".yaml", ".yml"):
            format = "yaml"
        else:
            format = "json"

    if format == "json":
        return json_to_model(content, model_class)
    elif format == "yaml":
        return yaml_to_model(content, model_class)
    else:
        raise ValueError(f"Unsupported format: {format}")


def sanitize_for_json(obj: Any) -> Any:
    """Recursively sanitize an object for JSON serialization.

    Converts datetime objects to ISO strings, Enums to their values,
    sets to lists, and handles other non-serializable types.

    Args:
        obj: The object to sanitize.

    Returns:
        A JSON-serializable version of the object.
    """
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [sanitize_for_json(item) for item in obj]
    elif isinstance(obj, datetime):
        return obj.isoformat()
    elif isinstance(obj, Enum):
        return obj.value
    elif isinstance(obj, set):
        return sorted(sanitize_for_json(item) for item in obj)
    elif isinstance(obj, Path):
        return str(obj)
    elif hasattr(obj, "__dict__"):
        return sanitize_for_json(vars(obj))
    return obj
