"""Configuration management for AutonomousAgent.

Loads configuration from environment variables and .env files using
pydantic-settings. Provides typed configuration with validation and defaults
for all system components.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

try:
    from pydantic_settings import BaseSettings

    class AppConfig(BaseSettings):
        """Main application configuration.

        Loads from environment variables and .env files. All settings
        can be overridden via environment variables with the prefix 'AA_'.
        """
        # General
        app_name: str = Field(default="AutonomousAgent", description="Application name")
        version: str = Field(default="1.0.0", description="Application version")
        debug: bool = Field(default=False, description="Debug mode")
        log_level: str = Field(default="INFO", description="Logging level")

        # Workflow
        workflows_dir: str = Field(default="workflows", description="Workflows directory")
        max_parallel_steps: int = Field(default=5, description="Max concurrent workflow steps")
        default_timeout: int = Field(default=300, description="Default step timeout")

        # Agent settings
        max_agents: int = Field(default=10, description="Maximum agents")
        agent_heartbeat_timeout: int = Field(default=60, description="Heartbeat timeout")
        checkpoint_interval: int = Field(default=30, description="Checkpoint interval seconds")
        max_checkpoints: int = Field(default=50, description="Max checkpoints per workflow")

        # Recovery
        max_retries: int = Field(default=3, description="Global max retries")
        retry_base_delay: float = Field(default=1.0, description="Retry base delay")
        retry_max_delay: float = Field(default=60.0, description="Retry max delay")
        circuit_breaker_threshold: int = Field(default=5, description="Circuit breaker threshold")

        # LLM
        llm_api_key: str = Field(default="", description="LLM API key")
        llm_base_url: str = Field(default="https://api.openai.com/v1", description="LLM base URL")
        llm_model: str = Field(default="gpt-4", description="Default LLM model")
        llm_max_tokens: int = Field(default=4096, description="LLM max tokens")
        llm_temperature: float = Field(default=0.7, description="LLM temperature")

        # Storage
        state_dir: str = Field(default=".state", description="State storage directory")

        model_config = {"env_prefix": "AA_", "env_file": ".env", "env_file_encoding": "utf-8"}

        def get_llm_config(self) -> dict:
            """Get LLM configuration as a dictionary."""
            return {
                "api_key": self.llm_api_key,
                "base_url": self.llm_base_url,
                "model": self.llm_model,
                "max_tokens": self.llm_max_tokens,
                "temperature": self.llm_temperature,
            }

except ImportError:

    class AppConfig(BaseModel):  # type: ignore[no-redef]
        """Fallback config model without pydantic-settings."""
        app_name: str = "AutonomousAgent"
        version: str = "1.0.0"
        debug: bool = False
        log_level: str = "INFO"
        workflows_dir: str = "workflows"
        max_parallel_steps: int = 5
        default_timeout: int = 300
        max_agents: int = 10
        agent_heartbeat_timeout: int = 60
        checkpoint_interval: int = 30
        max_checkpoints: int = 50
        max_retries: int = 3
        retry_base_delay: float = 1.0
        retry_max_delay: float = 60.0
        circuit_breaker_threshold: int = 5
        llm_api_key: str = ""
        llm_base_url: str = "https://api.openai.com/v1"
        llm_model: str = "gpt-4"
        llm_max_tokens: int = 4096
        llm_temperature: float = 0.7
        state_dir: str = ".state"

        def get_llm_config(self) -> dict:
            """Get LLM configuration as a dictionary."""
            return {
                "api_key": self.llm_api_key,
                "base_url": self.llm_base_url,
                "model": self.llm_model,
                "max_tokens": self.llm_max_tokens,
                "temperature": self.llm_temperature,
            }


def load_config(env_file: Optional[str] = None) -> AppConfig:
    """Load application configuration from environment and .env file.

    Args:
        env_file: Optional path to .env file. Uses default if not specified.

    Returns:
        AppConfig instance with loaded settings.
    """
    try:
        if env_file:
            return AppConfig(_env_file=env_file)
        return AppConfig()
    except Exception:
        return AppConfig()


# Global config singleton
_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """Get or create the global configuration instance.

    Returns:
        The global AppConfig singleton.
    """
    global _config
    if _config is None:
        _config = load_config()
    return _config


def reset_config() -> None:
    """Reset the global configuration (for testing)."""
    global _config
    _config = None
