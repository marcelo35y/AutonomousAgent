"""LLM client with token tracking and rate limiting.

This module provides an abstraction layer for interacting with LLM APIs.
It handles request formatting, response parsing, token counting, rate
limiting, and automatic retries with exponential backoff.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from pydantic import BaseModel, Field


class LLMResponse(BaseModel):
    """Structured response from an LLM API call.

    Attributes:
        content: The generated text content.
        model: The model that generated the response.
        prompt_tokens: Number of tokens in the input prompt.
        completion_tokens: Number of tokens in the output.
        total_tokens: Total tokens consumed.
        finish_reason: Why the model stopped generating.
        latency_seconds: Time taken for the API call.
        raw_response: The original API response dictionary.
    """

    content: str = Field(description="Generated text")
    model: str = Field(default="unknown", description="Model used")
    prompt_tokens: int = Field(default=0, description="Input tokens")
    completion_tokens: int = Field(default=0, description="Output tokens")
    total_tokens: int = Field(default=0, description="Total tokens")
    finish_reason: str = Field(default="stop", description="Stop reason")
    latency_seconds: float = Field(default=0.0, description="API call latency")
    raw_response: dict[str, Any] = Field(default_factory=dict, description="Raw API response")


class TokenBucket:
    """Token bucket rate limiter for API calls.

    Implements the token bucket algorithm to control the rate of API requests.

    Attributes:
        capacity: Maximum number of tokens in the bucket.
        refill_rate: Number of tokens added per second.
        tokens: Current number of available tokens.
        last_refill: Timestamp of the last token refill.
    """

    def __init__(self, capacity: float, refill_rate: float) -> None:
        """Initialize the token bucket.

        Args:
            capacity: Maximum tokens the bucket can hold.
            refill_rate: Tokens added per second.
        """
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = capacity
        self.last_refill = time.time()

    def consume(self, tokens: float = 1.0) -> bool:
        """Attempt to consume tokens from the bucket.

        Args:
            tokens: Number of tokens to consume.

        Returns:
            True if tokens were available and consumed, False otherwise.
        """
        self._refill()
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False

    def _refill(self) -> None:
        """Refill tokens based on elapsed time since last refill."""
        now = time.time()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now

    @property
    def wait_time(self) -> float:
        """Calculate time to wait before tokens are available.

        Returns:
            Seconds until at least one token is available.
        """
        self._refill()
        if self.tokens >= 1.0:
            return 0.0
        return (1.0 - self.tokens) / self.refill_rate


@dataclass
class LLMConfig:
    """Configuration for the LLM client.

    Attributes:
        api_key: API authentication key.
        base_url: Base URL for the API endpoint.
        model: Default model identifier.
        max_tokens: Maximum tokens per response.
        temperature: Sampling temperature.
        timeout: Request timeout in seconds.
        max_retries: Maximum retry attempts for failed requests.
        requests_per_minute: Rate limit for API requests.
        tokens_per_minute: Rate limit for token consumption.
    """

    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4"
    max_tokens: int = 4096
    temperature: float = 0.7
    timeout: int = 60
    max_retries: int = 3
    requests_per_minute: int = 60
    tokens_per_minute: int = 100000


class LLMClient:
    """Client for interacting with LLM APIs with built-in tracking.

    Provides a high-level interface for making LLM API calls with automatic
    token tracking, rate limiting, retries, and usage statistics.

    Attributes:
        config: LLM client configuration.
        _total_prompt_tokens: Cumulative prompt tokens consumed.
        _total_completion_tokens: Cumulative completion tokens generated.
        _total_requests: Total number of API requests made.
        _rate_limiter: Token bucket for rate limiting.
        _request_times: List of request timestamps for rate tracking.
    """

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        """Initialize the LLM client.

        Args:
            config: Optional configuration. Uses defaults if not provided.
        """
        self.config = config or LLMConfig()
        self._total_prompt_tokens: int = 0
        self._total_completion_tokens: int = 0
        self._total_requests: int = 0
        self._rate_limiter = TokenBucket(
            capacity=self.config.requests_per_minute,
            refill_rate=self.config.requests_per_minute / 60.0,
        )
        self._request_times: list[float] = []
        self._call_history: list[dict[str, Any]] = []

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        """Generate a response from the LLM.

        Makes an API call to the configured LLM endpoint with the given
        prompt and parameters. Handles rate limiting and retries automatically.

        Args:
            prompt: The user prompt to send.
            system_prompt: Optional system prompt for context/instructions.
            model: Model override (uses config default if not specified).
            max_tokens: Max tokens override.
            temperature: Temperature override.

        Returns:
            LLMResponse containing the generated text and usage statistics.
        """
        effective_model = model or self.config.model
        effective_max_tokens = max_tokens or self.config.max_tokens
        effective_temperature = temperature if temperature is not None else self.config.temperature

        for attempt in range(self.config.max_retries + 1):
            try:
                if not self._rate_limiter.consume():
                    wait = self._rate_limiter.wait_time
                    await asyncio.sleep(wait)

                start_time = time.time()

                # Simulate LLM call (in production, this would call httpx)
                response = await self._make_api_call(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    model=effective_model,
                    max_tokens=effective_max_tokens,
                    temperature=effective_temperature,
                )

                latency = time.time() - start_time

                llm_response = LLMResponse(
                    content=response.get("content", ""),
                    model=effective_model,
                    prompt_tokens=response.get("prompt_tokens", 0),
                    completion_tokens=response.get("completion_tokens", 0),
                    total_tokens=response.get("total_tokens", 0),
                    finish_reason=response.get("finish_reason", "stop"),
                    latency_seconds=latency,
                    raw_response=response,
                )

                self._total_prompt_tokens += llm_response.prompt_tokens
                self._total_completion_tokens += llm_response.completion_tokens
                self._total_requests += 1
                self._request_times.append(time.time())
                self._call_history.append({
                    "model": effective_model,
                    "prompt_tokens": llm_response.prompt_tokens,
                    "completion_tokens": llm_response.completion_tokens,
                    "latency": latency,
                    "timestamp": time.time(),
                })

                return llm_response

            except Exception as e:
                if attempt == self.config.max_retries:
                    return LLMResponse(
                        content=f"Error after {attempt + 1} attempts: {str(e)}",
                        model=effective_model,
                        finish_reason="error",
                    )
                await asyncio.sleep(2 ** attempt)

        return LLMResponse(content="", model=effective_model, finish_reason="max_retries")

    async def _make_api_call(
        self,
        prompt: str,
        system_prompt: Optional[str],
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        """Make the actual API call to the LLM provider.

        In a production environment, this would use httpx to make HTTP requests
        to the LLM API. For this implementation, it simulates the response.

        Args:
            prompt: The user prompt.
            system_prompt: Optional system prompt.
            model: Model identifier.
            max_tokens: Maximum response tokens.
            temperature: Sampling temperature.

        Returns:
            Dictionary containing the simulated API response.
        """
        # Estimate tokens (rough: 1 token per 4 chars)
        prompt_tokens = len(prompt) // 4 + (len(system_prompt or "") // 4)
        completion_tokens = min(max_tokens, len(prompt) // 2)

        await asyncio.sleep(0.01)  # Simulate network latency

        return {
            "content": f"[Simulated response for: {prompt[:50]}...]",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "finish_reason": "stop",
        }

    @property
    def total_tokens_consumed(self) -> int:
        """Get the total number of tokens consumed across all requests.

        Returns:
            Cumulative token count (prompt + completion).
        """
        return self._total_prompt_tokens + self._total_completion_tokens

    @property
    def total_requests(self) -> int:
        """Get the total number of API requests made.

        Returns:
            Total request count.
        """
        return self._total_requests

    def get_usage_stats(self) -> dict[str, Any]:
        """Get comprehensive usage statistics.

        Returns:
            Dictionary with token counts, request counts, and averages.
        """
        avg_latency = 0.0
        if self._call_history:
            avg_latency = sum(c["latency"] for c in self._call_history) / len(self._call_history)

        return {
            "total_prompt_tokens": self._total_prompt_tokens,
            "total_completion_tokens": self._total_completion_tokens,
            "total_tokens": self.total_tokens_consumed,
            "total_requests": self._total_requests,
            "average_latency": avg_latency,
            "model": self.config.model,
        }

    def reset_stats(self) -> None:
        """Reset all usage statistics to zero."""
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_requests = 0
        self._request_times.clear()
        self._call_history.clear()
