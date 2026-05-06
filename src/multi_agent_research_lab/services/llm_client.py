"""LLM client abstraction using Anthropic API.

Production note: agents should depend on this interface instead of importing an SDK directly.
Retry, timeout, and token logging are handled here rather than inside agents.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from multi_agent_research_lab.core.config import get_settings

logger = logging.getLogger(__name__)

# Approximate cost per token (USD) for claude-haiku-4.5
_COST_PER_INPUT_TOKEN = 0.00000025   # $0.25 / 1M tokens
_COST_PER_OUTPUT_TOKEN = 0.00000125  # $1.25 / 1M tokens


@dataclass(frozen=True)
class LLMResponse:
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


class LLMClient:
    """Anthropic-backed LLM client with retry, timeout, and token tracking."""

    def __init__(self, model: str | None = None) -> None:
        settings = get_settings()
        # Use sonnet as default — haiku may not be supported on all proxy endpoints
        self._model = model or settings.anthropic_default_sonnet_model
        self._timeout = settings.timeout_seconds

        client_kwargs: dict = {"api_key": settings.anthropic_auth_token}
        if settings.anthropic_base_url:
            client_kwargs["base_url"] = settings.anthropic_base_url

        self._client = anthropic.Anthropic(**client_kwargs)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Return a model completion with retry on transient errors."""

        start = time.perf_counter()
        logger.debug("LLM call: model=%s prompt_len=%d", self._model, len(user_prompt))

        response = self._client.messages.create(
            model=self._model,
            max_tokens=2048,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            timeout=self._timeout,
        )

        elapsed = time.perf_counter() - start
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens
        cost = input_tokens * _COST_PER_INPUT_TOKEN + output_tokens * _COST_PER_OUTPUT_TOKEN
        content = response.content[0].text

        logger.debug(
            "LLM done: elapsed=%.2fs input_tok=%d output_tok=%d cost=$%.5f",
            elapsed,
            input_tokens,
            output_tokens,
            cost,
        )

        return LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
        )
