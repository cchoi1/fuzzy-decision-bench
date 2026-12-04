"""
LLM HTTP client (stdlib-only, OpenAI-compatible).

Supports OpenAI, Anthropic, Google Gemini, TogetherAI, Moonshot, OpenRouter,
and local OpenAI-compatible servers.
"""

from fuzzy_bench.llm.client import (
    LLMClient,
    LLMConfig,
    LLMResponse,
    create_llm_client,
    _is_thinking_model,
)

__all__ = [
    "LLMClient", "LLMConfig", "LLMResponse",
    "create_llm_client",
    "_is_thinking_model",
]
