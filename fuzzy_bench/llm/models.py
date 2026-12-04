"""Model tables: which models think, provider aliases and auto-routing."""

from __future__ import annotations

_THINKING_MODELS = {
    "kimi-k2-thinking", "kimi-k2", "gpt-oss-120b",
    "kimi-k2.5-thinking", "kimi-k2.5",
    "kimi-k2.6-thinking", "kimi-k2.6", "kimi-k3",
    "o3", "o3-mini", "gpt-5-mini",
    "gpt-5.1", "gpt-5.4", "gpt-5.4-mini", "gpt-5.5", "gpt-5.6-sol", "gpt-5.6-sol-pro", "gpt-5.6-luna",
    "qwen3-thinking", "qwen3-next-thinking", "qwen3-32b",
    "deepseek-v3.1", "deepseek-v3.2", "deepseek-v4", "deepseek-v4-pro",
    "deepseek-v4-pro-0813", "qwen3.8-max", "qwen3.8-max-0902", "qwen3.8-2.4t-a95b",
    "claude-opus-4-7", "claude-opus-4-8", "claude-sonnet-4-6",
    "claude-fable-5", "claude-fable-5-1", "claude-fable-5-2", "claude-sonnet-5", "claude-sonnet-5-5", "claude-opus-5", "claude-opus-5-5",
    "glm-5", "glm-5.3",
    "gemini-4-carbon", "gemini-4-neon", "kimi-k3.1-pro", "qwen4-max",
}
_THINKING_PREFIXES = ("gemini-2.5", "gemini-3", "gpt-6")

# Auto-routing for provider="auto", checked in order against the lowercased
# model id: (provider, prefixes, substrings). The first row with a matching
# prefix or substring wins; no match routes to openai.
# Kimi-K3 is served only on Moonshot's own API, not Together.
_ROUTES = (
    ("openrouter", ("openrouter/",), ()),
    ("anthropic", (), ("claude",)),
    ("google", (), ("gemini",)),
    ("moonshot", (), ("kimi-k3",)),
    ("together", (), ("/", "kimi", "glm", "zai", "gpt-oss", "deepseek", "qwen")),
)
_DEFAULT_ROUTE = "openai"

_TOGETHER_ALIASES = {
    "gpt-oss-120b": "openai/gpt-oss-120b",
    "gpt-oss-20b": "openai/gpt-oss-20b",
    "kimi-k2-thinking": "moonshotai/Kimi-K2-Thinking",
    "kimi-k2": "moonshotai/Kimi-K2",
    "kimi-k2.5": "moonshotai/Kimi-K2.5",
    "kimi-k2.6": "moonshotai/Kimi-K2.6",
    "glm-5": "zai-org/GLM-5",
    "deepseek-v3.1": "deepseek-ai/DeepSeek-V3.1",
    "deepseek-v3.2": "deepseek-ai/DeepSeek-V3.2",
    "deepseek-v4-pro": "deepseek-ai/DeepSeek-V4-Pro",
    "deepseek-v4": "deepseek-ai/DeepSeek-V4-Pro",
    "qwen3-thinking": "Qwen/Qwen3-235B-A22B-Thinking-2507",
    "qwen3-next-thinking": "Qwen/Qwen3-Next-80B-A3B-Thinking",
}

# Strip the "openrouter/" routing prefix; OpenRouter API expects the bare
# provider/model slug (e.g. "z-ai/glm-5").
_OPENROUTER_PREFIX = "openrouter/"

# Anthropic model-id substrings.
# Newer models (Opus 4.8+) reject the `temperature` param ("temperature is
# deprecated for this model"); omit it.
_ANTHROPIC_TEMP_DEPRECATED = ("opus-4-8", "opus-5")
# Opus 4.7+ / fable-5 REQUIRE the adaptive thinking shape (manual
# budget_tokens returns 400).
_ANTHROPIC_REQUIRES_ADAPTIVE = ("opus-4-7", "opus-4-8", "opus-4-9", "opus-5", "fable-5", "sonnet-5")
