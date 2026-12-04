"""
LLM HTTP client implementation (stdlib-only, OpenAI-compatible).

**Prompt caching (cost control)**

- **Anthropic:** Combined ``system`` messages are sent as a single content block with
  ``cache_control: {"type": "ephemeral"}`` (requires beta ``prompt-caching-2024-07-31``).
  Disable via env ``ANTHROPIC_PROMPT_CACHE=0`` if needed for debugging.

- **OpenAI:** Automatic prefix caching on supported models — keep the **system message
  byte-identical** across calls (dynamics already uses a fixed ``LLMDynamicsModel.system_prompt``).
  Response usage may include ``prompt_tokens_details.cached_tokens``.

- **Gemini (Google AI):** The default path uses the OpenAI-compatible endpoint. For **explicit**
  context caching (native ``cachedContents`` + ``generateContent``), set ``GEMINI_CONTEXT_CACHE=1``.
  TTL via ``GEMINI_CONTEXT_CACHE_TTL_S`` (default 3600). Skipped when ``response_format`` is set
  (structured JSON dynamics) — those calls stay on the OpenAI-compat route.

Per-provider request building and response parsing live in ``providers``;
model tables in ``models``.
"""

from __future__ import annotations

import http.client
import json
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from . import providers
from .models import (
    _DEFAULT_ROUTE,
    _OPENROUTER_PREFIX,
    _ROUTES,
    _THINKING_MODELS,
    _THINKING_PREFIXES,
    _TOGETHER_ALIASES,
)


@dataclass
class LLMConfig:
    provider: str = "auto"
    model: str = "gpt-5.2"
    temperature: float = 0.0
    max_tokens: int = 700
    timeout_s: float = 180.0
    retries: int = 5
    base_url: Optional[str] = None  # custom endpoint for local/vLLM servers
    thinking_budget: Optional[int] = None  # Claude extended thinking token budget
    reasoning_effort: Optional[str] = None  # OpenAI Responses API reasoning.effort
    seed: Optional[int] = None  # sampling seed; honored only by providers that accept one


@dataclass
class LLMResponse:
    content: str
    reasoning: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0    # tokens served from cache (billed at ~10%)
    cache_creation_tokens: int = 0  # tokens written to cache this call
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)

    def __str__(self) -> str:
        return self.content

    def strip(self) -> str:
        """Allow callers that expect a plain string to call .strip() directly."""
        return self.content.strip()


class LLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        # Gemini explicit context cache (native API); see module docstring.
        self._gemini_cached_content_name: Optional[str] = None
        self._gemini_cached_system_fingerprint: Optional[str] = None

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        response_format: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
    ) -> LLMResponse:
        """Send a chat request.

        ``response_format``: a JSON-schema spec to enforce structured output.
        Shape matches the Responses API ``text.format`` payload
        (``{"type": "json_schema", "name": ..., "schema": ..., "strict":
        bool}``); passed through verbatim to the Responses API and re-shaped
        automatically for the chat/completions fallback. Anthropic requests
        do not send it; the engine still validates every reply.
        """
        kwargs = dict(response_format=response_format, tools=tools, tool_choice=tool_choice)
        return _llm_chat(self.cfg, messages, client=self, **kwargs)


def _is_thinking_model(model: str) -> bool:
    low = model.lower().rsplit("/", 1)[-1]  # strip provider prefix
    if low in _THINKING_MODELS:
        return True
    return any(low.startswith(p) for p in _THINKING_PREFIXES)


# One effort scale for every provider. Each provider gets its own name for a
# level; "max" is the provider's highest documented setting and "default"
# turns reasoning on at the provider's own default depth.
EFFORT_LEVELS = ("default", "none", "minimal", "low", "medium", "high", "xhigh", "max")
_PROVIDER_EFFORT = {
    # Claude adaptive thinking cannot be switched off on current models.
    "anthropic": {"none": "low", "minimal": "low", "xhigh": "xhigh", "max": "max"},
    "openai": {"max": "xhigh"},
    "google": {"minimal": "low", "xhigh": "high", "max": "high"},
    "together": {"xhigh": "high", "max": "high"},
}


def provider_effort(provider: str, level: Optional[str]) -> Optional[str]:
    """The provider's value for a level on the shared effort scale."""
    if level is None:
        return None
    if level not in EFFORT_LEVELS:
        raise ValueError(f"unknown effort {level!r}; use one of {EFFORT_LEVELS}")
    if level == "default":
        return None
    return _PROVIDER_EFFORT.get(provider, {}).get(level, level)


def _route(model: str) -> str:
    low = model.lower()
    for prov, prefixes, substrings in _ROUTES:
        if any(low.startswith(p) for p in prefixes) or any(s in low for s in substrings):
            return prov
    return _DEFAULT_ROUTE


def create_llm_client(
    model: str = "gpt-5.2", provider: str = "auto",
    temperature: float = 0.0, max_tokens: Optional[int] = None,
    base_url: Optional[str] = None,
    thinking_budget: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    timeout_s: float = 180.0,
    retries: int = 5,
    seed: Optional[int] = None,
) -> LLMClient:
    prov = provider.lower().strip()
    if base_url:
        prov = "local"
    elif prov == "auto":
        prov = _route(model)
    if max_tokens is None:
        max_tokens = 32768 if _is_thinking_model(model) else 700
    return LLMClient(cfg=LLMConfig(
        provider=prov, model=model, temperature=temperature,
        max_tokens=max_tokens, base_url=base_url,
        thinking_budget=thinking_budget,
        reasoning_effort=reasoning_effort,
        timeout_s=timeout_s,
        retries=retries,
        seed=seed,
    ))


_tls = threading.local()
_ssl_ctx = ssl.create_default_context()



def _make_conn(host: str, port: Optional[int], scheme: str, timeout_s: float):
    if scheme == "http":
        return http.client.HTTPConnection(host, port=port or 80, timeout=timeout_s)
    return http.client.HTTPSConnection(host, port=port, timeout=timeout_s, context=_ssl_ctx)


def _get_conn(host: str, port: Optional[int], scheme: str, timeout_s: float):
    """Return a thread-local keep-alive connection for *host*."""
    pool = getattr(_tls, "pool", None)
    if pool is None:
        pool = {}
        _tls.pool = pool
    key = (host, port, scheme)
    conn = pool.get(key)
    if conn is not None:
        try:
            if conn.sock is not None:
                return conn
        except Exception:
            pass
    conn = _make_conn(host, port, scheme, timeout_s)
    pool[key] = conn
    return conn


def _http_json(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout_s: float) -> Dict[str, Any]:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or ""
    port = parsed.port
    scheme = parsed.scheme or "https"
    path = parsed.path
    if parsed.query:
        path += "?" + parsed.query

    data = json.dumps(payload).encode("utf-8")
    req_headers = {
        **headers,
        "Content-Type": "application/json",
        "User-Agent": "fuzzy-decisions/1.0",
        "Connection": "keep-alive",
    }

    conn = _get_conn(host, port, scheme, timeout_s)
    for attempt in range(2):
        try:
            conn.request("POST", path, body=data, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status >= 400:
                raise urllib.error.HTTPError(
                    url, resp.status, f"{resp.reason}: {raw}", resp.headers, None
                )
            return json.loads(raw)
        except (http.client.RemoteDisconnected, http.client.CannotSendRequest,
                ConnectionResetError, BrokenPipeError, OSError):
            if attempt == 0:
                conn = _make_conn(host, port, scheme, timeout_s)
                pool = getattr(_tls, "pool", {})
                pool[(host, port, scheme)] = conn
                _tls.pool = pool
                continue
            raise


def _llm_chat(
    cfg: LLMConfig,
    messages: List[Dict[str, str]],
    *,
    response_format: Optional[Dict[str, Any]] = None,
    client: Optional["LLMClient"] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[str] = None,
) -> LLMResponse:
    provider = cfg.provider.lower().strip()
    model = _normalize_model(provider, cfg.model)

    last_err: Optional[Exception] = None
    for attempt in range(cfg.retries + 1):
        try:
            send = providers.DISPATCH.get(provider)
            if send is None:
                raise ValueError(f"Unknown provider: {cfg.provider}")
            return send(cfg, model, messages, response_format=response_format,
                        tools=tools, tool_choice=tool_choice, client=client)
        except urllib.error.HTTPError as e:
            last_err = e
            _err_text = str(e)
            _openrouter_inflight = (
                e.code == 402 and "in_flight_budget_exhausted" in _err_text
            )
            if e.code == 429 or _openrouter_inflight:
                # Rate/in-flight limit: retry up to 8 times with parsed or
                # exponential backoff. OpenRouter reports its temporary
                # in-flight credit ceiling as 402 with Retry-After in JSON.
                if attempt < max(cfg.retries, 8):
                    wait = min(2.0 * (2 ** attempt), 120.0)
                    msg = _err_text
                    import re as _re
                    m = _re.search(r"try again in ([\d.]+)\s*(ms|s)", msg, _re.IGNORECASE)
                    if m:
                        val = float(m.group(1))
                        wait = max(0.2, val / 1000 if m.group(2).lower() == "ms" else val)
                    elif _openrouter_inflight:
                        m = _re.search(r'Retry-After[\\\"]*\s*:\s*[\\\"]*([\d.]+)', msg, _re.IGNORECASE)
                        if m:
                            wait = max(1.0, float(m.group(1)))
                    time.sleep(wait)
                    continue
                raise
            if attempt < cfg.retries:
                time.sleep(0.8 * (attempt + 1))
                continue
            raise
        except Exception as e:
            last_err = e
            if attempt < cfg.retries:
                time.sleep(0.8 * (attempt + 1))
                continue
            raise

    assert last_err is not None
    raise last_err


def _normalize_model(provider: str, model: str) -> str:
    m = (model or "").strip()
    low = m.lower()
    if provider == "together":
        return _TOGETHER_ALIASES.get(low, m)
    if provider == "openrouter":
        if low.startswith(_OPENROUTER_PREFIX):
            return m[len(_OPENROUTER_PREFIX):]
        return m
    return m
