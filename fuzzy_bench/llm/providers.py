"""One request/response function per provider family.

Each function sends a single request (plus any provider-specific resend) and
parses the reply into an ``LLMResponse``; retries live in ``client._llm_chat``.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
from typing import Any, Dict, List, Optional

from . import client as _c
from .models import _ANTHROPIC_REQUIRES_ADAPTIVE, _ANTHROPIC_TEMP_DEPRECATED


# ───────────────────────────── shared helpers ─────────────────────────────

def _split_system_messages(
    messages: List[Dict[str, str]],
) -> tuple[str, List[Dict[str, str]]]:
    """Concatenate system turns; return (system_text, non_system_messages)."""
    sys_parts: List[str] = []
    rest: List[Dict[str, str]] = []
    for m in messages:
        if m.get("role") == "system":
            sys_parts.append(str(m.get("content", "")))
        else:
            rest.append(m)
    return "\n".join(sys_parts).strip(), rest


def _extract_usage(out: Dict[str, Any]) -> tuple:
    """Extract (input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens).

    Works for OpenAI (chat + responses), Anthropic, Google, Together.
    Cache tokens default to 0 for providers that don't support caching.
    """
    usage = out.get("usage", {})
    if not usage:
        return 0, 0, 0, 0
    inp = usage.get("input_tokens") or usage.get("prompt_tokens") or 0
    out_tok = usage.get("output_tokens") or usage.get("completion_tokens") or 0
    # Anthropic: cache_read_input_tokens / cache_creation_input_tokens
    cache_read = int(usage.get("cache_read_input_tokens", 0) or 0)
    cache_creation = int(usage.get("cache_creation_input_tokens", 0) or 0)
    # OpenAI chat/completions: prompt_tokens_details.cached_tokens (automatic caching)
    if not cache_read:
        details = usage.get("prompt_tokens_details", {}) or {}
        cache_read = int(details.get("cached_tokens", 0) or 0)
    # OpenAI Responses API: input_tokens_details.cached_tokens (automatic caching)
    if not cache_read:
        details = usage.get("input_tokens_details", {}) or {}
        cache_read = int(details.get("cached_tokens", 0) or 0)
    return int(inp), int(out_tok), cache_read, cache_creation


def _add_tools(payload: Dict[str, Any], tools, tool_choice) -> None:
    if tools is not None:
        payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice


def _post_dropping_seed_on_400(url, headers, payload, seed_holder, timeout_s):
    """POST; on a 400 while ``seed_holder`` carries a seed, drop it and resend once.

    Some Gemini models reject an unknown ``seed`` field; this keeps the seed
    best-effort rather than fatal. ``seed_holder`` is the dict inside
    ``payload`` that holds the ``seed`` key.
    """
    try:
        return _c._http_json(url, headers=headers, payload=payload, timeout_s=timeout_s)
    except urllib.error.HTTPError as e:
        if e.code != 400 or "seed" not in seed_holder:
            raise
        seed_holder.pop("seed", None)
        return _c._http_json(url, headers=headers, payload=payload, timeout_s=timeout_s)


# ───────────────────────── OpenAI-compatible chat ─────────────────────────

def openai_compatible(
    cfg,
    model: str,
    messages: List[Dict[str, str]],
    *,
    url: str,
    key: str,
    tools=None,
    tool_choice=None,
    openrouter_reasoning: bool = False,
    none_content_to_empty: bool = False,
    extract_reasoning: bool = True,
    content_falls_back_to_reasoning: bool = True,
):
    """chat/completions for OpenRouter, Together, Moonshot and local servers.

    Quirks, per provider:
      openrouter_reasoning: send OpenRouter's ``reasoning`` field for thinking
        models ({"enabled": true} at "default", else {"effort": ...}).
      none_content_to_empty: ``content: null`` becomes "" (else stays None).
      extract_reasoning: read ``reasoning_content`` / ``thinking`` from the reply.
      content_falls_back_to_reasoning: empty content is replaced by reasoning.
    """
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
    }
    if cfg.seed is not None:
        payload["seed"] = cfg.seed
    if openrouter_reasoning:
        if cfg.reasoning_effort == "default" and _c._is_thinking_model(model):
            payload["reasoning"] = {"enabled": True}
        elif cfg.reasoning_effort and _c._is_thinking_model(model):
            payload["reasoning"] = {"effort": _c.provider_effort("openrouter", cfg.reasoning_effort)}
    _add_tools(payload, tools, tool_choice)
    out = _c._http_json(url, headers={"Authorization": f"Bearer {key}"}, payload=payload, timeout_s=cfg.timeout_s)
    msg = out["choices"][0]["message"]
    content = (msg.get("content") or "") if none_content_to_empty else msg.get("content", "")
    reasoning = (msg.get("reasoning_content") or msg.get("thinking") or None) if extract_reasoning else None
    if content_falls_back_to_reasoning and not content and reasoning:
        content = reasoning
    tool_calls = msg.get("tool_calls") or []
    inp_t, out_t, cr, cc = _extract_usage(out)
    return _c.LLMResponse(content=content, reasoning=reasoning, input_tokens=inp_t, output_tokens=out_t,
                          cache_read_tokens=cr, cache_creation_tokens=cc,
                          tool_calls=tool_calls)


def _require_key(env: str, label: str) -> str:
    key = os.environ.get(env)
    if not key:
        raise RuntimeError(f"Missing {env} for {label} provider.")
    return key


def openrouter(cfg, model, messages, *, tools=None, tool_choice=None, **_):
    key = _require_key("OPENROUTER_API_KEY", "OpenRouter")
    return openai_compatible(
        cfg, model, messages, url="https://openrouter.ai/api/v1/chat/completions", key=key,
        tools=tools, tool_choice=tool_choice,
        openrouter_reasoning=True, none_content_to_empty=True)


def together(cfg, model, messages, *, tools=None, tool_choice=None, **_):
    key = _require_key("TOGETHER_API_KEY", "Together")
    return openai_compatible(
        cfg, model, messages, url="https://api.together.xyz/v1/chat/completions", key=key,
        tools=tools, tool_choice=tool_choice)


def moonshot(cfg, model, messages, *, tools=None, tool_choice=None, **_):
    # Moonshot's own API (OpenAI-compatible chat/completions). Used for
    # Kimi-K3, which is not available on Together.
    key = _require_key("MOONSHOT_API_KEY", "Moonshot")
    return openai_compatible(
        cfg, model, messages, url="https://api.moonshot.ai/v1/chat/completions", key=key,
        tools=tools, tool_choice=tool_choice)


def local(cfg, model, messages, *, tools=None, tool_choice=None, **_):
    base = (cfg.base_url or "").rstrip("/")
    if not base:
        raise RuntimeError(
            "provider='local' requires base_url "
            "(e.g. http://localhost:8000/v1)")
    return openai_compatible(
        cfg, model, messages, url=f"{base}/chat/completions",
        key=os.environ.get("LOCAL_API_KEY", "none"),
        tools=tools, tool_choice=tool_choice,
        extract_reasoning=False, content_falls_back_to_reasoning=False)


# ──────────────────────────────── OpenAI ─────────────────────────────────

def _responses_extract_reasoning(out: Dict[str, Any]) -> Optional[str]:
    """Extract reasoning/thinking text from OpenAI Responses API output."""
    output = out.get("output")
    if not isinstance(output, list):
        return None
    texts: List[str] = []
    for item in output:
        if not isinstance(item, dict):
            continue
        # Reasoning items have type "reasoning"
        if item.get("type") == "reasoning":
            summary = item.get("summary")
            if isinstance(summary, list):
                for part in summary:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        texts.append(part["text"])
            elif isinstance(summary, str):
                texts.append(summary)
    return "\n".join(texts).strip() or None


def _responses_extract_text(out: Dict[str, Any]) -> Optional[str]:
    """
    Best-effort extraction of assistant text from OpenAI Responses API payloads.

    Common shape:
      out["output"] = [
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"..."}]}
      ]
    """
    output = out.get("output")
    if not isinstance(output, list):
        return None
    texts: List[str] = []
    for item in output:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype not in ("output_text", "text"):
                continue
            txt = part.get("text")
            if isinstance(txt, str):
                texts.append(txt)
            elif isinstance(txt, dict):
                # Some variants: {"text":{"value":"..."}} or {"text":{"text":"..."}}
                for k in ("value", "text"):
                    if isinstance(txt.get(k), str):
                        texts.append(txt[k])
                        break
    joined = "\n".join(t for t in texts if t is not None).strip()
    return joined or None


def openai(cfg, model, messages, *, response_format=None, tools=None, tool_choice=None, **_):
    key = _require_key("OPENAI_API_KEY", "OpenAI")
    is_thinking = _c._is_thinking_model
    effort = _c.provider_effort

    # Prefer Responses API, fallback to chat/completions. Tool calls
    # use chat/completions so the message shape matches canonical
    # YC-Bench's LiteLLM runtime.
    # OpenAI prompt caching is automatic on supported models when the request
    # prefix (especially the system message) is byte-identical across calls.
    # Without a `prompt_cache_key` the routing is best-effort and under
    # concurrency (parallel eval workers) frequently misses → 0% cache. We
    # derive a stable key from model + the fixed system prompt so all calls
    # sharing that prefix (e.g. every dynamics step in an env) route to the
    # same cache and reuse the ~13k-token spec prefix.
    _sys_prefix = next((m.get("content", "") for m in messages
                        if m.get("role") == "system"), "")
    _cache_key = "fb-" + hashlib.sha256(
        (model + "::" + (_sys_prefix or "")).encode("utf-8")
    ).hexdigest()[:48]
    try:
        if tools is not None:
            raise urllib.error.HTTPError("", 400, "use chat tools", {}, None)
        url = "https://api.openai.com/v1/responses"
        payload: Dict[str, Any] = {
            "model": model,
            "input": [{"role": m["role"], "content": m["content"]} for m in messages],
            "max_output_tokens": cfg.max_tokens,
            "prompt_cache_key": _cache_key,
        }
        if effort("openai", cfg.reasoning_effort) and is_thinking(model):
            payload["reasoning"] = {"effort": effort("openai", cfg.reasoning_effort)}
        if not is_thinking(model):
            payload["temperature"] = cfg.temperature
        if response_format is not None:
            # Responses API: structured output goes under text.format
            # ({"type":"json_schema","name":..,"schema":..,"strict":..}).
            payload["text"] = {"format": response_format}
        out = _c._http_json(url, headers={"Authorization": f"Bearer {key}"}, payload=payload, timeout_s=cfg.timeout_s)
        reasoning = _responses_extract_reasoning(out)
        inp_t, out_t, cr, cc = _extract_usage(out)
        if "output_text" in out and isinstance(out["output_text"], str):
            content = out["output_text"]
        else:
            content = _responses_extract_text(out) or json.dumps(out)
        return _c.LLMResponse(content=content, reasoning=reasoning, input_tokens=inp_t, output_tokens=out_t,
                              cache_read_tokens=cr, cache_creation_tokens=cc)
    except urllib.error.HTTPError:
        url = "https://api.openai.com/v1/chat/completions"
        payload = {
            "model": model,
            "messages": messages,
            "prompt_cache_key": _cache_key,
        }
        if is_thinking(model):
            payload["max_completion_tokens"] = cfg.max_tokens
            if effort("openai", cfg.reasoning_effort):
                payload["reasoning_effort"] = effort("openai", cfg.reasoning_effort)
        else:
            payload["temperature"] = cfg.temperature
            payload["max_tokens"] = cfg.max_tokens
        if cfg.seed is not None:
            payload["seed"] = cfg.seed
        if response_format is not None:
            # chat/completions wraps json_schema differently:
            # {"type":"json_schema","json_schema":{name,schema,strict}}.
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_format.get("name", "response"),
                    "schema": response_format.get("schema", {}),
                    "strict": bool(response_format.get("strict", False)),
                },
            }
        _add_tools(payload, tools, tool_choice)
        out = _c._http_json(url, headers={"Authorization": f"Bearer {key}"}, payload=payload, timeout_s=cfg.timeout_s)
        msg = out["choices"][0]["message"]
        content = msg.get("content", "")
        reasoning = msg.get("reasoning_content") or msg.get("thinking") or None
        tool_calls = msg.get("tool_calls") or []
        inp_t, out_t, cr, cc = _extract_usage(out)
        return _c.LLMResponse(content=content, reasoning=reasoning, input_tokens=inp_t, output_tokens=out_t,
                              cache_read_tokens=cr, cache_creation_tokens=cc,
                              tool_calls=tool_calls)


# ─────────────────────────────── Anthropic ───────────────────────────────

def _anthropic_tools_from_openai_tools(
    tools: Optional[List[Dict[str, Any]]],
) -> Optional[List[Dict[str, Any]]]:
    if tools is None:
        return None
    converted: List[Dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict):
            continue
        converted.append({
            "name": str(fn.get("name") or ""),
            "description": str(fn.get("description") or ""),
            "input_schema": fn.get("parameters") or {"type": "object"},
        })
    return converted or None


def _anthropic_messages_from_openai_messages(
    messages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Convert OpenAI chat/tool messages into Anthropic Messages format."""
    converted: List[Dict[str, Any]] = []
    for message in messages:
        role = message.get("role", "user")
        if role == "tool":
            converted.append({
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": str(message.get("tool_call_id", "")),
                        "content": str(message.get("content", "")),
                    }
                ],
            })
            continue

        if role == "assistant" and message.get("tool_calls"):
            blocks: List[Dict[str, Any]] = []
            content = message.get("content")
            if isinstance(content, str) and content:
                blocks.append({"type": "text", "text": content})
            for idx, tool_call in enumerate(message.get("tool_calls") or []):
                if not isinstance(tool_call, dict):
                    continue
                fn = tool_call.get("function") or {}
                args_raw = fn.get("arguments") or "{}"
                try:
                    args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                except json.JSONDecodeError:
                    args = {}
                blocks.append({
                    "type": "tool_use",
                    "id": str(tool_call.get("id") or f"call_{idx}"),
                    "name": str(fn.get("name") or ""),
                    "input": args if isinstance(args, dict) else {},
                })
            converted.append({"role": "assistant", "content": blocks})
            continue

        converted.append({
            "role": "assistant" if role == "assistant" else "user",
            "content": str(message.get("content", "")),
        })
    return converted


def anthropic(cfg, model, messages, *, response_format=None, tools=None, tool_choice=None, **_):
    key = _require_key("ANTHROPIC_API_KEY", "Anthropic")
    is_thinking = _c._is_thinking_model
    url = "https://api.anthropic.com/v1/messages"
    system_text, api_messages = _split_system_messages(messages)
    if tools is not None:
        api_messages = _anthropic_messages_from_openai_messages(api_messages)
    payload: Dict[str, Any] = {
        "model": model,
        "messages": api_messages,
        "max_tokens": cfg.max_tokens,
    }
    anthropic_tools = _anthropic_tools_from_openai_tools(tools)
    if anthropic_tools is not None:
        payload["tools"] = anthropic_tools
        if tool_choice == "auto":
            payload["tool_choice"] = {"type": "auto"}
    _temp_deprecated = any(m in model.lower() for m in _ANTHROPIC_TEMP_DEPRECATED)
    if not is_thinking(model) and not _temp_deprecated:
        payload["temperature"] = cfg.temperature
    claude_effort = _c.provider_effort("anthropic", cfg.reasoning_effort)
    use_extended_thinking = (
        (cfg.thinking_budget is not None or cfg.reasoning_effort is not None)
        and "claude" in model.lower() and is_thinking(model)
    )
    # Models that require adaptive thinking always get it. Other thinking
    # models (e.g. sonnet-4-6) use adaptive when an `effort` is given, else
    # the older budget_tokens form. effort ∈ {low, medium, high, xhigh, max}.
    _requires_adaptive = any(m in model.lower() for m in _ANTHROPIC_REQUIRES_ADAPTIVE)
    use_adaptive_thinking = use_extended_thinking and (
        _requires_adaptive or claude_effort is not None or cfg.reasoning_effort is not None)
    if use_adaptive_thinking:
        payload["thinking"] = {"type": "adaptive"}
        if claude_effort or cfg.reasoning_effort != "default":
            payload["output_config"] = {"effort": claude_effort or "high"}
    elif use_extended_thinking:
        payload["thinking"] = {"type": "enabled", "budget_tokens": cfg.thinking_budget}
        # max_tokens must exceed budget_tokens; ensure enough room for output
        if payload["max_tokens"] < cfg.thinking_budget + 1000:
            payload["max_tokens"] = cfg.thinking_budget + 8000
    _pc_raw = (os.environ.get("ANTHROPIC_PROMPT_CACHE") or "1").strip().lower()
    use_prompt_cache = _pc_raw not in ("0", "false", "no")
    if system_text.strip():
        if use_prompt_cache:
            payload["system"] = [
                {"type": "text", "text": system_text,
                 "cache_control": {"type": "ephemeral"}},
            ]
        else:
            payload["system"] = system_text
    beta_parts: List[str] = []
    if use_prompt_cache:
        beta_parts.append("prompt-caching-2024-07-31")
    if use_extended_thinking:
        beta_parts.append("interleaved-thinking-2025-05-14")
    headers: Dict[str, str] = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
    }
    if beta_parts:
        headers["anthropic-beta"] = ",".join(beta_parts)
    out = _c._http_json(url, headers=headers, payload=payload, timeout_s=cfg.timeout_s)
    content_blocks = out.get("content", [])
    texts: List[str] = []
    thinking_texts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    for block in content_blocks:
        if isinstance(block, dict):
            if block.get("type") == "text":
                texts.append(block["text"])
            elif block.get("type") == "thinking":
                thinking_texts.append(block.get("thinking", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append({
                    "id": str(block.get("id") or f"call_{len(tool_calls)}"),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name") or ""),
                        "arguments": json.dumps(block.get("input") or {}),
                    },
                })
    inp_t, out_t, cr, cc = _extract_usage(out)
    reasoning = "\n".join(thinking_texts) if thinking_texts else None
    text = "\n".join(texts)
    return _c.LLMResponse(content=text, reasoning=reasoning,
                          input_tokens=inp_t, output_tokens=out_t,
                          cache_read_tokens=cr, cache_creation_tokens=cc,
                          tool_calls=tool_calls)


# ──────────────────────────────── Google ─────────────────────────────────

def _gemini_models_prefix(model: str) -> str:
    m = (model or "").strip()
    if m.startswith("models/"):
        return m
    return f"models/{m}"


def _gemini_contents_from_messages(api_messages: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Map OpenAI-style roles to Gemini ``contents`` entries."""
    out: List[Dict[str, Any]] = []
    for m in api_messages:
        role = m.get("role", "user")
        gem_role = "model" if role == "assistant" else "user"
        out.append({"role": gem_role, "parts": [{"text": str(m.get("content", ""))}]})
    return out


def _gemini_extract_text(out: Dict[str, Any]) -> str:
    cands = out.get("candidates") or []
    if not cands:
        return ""
    parts = ((cands[0].get("content") or {}).get("parts")) or []
    texts = [p.get("text", "") for p in parts if isinstance(p, dict)]
    return "\n".join(t for t in texts if t).strip()


def _gemini_native_usage(out: Dict[str, Any]) -> tuple[int, int, int, int]:
    um = out.get("usageMetadata") or {}
    inp = int(um.get("promptTokenCount", 0) or 0)
    # Thinking is billed as output but reported separately.
    out_t = int(um.get("candidatesTokenCount", 0) or 0) + int(um.get("thoughtsTokenCount", 0) or 0)
    cache_read = int(
        um.get("cachedContentTokenCount")
        or um.get("cached_content_token_count")
        or 0
    )
    return inp, out_t, cache_read, 0


def _gemini_create_cached_content(
    api_key: str,
    model: str,
    system_text: str,
    ttl_seconds: int,
    timeout_s: float,
) -> str:
    mid = _gemini_models_prefix(model)
    url = "https://generativelanguage.googleapis.com/v1beta/cachedContents"
    ttl_seconds = max(60, min(int(ttl_seconds), 86400))
    payload: Dict[str, Any] = {
        "model": mid,
        "systemInstruction": {"parts": [{"text": system_text}]},
        "ttl": f"{ttl_seconds}s",
    }
    out = _c._http_json(
        url,
        headers={"x-goog-api-key": api_key},
        payload=payload,
        timeout_s=timeout_s,
    )
    name = out.get("name")
    if not name:
        raise RuntimeError(f"Gemini cachedContents.create missing name: {out}")
    return str(name)


def _gemini_generate_with_cached_content(
    api_key: str,
    model: str,
    cached_name: str,
    contents: List[Dict[str, Any]],
    cfg,
    *,
    thinking_model: bool,
):
    mid = _gemini_models_prefix(model)
    url = f"https://generativelanguage.googleapis.com/v1beta/{mid}:generateContent"
    gen_cfg: Dict[str, Any] = {
        "maxOutputTokens": cfg.max_tokens,
    }
    if not thinking_model:
        gen_cfg["temperature"] = cfg.temperature
    elif _c.provider_effort("google", cfg.reasoning_effort):
        gen_cfg["thinkingConfig"] = {"thinkingLevel": _c.provider_effort("google", cfg.reasoning_effort)}
    if cfg.seed is not None:
        gen_cfg["seed"] = cfg.seed
    payload: Dict[str, Any] = {
        "cachedContent": cached_name,
        "contents": contents,
        "generationConfig": gen_cfg,
    }
    out = _post_dropping_seed_on_400(url, {"x-goog-api-key": api_key}, payload, gen_cfg, cfg.timeout_s)
    content = _gemini_extract_text(out)
    inp_t, out_t, cr, cc = _gemini_native_usage(out)
    return _c.LLMResponse(
        content=content,
        input_tokens=inp_t,
        output_tokens=out_t,
        cache_read_tokens=cr,
        cache_creation_tokens=cc,
    )


def google(cfg, model, messages, *, response_format=None, tools=None, tool_choice=None, client=None):
    key = _require_key("GOOGLE_API_KEY", "Google")
    system_text, api_messages = _split_system_messages(messages)
    use_native_cache = (
        (os.environ.get("GEMINI_CONTEXT_CACHE") or "").strip().lower()
        in ("1", "true", "yes")
        and client is not None
        and bool(system_text)
        and response_format is None
        and tools is None
    )
    # Native cachedContents + generateContent: cheaper repeated-prefix runs.
    # Not used with ``response_format`` (structured dynamics); use OpenAI-compat.
    fp = hashlib.sha256(system_text.encode("utf-8")).hexdigest() if system_text else ""
    if use_native_cache and fp == getattr(client, "_gemini_uncacheable_fingerprint", None):
        use_native_cache = False
    if use_native_cache and client._gemini_cached_system_fingerprint != fp:
        client._gemini_cached_content_name = None
        try:
            client._gemini_cached_content_name = _gemini_create_cached_content(
                key, model, system_text,
                int(os.environ.get("GEMINI_CONTEXT_CACHE_TTL_S") or "3600"),
                cfg.timeout_s,
            )
            client._gemini_cached_system_fingerprint = fp
        except Exception as e:
            # Gemini refuses to cache prompts under its minimum size
            # (1024 tokens), and some models do not support explicit
            # caching at all; use the uncached endpoint for this prompt.
            msg = str(e).lower()
            if "too small" not in msg and "caching is not supported" not in msg:
                raise
            client._gemini_uncacheable_fingerprint = fp
            use_native_cache = False
    if use_native_cache:
        contents = _gemini_contents_from_messages(api_messages)
        return _gemini_generate_with_cached_content(
            key,
            model,
            client._gemini_cached_content_name,
            contents,
            cfg,
            thinking_model=_c._is_thinking_model(model),
        )

    # Default: Gemini OpenAI-compatible endpoint (automatic prefix cache where supported).
    url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
    }
    if _c.provider_effort("google", cfg.reasoning_effort) and _c._is_thinking_model(model):
        payload["reasoning_effort"] = _c.provider_effort("google", cfg.reasoning_effort)
    if cfg.seed is not None:
        payload["seed"] = cfg.seed
    _add_tools(payload, tools, tool_choice)
    out = _post_dropping_seed_on_400(url, {"Authorization": f"Bearer {key}"}, payload, payload, cfg.timeout_s)
    msg = out["choices"][0]["message"]
    content = msg.get("content", "")
    reasoning = msg.get("reasoning_content") or msg.get("thinking") or None
    tool_calls = msg.get("tool_calls") or []
    inp_t, out_t, cr, cc = _extract_usage(out)
    # completion_tokens omits thinking; it is only in total_tokens.
    total = int((out.get("usage") or {}).get("total_tokens") or 0)
    out_t = max(out_t, total - inp_t)
    return _c.LLMResponse(content=content, reasoning=reasoning, input_tokens=inp_t, output_tokens=out_t,
                          cache_read_tokens=cr, cache_creation_tokens=cc,
                          tool_calls=tool_calls)


DISPATCH = {
    "openrouter": openrouter,
    "together": together,
    "moonshot": moonshot,
    "openai": openai,
    "anthropic": anthropic,
    "google": google,
    "local": local,
}
