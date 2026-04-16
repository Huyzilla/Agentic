"""
OpenRouter LLM client abstraction.
- Reads API key from environment (never hardcoded)
- Routes through LangChain adapter when Langfuse tracing is enabled
- Falls back to direct requests when tracing is off or LangChain unavailable
- Multi-model fallback chain (reasoning) or single model (extraction)
- Optional JSON Schema structured outputs (OpenRouter)
- Retry with exponential backoff (direct mode)
- Response caching (via llm.cache)
"""
from __future__ import annotations

import time
import requests
from typing import Any, Optional

import config as cfg
from config import get_logger
from llm.cache import get_cached, set_cached

log = get_logger(__name__)

_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
_MAX_RETRIES = 3
_TIMEOUT_SECONDS = 30

# Track LLM call count for the current run
_call_count = 0


def get_call_count() -> int:
    """Return number of LLM calls made this session."""
    return _call_count


def reset_call_count() -> None:
    """Reset call counter (at start of pipeline run)."""
    global _call_count
    _call_count = 0


def _resolve_model_list(
    model: Optional[str],
    models: Optional[list[str]],
) -> list[str]:
    if models is not None:
        lst = list(models)
        if lst:
            return lst
    if model:
        return [model]
    seq = getattr(cfg, "REASONING_MODEL_SEQUENCE", None) or []
    if seq:
        return list(seq)
    return [cfg.LLM_DEFAULT_MODEL]


def complete(
    prompt: str,
    system: str = "You are a helpful assistant.",
    model: Optional[str] = None,
    *,
    models: Optional[list[str]] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    use_cache: bool = True,
    trace_name: str = "llm-call",
    json_schema: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    """
    Send a chat completion request.

    If `models` is set, tries each model in order until one succeeds.
    If only `model` is set, uses a single model.
    Otherwise uses cfg.REASONING_MODEL_SEQUENCE (borderline verification default).

    When `json_schema` is set (OpenRouter structured outputs), passes
    response_format type json_schema. On HTTP 400, retries the same
    request without structured output for that model.

    Routes: cache → LangChain+Langfuse (if tracing on) → direct HTTP.
    """
    global _call_count

    if not cfg.LLM_ENABLED:
        log.debug("LLM disabled, returning None")
        return None

    if not cfg.OPENROUTER_API_KEY:
        log.warning("No OPENROUTER_API_KEY set, returning None")
        return None

    model_list = _resolve_model_list(model, models)
    temperature = temperature if temperature is not None else cfg.LLM_TEMPERATURE
    max_tokens = max_tokens or cfg.LLM_MAX_TOKENS

    last_error: Optional[str] = None
    for model_name in model_list:
        # Check cache (per model)
        if use_cache:
            cached = get_cached(prompt, system, model_name)
            if cached is not None:
                log.debug("Cache hit for prompt (len=%d, model=%s)", len(prompt), model_name)
                return cached

        result: Optional[str] = None

        if cfg.TRACING_ENABLED:
            result = _complete_via_langchain(
                prompt, system, temperature, max_tokens, trace_name,
                model=model_name, json_schema=json_schema,
            )
            if result is None:
                log.debug("LangChain adapter failed for %s, trying direct", model_name)

        if result is None:
            result = _complete_direct(
                prompt, system, model_name, temperature, max_tokens, json_schema=json_schema,
            )

        if result is not None:
            _call_count += 1
            if use_cache:
                set_cached(prompt, system, model_name, result)
            return result

        last_error = model_name

    log.warning("All models in chain failed (last tried: %s)", last_error)
    return None


def _complete_via_langchain(
    prompt: str,
    system: str,
    temperature: Optional[float],
    max_tokens: Optional[int],
    trace_name: str,
    *,
    model: str,
    json_schema: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    """Try completing via LangChain adapter with Langfuse tracing."""
    try:
        from llm.openrouter_langchain_client import invoke
        return invoke(
            prompt=prompt,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            trace_name=trace_name,
            model=model,
            json_schema=json_schema,
        )
    except ImportError:
        log.debug("LangChain adapter not available")
        return None
    except Exception as e:
        log.warning("LangChain adapter error: %s", e)
        return None


def _build_payload(
    model: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    json_schema: Optional[dict[str, Any]],
) -> dict:
    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": json_schema,
        }
    return payload


def _complete_direct(
    prompt: str,
    system: str,
    model: str,
    temperature: float,
    max_tokens: int,
    *,
    json_schema: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    """Direct HTTP request to OpenRouter (no tracing)."""
    headers = {
        "Authorization": f"Bearer {cfg.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    # Try structured output first; if API returns 400, retry same model without schema
    schema_attempts: list[Optional[dict[str, Any]]] = (
        [json_schema, None] if json_schema else [None]
    )

    for schema_attempt in schema_attempts:
        payload = _build_payload(model, system, prompt, temperature, max_tokens, schema_attempt)

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                resp = requests.post(
                    _BASE_URL,
                    headers=headers,
                    json=payload,
                    timeout=_TIMEOUT_SECONDS,
                )
            except requests.exceptions.Timeout:
                log.warning("LLM timeout (attempt %d/%d)", attempt, _MAX_RETRIES)
                if attempt < _MAX_RETRIES:
                    time.sleep(2 ** attempt)
                continue
            except requests.exceptions.RequestException as e:
                log.warning("LLM request error: %s (attempt %d/%d)", e, attempt, _MAX_RETRIES)
                if attempt < _MAX_RETRIES:
                    time.sleep(2 ** attempt)
                continue

            if resp.status_code == 400 and schema_attempt is not None:
                log.warning(
                    "Model %s rejected structured output (400), retrying without schema",
                    model,
                )
                break  # next schema_attempt (plain JSON prompt)

            if resp.status_code == 429:
                wait = 2 ** attempt
                log.warning("Rate limited, waiting %ds (attempt %d/%d)", wait, attempt, _MAX_RETRIES)
                time.sleep(wait)
                continue

            if not resp.ok:
                log.warning(
                    "LLM HTTP %s: %s (attempt %d/%d)",
                    resp.status_code, resp.text[:200], attempt, _MAX_RETRIES,
                )
                if attempt < _MAX_RETRIES:
                    time.sleep(2 ** attempt)
                continue

            try:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                log.debug("Direct LLM call success (model=%s, attempt=%d)", model, attempt)
                return content
            except (KeyError, IndexError, ValueError) as e:
                log.warning("LLM response parse error: %s", e)
                return None

    log.error("All LLM retries exhausted for model %s", model)
    return None
