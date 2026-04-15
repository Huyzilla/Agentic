"""
OpenRouter LLM client abstraction.
- Reads API key from environment (never hardcoded)
- Routes through LangChain adapter when Langfuse tracing is enabled
- Falls back to direct requests when tracing is off or LangChain unavailable
- Retry with exponential backoff (direct mode)
- Response caching (via llm.cache)
- Graceful fallback when LLM is disabled or fails
"""
from __future__ import annotations
import time
import requests
from typing import Optional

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


def complete(
    prompt: str,
    system: str = "You are a helpful assistant.",
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    use_cache: bool = True,
    trace_name: str = "llm-call",
) -> Optional[str]:
    """
    Send a chat completion request.
    Routes: cache → LangChain+Langfuse (if tracing on) → direct requests (fallback).
    Returns the response text, or None if disabled / all retries fail.
    """
    global _call_count

    if not cfg.LLM_ENABLED:
        log.debug("LLM disabled, returning None")
        return None

    if not cfg.OPENROUTER_API_KEY:
        log.warning("No OPENROUTER_API_KEY set, returning None")
        return None

    model = model or cfg.LLM_DEFAULT_MODEL
    temperature = temperature if temperature is not None else cfg.LLM_TEMPERATURE
    max_tokens = max_tokens or cfg.LLM_MAX_TOKENS

    # Check cache
    if use_cache:
        cached = get_cached(prompt, system, model)
        if cached is not None:
            log.debug("Cache hit for prompt (len=%d)", len(prompt))
            return cached

    # Route 1: LangChain + Langfuse tracing (preferred when tracing enabled)
    if cfg.TRACING_ENABLED:
        result = _complete_via_langchain(prompt, system, temperature, max_tokens, trace_name)
        if result is not None:
            _call_count += 1
            if use_cache:
                set_cached(prompt, system, model, result)
            return result
        log.warning("LangChain adapter failed, falling back to direct requests")

    # Route 2: Direct requests (fallback / non-tracing mode)
    result = _complete_direct(prompt, system, model, temperature, max_tokens)
    if result is not None:
        _call_count += 1
        if use_cache:
            set_cached(prompt, system, model, result)
    return result


def _complete_via_langchain(
    prompt: str,
    system: str,
    temperature: Optional[float],
    max_tokens: Optional[int],
    trace_name: str,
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
        )
    except ImportError:
        log.debug("LangChain adapter not available")
        return None
    except Exception as e:
        log.warning("LangChain adapter error: %s", e)
        return None


def _complete_direct(
    prompt: str,
    system: str,
    model: str,
    temperature: float,
    max_tokens: int,
) -> Optional[str]:
    """Direct HTTP request to OpenRouter (no tracing)."""
    headers = {
        "Authorization": f"Bearer {cfg.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            resp = requests.post(
                _BASE_URL,
                headers=headers,
                json=payload,
                timeout=_TIMEOUT_SECONDS,
            )
            if resp.status_code == 429:
                wait = 2 ** attempt
                log.warning("Rate limited, waiting %ds (attempt %d/%d)", wait, attempt, _MAX_RETRIES)
                time.sleep(wait)
                continue

            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]

            log.debug("Direct LLM call success (model=%s, attempt=%d)", model, attempt)
            return content

        except requests.exceptions.Timeout:
            log.warning("LLM timeout (attempt %d/%d)", attempt, _MAX_RETRIES)
        except requests.exceptions.RequestException as e:
            log.warning("LLM request error: %s (attempt %d/%d)", e, attempt, _MAX_RETRIES)
        except (KeyError, IndexError) as e:
            log.warning("LLM response parse error: %s", e)
            return None

        if attempt < _MAX_RETRIES:
            time.sleep(2 ** attempt)

    log.error("All %d LLM retries exhausted", _MAX_RETRIES)
    return None
