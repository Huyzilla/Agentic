"""
OpenRouter adapter using LangChain's ChatOpenAI.
This is the ONLY module in the project that imports LangChain.

Purpose: enable Langfuse tracing via LangChain callbacks while keeping
the rest of the codebase LangChain-free.

Creates a ChatOpenAI instance per invoke so temperature, max_tokens, and
structured output match each call (tracing + OpenRouter).
"""
from __future__ import annotations

from typing import Any, Optional

import config as cfg
from config import get_logger
from llm.langfuse_tracing import create_callback_handler, get_session_id

log = get_logger(__name__)


def invoke(
    prompt: str,
    system: str = "You are a helpful assistant.",
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    trace_name: str = "llm-call",
    *,
    model: Optional[str] = None,
    json_schema: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    """
    Invoke LLM via LangChain ChatOpenAI + Langfuse tracing.
    Returns response text or None on failure.
    """
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        log.warning("langchain-openai not installed — LangChain adapter unavailable")
        return None

    model_name = model or cfg.OPENROUTER_MODEL
    temp = temperature if temperature is not None else cfg.LLM_TEMPERATURE
    mt = max_tokens if max_tokens is not None else cfg.LLM_MAX_TOKENS

    chat_kwargs: dict[str, Any] = {
        "model": model_name,
        "openai_api_key": cfg.OPENROUTER_API_KEY,
        "openai_api_base": "https://openrouter.ai/api/v1",
        "temperature": temp,
        "max_tokens": mt,
        "request_timeout": 60,
    }
    if json_schema is not None:
        chat_kwargs["model_kwargs"] = {
            "response_format": {
                "type": "json_schema",
                "json_schema": json_schema,
            },
        }

    try:
        chat = ChatOpenAI(**chat_kwargs)
    except Exception as e:
        log.warning("Failed to init ChatOpenAI: %s", e)
        return None

    from langchain_core.messages import SystemMessage, HumanMessage

    messages = [SystemMessage(content=system), HumanMessage(content=prompt)]

    session_id = get_session_id()
    handler = create_callback_handler(
        session_id=session_id or "no-session",
        trace_name=trace_name,
    )
    lc_config: dict[str, Any] = {}
    if handler is not None:
        lc_config["callbacks"] = [handler]
        lc_config["metadata"] = {"langfuse_session_id": session_id}

    try:
        response = chat.invoke(messages, config=lc_config)
        content = response.content
        log.debug("LangChain invoke success (trace=%s, model=%s)", trace_name, model_name)
        return content if isinstance(content, str) else str(content)
    except Exception as e:
        log.warning("LangChain invoke failed: %s", e)
        return None
