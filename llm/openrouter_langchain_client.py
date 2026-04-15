"""
OpenRouter adapter using LangChain's ChatOpenAI.
This is the ONLY module in the project that imports LangChain.

Purpose: enable Langfuse tracing via LangChain callbacks while keeping
the rest of the codebase LangChain-free.
"""
from __future__ import annotations

from typing import Optional

import config as cfg
from config import get_logger
from llm.langfuse_tracing import create_callback_handler, get_session_id

log = get_logger(__name__)

# Lazy singleton
_chat_model = None


def _get_chat_model():
    """Lazy-init ChatOpenAI pointing at OpenRouter."""
    global _chat_model
    if _chat_model is not None:
        return _chat_model

    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        log.warning("langchain-openai not installed — LangChain adapter unavailable")
        return None

    try:
        _chat_model = ChatOpenAI(
            model=cfg.OPENROUTER_MODEL,
            openai_api_key=cfg.OPENROUTER_API_KEY,
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=cfg.LLM_TEMPERATURE,
            max_tokens=cfg.LLM_MAX_TOKENS,
        )
        log.info("LangChain ChatOpenAI adapter initialized (model=%s)", cfg.OPENROUTER_MODEL)
        return _chat_model
    except Exception as e:
        log.warning("Failed to init ChatOpenAI: %s", e)
        return None


def invoke(
    prompt: str,
    system: str = "You are a helpful assistant.",
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    trace_name: str = "llm-call",
) -> Optional[str]:
    """
    Invoke LLM via LangChain ChatOpenAI + Langfuse tracing.
    Returns response text or None on failure.
    """
    model = _get_chat_model()
    if model is None:
        return None

    # Build messages
    from langchain_core.messages import SystemMessage, HumanMessage
    messages = [SystemMessage(content=system), HumanMessage(content=prompt)]

    # Override params if provided
    invoke_kwargs = {}
    if temperature is not None or max_tokens is not None:
        model_kwargs = {}
        if temperature is not None:
            model_kwargs["temperature"] = temperature
        if max_tokens is not None:
            model_kwargs["max_tokens"] = max_tokens
        invoke_kwargs = model_kwargs  # ChatOpenAI handles these via invoke config

    # Build config with Langfuse callback
    config = {}
    session_id = get_session_id()
    handler = create_callback_handler(
        session_id=session_id or "no-session",
        trace_name=trace_name,
    )
    if handler is not None:
        config["callbacks"] = [handler]
        # Pass session metadata
        config["metadata"] = {"langfuse_session_id": session_id}

    try:
        response = model.invoke(messages, config=config)
        content = response.content
        log.debug("LangChain invoke success (trace=%s)", trace_name)
        return content
    except Exception as e:
        log.warning("LangChain invoke failed: %s", e)
        return None
