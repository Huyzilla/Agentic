"""
Langfuse tracing utilities.
Provides session ID generation, singleton Langfuse client, CallbackHandler
factory, and flush utility.

This module is the ONLY place that directly imports langfuse SDK.
Everything else goes through llm/client.py abstraction.
"""
from __future__ import annotations

import os
from typing import Optional

import config as cfg
from config import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Lazy imports — langfuse may not be installed in all environments
# ---------------------------------------------------------------------------
_langfuse_client = None
_session_id: Optional[str] = None


def _import_langfuse():
    """Import langfuse lazily to avoid hard dependency."""
    try:
        from langfuse import Langfuse
        try:
            from langfuse.callback import CallbackHandler
        except ImportError:
            from langfuse.langchain import CallbackHandler
        return Langfuse, CallbackHandler
    except ImportError:
        log.warning("langfuse not installed — tracing disabled")
        return None, None


def _import_ulid():
    try:
        import ulid
        return ulid
    except ImportError:
        log.warning("ulid-py not installed — using fallback ID generation")
        return None


# ---------------------------------------------------------------------------
# Session ID: {TEAM_NAME}-{ULID}
# ---------------------------------------------------------------------------
def generate_session_id() -> str:
    """Generate a session ID in format {TEAM_NAME}-{ULID}."""
    ulid_mod = _import_ulid()
    if ulid_mod:
        uid = str(ulid_mod.new())
    else:
        import uuid
        uid = uuid.uuid4().hex[:26].upper()

    team = cfg.TEAM_NAME.replace(" ", "-")
    session_id = f"{team}-{uid}"
    return session_id


# ---------------------------------------------------------------------------
# Singleton Langfuse client
# ---------------------------------------------------------------------------
def get_langfuse_client():
    """Get or create singleton Langfuse client."""
    global _langfuse_client
    if _langfuse_client is not None:
        return _langfuse_client

    if not cfg.TRACING_ENABLED:
        return None

    Langfuse, _ = _import_langfuse()
    if Langfuse is None:
        return None

    try:
        _langfuse_client = Langfuse(
            public_key=cfg.LANGFUSE_PUBLIC_KEY,
            secret_key=cfg.LANGFUSE_SECRET_KEY,
            host=cfg.LANGFUSE_HOST,
        )
        log.info("Langfuse client initialized (host=%s)", cfg.LANGFUSE_HOST)
        return _langfuse_client
    except Exception as e:
        log.warning("Failed to init Langfuse: %s — tracing disabled", e)
        return None


# ---------------------------------------------------------------------------
# CallbackHandler factory
# ---------------------------------------------------------------------------
def create_callback_handler(session_id: str, trace_name: str = "llm-call") -> Optional[object]:
    """
    Create a Langfuse CallbackHandler for LangChain integration.
    Returns None if tracing is not available.

    Langfuse v3 reads keys from env vars (LANGFUSE_PUBLIC_KEY,
    LANGFUSE_SECRET_KEY, LANGFUSE_HOST). session_id is passed via
    LangChain invoke metadata instead.
    """
    if not cfg.TRACING_ENABLED:
        return None

    _, CallbackHandler = _import_langfuse()
    if CallbackHandler is None:
        return None

    try:
        # Ensure env vars are set for Langfuse v3 auto-config
        import os
        os.environ["LANGFUSE_PUBLIC_KEY"] = cfg.LANGFUSE_PUBLIC_KEY
        os.environ["LANGFUSE_SECRET_KEY"] = cfg.LANGFUSE_SECRET_KEY
        os.environ["LANGFUSE_HOST"] = cfg.LANGFUSE_HOST

        # v3 requires a singleton Langfuse client to be initialized first
        get_langfuse_client()

        handler = CallbackHandler(
            public_key=cfg.LANGFUSE_PUBLIC_KEY,
            trace_context={"trace_id": f"{session_id}-{trace_name}"},
            update_trace=True,
        )
        return handler
    except Exception as e:
        log.warning("Failed to create CallbackHandler: %s", e)
        return None


# ---------------------------------------------------------------------------
# Session management
# ---------------------------------------------------------------------------
def init_session() -> str:
    """Initialize a new tracing session. Returns session_id."""
    global _session_id
    _session_id = generate_session_id()
    log.info("Tracing session: %s (enabled=%s)", _session_id, cfg.TRACING_ENABLED)
    return _session_id


def get_session_id() -> Optional[str]:
    """Get current session ID, or None if not initialized."""
    return _session_id


# ---------------------------------------------------------------------------
# Flush
# ---------------------------------------------------------------------------
def flush():
    """Flush all pending Langfuse traces. Call at end of pipeline run."""
    client = get_langfuse_client()
    if client is not None:
        try:
            client.flush()
            log.info("Langfuse traces flushed")
        except Exception as e:
            log.warning("Failed to flush Langfuse: %s", e)
