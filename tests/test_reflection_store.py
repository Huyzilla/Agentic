"""Tests for reflection store — load, save, add, context retrieval."""
import sys
import json
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg
from memory.reflection_store import (
    load_reflections, save_reflections, add_reflection,
    get_citizen_context, get_reflection_summary,
)


def test_empty_store():
    """Empty store should have _global key."""
    original = cfg.REFLECTION_FILE
    cfg.REFLECTION_FILE = Path(tempfile.mktemp(suffix=".json"))
    try:
        store = load_reflections()
        assert "_global" in store
        assert len(store["_global"]) == 0
    finally:
        cfg.REFLECTION_FILE = original


def test_add_and_retrieve():
    """Add a reflection and retrieve context."""
    original = cfg.REFLECTION_FILE
    tmp = Path(tempfile.mktemp(suffix=".json"))
    cfg.REFLECTION_FILE = tmp
    try:
        store = load_reflections()

        add_reflection(
            store=store,
            citizen_id="CIT001",
            decision="flag",
            confidence="medium",
            borderline_reason="score near threshold",
            reasoning="Persona indicates social withdrawal",
            memory_note="Social withdrawal in young adults often precedes health decline",
            source="llm_verified",
            level="level_1",
        )

        assert "CIT001" in store
        assert len(store["CIT001"]) == 1
        assert len(store["_global"]) == 1
        assert "social withdrawal" in store["_global"][0]["heuristic"].lower()

        # Context retrieval
        context = get_citizen_context(store, "CIT001")
        assert "CIT001" in context or "flag" in context

        # Save and reload
        save_reflections(store)
        store2 = load_reflections()
        assert "CIT001" in store2
        assert len(store2["_global"]) == 1

    finally:
        cfg.REFLECTION_FILE = original
        if tmp.exists():
            tmp.unlink()


def test_summary():
    store = {"_global": [{"heuristic": "test"}], "CIT001": [{"note": "a"}], "CIT002": [{"note": "b"}, {"note": "c"}]}
    summary = get_reflection_summary(store)
    assert summary["citizens_tracked"] == 2
    assert summary["total_citizen_notes"] == 3
    assert summary["global_heuristics"] == 1


def test_context_no_prior():
    """Context for unknown citizen should return appropriate message."""
    store = {"_global": []}
    ctx = get_citizen_context(store, "UNKNOWN")
    assert "no prior" in ctx.lower() or "No prior" in ctx


def test_disabled_mode():
    """When reflection memory disabled, load/save should be no-ops."""
    original_enabled = cfg.ENABLE_REFLECTION_MEMORY
    cfg.ENABLE_REFLECTION_MEMORY = False
    try:
        store = load_reflections()
        assert "_global" in store
        save_reflections(store)  # should not crash
    finally:
        cfg.ENABLE_REFLECTION_MEMORY = original_enabled


if __name__ == "__main__":
    test_empty_store()
    test_add_and_retrieve()
    test_summary()
    test_context_no_prior()
    test_disabled_mode()
    print("All reflection store tests passed!")
