"""
Reflection store — Reflexion-inspired memory for cross-run learning.
Stores per-citizen decision history and global heuristics.
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Dict, List, Optional

from config import REFLECTION_FILE, get_logger

log = get_logger("memory.reflection")


def load_reflections() -> Dict[str, List[dict]]:
    """Load reflection store from disk. Returns empty dict if file missing."""
    if REFLECTION_FILE.exists():
        try:
            data = json.loads(REFLECTION_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                log.info("Loaded reflections from %s", REFLECTION_FILE)
                return data
        except (json.JSONDecodeError, OSError) as e:
            log.warning("Failed to load reflections: %s", e)
    return {}


def save_reflections(store: Dict[str, List[dict]]) -> None:
    """Persist the reflection store to disk."""
    REFLECTION_FILE.parent.mkdir(parents=True, exist_ok=True)
    REFLECTION_FILE.write_text(json.dumps(store, indent=2), encoding="utf-8")
    log.info("Saved reflections to %s", REFLECTION_FILE)


def add_reflection(
    store: Dict[str, List[dict]],
    citizen_id: str,
    decision: str,
    confidence: str,
    borderline_reason: str = "",
    reasoning: str = "",
    memory_note: str = "",
    source: str = "",
    level: str = "",
) -> None:
    """Add a reflection note for a citizen and optionally a global heuristic."""
    note = {
        "timestamp": datetime.now().isoformat(),
        "level": level,
        "decision": decision,
        "confidence": confidence,
        "borderline_reason": borderline_reason,
        "reasoning": reasoning,
        "source": source,
    }
    store.setdefault(citizen_id, []).append(note)

    if memory_note and len(memory_note) > 10:
        store.setdefault("_global", []).append({
            "timestamp": datetime.now().isoformat(),
            "level": level,
            "heuristic": memory_note,
            "derived_from": citizen_id,
        })


def get_citizen_context(store: Dict[str, List[dict]], citizen_id: str) -> str:
    """Get formatted context string for a citizen (last 3 notes + last 5 global)."""
    parts = []

    citizen_notes = store.get(citizen_id, [])
    if citizen_notes:
        recent = citizen_notes[-3:]
        lines = []
        for n in recent:
            lines.append(
                f"- [{n.get('level', '?')}] {n.get('decision', '?')} "
                f"({n.get('confidence', '?')}): {n.get('reasoning', '')}"
            )
        parts.append(f"Last {len(recent)} notes for {citizen_id}:\n" + "\n".join(lines))

    global_notes = store.get("_global", [])
    if global_notes:
        recent_global = global_notes[-5:]
        lines = []
        for g in recent_global:
            lines.append(f"- {g.get('heuristic', '')}")
        parts.append("Recent global heuristics:\n" + "\n".join(lines))

    return "\n\n".join(parts) if parts else "No prior notes."


def get_reflection_summary(store: Dict[str, List[dict]]) -> dict:
    """Return a summary of the reflection store contents."""
    citizen_keys = [k for k in store if k != "_global"]
    total_notes = sum(len(store[k]) for k in citizen_keys)
    global_heuristics = len(store.get("_global", []))
    return {
        "total_citizens": len(citizen_keys),
        "total_citizen_notes": total_notes,
        "global_heuristics": global_heuristics,
    }
