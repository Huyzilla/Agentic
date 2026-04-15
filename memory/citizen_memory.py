"""
Citizen memory — longitudinal state tracking (EHRAgent-inspired).
Each citizen has a JSON file at memory/citizen_memories/{ID}.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from config import MEMORY_DIR, get_logger
from schemas.types import CitizenMemory

log = get_logger("memory.citizen")

_MEMORIES_DIR = MEMORY_DIR / "citizen_memories"


def build_memory(citizen_id: str, temporal_feats: Dict[str, float], persona_risk: str) -> CitizenMemory:
    """Build a CitizenMemory from temporal features and persona risk level."""
    return CitizenMemory(
        citizen_id=citizen_id,
        baseline_activity=temporal_feats.get("baseline_activity", 0),
        baseline_sleep=temporal_feats.get("baseline_sleep", 0),
        baseline_env=temporal_feats.get("baseline_env", 0),
        baseline_event_interval_days=temporal_feats.get("baseline_event_interval_days", 0),
        recent_activity=temporal_feats.get("recent_activity", 0),
        recent_sleep=temporal_feats.get("recent_sleep", 0),
        recent_env=temporal_feats.get("recent_env", 0),
        recent_event_interval_days=temporal_feats.get("recent_event_interval_days", 0),
        activity_drift=temporal_feats.get("activity_drift", 0),
        sleep_drift=temporal_feats.get("sleep_drift", 0),
        env_drift=temporal_feats.get("env_drift", 0),
        persona_risk=persona_risk,
    )


def save_all_memories(memories: Dict[str, CitizenMemory]) -> None:
    """Persist all citizen memories as individual JSON files."""
    _MEMORIES_DIR.mkdir(parents=True, exist_ok=True)
    for cid, mem in memories.items():
        path = _MEMORIES_DIR / f"{cid}.json"
        data = {
            "citizen_id": mem.citizen_id,
            "baseline_activity": mem.baseline_activity,
            "baseline_sleep": mem.baseline_sleep,
            "baseline_env": mem.baseline_env,
            "baseline_event_interval_days": mem.baseline_event_interval_days,
            "recent_activity": mem.recent_activity,
            "recent_sleep": mem.recent_sleep,
            "recent_env": mem.recent_env,
            "recent_event_interval_days": mem.recent_event_interval_days,
            "activity_drift": mem.activity_drift,
            "sleep_drift": mem.sleep_drift,
            "env_drift": mem.env_drift,
            "persona_risk": mem.persona_risk,
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    log.info("Saved %d citizen memories to %s", len(memories), _MEMORIES_DIR)
