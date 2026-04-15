"""
Build privacy-aware structured summaries for LLM verifier.
Only sends aggregated features — never raw event data, names, or coordinates.
"""
from __future__ import annotations

from typing import Dict

from config import COMPOSITE_FLAG_THRESHOLD


def build_citizen_summary(
    citizen_id: str,
    temporal: Dict[str, float],
    mobility: Dict[str, float],
    static: Dict[str, float],
    persona_profile: dict,
    composite_score: float,
    borderline_reason: str,
    reflection_context: str = "",
) -> dict:
    """
    Build a minimal, privacy-aware summary dict for LLM prompt formatting.
    """
    age = static.get("age", 0)
    if age >= 75:
        age_group = "elderly (75+)"
    elif age >= 60:
        age_group = "senior (60-74)"
    elif age >= 40:
        age_group = "middle-aged (40-59)"
    elif age >= 25:
        age_group = "young adult (25-39)"
    else:
        age_group = "young (<25)"

    warnings = persona_profile.get("known_warning_signals", [])
    vuln = persona_profile.get("health_vulnerability_level", "unknown")

    return {
        "citizen_id": citizen_id,
        "age": int(age),
        "age_group": age_group,
        "job": "unknown",  # not in static feat dict; populated by caller if available
        "persona_risk": vuln,
        "persona_warnings": ", ".join(warnings) if warnings else "none",
        "baseline_activity": temporal.get("baseline_activity", 0),
        "recent_activity": temporal.get("recent_activity", 0),
        "activity_slope": temporal.get("activity_slope", 0),
        "baseline_sleep": temporal.get("baseline_sleep", 0),
        "recent_sleep": temporal.get("recent_sleep", 0),
        "sleep_slope": temporal.get("sleep_slope", 0),
        "baseline_env": temporal.get("baseline_env", 0),
        "recent_env": temporal.get("recent_env", 0),
        "env_slope": temporal.get("env_slope", 0),
        "escalation_count": int(temporal.get("escalation_count", 0)),
        "mobility_trend": mobility.get("mobility_trend", 0),
        "composite_score": composite_score,
        "threshold": COMPOSITE_FLAG_THRESHOLD,
        "borderline_reason": borderline_reason,
        "reflection_context": reflection_context or "No prior notes.",
    }
