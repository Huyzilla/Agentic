"""
Join data from all sources into citizen-centric CitizenRecord objects.
Inspired by EHRAgent's approach to longitudinal per-subject data organization.
"""
from __future__ import annotations
import re
from collections import defaultdict
from typing import Dict, List

from schemas.types import (
    CitizenRecord, LocationPing, PersonaPriors, StatusEvent, UserProfile,
)
from config import get_logger

log = get_logger(__name__)

# Keywords that signal risk in persona text
RISK_KEYWORDS = [
    "withdrawing", "declining", "fatigue", "pain", "sleep issues",
    "skipping", "cancelled", "cancelling", "isolated", "weight loss",
    "avoids", "irregular", "stopped", "erratic", "exhausted", "run-down",
    "run down", "alcohol", "trouble sleeping", "distracted",
    "chest tightness", "appetite loss", "energy drinks",
    "back pain", "poorly", "headaches", "tired",
]

MOBILITY_LEVELS = {
    "very low": "very_low",
    "very high": "very_high",
    "low-moderate": "low_moderate",
    "moderate-high": "moderate_high",
    "extremely high": "very_high",
}


def _parse_persona_priors(text: str) -> PersonaPriors:
    """
    Extract structured priors from persona markdown block using regex.
    No LLM needed — the format is consistent across all levels.
    """
    lower = text.lower()

    # Find risk keywords
    found_keywords = [kw for kw in RISK_KEYWORDS if kw in lower]

    # Extract mobility level from **Mobility:** line
    mob_match = re.search(r"\*\*mobility:\*\*\s*(.+?)(?:\.|$)", lower, re.MULTILINE)
    mobility = "unknown"
    if mob_match:
        mob_text = mob_match.group(1).strip()
        for pattern, level in MOBILITY_LEVELS.items():
            if pattern in mob_text:
                mobility = level
                break
        else:
            if "high" in mob_text:
                mobility = "high"
            elif "moderate" in mob_text:
                mobility = "moderate"
            elif "low" in mob_text:
                mobility = "low"

    # Extract health status
    health_match = re.search(r"\*\*health behavior:\*\*\s*(.+?)(?:\n|$)", lower, re.MULTILINE)
    health = "stable"
    if health_match:
        h_text = health_match.group(1)
        if any(w in h_text for w in ["declining", "critical", "fatigue", "pain", "irregular", "weight loss"]):
            health = "declining"
        elif any(w in h_text for w in ["active", "good", "healthy", "runner", "gym"]):
            health = "healthy"

    # Extract social status
    social_match = re.search(r"\*\*social pattern:\*\*\s*(.+?)(?:\n|$)", lower, re.MULTILINE)
    social = "stable"
    if social_match:
        s_text = social_match.group(1)
        if any(w in s_text for w in ["withdrawing", "isolated", "declining", "alone", "shrinking"]):
            social = "withdrawing"
        elif any(w in s_text for w in ["active", "broad", "strong", "regular"]):
            social = "active"

    # Estimated risk
    kw_count = len(found_keywords)
    if kw_count >= 3:
        risk = "high"
    elif kw_count >= 1:
        risk = "medium"
    else:
        risk = "low"

    return PersonaPriors(
        mobility_level=mobility,
        health_status=health,
        social_status=social,
        risk_keywords=found_keywords,
        risk_keyword_count=kw_count,
        estimated_risk=risk,
    )


def join_citizen_data(
    events: List[StatusEvent],
    users: List[UserProfile],
    locations: List[LocationPing],
    personas: Dict[str, str],
) -> Dict[str, CitizenRecord]:
    """
    Join all data sources by citizen_id → produce CitizenRecord per citizen.
    """
    # Index users
    user_map: Dict[str, UserProfile] = {u.user_id: u for u in users}

    # Group events by citizen
    events_by_citizen: Dict[str, List[StatusEvent]] = defaultdict(list)
    for e in events:
        events_by_citizen[e.citizen_id].append(e)

    # Group locations by citizen
    locs_by_citizen: Dict[str, List[LocationPing]] = defaultdict(list)
    for loc in locations:
        locs_by_citizen[loc.user_id].append(loc)

    # Union of all known citizen IDs
    all_ids = set(user_map.keys()) | set(events_by_citizen.keys())

    citizens: Dict[str, CitizenRecord] = {}
    for cid in sorted(all_ids):
        profile = user_map.get(cid)
        if profile is None:
            log.warning("No user profile for citizen %s, skipping", cid)
            continue

        cit_events = sorted(events_by_citizen.get(cid, []), key=lambda e: e.timestamp)
        cit_locs = sorted(locs_by_citizen.get(cid, []), key=lambda l: l.timestamp)
        persona_text = personas.get(cid, "")
        persona_priors = _parse_persona_priors(persona_text)

        citizens[cid] = CitizenRecord(
            citizen_id=cid,
            profile=profile,
            events=cit_events,
            locations=cit_locs,
            persona_text=persona_text,
            persona_priors=persona_priors,
        )

    log.info("Joined data for %d citizens", len(citizens))
    return citizens
