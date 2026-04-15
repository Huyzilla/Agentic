"""
LLM-assisted persona extraction.
Converts raw persona markdown into structured risk profiles via LLM.
Falls back to regex heuristic when LLM is disabled or fails.

Output cached to outputs/cache/persona_profiles.json to avoid repeated calls.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Optional

import config as cfg
from config import get_logger
from llm import client as llm_client
from llm.prompts import PERSONA_EXTRACTION

log = get_logger(__name__)

# Default structured profile when extraction fails or is skipped
_DEFAULT_PROFILE = {
    "expected_mobility_level": "unknown",
    "expected_social_regularity": "unknown",
    "expected_travel_frequency": "unknown",
    "health_vulnerability_level": "low",
    "baseline_risk_hints": [],
    "known_warning_signals": [],
}

# Keywords for heuristic fallback
_MOBILITY_MAP = {
    "very low": "very_low", "very high": "very_high",
    "extremely high": "very_high",
    "low-moderate": "moderate", "moderate-high": "high",
    "low": "low", "moderate": "moderate", "high": "high",
}

_WARNING_KEYWORDS = [
    "withdrawing", "declining", "fatigue", "pain", "sleep issues",
    "skipping", "cancelled", "cancelling", "isolated", "weight loss",
    "avoids", "irregular", "stopped", "erratic", "exhausted", "run-down",
    "run down", "alcohol", "trouble sleeping", "distracted",
    "chest tightness", "appetite loss", "energy drinks",
    "back pain", "poorly", "headaches", "tired", "thinner", "slower",
    "forgetting", "repeating stories",
]


# ---------------------------------------------------------------------------
# Cache management
# ---------------------------------------------------------------------------
def _load_cache() -> Dict[str, dict]:
    cache_file = cfg.PERSONA_CACHE_FILE
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _save_cache(cache: Dict[str, dict]) -> None:
    cache_file = cfg.PERSONA_CACHE_FILE
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Heuristic fallback (no LLM)
# ---------------------------------------------------------------------------
def _heuristic_extract(persona_text: str) -> dict:
    """Regex-based extraction when LLM is unavailable."""
    lower = persona_text.lower()
    profile = dict(_DEFAULT_PROFILE)
    profile["baseline_risk_hints"] = []
    profile["known_warning_signals"] = []

    # Mobility
    mob_match = re.search(r"\*\*mobility:\*\*\s*(.+?)(?:\.|$)", lower, re.MULTILINE)
    if mob_match:
        mob_text = mob_match.group(1).strip()
        for pattern, level in _MOBILITY_MAP.items():
            if pattern in mob_text:
                profile["expected_mobility_level"] = level
                break

    # Travel
    if any(w in lower for w in ["multiple international", "very frequent", "frequently"]):
        profile["expected_travel_frequency"] = "very_frequent"
    elif any(w in lower for w in ["several times a year", "travels frequently"]):
        profile["expected_travel_frequency"] = "frequent"
    elif any(w in lower for w in ["once a year", "occasionally", "rare"]):
        profile["expected_travel_frequency"] = "rare"
    elif "never" in lower or "has not traveled" in lower:
        profile["expected_travel_frequency"] = "never"
    else:
        profile["expected_travel_frequency"] = "occasional"

    # Social
    if any(w in lower for w in ["isolated", "alone most", "spending more time alone"]):
        profile["expected_social_regularity"] = "isolated"
    elif any(w in lower for w in ["withdrawing", "cancelling plans", "declining invitations"]):
        profile["expected_social_regularity"] = "low"
    elif any(w in lower for w in ["broad", "active", "strong", "extensive", "very active"]):
        profile["expected_social_regularity"] = "high"
    else:
        profile["expected_social_regularity"] = "moderate"

    # Warning signals
    found = [kw for kw in _WARNING_KEYWORDS if kw in lower]
    profile["known_warning_signals"] = found

    # Health vulnerability
    if len(found) >= 3:
        profile["health_vulnerability_level"] = "high"
    elif len(found) >= 1:
        profile["health_vulnerability_level"] = "moderate"
    else:
        profile["health_vulnerability_level"] = "low"

    # Risk hints
    if "lives alone" in lower or "living alone" in lower or "widowed" in lower:
        profile["baseline_risk_hints"].append("lives alone")
    if "retired" in lower:
        profile["baseline_risk_hints"].append("retired")
    age_match = re.search(r"\*\*age:\*\*\s*(\d+)", lower)
    if age_match and int(age_match.group(1)) >= 75:
        profile["baseline_risk_hints"].append("elderly (75+)")
    if "irregular" in lower:
        profile["baseline_risk_hints"].append("irregular schedule")
    if "chronic" in lower:
        profile["baseline_risk_hints"].append("chronic conditions")

    return profile


# ---------------------------------------------------------------------------
# LLM extraction
# ---------------------------------------------------------------------------
def _llm_extract(persona_text: str) -> Optional[dict]:
    """Call LLM to parse persona into structured profile."""
    prompt = PERSONA_EXTRACTION.format(persona_text=persona_text)
    response = llm_client.complete(
        prompt,
        system="You are a health-risk analysis assistant. Return only valid JSON.",
        temperature=0.05,
        max_tokens=400,
        trace_name="persona-extraction",
    )
    if response is None:
        return None

    # Parse JSON from response (handle markdown fences)
    text = response.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)
        # Validate required keys
        required = {"expected_mobility_level", "health_vulnerability_level",
                     "known_warning_signals"}
        if not required.issubset(parsed.keys()):
            log.warning("LLM response missing required keys, falling back")
            return None
        return parsed
    except json.JSONDecodeError as e:
        log.warning("LLM returned invalid JSON: %s", e)
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def extract_persona_profiles(
    personas: Dict[str, str],
) -> Dict[str, dict]:
    """
    Extract structured profiles for all citizens.
    Uses cache → LLM → heuristic fallback chain.
    Returns {citizen_id: profile_dict}.
    """
    cache = _load_cache()
    results: Dict[str, dict] = {}
    llm_calls = 0

    for cid, text in personas.items():
        # 1. Check cache
        if cid in cache:
            results[cid] = cache[cid]
            continue

        # 2. Try LLM if enabled
        if cfg.LLM_ENABLED and cfg.ENABLE_PERSONA_LLM:
            profile = _llm_extract(text)
            if profile is not None:
                results[cid] = profile
                cache[cid] = profile
                llm_calls += 1
                log.info("LLM persona extraction for %s: vuln=%s, warnings=%s",
                         cid, profile.get("health_vulnerability_level"),
                         profile.get("known_warning_signals"))
                continue

        # 3. Heuristic fallback
        profile = _heuristic_extract(text)
        results[cid] = profile
        cache[cid] = profile
        log.debug("Heuristic persona extraction for %s", cid)

    # Persist cache
    _save_cache(cache)
    log.info("Persona extraction complete: %d citizens, %d LLM calls", len(results), llm_calls)
    return results
