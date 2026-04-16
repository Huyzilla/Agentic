"""
Persona extraction: code-first structured parsing of markdown personas.
LLM is only used as fallback when the heuristic parser reports low confidence.

Output cached to outputs/cache/persona_profiles.json to avoid repeated calls.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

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
    # Paragraph / narrative signals (from real personas)
    "sleeping poorly", "barely drives", "stopped traveling", "increasingly",
    "fast food", "looks increasingly", "run down", "more days off",
    "avoiding medical", "avoid medical", "fewer hours", "barely",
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


def _extract_main_paragraph(persona_text: str) -> str:
    """Narrative paragraph(s) between header block and **Mobility:**."""
    # Standard: **City:** ... then blank line(s) then prose
    m = re.search(
        r"\*\*City:\*\*[^\n]*(?:\n[^\n]*)*\n\n(.+?)(?=\n\n\*\*Mobility:)",
        persona_text,
        re.DOTALL | re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()
    # No City line: prose after occupation line until Mobility
    m2 = re.search(
        r"(?:^##[^\n]+\n(?:[^\n]+\n)?\n)(.+?)(?=\n\n\*\*Mobility:)",
        persona_text,
        re.DOTALL | re.IGNORECASE,
    )
    if m2:
        return m2.group(1).strip()
    return ""


def _heuristic_extract(persona_text: str) -> Tuple[dict, str]:
    """
    Regex-based extraction. Returns (profile, confidence) where confidence is
    high | medium | low. LLM fallback should run only when confidence == low.
    """
    lower = persona_text.lower()
    profile = dict(_DEFAULT_PROFILE)
    profile["baseline_risk_hints"] = []
    profile["known_warning_signals"] = []

    paragraph = _extract_main_paragraph(persona_text)
    combined = lower + "\n" + paragraph.lower()

    # Mobility (structured line)
    mob_match = re.search(r"\*\*mobility:\*\*\s*(.+?)(?:\.|$)", lower, re.MULTILINE)
    if mob_match:
        mob_text = mob_match.group(1).strip()
        for pattern, level in _MOBILITY_MAP.items():
            if pattern in mob_text:
                profile["expected_mobility_level"] = level
                break

    # Travel
    if any(w in combined for w in ["multiple international", "very frequent", "frequently"]):
        profile["expected_travel_frequency"] = "very_frequent"
    elif any(w in combined for w in ["several times a year", "travels frequently"]):
        profile["expected_travel_frequency"] = "frequent"
    elif any(w in combined for w in ["once a year", "occasionally", "rare"]):
        profile["expected_travel_frequency"] = "rare"
    elif "never" in combined or "has not traveled" in combined:
        profile["expected_travel_frequency"] = "never"
    else:
        profile["expected_travel_frequency"] = "occasional"

    # Social
    if any(w in combined for w in ["isolated", "alone most", "spending more time alone"]):
        profile["expected_social_regularity"] = "isolated"
    elif any(w in combined for w in ["withdrawing", "cancelling plans", "declining invitations"]):
        profile["expected_social_regularity"] = "low"
    elif any(w in combined for w in ["broad", "active", "strong", "extensive", "very active"]):
        profile["expected_social_regularity"] = "high"
    else:
        profile["expected_social_regularity"] = "moderate"

    # Warning signals (full text + paragraph)
    found = [kw for kw in _WARNING_KEYWORDS if kw in combined]
    profile["known_warning_signals"] = list(dict.fromkeys(found))

    # Health vulnerability
    if len(profile["known_warning_signals"]) >= 3:
        profile["health_vulnerability_level"] = "high"
    elif len(profile["known_warning_signals"]) >= 1:
        profile["health_vulnerability_level"] = "moderate"
    else:
        profile["health_vulnerability_level"] = "low"

    # Risk hints
    if "lives alone" in combined or "living alone" in combined or "widowed" in combined:
        profile["baseline_risk_hints"].append("lives alone")
    if "retired" in combined:
        profile["baseline_risk_hints"].append("retired")
    age_match = re.search(r"\*\*age:\*\*\s*(\d+)", lower)
    if age_match and int(age_match.group(1)) >= 75:
        profile["baseline_risk_hints"].append("elderly (75+)")
    if "irregular" in combined:
        profile["baseline_risk_hints"].append("irregular schedule")
    if "chronic" in combined:
        profile["baseline_risk_hints"].append("chronic conditions")

    # --- Confidence scoring ---
    has_header = bool(re.search(r"^##\s+\S+", persona_text, re.MULTILINE))
    has_mob = bool(re.search(r"\*\*mobility:\*\*", lower))
    has_health = bool(re.search(r"\*\*health behavior:\*\*", lower))
    has_social = bool(re.search(r"\*\*social pattern:\*\*", lower))
    has_city = bool(re.search(r"\*\*city:\*\*", lower))
    struct_count = sum(1 for x in (has_mob, has_health, has_social) if x)
    para_ok = len(paragraph) > 30
    text_len_ok = len(persona_text.strip()) >= 40

    if not has_header or not text_len_ok:
        confidence = "low"
    elif struct_count >= 3 and (para_ok or has_city):
        confidence = "high"
    elif struct_count >= 2:
        confidence = "medium"
    else:
        confidence = "low"

    return profile, confidence


# ---------------------------------------------------------------------------
# LLM extraction (fallback only)
# ---------------------------------------------------------------------------
def _llm_extract(persona_text: str) -> Optional[dict]:
    """Call LLM to parse persona into structured profile (cheap model)."""
    prompt = PERSONA_EXTRACTION.format(persona_text=persona_text)
    response = llm_client.complete(
        prompt,
        system="You are a health-risk analysis assistant. Return only valid JSON.",
        models=[cfg.EXTRACTION_FALLBACK_MODEL],
        temperature=cfg.EXTRACTION_TEMPERATURE,
        max_tokens=cfg.EXTRACTION_MAX_TOKENS,
        trace_name="persona-extraction",
    )
    if response is None:
        return None

    text = response.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)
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
    Uses cache → code parser → (optional LLM when confidence low).
    Returns {citizen_id: profile_dict}.
    """
    cache = _load_cache()
    results: Dict[str, dict] = {}
    llm_calls = 0

    for cid, text in personas.items():
        if cid in cache:
            results[cid] = cache[cid]
            continue

        profile, confidence = _heuristic_extract(text)

        if (
            cfg.LLM_ENABLED
            and cfg.ENABLE_PERSONA_LLM
            and confidence == "low"
        ):
            llm_profile = _llm_extract(text)
            if llm_profile is not None:
                profile = llm_profile
                llm_calls += 1
                log.info(
                    "LLM persona fallback for %s (code confidence=low): vuln=%s",
                    cid, profile.get("health_vulnerability_level"),
                )
            else:
                log.debug("LLM persona fallback failed for %s, using heuristic", cid)
        else:
            log.debug(
                "Heuristic persona for %s (confidence=%s)",
                cid, confidence,
            )

        results[cid] = profile
        cache[cid] = profile

    _save_cache(cache)
    log.info("Persona extraction complete: %d citizens, %d LLM calls", len(results), llm_calls)
    return results
