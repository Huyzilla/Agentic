"""
Borderline case selector.
Decides which citizens need escalation to LLM verifier.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from schemas.types import RiskScoreResult
from config import (
    COMPOSITE_FLAG_THRESHOLD,
    BORDERLINE_MARGIN,
    get_logger,
)

log = get_logger(__name__)


def select_borderline_cases(
    decisions: Dict[str, RiskScoreResult],
    temporal_feats: Dict[str, Dict[str, float]],
    static_feats: Dict[str, Dict[str, float]],
    persona_profiles: Dict[str, dict],
) -> List[Tuple[str, str]]:
    """
    Identify borderline cases that warrant LLM review.
    Returns list of (citizen_id, reason) tuples.

    A case is borderline if ANY of the following hold:
      1. Score is close to threshold (within margin)
      2. Deterministic decision has low confidence
      3. Persona strongly indicates risk but rules did NOT flag
      4. Strong drift signals but no escalation events
      5. Persona-data mismatch (persona says healthy, data declining, or vice versa)
    """
    borderline: List[Tuple[str, str]] = []

    for cid, decision in decisions.items():
        t = temporal_feats.get(cid, {})
        s = static_feats.get(cid, {})
        pp = persona_profiles.get(cid, {})

        reasons: List[str] = []

        # 1. Score close to threshold
        score = decision.composite_score
        distance = abs(score - COMPOSITE_FLAG_THRESHOLD)
        if distance <= BORDERLINE_MARGIN and not decision.hard_rule_triggered:
            reasons.append(f"score {score:.3f} within margin of threshold {COMPOSITE_FLAG_THRESHOLD}")

        # 2. Low confidence from deterministic scorer
        if decision.confidence == "low":
            reasons.append("deterministic confidence=low")

        # 3. Persona indicates risk but not flagged
        vuln = pp.get("health_vulnerability_level", "low")
        warnings = pp.get("known_warning_signals", [])
        if not decision.flag and vuln in ("high", "critical"):
            reasons.append(f"persona vulnerability={vuln} but not flagged")
        if not decision.flag and len(warnings) >= 3:
            reasons.append(f"persona has {len(warnings)} warning signals but not flagged")

        # 4. Strong drift but no escalation
        act_drift = t.get("activity_drift", 0)
        sleep_drift = t.get("sleep_drift", 0)
        esc = t.get("escalation_count", 0)
        if act_drift < -8 and esc == 0 and not decision.flag:
            reasons.append(f"activity drift={act_drift:.1f} but no escalation events")
        if sleep_drift < -10 and esc == 0 and not decision.flag:
            reasons.append(f"sleep drift={sleep_drift:.1f} but no escalation events")

        # 5. Persona-data mismatch
        if decision.flag and vuln == "low" and len(warnings) == 0:
            reasons.append("flagged but persona indicates low vulnerability")

        if reasons:
            combined = "; ".join(reasons)
            borderline.append((cid, combined))

    log.info("Borderline selection: %d/%d cases identified", len(borderline), len(decisions))
    for cid, reason in borderline:
        log.info("  BORDERLINE %s: %s", cid, reason)

    return borderline
