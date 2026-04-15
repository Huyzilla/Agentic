"""
Composite risk scorer.
Combines all features into a 0-1 risk score and makes the final flag decision.
Layer 1 (hard rules) → Layer 2 (composite score) → Layer 3 (persona cross-check).
"""
from __future__ import annotations
from typing import Dict

from schemas.types import RiskScoreResult
from risk.rule_engine import apply_hard_rules
from config import (
    COMPOSITE_FLAG_THRESHOLD,
    COMPOSITE_BORDERLINE_LOW,
    get_logger,
)

log = get_logger(__name__)


def _normalize(value: float, low: float, high: float) -> float:
    """Clamp and normalize a value to 0-1 range."""
    if high == low:
        return 0.0
    return max(0.0, min(1.0, (value - low) / (high - low)))


def compute_risk_score(
    citizen_id: str,
    temporal: Dict[str, float],
    mobility: Dict[str, float],
    static: Dict[str, float],
) -> RiskScoreResult:
    """
    Multi-layer scoring:
      1. Hard rules → auto-flag with high confidence
      2. Composite weighted score → flag / borderline / no-flag
      3. Persona cross-check → adjust confidence
    """
    result = RiskScoreResult(citizen_id=citizen_id)

    # ── Layer 1: Hard rules ───────────────────────────────────────────
    triggered, reason = apply_hard_rules(temporal)
    if triggered:
        result.hard_rule_triggered = True
        result.hard_rule_reason = reason
        result.flag = True
        result.confidence = "high"
        result.reasons.append(f"[HARD RULE] {reason}")
        result.composite_score = 1.0
        return result

    # ── Layer 2: Composite score ──────────────────────────────────────
    # Activity deterioration (negative drift = bad)
    activity_det = _normalize(-temporal.get("activity_drift", 0), 0, 30)

    # Sleep deterioration
    sleep_det = _normalize(-temporal.get("sleep_drift", 0), 0, 20)

    # Environmental exposure increase (positive drift = bad)
    env_inc = _normalize(temporal.get("env_drift", 0), 0, 30)

    # Activity slope (negative = bad)
    slope_risk = _normalize(-temporal.get("activity_slope", 0), 0, 2)

    # Escalation presence (softer than hard rules)
    esc_score = min(1.0, temporal.get("escalation_count", 0) / 3.0)

    # Event frequency acceleration (negative interval slope = more frequent = concerning)
    freq_accel = _normalize(-temporal.get("event_interval_slope", 0), 0, 5)

    # Mobility contraction (negative trend = concerning)
    mob_contract = _normalize(-mobility.get("mobility_trend", 0), 0, 5)

    # Persona risk
    persona_score = static.get("persona_risk_score", 0)

    # Weighted composite
    composite = (
        0.20 * activity_det
        + 0.12 * sleep_det
        + 0.12 * env_inc
        + 0.15 * slope_risk
        + 0.18 * esc_score
        + 0.05 * freq_accel
        + 0.08 * mob_contract
        + 0.10 * persona_score
    )

    result.composite_score = round(composite, 4)

    # ── Layer 3: Decision with persona cross-check ────────────────────
    if composite >= COMPOSITE_FLAG_THRESHOLD:
        result.flag = True
        result.confidence = "medium"
        result.reasons.append(f"Composite score {composite:.3f} >= {COMPOSITE_FLAG_THRESHOLD}")
    elif composite >= COMPOSITE_BORDERLINE_LOW:
        # Borderline — check persona for tiebreaker
        if static.get("persona_health_declining", 0) or static.get("persona_social_withdrawing", 0):
            result.flag = True
            result.confidence = "low"
            result.reasons.append(
                f"Borderline score {composite:.3f} + persona indicates risk"
            )
        else:
            result.flag = False
            result.confidence = "low"
            result.reasons.append(f"Borderline score {composite:.3f}, persona stable → no flag")
    else:
        result.flag = False
        result.confidence = "medium"
        result.reasons.append(f"Low risk score {composite:.3f}")

    # ── Boost: combine slope severity ─────────────────────────────────
    # If activity has severe negative slope AND env is rising, boost even if
    # composite didn't quite cross threshold (catch edge cases)
    if (
        not result.flag
        and temporal.get("activity_slope", 0) < -0.5
        and temporal.get("env_slope", 0) > 0.5
        and temporal.get("last_activity", 100) < 35
    ):
        result.flag = True
        result.confidence = "low"
        result.reasons.append("Severe multi-signal decline (activity+env slopes)")
        result.composite_score = max(result.composite_score, COMPOSITE_FLAG_THRESHOLD)

    return result
