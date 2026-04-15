"""
Deterministic rule engine for hard-flagging citizens.
If any hard rule fires, the citizen is flagged immediately with high confidence.
No LLM used — pure feature thresholds.
"""
from __future__ import annotations
from typing import Dict, List, Tuple

from config import (
    HARD_FLAG_ESCALATION_COUNT,
    ACTIVITY_CRITICAL,
    SLEEP_CRITICAL,
    get_logger,
)

log = get_logger(__name__)


def apply_hard_rules(feats: Dict[str, float]) -> Tuple[bool, str]:
    """
    Check deterministic hard rules.
    Returns (triggered: bool, reason: str).
    """
    reasons: List[str] = []

    esc_count = feats.get("escalation_count", 0)
    activity_slope = feats.get("activity_slope", 0)
    last_activity = feats.get("last_activity", 100)
    last_sleep = feats.get("last_sleep", 100)
    same_day = feats.get("same_day_max_events", 1)
    has_esc = feats.get("has_escalation", 0)

    # Rule 1: Multiple escalation events → almost certainly needs support
    if esc_count >= HARD_FLAG_ESCALATION_COUNT:
        reasons.append(f"Multiple escalation events ({int(esc_count)})")

    # Rule 2: Escalation + declining activity
    if has_esc and activity_slope < -0.3:
        reasons.append(f"Escalation event + activity slope={activity_slope:.2f}")

    # Rule 3: Critical activity and sleep levels
    if last_activity < ACTIVITY_CRITICAL and last_sleep < SLEEP_CRITICAL:
        reasons.append(f"Critical levels: activity={last_activity:.0f}, sleep={last_sleep:.0f}")

    # Rule 4: Same-day event clustering (crisis indicator)
    if same_day >= 2 and esc_count >= 1:
        reasons.append(f"Crisis clustering: {int(same_day)} events same day + escalations")

    triggered = len(reasons) > 0
    reason_str = "; ".join(reasons) if reasons else ""

    if triggered:
        log.debug("Hard rules triggered: %s", reason_str)

    return triggered, reason_str
