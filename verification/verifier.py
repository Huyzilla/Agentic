"""
Verifier agent — Reflexion-inspired self-critique loop.
Phase 1: Rule-based consistency checker.
Phase 2+ (TODO): LLM-assisted verification for borderline cases.
"""
from __future__ import annotations
from typing import Dict, List, Tuple

from schemas.types import CitizenMemory, RiskScoreResult
from config import get_logger

log = get_logger(__name__)


def verify_decisions(
    decisions: Dict[str, RiskScoreResult],
    memories: Dict[str, CitizenMemory],
    temporal_feats: Dict[str, Dict[str, float]],
    static_feats: Dict[str, Dict[str, float]],
) -> Dict[str, RiskScoreResult]:
    """
    Post-scoring verification pass.
    Checks for consistency, multi-signal agreement, and persona-data alignment.
    Modifies decision confidence and can flip borderline flags.
    """
    verified = dict(decisions)

    for cid, decision in verified.items():
        t_feats = temporal_feats.get(cid, {})
        s_feats = static_feats.get(cid, {})
        mem = memories.get(cid)

        notes: List[str] = []

        if decision.flag:
            # --- Verify flagged citizens: do multiple signals agree? ---
            signal_count = _count_risk_signals(t_feats, s_feats)

            if decision.confidence == "high":
                notes.append(f"High-confidence flag, {signal_count} signals")
            elif signal_count >= 3:
                decision.confidence = "medium"
                notes.append(f"Upgraded confidence: {signal_count} converging signals")
            elif signal_count <= 1 and not decision.hard_rule_triggered:
                # Weak flag — consider removing
                decision.flag = False
                decision.confidence = "low"
                notes.append(f"Removed flag: only {signal_count} signal, likely noise")
                log.info("Verifier removed flag for %s (weak signal)", cid)

        else:
            # --- Verify unflagged: did we miss someone? ---
            # Check if persona screams risk but data is borderline
            if (
                s_feats.get("persona_health_declining", 0)
                and s_feats.get("persona_social_withdrawing", 0)
                and t_feats.get("activity_slope", 0) < -0.2
            ):
                decision.flag = True
                decision.confidence = "low"
                decision.reasons.append("[VERIFIER] Persona strongly indicates risk + mild data decline")
                notes.append("Verifier escalated: persona+data alignment")
                log.info("Verifier escalated %s based on persona+data alignment", cid)

        # Record notes in memory
        if mem and notes:
            mem.verifier_notes.extend(notes)

    flagged = [cid for cid, d in verified.items() if d.flag]
    log.info(
        "Verification complete: %d/%d citizens flagged",
        len(flagged), len(verified),
    )

    return verified


def _count_risk_signals(t: Dict[str, float], s: Dict[str, float]) -> int:
    """Count how many independent risk signals are active."""
    count = 0
    if t.get("activity_drift", 0) < -5:
        count += 1
    if t.get("sleep_drift", 0) < -5:
        count += 1
    if t.get("env_drift", 0) > 10:
        count += 1
    if t.get("escalation_count", 0) >= 1:
        count += 1
    if t.get("activity_slope", 0) < -0.3:
        count += 1
    if s.get("persona_health_declining", 0):
        count += 1
    if s.get("persona_social_withdrawing", 0):
        count += 1
    return count


def generate_reflection_report(
    decisions: Dict[str, RiskScoreResult],
    level_name: str,
) -> Dict:
    """Generate a level-wise reflection summary for future calibration."""
    flagged = [d for d in decisions.values() if d.flag]
    total = len(decisions)
    flag_ratio = len(flagged) / total if total > 0 else 0

    high_conf = sum(1 for d in flagged if d.confidence == "high")
    med_conf = sum(1 for d in flagged if d.confidence == "medium")
    low_conf = sum(1 for d in flagged if d.confidence == "low")

    report = {
        "level": level_name,
        "total_citizens": total,
        "flagged_count": len(flagged),
        "flag_ratio": round(flag_ratio, 3),
        "confidence_breakdown": {
            "high": high_conf,
            "medium": med_conf,
            "low": low_conf,
        },
        "flagged_ids": [d.citizen_id for d in flagged],
    }

    log.info(
        "Reflection [%s]: %d/%d flagged (%.1f%%), confidence: H=%d M=%d L=%d",
        level_name, len(flagged), total, flag_ratio * 100,
        high_conf, med_conf, low_conf,
    )
    return report
