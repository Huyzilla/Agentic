"""
Tiered fraud scoring for MirrorPay.

Scoring logic:
  - Tier 1 rule hit → score = 1.0, auto-flag
  - Tier 2: each rule = +0.25 → flag when sum > 0.5
  - Tier 3 context: phishing in 48h before → ×1.5 multiplier
  - User susceptibility from description → risk modifier
  - Asymmetric cost: FP < FN → threshold = 0.45
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional, Tuple

from fraud.schemas import FraudScoreResult

# Thresholds
_FLAG_THRESHOLD = 0.45          # Asymmetric: prefer catching fraud
_BORDERLINE_LOW = 0.25          # Below this = clearly safe
_TIER2_WEIGHT = 0.25            # Each Tier-2 rule adds +0.25


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def tiered_fraud_score(
    tier1_reasons: List[str],
    tier2_reasons: List[str],
    phishing_within_48h: bool,
    user_susceptibility: float,
) -> Tuple[float, List[str], str]:
    """
    Compute final fraud score from tiered rule hits + context.

    Returns (score, all_reasons, confidence).
    """
    all_reasons = list(tier1_reasons) + list(tier2_reasons)

    # Tier 1 → instant flag
    if tier1_reasons:
        return 1.0, all_reasons, "high"

    # Tier 2 additive
    base_score = len(tier2_reasons) * _TIER2_WEIGHT

    # Tier 3 context multiplier: phishing in 48h → ×1.5
    if phishing_within_48h and base_score > 0:
        base_score *= 1.5
        all_reasons.append("[T3] phishing within 48h → ×1.5 multiplier")

    # User susceptibility modifier (0-1): adds up to 0.1
    sus_bonus = user_susceptibility * 0.1
    base_score += sus_bonus

    score = round(_clamp01(base_score), 4)

    if score >= _FLAG_THRESHOLD:
        confidence = "medium"
    elif score >= _BORDERLINE_LOW:
        confidence = "low"
    else:
        confidence = "medium"

    return score, all_reasons, confidence


def decide_from_tiered(
    txn_id: str,
    tier1_reasons: List[str],
    tier2_reasons: List[str],
    phishing_within_48h: bool,
    user_susceptibility: float,
) -> FraudScoreResult:
    """Build FraudScoreResult from tiered rule evaluation."""
    score, reasons, confidence = tiered_fraud_score(
        tier1_reasons, tier2_reasons, phishing_within_48h, user_susceptibility,
    )
    is_tier1 = len(tier1_reasons) > 0
    flag = is_tier1 or score >= _FLAG_THRESHOLD

    return FraudScoreResult(
        txn_id=txn_id,
        fraud_score=score,
        flag=flag,
        confidence=confidence,
        hard_rule=is_tier1,
        reasons=reasons,
    )


def is_borderline(score: float) -> bool:
    """Score in the review zone: might be fraud, needs LLM."""
    return _BORDERLINE_LOW <= score < _FLAG_THRESHOLD


# ---------------------------------------------------------------------------
# Legacy API (kept for backward compatibility if needed)
# ---------------------------------------------------------------------------

def composite_fraud_score(features: Dict[str, float]) -> Tuple[float, List[str]]:
    """Legacy weighted-blend scorer — kept for reference / fallback."""
    reasons: List[str] = []

    ratio = features.get("ratio_monthly_salary", 0.0)
    ratio_risk = _clamp01((ratio - 0.15) / 4.0)
    if ratio_risk > 0.5:
        reasons.append(f"high amount vs monthly income (ratio {ratio:.2f})")

    z = abs(features.get("z_amount_vs_user", 0.0))
    z_risk = _clamp01(z / 4.0)
    if z_risk > 0.45:
        reasons.append(f"amount unusual vs user history (|z|={z:.2f})")

    h_phish = features.get("hours_since_phishing", 9000.0)
    phish_prox = 1.0 - _clamp01(h_phish / 336.0)
    if phish_prox > 0.4:
        reasons.append("transaction soon after phishing window")

    phish_ct = features.get("phishing_count_7d_before", 0.0)
    phish_ct_r = _clamp01(phish_ct / 4.0)
    if phish_ct_r > 0.3:
        reasons.append("multiple phishing messages in prior week")

    first = features.get("first_time_recipient", 0.0)
    ecom = features.get("type_ecom", 0.0)
    new_pay_risk = _clamp01(first * (0.9 if ecom > 0.5 else 0.35))
    if new_pay_risk > 0.4:
        reasons.append("first-time payee or rare recipient")

    sus = features.get("user_phish_susceptibility", 0.35)
    burst = _clamp01(features.get("same_day_txn_count", 0.0) / 4.0)
    geo_loose = 1.0 - _clamp01(features.get("min_km_to_recent_pings", 0.0) / 500.0)

    score = (
        0.22 * ratio_risk + 0.14 * z_risk + 0.20 * phish_prox
        + 0.12 * phish_ct_r + 0.14 * new_pay_risk + 0.10 * sus
        + 0.05 * burst + 0.03 * geo_loose
    )
    score = round(_clamp01(score), 4)
    if not reasons:
        reasons.append(f"composite={score:.3f}")
    return score, reasons


def decide_from_score(
    txn_id: str,
    fraud_score: float,
    hard_rule: bool,
    hard_reasons: List[str],
    composite_reasons: List[str],
) -> FraudScoreResult:
    """Legacy decision function."""
    reasons = list(hard_reasons)
    if hard_rule:
        return FraudScoreResult(
            txn_id=txn_id, fraud_score=1.0, flag=True,
            confidence="high", hard_rule=True,
            reasons=reasons + composite_reasons,
        )
    reasons.extend(composite_reasons)
    flag = fraud_score >= _FLAG_THRESHOLD
    confidence = "medium" if flag else ("low" if fraud_score >= _BORDERLINE_LOW else "medium")
    return FraudScoreResult(
        txn_id=txn_id, fraud_score=fraud_score, flag=flag,
        confidence=confidence, hard_rule=False, reasons=reasons,
    )
