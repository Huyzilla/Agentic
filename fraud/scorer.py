"""
Composite fraud score (0–1) and decision thresholds.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from config import COMPOSITE_BORDERLINE_LOW, COMPOSITE_FLAG_THRESHOLD
from fraud.schemas import FraudScoreResult

# Slightly lower defaults for fraud vs health pipeline if YAML not tuned
_FRAUD_HIGH = float(COMPOSITE_FLAG_THRESHOLD)
_FRAUD_LOW = float(COMPOSITE_BORDERLINE_LOW)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def composite_fraud_score(features: Dict[str, float]) -> Tuple[float, List[str]]:
    """
    Weighted blend of engineered features → single score + human-readable reasons.
    """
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
    phish_prox = 1.0 - _clamp01(h_phish / 336.0)  # 14 days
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

    geo_loose = 1.0 - _clamp01(
        features.get("min_km_to_recent_pings", 0.0) / 500.0
    )

    score = (
        0.22 * ratio_risk
        + 0.14 * z_risk
        + 0.20 * phish_prox
        + 0.12 * phish_ct_r
        + 0.14 * new_pay_risk
        + 0.10 * sus
        + 0.05 * burst
        + 0.03 * geo_loose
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
    reasons = list(hard_reasons)
    if hard_rule:
        return FraudScoreResult(
            txn_id=txn_id,
            fraud_score=1.0,
            flag=True,
            confidence="high",
            hard_rule=True,
            reasons=reasons + composite_reasons,
        )

    reasons.extend(composite_reasons)
    flag = False
    confidence = "medium"
    if fraud_score >= _FRAUD_HIGH:
        flag = True
        confidence = "medium"
    elif fraud_score >= _FRAUD_LOW:
        confidence = "low"
    else:
        confidence = "medium"

    return FraudScoreResult(
        txn_id=txn_id,
        fraud_score=fraud_score,
        flag=flag,
        confidence=confidence,
        hard_rule=False,
        reasons=reasons,
    )


def is_borderline(score: float) -> bool:
    return _FRAUD_LOW <= score < _FRAUD_HIGH
