"""
Tabular fraud scorer: deterministic scoring + optional tree-based model.

This module provides:
1. A deterministic weighted scoring function (no labels needed)
2. A threshold search utility (when labels are available)
3. Top-K ranking utility
4. Decision object builder
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Feature weights for deterministic scoring (no training data needed)
# ---------------------------------------------------------------------------
# Each weight represents how much the feature contributes to fraud risk.
# Positive = increases risk, Negative = decreases risk.

_FEATURE_WEIGHTS: Dict[str, float] = {
    # --- Transaction anomaly signals ---
    # amount_vs_salary_ratio is common for rent etc; only flag extreme values
    "amount_vs_salary_ratio": 0.02,
    "amount_zscore": 0.03,
    "amount_above_p75": 0.02,
    "amount_spike": 0.06,
    "amount_vs_user_mean": 0.01,

    # --- Temporal message signals (CRITICAL for phishing-driven fraud) ---
    "suspicious_msg_6h": 0.25,
    "suspicious_msg_24h": 0.18,
    "suspicious_msg_72h": 0.08,
    "suspicious_msg_7d": 0.03,
    "max_phish_score_24h": 0.15,
    "suspicious_domain_24h": 0.12,
    "verify_word_24h": 0.10,
    "lock_threat_24h": 0.12,
    "payment_request_24h": 0.12,
    "brand_impersonation_24h": 0.10,
    "legit_confirm_24h": -0.15,  # reduces risk
    "legit_confirm_72h": -0.08,

    # Phishing score aggregation across windows
    "max_phish_score_24h": 0.15,
    "max_phish_score_72h": 0.10,

    # --- Novelty signals ---
    "recipient_new": 0.04,
    "recipient_first_time_high_amount": 0.08,
    "payment_method_new": 0.02,
    "txn_type_new": 0.01,

    # --- Velocity ---
    "tx_count_last_1h": 0.05,
    "tx_count_last_24h": 0.01,
    "tx_sum_last_1h": 0.02,

    # --- Geo ---
    "far_from_home_500km": 0.06,
    "distance_from_nearest_ping_km": 0.005,
    "city_mismatch": 0.04,
    "impossible_travel": 0.20,
    "geo_consistency_score": -0.04,
    "possible_trip_context": -0.06,

    # --- Time anomaly ---
    "is_night": 0.04,
    "hour_deviation": 0.005,  # very weak — hour deviation is common
    "is_weekend": 0.005,

    # --- Graph ---
    "recipient_fan_in": 0.03,
    "sender_fan_out": 0.01,
    "recipient_seen_globally": -0.02,

    # --- E-commerce burst ---
    "ecommerce_burst_same_day": 0.04,

    # --- Interaction features ---
    "susp_x_phishing": 0.15,
}

# Hard-flag conditions (automatic fraud flag regardless of score)
_HARD_FLAG_CONDITIONS = [
    # (feature_name, operator, threshold, reason_code)
    ("impossible_travel", "==", 1.0, "IMPOSSIBLE_TRAVEL"),
]


def compute_fraud_score(
    features: Dict[str, float],
) -> Tuple[float, List[str]]:
    """
    Compute a deterministic fraud risk score from features.

    Returns:
        (risk_score: float 0-1, reason_codes: List[str])
    """
    raw_score = 0.0
    reason_codes = []

    for feat_name, weight in _FEATURE_WEIGHTS.items():
        val = features.get(feat_name, 0.0)
        if val == 0.0:
            continue

        contribution = 0.0
        if weight > 0:
            # Positive signal: clamp contribution
            if isinstance(val, bool):
                val = float(val)
            contribution = weight * min(val, 5.0)  # cap at 5x
        else:
            # Negative signal (risk reducer)
            contribution = weight * min(val, 3.0)

        raw_score += contribution

        # Track significant contributors
        if abs(contribution) >= 0.05:
            code = _feature_to_reason_code(feat_name)
            reason_codes.append(code)

    # Check hard-flag conditions
    hard_flagged = False
    for feat_name, op, threshold, reason in _HARD_FLAG_CONDITIONS:
        val = features.get(feat_name, 0.0)
        if op == ">=" and val >= threshold:
            hard_flagged = True
            reason_codes.append(reason)
        elif op == "==" and val == threshold:
            hard_flagged = True
            reason_codes.append(reason)

    # Unknown sender IBAN check
    if features.get("unknown_sender_iban", 0.0) > 0:
        hard_flagged = True
        reason_codes.append("UNKNOWN_SENDER_IBAN")
        raw_score += 0.5

    # Sigmoid normalization to [0, 1]
    risk_score = _sigmoid(raw_score, steepness=5.0, midpoint=0.35)

    if hard_flagged:
        risk_score = max(risk_score, 0.85)

    return risk_score, list(set(reason_codes))


def _sigmoid(x: float, steepness: float = 4.0, midpoint: float = 0.3) -> float:
    """Sigmoid function mapping raw score to [0, 1]."""
    return 1.0 / (1.0 + math.exp(-steepness * (x - midpoint)))


def _feature_to_reason_code(feat_name: str) -> str:
    """Convert feature name to human-readable reason code."""
    mapping = {
        "suspicious_msg_6h": "SUSPICIOUS_SMS_6H",
        "suspicious_msg_24h": "SUSPICIOUS_SMS_24H",
        "suspicious_msg_72h": "SUSPICIOUS_MSG_72H",
        "max_phish_score_24h": "HIGH_PHISHING_SCORE",
        "max_phish_score_72h": "HIGH_PHISHING_72H",
        "suspicious_domain_24h": "SUSPICIOUS_DOMAIN",
        "verify_word_24h": "VERIFY_WORD_SEEN",
        "lock_threat_24h": "LOCK_THREAT",
        "payment_request_24h": "PAYMENT_REQUEST",
        "brand_impersonation_24h": "BRAND_IMPERSONATION",
        "amount_spike": "AMOUNT_SPIKE",
        "amount_vs_salary_ratio": "HIGH_AMOUNT_VS_SALARY",
        "amount_zscore": "AMOUNT_ANOMALY",
        "recipient_new": "NEW_RECIPIENT",
        "recipient_first_time_high_amount": "NEW_RECIPIENT_HIGH_AMOUNT",
        "payment_method_new": "NEW_PAYMENT_METHOD",
        "far_from_home_500km": "GEO_FAR_FROM_HOME",
        "city_mismatch": "GEO_CITY_MISMATCH",
        "impossible_travel": "IMPOSSIBLE_TRAVEL",
        "is_night": "NIGHT_TRANSACTION",
        "tx_count_last_1h": "HIGH_VELOCITY",
        "tx_sum_last_1h": "HIGH_VELOCITY_AMOUNT",
        "ecommerce_burst_same_day": "ECOMMERCE_BURST",
        "legit_confirm_24h": "LEGIT_CONFIRMATION",
        "geo_consistency_score": "GEO_CONSISTENT",
    }
    return mapping.get(feat_name, feat_name.upper())


# ---------------------------------------------------------------------------
# Decision object builder
# ---------------------------------------------------------------------------

def build_decision(
    txn_id: str,
    user_id: str,
    risk_score: float,
    reason_codes: List[str],
    features: Dict[str, float],
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    Build the final decision object for a transaction.
    """
    if risk_score >= 0.85:
        risk_level = "critical"
    elif risk_score >= threshold:
        risk_level = "high"
    elif risk_score >= threshold * 0.6:
        risk_level = "medium"
    else:
        risk_level = "low"

    fraud_prediction = risk_score >= threshold

    if risk_score >= 0.85:
        confidence = min(1.0, risk_score)
        action = "block"
    elif risk_score >= threshold:
        confidence = risk_score
        action = "hold"
    elif risk_score >= threshold * 0.6:
        confidence = risk_score
        action = "review"
    else:
        confidence = 1.0 - risk_score
        action = "allow"

    explanation_parts = []
    if "SUSPICIOUS_SMS_24H" in reason_codes or "SUSPICIOUS_SMS_6H" in reason_codes:
        explanation_parts.append("preceded by suspicious message")
    if "NEW_RECIPIENT" in reason_codes or "NEW_RECIPIENT_HIGH_AMOUNT" in reason_codes:
        explanation_parts.append("new recipient")
    if "AMOUNT_SPIKE" in reason_codes or "HIGH_AMOUNT_VS_SALARY" in reason_codes:
        explanation_parts.append("unusual amount")
    if "GEO_FAR_FROM_HOME" in reason_codes or "GEO_CITY_MISMATCH" in reason_codes:
        explanation_parts.append("geographic anomaly")
    if "IMPOSSIBLE_TRAVEL" in reason_codes:
        explanation_parts.append("impossible travel detected")
    if "HIGH_VELOCITY" in reason_codes:
        explanation_parts.append("unusual transaction frequency")
    if "UNKNOWN_SENDER_IBAN" in reason_codes:
        explanation_parts.append("unknown sender account")

    explanation = (
        "Transaction " + ", ".join(explanation_parts) + "."
        if explanation_parts
        else "No significant risk indicators."
    )

    return {
        "transaction_id": txn_id,
        "user_id": user_id,
        "risk_score": round(risk_score, 4),
        "risk_level": risk_level,
        "fraud_prediction": fraud_prediction,
        "confidence": round(confidence, 4),
        "reason_codes": reason_codes,
        "explanation": explanation,
        "recommended_action": action,
    }


# ---------------------------------------------------------------------------
# Threshold search & ranking utilities
# ---------------------------------------------------------------------------

def rank_transactions(
    decisions: List[Dict[str, Any]],
    top_k: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Rank transactions by risk score descending."""
    ranked = sorted(decisions, key=lambda d: d["risk_score"], reverse=True)
    if top_k:
        return ranked[:top_k]
    return ranked


def search_threshold(
    scores: List[float],
    labels: List[bool],
    steps: int = 100,
) -> Dict[str, Any]:
    """
    Search for optimal threshold maximizing F1 score.
    Only usable when ground-truth labels are available.
    """
    best_f1 = 0.0
    best_threshold = 0.5
    results = []

    for i in range(steps + 1):
        t = i / steps
        tp = fp = fn = tn = 0
        for s, l in zip(scores, labels):
            pred = s >= t
            if pred and l:
                tp += 1
            elif pred and not l:
                fp += 1
            elif not pred and l:
                fn += 1
            else:
                tn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        results.append({
            "threshold": t,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        })

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t

    return {
        "best_threshold": best_threshold,
        "best_f1": best_f1,
        "curve": results,
    }
