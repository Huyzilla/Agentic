"""
Temporal evidence linker: attach message-based features to transactions
using rolling time windows.

For each transaction, computes:
- suspicious message counts in 6h / 24h / 72h / 7d windows before the txn
- legitimate confirmation in 24h window
- whether new payee follows suspicious message
- whether amount spike follows suspicious message
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from features.text_features import MessageFeatures


def _parse_ts(ts_str: str) -> Optional[datetime]:
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f"):
        try:
            return datetime.strptime(ts_str, fmt)
        except (ValueError, TypeError):
            pass
    return None


def build_temporal_message_features(
    messages: List[MessageFeatures],
    biotag_to_timestamps: Dict[str, List[Tuple[datetime, MessageFeatures]]],
) -> Dict[str, List[Tuple[datetime, MessageFeatures]]]:
    """
    Group messages by biotag with parsed timestamps for efficient lookup.
    Returns {biotag: [(datetime, MessageFeatures), ...]} sorted by time.
    """
    result: Dict[str, List[Tuple[datetime, MessageFeatures]]] = {}
    for biotag, items in biotag_to_timestamps.items():
        result[biotag] = sorted(items, key=lambda x: x[0])
    return result


def count_suspicious_in_window(
    msg_timeline: List[Tuple[datetime, MessageFeatures]],
    txn_time: datetime,
    hours: float,
) -> int:
    """Count suspicious messages in [txn_time - hours, txn_time]."""
    cutoff = txn_time - timedelta(hours=hours)
    count = 0
    for ts, mf in msg_timeline:
        if ts > txn_time:
            break
        if ts >= cutoff and mf.is_phishing:
            count += 1
    return count


def count_legit_in_window(
    msg_timeline: List[Tuple[datetime, MessageFeatures]],
    txn_time: datetime,
    hours: float,
) -> int:
    """Count legitimate confirmation messages in window."""
    cutoff = txn_time - timedelta(hours=hours)
    count = 0
    for ts, mf in msg_timeline:
        if ts > txn_time:
            break
        if ts >= cutoff and mf.is_legit_confirmation:
            count += 1
    return count


def max_phishing_score_in_window(
    msg_timeline: List[Tuple[datetime, MessageFeatures]],
    txn_time: datetime,
    hours: float,
) -> float:
    """Max phishing score of messages in window."""
    cutoff = txn_time - timedelta(hours=hours)
    best = 0.0
    for ts, mf in msg_timeline:
        if ts > txn_time:
            break
        if ts >= cutoff:
            best = max(best, mf.phishing_score)
    return best


def any_suspicious_domain_in_window(
    msg_timeline: List[Tuple[datetime, MessageFeatures]],
    txn_time: datetime,
    hours: float,
) -> bool:
    """Any suspicious domain seen in window."""
    cutoff = txn_time - timedelta(hours=hours)
    for ts, mf in msg_timeline:
        if ts > txn_time:
            break
        if ts >= cutoff and mf.suspicious_domain:
            return True
    return False


def any_pattern_in_window(
    msg_timeline: List[Tuple[datetime, MessageFeatures]],
    txn_time: datetime,
    hours: float,
    attr: str,
) -> bool:
    """Check if any message in window has attr=True."""
    cutoff = txn_time - timedelta(hours=hours)
    for ts, mf in msg_timeline:
        if ts > txn_time:
            break
        if ts >= cutoff and getattr(mf, attr, False):
            return True
    return False


def compute_temporal_evidence(
    msg_timeline: List[Tuple[datetime, MessageFeatures]],
    txn_time: datetime,
) -> Dict[str, float]:
    """
    Compute all temporal message features for one transaction.
    Returns dict of feature_name -> value.
    """
    feats = {}

    # Suspicious SMS/email counts in windows
    feats["suspicious_msg_6h"] = count_suspicious_in_window(msg_timeline, txn_time, 6)
    feats["suspicious_msg_24h"] = count_suspicious_in_window(msg_timeline, txn_time, 24)
    feats["suspicious_msg_72h"] = count_suspicious_in_window(msg_timeline, txn_time, 72)
    feats["suspicious_msg_7d"] = count_suspicious_in_window(msg_timeline, txn_time, 168)

    # Legit confirmations
    feats["legit_confirm_24h"] = count_legit_in_window(msg_timeline, txn_time, 24)
    feats["legit_confirm_72h"] = count_legit_in_window(msg_timeline, txn_time, 72)

    # Max phishing score in window
    feats["max_phish_score_24h"] = max_phishing_score_in_window(msg_timeline, txn_time, 24)
    feats["max_phish_score_72h"] = max_phishing_score_in_window(msg_timeline, txn_time, 72)

    # Pattern flags in 24h window
    feats["suspicious_domain_24h"] = float(any_suspicious_domain_in_window(msg_timeline, txn_time, 24))
    feats["verify_word_24h"] = float(any_pattern_in_window(msg_timeline, txn_time, 24, "verify_login"))
    feats["lock_threat_24h"] = float(any_pattern_in_window(msg_timeline, txn_time, 24, "lock_threat"))
    feats["payment_request_24h"] = float(any_pattern_in_window(msg_timeline, txn_time, 24, "payment_request"))
    feats["brand_impersonation_24h"] = float(
        any_pattern_in_window(msg_timeline, txn_time, 24, "brand_mentioned")
        and any_suspicious_domain_in_window(msg_timeline, txn_time, 24)
    )

    return feats
