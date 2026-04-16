"""
Transaction drift / novelty features and graph-risk features.

Drift:
- New recipient, merchant, payment method
- Amount anomaly, hour anomaly, frequency anomaly
- Gap from previous transaction

Graph:
- Recipient in-degree / out-degree
- Unique senders per recipient
- Repeated high-risk recipients
- Fan-in / fan-out patterns
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple


def _parse_ts(ts_str: str) -> Optional[datetime]:
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(ts_str, fmt)
        except (ValueError, TypeError):
            pass
    return None


# ---------------------------------------------------------------------------
# Transaction drift / novelty
# ---------------------------------------------------------------------------

def compute_drift_features(
    txn: dict,
    prior_txns: List[dict],
    user_baseline: Dict[str, Any],
) -> Dict[str, float]:
    """
    Compute drift features for a single transaction relative to user's prior txns.

    Args:
        txn: current transaction dict
        prior_txns: all prior transactions from same sender, sorted by time
        user_baseline: precomputed baseline dict for this user
    """
    feats: Dict[str, float] = {}
    amt = float(txn.get("amount", 0))
    txn_ts = _parse_ts(txn.get("timestamp", ""))

    # --- Gap from previous ---
    if prior_txns and txn_ts:
        prev_ts = _parse_ts(prior_txns[-1].get("timestamp", ""))
        if prev_ts:
            gap_hours = (txn_ts - prev_ts).total_seconds() / 3600.0
            feats["tx_gap_hours"] = max(0, gap_hours)
        else:
            feats["tx_gap_hours"] = 0.0
    else:
        feats["tx_gap_hours"] = 0.0

    # --- Rolling counts ---
    if txn_ts:
        cutoff_24h = txn_ts - timedelta(hours=24)
        cutoff_1h = txn_ts - timedelta(hours=1)
        recent_24h = [t for t in prior_txns if _in_window(t, cutoff_24h, txn_ts)]
        recent_1h = [t for t in prior_txns if _in_window(t, cutoff_1h, txn_ts)]

        feats["tx_count_last_24h"] = float(len(recent_24h))
        feats["tx_count_last_1h"] = float(len(recent_1h))
        feats["tx_sum_last_24h"] = sum(float(t.get("amount", 0)) for t in recent_24h)
        feats["tx_sum_last_1h"] = sum(float(t.get("amount", 0)) for t in recent_1h)
    else:
        feats["tx_count_last_24h"] = 0.0
        feats["tx_count_last_1h"] = 0.0
        feats["tx_sum_last_24h"] = 0.0
        feats["tx_sum_last_1h"] = 0.0

    # --- Sequence position ---
    feats["txn_sequence_num"] = float(len(prior_txns))

    # --- Recipient novelty ---
    prior_recipients = {t.get("recipient_id", "") for t in prior_txns if t.get("recipient_id")}
    rid = txn.get("recipient_id", "")
    feats["recipient_new"] = float(rid != "" and rid not in prior_recipients)
    feats["recipient_first_time_high_amount"] = float(
        feats["recipient_new"] > 0 and amt > user_baseline.get("median_amount", 999)
    )

    # --- Payment method novelty ---
    prior_methods = {t.get("payment_method", "") for t in prior_txns if t.get("payment_method")}
    pm = txn.get("payment_method", "")
    feats["payment_method_new"] = float(pm != "" and pm not in prior_methods)

    # --- Transaction type novelty ---
    prior_types = {t.get("transaction_type", "") for t in prior_txns if t.get("transaction_type")}
    tt = txn.get("transaction_type", "")
    feats["txn_type_new"] = float(tt != "" and tt not in prior_types)

    # --- Amount spike ---
    if prior_txns:
        prior_amts = [float(t.get("amount", 0)) for t in prior_txns[-20:]]
        if prior_amts:
            recent_max = max(prior_amts)
            recent_mean = sum(prior_amts) / len(prior_amts)
            feats["amount_vs_recent_max"] = amt / max(recent_max, 1)
            feats["amount_vs_recent_mean"] = amt / max(recent_mean, 1)
            feats["amount_spike"] = float(amt > recent_max * 1.5)
        else:
            feats["amount_vs_recent_max"] = 1.0
            feats["amount_vs_recent_mean"] = 1.0
            feats["amount_spike"] = 0.0
    else:
        feats["amount_vs_recent_max"] = 1.0
        feats["amount_vs_recent_mean"] = 1.0
        feats["amount_spike"] = 0.0

    # --- E-commerce burst ---
    if txn_ts and txn.get("transaction_type") == "e-commerce":
        same_day_ecomm = sum(
            1 for t in prior_txns
            if t.get("transaction_type") == "e-commerce"
            and _same_day(t, txn_ts)
        )
        feats["ecommerce_burst_same_day"] = float(same_day_ecomm)
    else:
        feats["ecommerce_burst_same_day"] = 0.0

    return feats


def _in_window(txn: dict, start: datetime, end: datetime) -> bool:
    ts = _parse_ts(txn.get("timestamp", ""))
    return ts is not None and start <= ts <= end


def _same_day(txn: dict, ref: datetime) -> bool:
    ts = _parse_ts(txn.get("timestamp", ""))
    return ts is not None and ts.date() == ref.date()


# ---------------------------------------------------------------------------
# Graph-risk features (computed globally, then looked up per-txn)
# ---------------------------------------------------------------------------

def build_graph_features(
    transactions: List[dict],
) -> Dict[str, Dict[str, float]]:
    """
    Build graph-level features for all transactions.

    Returns {txn_id: {feature_name: value}}
    """
    # Build global recipient / sender stats
    recipient_senders: Dict[str, Set[str]] = defaultdict(set)
    sender_recipients: Dict[str, Set[str]] = defaultdict(set)
    recipient_amounts: Dict[str, List[float]] = defaultdict(list)
    recipient_count: Dict[str, int] = Counter()

    for t in transactions:
        sid = t.get("sender_iban", "") or t.get("sender_id", "")
        rid = t.get("recipient_id", "")
        if not rid:
            continue
        recipient_senders[rid].add(sid)
        sender_recipients[sid].add(rid)
        recipient_amounts[rid].append(float(t.get("amount", 0)))
        recipient_count[rid] += 1

    # Build per-txn features
    result: Dict[str, Dict[str, float]] = {}
    for t in transactions:
        tid = t.get("transaction_id", "")
        sid = t.get("sender_iban", "") or t.get("sender_id", "")
        rid = t.get("recipient_id", "")

        feats: Dict[str, float] = {}
        if rid:
            feats["recipient_in_degree"] = float(len(recipient_senders.get(rid, set())))
            feats["recipient_total_txns"] = float(recipient_count.get(rid, 0))
            feats["recipient_unique_senders"] = float(len(recipient_senders.get(rid, set())))
            # High-risk: single sender sends to many recipients
            feats["sender_unique_recipients"] = float(len(sender_recipients.get(sid, set())))
            # Fan-out: sender sends to many different recipients
            feats["sender_fan_out"] = float(len(sender_recipients.get(sid, set())) > 10)
            # Fan-in: many senders send to same recipient
            feats["recipient_fan_in"] = float(len(recipient_senders.get(rid, set())) > 5)
            # Recipient seen globally
            feats["recipient_seen_globally"] = float(recipient_count.get(rid, 0) > 1)
        else:
            feats["recipient_in_degree"] = 0.0
            feats["recipient_total_txns"] = 0.0
            feats["recipient_unique_senders"] = 0.0
            feats["sender_unique_recipients"] = 0.0
            feats["sender_fan_out"] = 0.0
            feats["recipient_fan_in"] = 0.0
            feats["recipient_seen_globally"] = 0.0

        result[tid] = feats

    return result
