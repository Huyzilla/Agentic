"""
User baseline feature computation.

Per-user historical profiles:
- salary-normalized spending
- typical spending bands
- usual active hours
- usual merchants/payees
- home city consistency
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple


def _parse_ts(ts_str: str) -> Optional[datetime]:
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(ts_str, fmt)
        except (ValueError, TypeError):
            pass
    return None


def build_user_baselines(
    transactions: list,
    users: list,
) -> Dict[str, Dict[str, Any]]:
    """
    Build per-user baseline stats from historical transactions.

    Args:
        transactions: list of dicts with transaction fields
        users: list of user dicts

    Returns:
        {iban: {feature_name: value, ...}}
    """
    # Build user lookup
    user_by_iban = {}
    for u in users:
        iban = u.get("iban", "")
        if iban:
            user_by_iban[iban] = u

    # Group transactions by sender
    txns_by_sender: Dict[str, List[dict]] = defaultdict(list)
    for t in transactions:
        sender = t.get("sender_iban", "")
        if sender:
            txns_by_sender[sender].append(t)

    baselines = {}
    for iban, txn_list in txns_by_sender.items():
        user = user_by_iban.get(iban, {})
        salary = float(user.get("salary", 0)) or 1.0
        monthly_salary = salary / 12.0

        amounts = []
        hours = []
        recipients: Set[str] = set()
        merchants: Set[str] = set()
        payment_methods: Set[str] = set()
        timestamps = []

        for t in txn_list:
            amt = float(t.get("amount", 0))
            amounts.append(amt)
            ts = _parse_ts(t.get("timestamp", ""))
            if ts:
                hours.append(ts.hour)
                timestamps.append(ts)
            rid = t.get("recipient_id", "")
            if rid:
                recipients.add(rid)
            pm = t.get("payment_method", "")
            if pm:
                payment_methods.add(pm)
            desc = t.get("description", "")
            if desc:
                # extract merchant-like words from description
                words = desc.split()
                if words:
                    merchants.add(words[0].lower())

        n = len(amounts)
        if n == 0:
            continue

        mean_amt = sum(amounts) / n
        median_amt = sorted(amounts)[n // 2]
        std_amt = math.sqrt(sum((a - mean_amt) ** 2 for a in amounts) / max(n, 1))

        # Typical hours
        mean_hour = sum(hours) / len(hours) if hours else 12.0
        night_ratio = sum(1 for h in hours if h < 6 or h >= 23) / max(len(hours), 1)

        # Gap stats
        if len(timestamps) >= 2:
            sorted_ts = sorted(timestamps)
            gaps = [(sorted_ts[i + 1] - sorted_ts[i]).total_seconds() / 3600.0
                    for i in range(len(sorted_ts) - 1)]
            mean_gap = sum(gaps) / len(gaps)
            min_gap = min(gaps)
        else:
            mean_gap = 0.0
            min_gap = 0.0

        baselines[iban] = {
            "user_salary": salary,
            "user_monthly_salary": monthly_salary,
            "user_age": 2087 - int(user.get("birth_year", 2050)),
            "user_job": user.get("job", "unknown"),
            "txn_count": n,
            "mean_amount": mean_amt,
            "median_amount": median_amt,
            "std_amount": std_amt,
            "max_amount": max(amounts),
            "min_amount": min(amounts),
            "p25_amount": sorted(amounts)[n // 4] if n >= 4 else min(amounts),
            "p75_amount": sorted(amounts)[3 * n // 4] if n >= 4 else max(amounts),
            "amount_salary_ratio_mean": mean_amt / monthly_salary,
            "mean_hour": mean_hour,
            "night_txn_ratio": night_ratio,
            "unique_recipients": len(recipients),
            "unique_merchants": len(merchants),
            "unique_payment_methods": len(payment_methods),
            "known_recipients": recipients,
            "known_merchants": merchants,
            "known_payment_methods": payment_methods,
            "mean_gap_hours": mean_gap,
            "min_gap_hours": min_gap,
        }

    return baselines


def compute_user_features_for_txn(
    txn: dict,
    baseline: Dict[str, Any],
) -> Dict[str, float]:
    """
    Compute user-baseline-relative features for a single transaction.
    """
    feats = {}
    amt = float(txn.get("amount", 0))
    salary = baseline.get("user_salary", 1.0)
    monthly = baseline.get("user_monthly_salary", 1.0)
    mean_amt = baseline.get("mean_amount", 1.0) or 1.0
    median_amt = baseline.get("median_amount", 1.0) or 1.0
    std_amt = baseline.get("std_amount", 1.0) or 1.0

    feats["amount"] = amt
    feats["log_amount"] = math.log1p(amt)
    feats["amount_vs_user_mean"] = amt / mean_amt
    feats["amount_vs_user_median"] = amt / median_amt
    feats["amount_vs_salary_ratio"] = amt / monthly
    feats["amount_zscore"] = (amt - mean_amt) / std_amt if std_amt > 0 else 0.0
    feats["amount_above_p75"] = float(amt > baseline.get("p75_amount", 9999))
    feats["amount_above_max"] = float(amt > baseline.get("max_amount", 99999))

    # Time features
    ts = _parse_ts(txn.get("timestamp", ""))
    if ts:
        feats["hour_of_day"] = float(ts.hour)
        feats["is_night"] = float(ts.hour < 6 or ts.hour >= 23)
        feats["is_weekend"] = float(ts.weekday() >= 5)
        feats["day_of_week"] = float(ts.weekday())
        feats["hour_deviation"] = abs(ts.hour - baseline.get("mean_hour", 12.0))
    else:
        feats["hour_of_day"] = 12.0
        feats["is_night"] = 0.0
        feats["is_weekend"] = 0.0
        feats["day_of_week"] = 0.0
        feats["hour_deviation"] = 0.0

    # Novelty
    rid = txn.get("recipient_id", "")
    feats["recipient_new"] = float(
        rid != "" and rid not in baseline.get("known_recipients", set())
    )
    pm = txn.get("payment_method", "")
    feats["payment_method_new"] = float(
        pm != "" and pm not in baseline.get("known_payment_methods", set())
    )

    # User profile
    feats["user_salary"] = salary
    feats["user_age"] = float(baseline.get("user_age", 50))
    feats["user_txn_count"] = float(baseline.get("txn_count", 0))
    feats["user_unique_recipients"] = float(baseline.get("unique_recipients", 0))
    feats["user_night_ratio"] = baseline.get("night_txn_ratio", 0.0)

    return feats
