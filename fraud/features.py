"""
Per-transaction feature vectors for fraud scoring.
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from fraud.schemas import Citizen, LocationPing, Transaction
def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance in km."""
    if not all(
        isinstance(x, (int, float)) for x in (lat1, lng1, lat2, lng2)
    ):
        return 0.0
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return r * c


def parse_ts(s: str) -> Optional[datetime]:
    if not s:
        return None
    s = s.strip().replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def citizen_for_transaction(
    t: Transaction, citizens: Dict[str, Citizen]
) -> Optional[Citizen]:
    if t.sender_iban in citizens:
        return citizens[t.sender_iban]
    if t.recipient_iban in citizens and str(t.sender_id).startswith("EMP"):
        return citizens[t.recipient_iban]
    return None


def min_dist_to_pings(
    lat: float, lng: float, pings: List[LocationPing], max_km: float = 5000.0
) -> float:
    if not pings:
        return max_km
    best = max_km
    for p in pings:
        d = haversine_km(lat, lng, p.lat, p.lng)
        if d < best:
            best = d
    return best


def build_transaction_features(
    transactions: List[Transaction],
    citizens: Dict[str, Citizen],
    locations_by_biotag: Dict[str, List[LocationPing]],
    phishing_times_by_biotag: Dict[str, List[datetime]],
) -> Dict[str, Dict[str, float]]:
    """
    Returns txn_id -> feature dict (all numeric).
    """
    # Sort txns by time per citizen IBAN (sender side)
    by_iban: Dict[str, List[Transaction]] = defaultdict(list)
    for t in transactions:
        c = citizen_for_transaction(t, citizens)
        if c:
            by_iban[c.iban].append(t)

    for iban in by_iban:
        by_iban[iban].sort(key=lambda x: parse_ts(x.timestamp) or datetime.min)

    # Recipient frequency per sender iban
    rec_freq: Dict[Tuple[str, str], int] = defaultdict(int)
    for t in transactions:
        c = citizen_for_transaction(t, citizens)
        if not c:
            continue
        key = (c.iban, t.recipient_id)
        rec_freq[key] += 1

    first_recipient_txn: Dict[str, float] = {}
    seen_pairs: set = set()
    for t in sorted(
        transactions, key=lambda x: parse_ts(x.timestamp) or datetime.min
    ):
        c = citizen_for_transaction(t, citizens)
        if not c:
            continue
        pair = (c.iban, t.recipient_id)
        is_first = pair not in seen_pairs
        seen_pairs.add(pair)
        first_recipient_txn[t.txn_id] = 1.0 if is_first else 0.0

    features: Dict[str, Dict[str, float]] = {}

    for t in transactions:
        c = citizen_for_transaction(t, citizens)
        if not c:
            continue
        tid = t.txn_id
        ts = parse_ts(t.timestamp)
        monthly_salary = max(c.salary / 12.0, 1.0)
        amt = t.amount

        # Amount
        ratio_monthly = amt / monthly_salary
        hist = [x.amount for x in by_iban[c.iban] if x.txn_id != tid]
        mean_a = sum(hist) / len(hist) if hist else amt
        std_a = (
            math.sqrt(sum((x - mean_a) ** 2 for x in hist) / len(hist))
            if len(hist) > 1
            else 0.0
        )
        z_amount = (amt - mean_a) / std_a if std_a > 1e-6 else 0.0
        max_hist = max(hist) if hist else amt
        amount_vs_max = amt / max_hist if max_hist > 0 else 1.0

        # Temporal
        hour = ts.hour if ts else 12
        dow = ts.weekday() if ts else 0
        prev_ts = None
        for x in by_iban[c.iban]:
            if x.txn_id == tid:
                break
            prev_ts = parse_ts(x.timestamp)
        gap_h = (
            (ts - prev_ts).total_seconds() / 3600.0
            if ts and prev_ts
            else 168.0
        )

        same_day = 0
        if ts:
            for x in by_iban[c.iban]:
                xt = parse_ts(x.timestamp)
                if xt and x.txn_id != tid and xt.date() == ts.date():
                    same_day += 1

        # Geo
        pings = locations_by_biotag.get(c.biotag, [])
        home_d = 0.0
        if c.lat and c.lng:
            home_d = min_dist_to_pings(c.lat, c.lng, pings) if pings else 0.0

        ping_window = timedelta(days=7)
        near_km = 5000.0
        if ts and pings:
            recent = [
                p
                for p in pings
                if parse_ts(p.timestamp)
                and ts - timedelta(days=7) <= parse_ts(p.timestamp) <= ts
            ]
            if recent and c.lat and c.lng:
                near_km = min_dist_to_pings(c.lat, c.lng, recent)

        location_nonempty = 1.0 if (t.location or "").strip() else 0.0

        # Recipient
        rcount = rec_freq.get((c.iban, t.recipient_id), 1)
        first_time = first_recipient_txn.get(t.txn_id, 0.0)
        recipient_rarity = 1.0 / min(10.0, float(rcount))

        # Balance
        bal_ratio = t.balance_after / max(c.salary, 1.0)

        # Phishing proximity
        ph_times = phishing_times_by_biotag.get(c.biotag, [])
        hours_since_phish = 8760.0
        count_7d = 0.0
        if ts:
            for pht in ph_times:
                delta = (ts - pht).total_seconds() / 3600.0
                if delta >= 0:
                    hours_since_phish = min(hours_since_phish, delta)
                if timedelta(0) <= (ts - pht) <= timedelta(days=7) and delta >= 0:
                    count_7d += 1.0

        type_onehot = {
            "type_transfer": 1.0 if t.txn_type == "transfer" else 0.0,
            "type_ecom": 1.0 if t.txn_type == "e-commerce" else 0.0,
            "type_dd": 1.0 if t.txn_type == "direct debit" else 0.0,
            "type_inperson": 1.0 if "in-person" in (t.txn_type or "").lower() else 0.0,
        }

        features[tid] = {
            "ratio_monthly_salary": float(ratio_monthly),
            "z_amount_vs_user": float(z_amount),
            "amount_vs_user_max": float(amount_vs_max),
            "hour_of_day": float(hour) / 24.0,
            "day_of_week": float(dow) / 7.0,
            "log_gap_hours": math.log1p(gap_h),
            "same_day_txn_count": float(same_day),
            "location_filled": location_nonempty,
            "min_km_to_recent_pings": float(min(near_km, 5000.0)),
            "home_ping_consistency": float(1.0 / (1.0 + home_d)),
            "recipient_freq": float(rcount),
            "recipient_rarity": float(recipient_rarity),
            "first_time_recipient": float(first_time),
            "balance_to_salary": float(bal_ratio),
            "hours_since_phishing": float(min(hours_since_phish, 8760.0)),
            "phishing_count_7d_before": float(count_7d),
            "user_phish_susceptibility": float(c.phishing_susceptibility),
            "is_salary_inbound": 1.0 if str(t.sender_id).startswith("EMP") else 0.0,
            **{k: float(v) for k, v in type_onehot.items()},
        }

    return features
