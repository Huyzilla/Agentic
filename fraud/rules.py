"""
Tiered fraud rules for MirrorPay fraud detection.

Tier 1 — Block ngay (score = 1.0, auto-flag):
  R1  IBAN mismatch         sender_iban not in users.json
  R2  Negative balance      balance_after < 0
  R3  Amount > 1.5× monthly single txn > salary/12 × 1.5
  R4  Unknown recipient     recipient_id never seen across dataset for this sender

Tier 2 — Suspicious patterns (each +0.25, flag when sum > 0.5):
  R5  Velocity              >3 txn in 1 hour from same sender
  R6  Geo anomaly           txn location >500 km from home city
  R7  Off-hours             txn 00:00-05:00 AND amount > avg × 2
  R8  Post-phishing txn     txn within 24 h after phishing SMS/mail
  R9  First-time recipient  new payee + amount > 200

Tier 3 context multiplier applied in scorer.
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple

from fraud.features import citizen_for_transaction, haversine_km, parse_ts
from fraud.schemas import Citizen, LocationPing, Transaction

# ---------------------------------------------------------------------------
# Tier 1 — Hard rules (auto-flag, score = 1.0)
# ---------------------------------------------------------------------------

def evaluate_tier1(
    txn: Transaction,
    citizen: Citizen,
    known_ibans: Set[str],
) -> List[str]:
    """Return list of Tier-1 reasons (any hit → auto-fraud)."""
    reasons: List[str] = []

    # Skip salary inbound
    if str(txn.sender_id).startswith("EMP"):
        return reasons

    monthly = max(citizen.salary / 12.0, 1.0)

    # R1 — IBAN mismatch: sender_iban not belonging to any known citizen
    if txn.sender_iban and txn.sender_iban not in known_ibans:
        reasons.append(
            f"[R1] sender IBAN {txn.sender_iban[:12]}.. not in users.json (account takeover?)"
        )

    # R2 — Negative balance after transaction
    if txn.balance_after < 0:
        reasons.append(
            f"[R2] balance_after={txn.balance_after:.2f} < 0 (illegitimate overdraft)"
        )

    # R3 — Amount > 1.5× monthly salary
    if txn.amount > monthly * 1.5:
        reasons.append(
            f"[R3] amount {txn.amount:.2f} > 1.5× monthly salary ({monthly:.2f})"
        )

    return reasons


# ---------------------------------------------------------------------------
# Tier 2 — Suspicious patterns (each worth +0.25 in scoring)
# ---------------------------------------------------------------------------

def evaluate_tier2(
    txn: Transaction,
    citizen: Citizen,
    phishing_times: List[datetime],
    prior_recipient_ids: List[str],
    velocity_map: Dict[str, int],
    avg_amount_by_iban: Dict[str, float],
    location_pings: List[LocationPing],
) -> List[str]:
    """Return list of Tier-2 reasons."""
    reasons: List[str] = []
    ts = parse_ts(txn.timestamp)

    if str(txn.sender_id).startswith("EMP"):
        return reasons

    # R5 — Velocity: >3 txn in 1-hour window
    vel = velocity_map.get(txn.txn_id, 0)
    if vel > 3:
        reasons.append(f"[R5] velocity: {vel} txns in same hour (bot/automation?)")

    # R6 — Geo anomaly: txn location >500 km from home
    if citizen.lat and citizen.lng and txn.location:
        # Try to find geo from location pings closest to txn time
        txn_lat, txn_lng = _estimate_txn_location(txn, ts, location_pings)
        if txn_lat is not None and txn_lng is not None:
            dist = haversine_km(citizen.lat, citizen.lng, txn_lat, txn_lng)
            if dist > 500:
                reasons.append(
                    f"[R6] geo anomaly: txn ~{dist:.0f} km from home {citizen.city}"
                )

    # R7 — Off-hours: 00:00-05:00 + amount > avg × 2
    if ts and 0 <= ts.hour < 5:
        avg = avg_amount_by_iban.get(citizen.iban, txn.amount)
        if txn.amount > avg * 2:
            reasons.append(
                f"[R7] off-hours ({ts.hour:02d}:{ts.minute:02d}) + amount {txn.amount:.2f} > 2× avg ({avg:.2f})"
            )

    # R8 — Post-phishing: txn within 24 h after phishing
    if ts and phishing_times:
        last_phish = max((p for p in phishing_times if p <= ts), default=None)
        if last_phish is not None:
            delta_h = (ts - last_phish).total_seconds() / 3600.0
            if delta_h <= 24.0:
                reasons.append(
                    f"[R8] txn within {delta_h:.1f}h after phishing message"
                )

    # R9 — First-time recipient + amount > 200
    if (
        txn.recipient_id
        and txn.recipient_id not in prior_recipient_ids
        and txn.amount > 200
    ):
        reasons.append(
            f"[R9] first-time recipient {txn.recipient_id[:12]}.. + amount {txn.amount:.2f} > 200"
        )

    return reasons


def _estimate_txn_location(
    txn: Transaction,
    ts: Optional[datetime],
    pings: List[LocationPing],
) -> Tuple[Optional[float], Optional[float]]:
    """Find the closest location ping to the txn time as proxy for txn geo."""
    if not ts or not pings:
        return None, None
    best_ping = None
    best_gap = float("inf")
    for p in pings:
        pt = parse_ts(p.timestamp)
        if pt:
            gap = abs((ts - pt).total_seconds())
            if gap < best_gap:
                best_gap = gap
                best_ping = p
    # Only use ping within 6 hours of txn
    if best_ping and best_gap < 21600:
        return best_ping.lat, best_ping.lng
    return None, None


# ---------------------------------------------------------------------------
# Pre-computation helpers (called once in pipeline)
# ---------------------------------------------------------------------------

def build_velocity_map(
    transactions: List[Transaction],
    citizens: Dict[str, Citizen],
) -> Dict[str, int]:
    """Map txn_id → count of txns by same sender in the same clock-hour."""
    by_hour: Dict[Tuple[str, Any], List[str]] = defaultdict(list)
    for t in transactions:
        c = citizen_for_transaction(t, citizens)
        if not c:
            continue
        ts = parse_ts(t.timestamp)
        if not ts:
            continue
        key = (c.iban, ts.date(), ts.hour)
        by_hour[key].append(t.txn_id)

    result: Dict[str, int] = {}
    for _, tids in by_hour.items():
        for tid in tids:
            result[tid] = len(tids)
    return result


def build_avg_amount_by_iban(
    transactions: List[Transaction],
    citizens: Dict[str, Citizen],
) -> Dict[str, float]:
    """Mean outgoing amount per citizen IBAN."""
    totals: Dict[str, List[float]] = defaultdict(list)
    for t in transactions:
        c = citizen_for_transaction(t, citizens)
        if not c or str(t.sender_id).startswith("EMP"):
            continue
        totals[c.iban].append(t.amount)
    return {
        iban: sum(amounts) / len(amounts) if amounts else 0.0
        for iban, amounts in totals.items()
    }


def burst_ecommerce_same_day(
    transactions: List[Transaction],
    citizens: Dict[str, Citizen],
) -> Dict[str, bool]:
    """Mark txn_ids that are part of a same-day 2+ e-commerce burst per sender."""
    by_day: Dict[Tuple[str, Any], List[Transaction]] = defaultdict(list)
    for t in transactions:
        c = citizen_for_transaction(t, citizens)
        if not c or "e-commerce" not in (t.txn_type or "").lower():
            continue
        ts = parse_ts(t.timestamp)
        if not ts:
            continue
        by_day[(c.iban, ts.date())].append(t)

    hot: Dict[str, bool] = {}
    for _, group in by_day.items():
        if len(group) >= 2:
            for t in group:
                hot[t.txn_id] = True
    return hot
