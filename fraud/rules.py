"""
Hard fraud rules (auto-flag) for Reply Mirror transactions.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from fraud.features import citizen_for_transaction, parse_ts
from fraud.schemas import Citizen, Transaction


def _city_from_location(location: str) -> str:
    s = (location or "").strip()
    if not s:
        return ""
    if " - " in s:
        return s.split(" - ")[0].strip()
    if "," in s:
        return s.split(",")[0].strip()
    return s


def _norm_city(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalnum() or c.isspace()).strip()


def _city_matches_residence(loc_city: str, citizen: Citizen) -> bool:
    if not loc_city:
        return True
    lc = _norm_city(loc_city)
    home = _norm_city(citizen.city)
    if not lc or not home:
        return True
    if home in lc or lc in home:
        return True
    # Hampstead / London
    if "hampstead" in lc and "london" in lc:
        return "hampstead" in home or "london" in home
    return False


def evaluate_hard_rules(
    txn: Transaction,
    citizen: Citizen,
    phishing_times: List,
    prior_recipient_ids: List[str],
) -> Tuple[bool, List[str]]:
    """
    prior_recipient_ids: recipient_ids seen before this txn (same sender) chronologically.
    """
    reasons: List[str] = []
    ts = parse_ts(txn.timestamp)
    monthly = max(citizen.salary / 12.0, 1.0)

    # 1) Outgoing amount exceeds annual salary (clearly impossible for legit single payment)
    if not str(txn.sender_id).startswith("EMP") and txn.amount > citizen.salary:
        reasons.append(f"amount {txn.amount:.2f} exceeds annual salary {citizen.salary:.2f}")

    # 2) Outgoing amount exceeds ~3× typical monthly net (salary/12) on non-rent / non-salary
    desc = (txn.description or "").lower()
    is_rent = "rent" in desc
    if (
        not str(txn.sender_id).startswith("EMP")
        and not is_rent
        and txn.amount > monthly * 3.5
    ):
        reasons.append(
            f"large non-rent payment {txn.amount:.2f} vs typical monthly ~{monthly:.2f}"
        )

    # 3) Geo: in-person payment in city inconsistent with residence
    if "in-person" in (txn.txn_type or "").lower():
        loc_city = _city_from_location(txn.location)
        if loc_city and not _city_matches_residence(loc_city, citizen):
            reasons.append(
                f"in-person location city '{loc_city}' inconsistent with residence {citizen.city}"
            )

    # 5) Post-phishing: e-commerce or transfer to first-time recipient shortly after phishing
    if ts and phishing_times:
        last_phish_before = max((p for p in phishing_times if p <= ts), default=None)
        if last_phish_before is not None:
            delta = (ts - last_phish_before).total_seconds() / 3600.0
            if delta <= 1440.0:  # 60 days
                if txn.txn_type == "e-commerce":
                    reasons.append(
                        f"e-commerce within {delta:.1f}h after phishing message"
                    )
                elif (
                    txn.recipient_id not in prior_recipient_ids
                    and not str(txn.sender_id).startswith("EMP")
                ):
                    reasons.append(
                        f"payment to new recipient within {delta:.1f}h after phishing"
                    )

    # 6) Same-day burst of e-commerce to distinct merchants (>=2)
    # (Handled in pipeline with counts; single-txn hook skipped here)

    return (len(reasons) > 0, reasons)


def burst_ecommerce_same_day(
    transactions: List[Transaction],
    citizens: Dict[str, Citizen],
) -> Dict[str, bool]:
    """Mark txn_ids that are part of a same-day 2+ e-commerce burst per sender."""
    from collections import defaultdict

    by_day: Dict[Tuple[str, object], List[Transaction]] = defaultdict(list)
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
