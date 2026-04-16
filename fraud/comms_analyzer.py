"""
SMS/email phishing heuristics and per-citizen exposure scores.
"""
from __future__ import annotations

import re
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional, Tuple

from fraud.schemas import Citizen, ParsedMessage


# Typosquat / suspicious URL/domain fragments (substring match)
PHISHING_DOMAIN_HINTS = [
    r"paypa1",
    r"amaz0n",
    r"ub3r",
    r"deutscheban",
    r"-secure\.net",
    r"verify\.com",
    r"bit\.ly/paypa1",
    r"amaz0n-verify",
]

URGENCY_PHRASES = [
    r"urgent",
    r"verify\s+now",
    r"avoid\s+suspension",
    r"account\s+lock",
    r"immediate\s+action",
    r"locked",
    r"within\s+48\s+hours",
    r"service\s+interruption",
]


def _compile_patterns() -> Tuple[List[re.Pattern], List[re.Pattern]]:
    dom = [re.compile(p, re.I) for p in PHISHING_DOMAIN_HINTS]
    urg = [re.compile(p, re.I) for p in URGENCY_PHRASES]
    return dom, urg


_DOMAIN_PAT, _URGENCY_PAT = _compile_patterns()


def _score_text_phishing(text: str) -> Tuple[float, float]:
    """
    Returns (score 0-1, urgency_bonus 0-0.3).
    """
    if not text:
        return 0.0, 0.0
    score = 0.0
    for p in _DOMAIN_PAT:
        if p.search(text):
            score += 0.35
    urgency = 0.0
    for p in _URGENCY_PAT:
        if p.search(text):
            urgency += 0.08
    urgency = min(0.3, urgency)
    score = min(1.0, score + urgency)
    return score, urgency


def _naive(dt: datetime) -> datetime:
    if dt.tzinfo is not None:
        return dt.replace(tzinfo=None)
    return dt


def parse_datetime_flexible(s: str) -> Optional[datetime]:
    if not s:
        return None
    s = s.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    try:
        return _naive(parsedate_to_datetime(s))
    except (TypeError, ValueError, OverflowError):
        pass
    try:
        return _naive(datetime.fromisoformat(s.replace("Z", "+00:00")))
    except ValueError:
        return None


def infer_biotag_for_text(
    text: str,
    citizens_by_iban: Dict[str, Citizen],
) -> str:
    """Match first/last name in message to citizen biotag (longest match wins)."""
    if not text:
        return ""
    low = text.lower()
    scored: List[Tuple[int, str]] = []
    for c in citizens_by_iban.values():
        if not c.biotag:
            continue
        fn = c.first_name.lower().replace("‑", "-")
        ln = c.last_name.lower()
        for token in fn.split("-"):
            if len(token) >= 3 and token in low:
                scored.append((len(token), c.biotag))
        if len(fn) >= 3 and fn in low:
            scored.append((len(fn), c.biotag))
        if len(ln) >= 3 and ln in low:
            scored.append((len(ln), c.biotag))
    if not scored:
        return ""
    scored.sort(key=lambda x: -x[0])
    return scored[0][1]


def analyze_sms_list(
    sms_rows: List[Dict[str, Any]],
    citizens: Dict[str, Citizen],
) -> List[ParsedMessage]:
    out: List[ParsedMessage] = []
    for row in sms_rows:
        raw = row.get("raw") or ""
        body = row.get("message") or raw
        combined = raw
        ph_score, _ = _score_text_phishing(combined)
        is_phish = ph_score >= 0.4
        ts = parse_datetime_flexible(row.get("date") or "")
        hint = infer_biotag_for_text(combined, citizens)
        out.append(
            ParsedMessage(
                raw=raw[:2000],
                source="sms",
                from_addr=row.get("from") or "",
                to_addr=row.get("to") or "",
                subject="",
                body_preview=body[:500],
                timestamp=ts,
                is_phishing=is_phish,
                phishing_score=ph_score,
                biotag_hint=hint,
            )
        )
    return out


def analyze_mails_list(
    mail_rows: List[Dict[str, Any]],
    citizens: Dict[str, Citizen],
) -> List[ParsedMessage]:
    out: List[ParsedMessage] = []
    for row in mail_rows:
        raw = row.get("raw") or ""
        body = row.get("body") or ""
        subj = row.get("subject") or ""
        combined = subj + "\n" + body + "\n" + raw[:500]
        ph_score, _ = _score_text_phishing(combined)
        # Also flag sender domain typosquat
        from_addr = row.get("from") or ""
        ph_score = max(ph_score, _score_text_phishing(from_addr)[0] * 0.8)
        is_phish = ph_score >= 0.4
        ts = parse_datetime_flexible(row.get("date") or "")
        hint = infer_biotag_for_text(combined + " " + from_addr, citizens)
        out.append(
            ParsedMessage(
                raw=raw[:2000],
                source="mail",
                from_addr=from_addr,
                to_addr=row.get("to") or "",
                subject=subj,
                body_preview=body[:500],
                timestamp=ts,
                is_phishing=is_phish,
                phishing_score=ph_score,
                biotag_hint=hint,
            )
        )
    return out


def phishing_events_by_biotag(
    messages: List[ParsedMessage],
) -> Dict[str, List[datetime]]:
    """Sorted phishing message timestamps per biotag."""
    by_tag: Dict[str, List[datetime]] = {}
    for m in messages:
        if not m.is_phishing or not m.biotag_hint:
            continue
        if not m.timestamp:
            continue
        by_tag.setdefault(m.biotag_hint, []).append(m.timestamp)
    for tag in by_tag:
        by_tag[tag].sort()
    return by_tag


def exposure_score_by_biotag(
    messages: List[ParsedMessage],
) -> Dict[str, float]:
    """
    Aggregate phishing exposure 0-1 per biotag: weighted count + max score.
    """
    by_tag: Dict[str, List[ParsedMessage]] = {}
    for m in messages:
        tag = m.biotag_hint
        if not tag:
            continue
        by_tag.setdefault(tag, []).append(m)

    out: Dict[str, float] = {}
    for tag, msgs in by_tag.items():
        phish = [m for m in msgs if m.is_phishing]
        if not phish:
            exp = 0.0
        else:
            max_s = max(m.phishing_score for m in phish)
            count = len(phish)
            exp = min(1.0, max_s * 0.5 + min(0.5, count * 0.08))
        out[tag] = exp
    return out
