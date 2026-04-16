"""
Load The Truman Show / Reply Mirror datasets into domain objects.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from fraud.schemas import Citizen, LocationPing, Transaction


def _looks_like_biotag(s: str) -> bool:
    """Citizen sender_id pattern e.g. GRSC-KRLH-807-DIE-1 (not EMP*)."""
    if not s or s.startswith("EMP"):
        return False
    return bool(re.match(r"^[A-Z]{4}-[A-Z0-9-]+$", s))


def extract_phishing_susceptibility(description: str) -> float:
    """Parse narrative for explicit % or heuristic default."""
    if not description:
        return 0.4
    m = re.search(r"(\d+)\s*%", description)
    if m:
        return min(1.0, max(0.0, int(m.group(1)) / 100.0))
    low = description.lower()
    if "as likely to click" in low or "as likely" in low and "suspicious" in low:
        return 0.5
    if "phishing" in low and ("confiance" in low or "trust" in low or "click" in low):
        return 0.45
    return 0.35


def derive_biotag_for_iban(iban: str, transactions: List[Transaction]) -> str:
    for t in transactions:
        if t.sender_iban == iban and _looks_like_biotag(t.sender_id):
            return t.sender_id
    return ""


def load_transactions(path: str | Path) -> List[Transaction]:
    path = Path(path)
    rows: List[Transaction] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                Transaction(
                    txn_id=(r.get("transaction_id") or "").strip(),
                    sender_id=(r.get("sender_id") or "").strip(),
                    recipient_id=(r.get("recipient_id") or "").strip(),
                    txn_type=(r.get("transaction_type") or "").strip(),
                    amount=float(r.get("amount") or 0),
                    location=(r.get("location") or "").strip(),
                    payment_method=(r.get("payment_method") or "").strip(),
                    sender_iban=(r.get("sender_iban") or "").strip(),
                    recipient_iban=(r.get("recipient_iban") or "").strip(),
                    balance_after=float(r.get("balance_after") or 0),
                    description=(r.get("description") or "").strip(),
                    timestamp=(r.get("timestamp") or "").strip(),
                )
            )
    return rows


def load_citizens(users_path: str | Path, transactions: List[Transaction]) -> Dict[str, Citizen]:
    users_path = Path(users_path)
    with open(users_path, encoding="utf-8") as f:
        raw: List[dict[str, Any]] = json.load(f)

    out: Dict[str, Citizen] = {}
    for u in raw:
        iban = (u.get("iban") or "").strip()
        if not iban:
            continue
        res = u.get("residence") or {}
        city = (res.get("city") or "").strip()
        lat = float(res.get("lat") or 0)
        lng = float(res.get("lng") or 0)
        biotag = derive_biotag_for_iban(iban, transactions)
        out[iban] = Citizen(
            iban=iban,
            biotag=biotag,
            first_name=(u.get("first_name") or "").strip(),
            last_name=(u.get("last_name") or "").strip(),
            birth_year=int(u.get("birth_year") or 0),
            salary=float(u.get("salary") or 0),
            job=(u.get("job") or "").strip(),
            city=city,
            lat=lat,
            lng=lng,
            description=(u.get("description") or "").strip(),
            phishing_susceptibility=extract_phishing_susceptibility(
                (u.get("description") or "").strip()
            ),
        )
    return out


def load_locations(path: str | Path) -> Dict[str, List[LocationPing]]:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        raw: List[dict[str, Any]] = json.load(f)

    by_tag: Dict[str, List[LocationPing]] = {}
    for row in raw:
        tag = (row.get("biotag") or "").strip()
        if not tag:
            continue
        ping = LocationPing(
            biotag=tag,
            timestamp=(row.get("timestamp") or "").strip(),
            lat=float(row.get("lat") or 0),
            lng=float(row.get("lng") or 0),
            city=(row.get("city") or "").strip(),
        )
        by_tag.setdefault(tag, []).append(ping)
    for tag in by_tag:
        by_tag[tag].sort(key=lambda p: p.timestamp)
    return by_tag


def _parse_sms_block(text: str) -> Dict[str, str]:
    """Parse From/To/Date/Message from sms.json string."""
    out: Dict[str, str] = {"raw": text}
    m_from = re.search(r"^From:\s*(.+)$", text, re.MULTILINE)
    m_to = re.search(r"^To:\s*(.+)$", text, re.MULTILINE)
    m_date = re.search(r"^Date:\s*(.+)$", text, re.MULTILINE)
    m_msg = re.search(r"^Message:\s*(.+)$", text, re.MULTILINE | re.DOTALL)
    if m_from:
        out["from"] = m_from.group(1).strip()
    if m_to:
        out["to"] = m_to.group(1).strip()
    if m_date:
        out["date"] = m_date.group(1).strip()
    if m_msg:
        out["message"] = m_msg.group(1).strip()
    else:
        # fallback: body after Message:
        idx = text.find("Message:")
        if idx >= 0:
            out["message"] = text[idx + len("Message:") :].strip()
    return out


def load_sms(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        raw: List[dict[str, Any]] = json.load(f)
    result: List[Dict[str, Any]] = []
    for item in raw:
        s = item.get("sms") or ""
        parsed = _parse_sms_block(s)
        parsed["raw"] = s
        result.append(parsed)
    return result


def _parse_mail_block(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {"raw": text}
    # Headers until blank line
    lines = text.split("\n")
    i = 0
    headers: List[str] = []
    while i < len(lines):
        line = lines[i]
        if line.strip() == "":
            i += 1
            break
        headers.append(line)
        i += 1
    header_blob = "\n".join(headers)
    m_from = re.search(r"^From:\s*(.+)$", header_blob, re.MULTILINE)
    m_to = re.search(r"^To:\s*(.+)$", header_blob, re.MULTILINE)
    m_subj = re.search(r"^Subject:\s*(.+)$", header_blob, re.MULTILINE)
    m_date = re.search(r"^Date:\s*(.+)$", header_blob, re.MULTILINE)
    if m_from:
        out["from"] = m_from.group(1).strip()
    if m_to:
        out["to"] = m_to.group(1).strip()
    if m_subj:
        out["subject"] = m_subj.group(1).strip()
    if m_date:
        out["date"] = m_date.group(1).strip()
    body = "\n".join(lines[i:])
    out["body"] = body.strip()
    return out


def load_mails(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        raw: List[dict[str, Any]] = json.load(f)
    result: List[Dict[str, Any]] = []
    for item in raw:
        m = item.get("mail") or ""
        parsed = _parse_mail_block(m)
        parsed["raw"] = m
        result.append(parsed)
    return result


def iban_to_biotag_map(citizens: Dict[str, Citizen]) -> Dict[str, str]:
    return {iban: c.biotag for iban, c in citizens.items() if c.biotag}
