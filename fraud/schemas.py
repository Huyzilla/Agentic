"""
Domain types for Reply Mirror fraud detection pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional


@dataclass
class Transaction:
    txn_id: str
    sender_id: str
    recipient_id: str
    txn_type: str  # transfer, e-commerce, direct debit, in-person payment
    amount: float
    location: str
    payment_method: str
    sender_iban: str
    recipient_iban: str
    balance_after: float
    description: str
    timestamp: str  # ISO-like string


@dataclass
class Citizen:
    iban: str
    biotag: str  # links transactions.sender_id and locations.biotag
    first_name: str
    last_name: str
    birth_year: int
    salary: float
    job: str
    city: str
    lat: float
    lng: float
    description: str
    phishing_susceptibility: float  # 0-1 from narrative

    @property
    def age(self) -> int:
        return 2087 - self.birth_year  # dataset year


@dataclass
class LocationPing:
    biotag: str
    timestamp: str
    lat: float
    lng: float
    city: str


@dataclass
class ParsedMessage:
    """Parsed SMS or email fragment."""
    raw: str
    source: str  # "sms" | "mail"
    from_addr: str
    to_addr: str
    subject: str
    body_preview: str
    timestamp: Optional[datetime] = None
    is_phishing: bool = False
    phishing_score: float = 0.0
    biotag_hint: str = ""  # inferred citizen biotag if any


@dataclass
class FraudScoreResult:
    txn_id: str
    fraud_score: float  # 0-1
    flag: bool
    confidence: str  # high, medium, low
    hard_rule: bool = False
    reasons: List[str] = field(default_factory=list)
