"""
Domain types used across the pipeline.
All are plain dataclasses — no heavy ORM or framework needed.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional


# ---------------------------------------------------------------------------
# Raw data types
# ---------------------------------------------------------------------------
@dataclass
class UserProfile:
    user_id: str
    first_name: str
    last_name: str
    birth_year: int
    job: str
    city: str
    lat: float
    lng: float

    @property
    def age(self) -> int:
        return 2026 - self.birth_year


@dataclass
class StatusEvent:
    event_id: int
    citizen_id: str
    event_type: str
    physical_activity: float
    sleep_quality: float
    env_exposure: float
    timestamp: str  # ISO-8601 string, parsed downstream


@dataclass
class LocationPing:
    user_id: str
    timestamp: str
    lat: float
    lng: float
    city: str


# ---------------------------------------------------------------------------
# Persona priors (extracted from markdown)
# ---------------------------------------------------------------------------
@dataclass
class PersonaPriors:
    mobility_level: str = "unknown"       # low / moderate / high / very_high
    health_status: str = "unknown"        # healthy / stable / declining / critical
    social_status: str = "unknown"        # active / stable / withdrawing / isolated
    risk_keywords: List[str] = field(default_factory=list)
    risk_keyword_count: int = 0
    estimated_risk: str = "low"           # low / medium / high


# ---------------------------------------------------------------------------
# Citizen unified record (one per citizen, aggregated from all sources)
# ---------------------------------------------------------------------------
@dataclass
class CitizenRecord:
    citizen_id: str
    profile: UserProfile
    events: List[StatusEvent]             # sorted by timestamp
    locations: List[LocationPing]         # sorted by timestamp
    persona_text: str
    persona_priors: PersonaPriors


# ---------------------------------------------------------------------------
# Citizen memory (longitudinal state tracking)
# ---------------------------------------------------------------------------
@dataclass
class CitizenMemory:
    citizen_id: str

    # Baselines (first N events)
    baseline_activity: float = 0.0
    baseline_sleep: float = 0.0
    baseline_env: float = 0.0
    baseline_event_interval_days: float = 0.0

    # Recent state (last M events)
    recent_activity: float = 0.0
    recent_sleep: float = 0.0
    recent_env: float = 0.0
    recent_event_interval_days: float = 0.0

    # Drift  (recent - baseline)
    activity_drift: float = 0.0
    sleep_drift: float = 0.0
    env_drift: float = 0.0

    # Persona risk
    persona_risk: str = "low"

    # Verifier notes
    verifier_notes: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Risk scoring result
# ---------------------------------------------------------------------------
@dataclass
class RiskScoreResult:
    citizen_id: str
    hard_rule_triggered: bool = False
    hard_rule_reason: str = ""
    composite_score: float = 0.0
    flag: bool = False
    confidence: str = "low"              # high / medium / low
    reasons: List[str] = field(default_factory=list)
