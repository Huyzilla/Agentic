"""
Static features derived from user profile and persona priors.
These do not change over time within a level.
"""
from __future__ import annotations
from typing import Dict
from schemas.types import CitizenRecord

# Occupation → baseline risk weight (higher = more structurally vulnerable)
_JOB_RISK: Dict[str, float] = {
    "retired": 0.3,
    "ride-share driver": 0.4,
    "delivery worker": 0.3,
    "office clerk": 0.1,
    "administrative assistant": 0.1,
    "student": 0.05,
    "freelance designer": 0.1,
    "digital creator": 0.1,
    "retail entrepreneur": 0.1,
    "company owner": 0.1,
    "restaurant owner": 0.2,
    "business manager": 0.1,
    "senior consultant": 0.1,
    "investor": 0.05,
}


def compute_static_features(citizen: CitizenRecord) -> Dict[str, float]:
    """Return dictionary of static features for one citizen."""
    age = citizen.profile.age
    job_lower = citizen.profile.job.lower()

    # Age risk: higher for elderly
    if age >= 80:
        age_risk = 0.4
    elif age >= 65:
        age_risk = 0.25
    elif age >= 50:
        age_risk = 0.1
    else:
        age_risk = 0.0

    job_risk = _JOB_RISK.get(job_lower, 0.1)

    # Persona-derived risk
    pp = citizen.persona_priors
    persona_risk_val = {"low": 0.0, "medium": 0.3, "high": 0.7}.get(pp.estimated_risk, 0.0)

    return {
        "age": float(age),
        "age_risk": age_risk,
        "job_risk": job_risk,
        "persona_risk_score": persona_risk_val,
        "persona_keyword_count": float(pp.risk_keyword_count),
        "persona_health_declining": 1.0 if pp.health_status == "declining" else 0.0,
        "persona_social_withdrawing": 1.0 if pp.social_status == "withdrawing" else 0.0,
    }
