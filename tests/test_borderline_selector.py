"""Tests for borderline case selector."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from schemas.types import RiskScoreResult
from verification.borderline_selector import select_borderline_cases
import config as cfg


def test_score_near_threshold():
    """Case with score near threshold should be borderline."""
    decisions = {
        "CIT001": RiskScoreResult(
            citizen_id="CIT001",
            composite_score=cfg.COMPOSITE_FLAG_THRESHOLD - 0.05,
            flag=False,
            confidence="low",
        ),
    }
    temporal = {"CIT001": {"activity_drift": -2, "sleep_drift": -1, "escalation_count": 0}}
    static = {"CIT001": {}}
    personas = {"CIT001": {"health_vulnerability_level": "low", "known_warning_signals": []}}

    result = select_borderline_cases(decisions, temporal, static, personas)
    cids = [cid for cid, _ in result]
    assert "CIT001" in cids, "Score near threshold should be borderline"


def test_high_confidence_not_borderline():
    """High-confidence hard-rule flag should NOT be borderline (unless persona mismatch)."""
    decisions = {
        "CIT002": RiskScoreResult(
            citizen_id="CIT002",
            composite_score=1.0,
            flag=True,
            confidence="high",
            hard_rule_triggered=True,
        ),
    }
    temporal = {"CIT002": {"activity_drift": -20, "sleep_drift": -15, "escalation_count": 5}}
    static = {"CIT002": {}}
    personas = {"CIT002": {"health_vulnerability_level": "high", "known_warning_signals": ["fatigue", "pain", "isolated"]}}

    result = select_borderline_cases(decisions, temporal, static, personas)
    cids = [cid for cid, _ in result]
    assert "CIT002" not in cids, "High-confidence flag should not be borderline"


def test_persona_mismatch_flagged():
    """Unflagged citizen with high persona vulnerability should be borderline."""
    decisions = {
        "CIT003": RiskScoreResult(
            citizen_id="CIT003",
            composite_score=0.2,
            flag=False,
            confidence="medium",
        ),
    }
    temporal = {"CIT003": {"activity_drift": -3, "sleep_drift": -2, "escalation_count": 0}}
    static = {"CIT003": {}}
    personas = {"CIT003": {
        "health_vulnerability_level": "high",
        "known_warning_signals": ["withdrawing", "fatigue", "alcohol", "weight loss"]
    }}

    result = select_borderline_cases(decisions, temporal, static, personas)
    cids = [cid for cid, _ in result]
    assert "CIT003" in cids, "High persona risk but not flagged should be borderline"


def test_strong_drift_no_escalation():
    """Strong activity drift with no escalation events should be borderline."""
    decisions = {
        "CIT004": RiskScoreResult(
            citizen_id="CIT004",
            composite_score=0.25,
            flag=False,
            confidence="medium",
        ),
    }
    temporal = {"CIT004": {"activity_drift": -15, "sleep_drift": -5, "escalation_count": 0}}
    static = {"CIT004": {}}
    personas = {"CIT004": {"health_vulnerability_level": "low", "known_warning_signals": []}}

    result = select_borderline_cases(decisions, temporal, static, personas)
    cids = [cid for cid, _ in result]
    assert "CIT004" in cids, "Strong drift without escalation should be borderline"


if __name__ == "__main__":
    test_score_near_threshold()
    test_high_confidence_not_borderline()
    test_persona_mismatch_flagged()
    test_strong_drift_no_escalation()
    print("All borderline selector tests passed!")
