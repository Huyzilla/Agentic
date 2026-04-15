"""Tests for LLM verifier — merge policy, fallback, disabled mode."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg
from schemas.types import RiskScoreResult
from verification.llm_verifier import (
    merge_verifier_decisions,
    verify_borderline_cases,
    _parse_llm_response,
)


def test_parse_valid_json():
    resp = '{"recommendation": "flag", "confidence": "high", "reasoning": "test", "memory_note": "note"}'
    result = _parse_llm_response(resp)
    assert result is not None
    assert result["recommendation"] == "flag"


def test_parse_markdown_fenced_json():
    resp = '```json\n{"recommendation": "no_flag", "confidence": "medium", "reasoning": "ok", "memory_note": ""}\n```'
    result = _parse_llm_response(resp)
    assert result is not None
    assert result["recommendation"] == "no_flag"


def test_parse_invalid_json():
    resp = "This is not JSON at all"
    result = _parse_llm_response(resp)
    assert result is None


def test_parse_missing_key():
    resp = '{"confidence": "high", "reasoning": "test"}'
    result = _parse_llm_response(resp)
    assert result is None, "Missing 'recommendation' key should return None"


def test_merge_policy_hard_rule_preserved():
    """Hard-rule high-confidence decisions must NOT be overridden by LLM."""
    decisions = {
        "CIT001": RiskScoreResult(
            citizen_id="CIT001", flag=True, confidence="high",
            hard_rule_triggered=True, composite_score=1.0,
        ),
    }
    verifier_results = {
        "CIT001": {
            "recommendation": "no_flag",
            "confidence": "high",
            "reasoning": "LLM says no",
            "memory_note": "",
            "source": "llm_verified",
        },
    }
    merged = merge_verifier_decisions(decisions, verifier_results)
    assert merged["CIT001"].flag is True, "Hard rule should NOT be overridden by LLM"


def test_merge_policy_borderline_upgrade():
    """LLM can upgrade a borderline unflagged case."""
    decisions = {
        "CIT002": RiskScoreResult(
            citizen_id="CIT002", flag=False, confidence="low",
            composite_score=0.5,
        ),
    }
    verifier_results = {
        "CIT002": {
            "recommendation": "flag",
            "confidence": "medium",
            "reasoning": "persona indicates risk",
            "memory_note": "",
            "source": "llm_verified",
        },
    }
    merged = merge_verifier_decisions(decisions, verifier_results)
    assert merged["CIT002"].flag is True, "LLM should upgrade borderline case"


def test_merge_policy_borderline_downgrade():
    """LLM can downgrade a borderline flagged case."""
    decisions = {
        "CIT003": RiskScoreResult(
            citizen_id="CIT003", flag=True, confidence="low",
            composite_score=0.55,
        ),
    }
    verifier_results = {
        "CIT003": {
            "recommendation": "no_flag",
            "confidence": "medium",
            "reasoning": "seasonal variation",
            "memory_note": "",
            "source": "llm_verified",
        },
    }
    merged = merge_verifier_decisions(decisions, verifier_results)
    assert merged["CIT003"].flag is False, "LLM should downgrade borderline case"


def test_llm_disabled_fallback():
    """When LLM is disabled, verify_borderline_cases should return fallback results."""
    cfg.LLM_ENABLED = False
    cfg.ENABLE_LLM_VERIFIER = False

    decisions = {
        "CIT004": RiskScoreResult(
            citizen_id="CIT004", flag=False, confidence="low",
            composite_score=0.45,
        ),
    }
    borderline = [("CIT004", "score near threshold")]

    results = verify_borderline_cases(borderline, decisions, {})
    assert results["CIT004"]["source"] == "fallback"
    assert results["CIT004"]["recommendation"] == "no_flag"


if __name__ == "__main__":
    test_parse_valid_json()
    test_parse_markdown_fenced_json()
    test_parse_invalid_json()
    test_parse_missing_key()
    test_merge_policy_hard_rule_preserved()
    test_merge_policy_borderline_upgrade()
    test_merge_policy_borderline_downgrade()
    test_llm_disabled_fallback()
    print("All LLM verifier tests passed!")
