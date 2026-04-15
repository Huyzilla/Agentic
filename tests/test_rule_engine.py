"""Tests for rule engine and scorer using known cases from level 1."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loaders import load_level
from data.joiner import join_citizen_data
from features.static_features import compute_static_features
from features.temporal_features import compute_temporal_features
from features.mobility_features import compute_mobility_features
from risk.rule_engine import apply_hard_rules
from risk.scorer import compute_risk_score

DATA_DIR = Path(__file__).resolve().parent.parent / "public_lev_1"


def _build_features():
    """Helper: load level 1 and compute features for all citizens."""
    events, users, locations, personas = load_level(DATA_DIR)
    citizens = join_citizen_data(events, users, locations, personas)
    feats = {}
    for cid, citizen in citizens.items():
        feats[cid] = {
            "static": compute_static_features(citizen),
            "temporal": compute_temporal_features(citizen),
            "mobility": compute_mobility_features(citizen),
        }
    return feats


def test_wnacroyx_flagged():
    """WNACROYX (Craig Connor) must be flagged — clear deterioration pattern."""
    feats = _build_features()
    t = feats["WNACROYX"]["temporal"]

    # Should have escalation events
    assert t["escalation_count"] >= 2, f"Expected >=2 escalation events, got {t['escalation_count']}"
    assert t["has_escalation"] == 1.0

    # Hard rules should fire
    triggered, reason = apply_hard_rules(t)
    assert triggered, f"Hard rules should trigger for WNACROYX, reason: {reason}"

    # Full scorer should flag
    result = compute_risk_score(
        "WNACROYX", t, feats["WNACROYX"]["mobility"], feats["WNACROYX"]["static"]
    )
    assert result.flag, f"WNACROYX should be flagged, got: {result}"
    assert result.confidence == "high"


def test_stable_citizens_not_flagged():
    """Stable citizens (IAFGUHCK, RFLFWVQA, DCGGXUWF) should NOT be flagged."""
    feats = _build_features()
    stable_ids = ["IAFGUHCK", "RFLFWVQA", "DCGGXUWF"]
    for cid in stable_ids:
        t = feats[cid]["temporal"]
        triggered, _ = apply_hard_rules(t)
        assert not triggered, f"{cid} should not trigger hard rules"

        result = compute_risk_score(
            cid, t, feats[cid]["mobility"], feats[cid]["static"]
        )
        assert not result.flag, f"{cid} should NOT be flagged, got score={result.composite_score}"


def test_escalation_types_detected():
    """Verify escalation event type detection logic."""
    feats = _build_features()
    # WNACROYX has specialist consultation + follow-up assessment
    assert feats["WNACROYX"]["temporal"]["escalation_count"] >= 2
    # Stable citizens should have 0
    assert feats["IAFGUHCK"]["temporal"]["escalation_count"] == 0


if __name__ == "__main__":
    test_wnacroyx_flagged()
    test_stable_citizens_not_flagged()
    test_escalation_types_detected()
    print("All rule engine tests passed!")
