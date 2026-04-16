"""Tests for LLM persona extractor — cache, fallback, heuristic mode."""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg


def test_heuristic_fallback():
    """When LLM disabled, heuristic extraction must still work."""
    # Force LLM off
    cfg.LLM_ENABLED = False
    cfg.ENABLE_PERSONA_LLM = False

    from llm.persona_extractor import _heuristic_extract

    persona_risk = """## WNACROYX - Craig Connor
**Age:** 35 | **Occupation:** Ride-share Driver | **City:** Bath, United Kingdom

Craig is a full-time ride-share driver. He has been cancelling plans more often.
His diet has shifted heavily toward energy drinks and fast food. He has mentioned
persistent back pain from driving and has started sleeping poorly.

**Mobility:** Variable. Can be very high during active periods, but has been taking more days off.
**Health behavior:** Irregular meals, heavy reliance on energy drinks. Mentioned back pain. Sleep issues.
**Social pattern:** Previously active social life, now increasingly cancelling plans. Spending more time alone.
"""
    profile, conf = _heuristic_extract(persona_risk)
    assert conf in ("high", "medium", "low")

    assert profile["health_vulnerability_level"] in ("moderate", "high"), \
        f"Expected moderate/high, got {profile['health_vulnerability_level']}"
    assert len(profile["known_warning_signals"]) >= 2, \
        f"Expected >=2 warnings, got {profile['known_warning_signals']}"
    assert "cancelling" in profile["known_warning_signals"] or \
           "back pain" in profile["known_warning_signals"]


def test_heuristic_healthy_citizen():
    """Healthy citizen should have low vulnerability."""
    cfg.LLM_ENABLED = False
    cfg.ENABLE_PERSONA_LLM = False

    from llm.persona_extractor import _heuristic_extract

    persona_healthy = """## RFLFWVQA - Denise Fisher
**Age:** 45 | **Occupation:** Retail Entrepreneur | **City:** St. Louis Park

Denise runs a small chain of boutique clothing stores. She is energetic,
health-conscious, and attends a morning fitness class twice a week.

**Mobility:** High. Drives across the Twin Cities daily.
**Health behavior:** Active lifestyle. Gym-goer. No unusual medical patterns.
**Social pattern:** Broad social and professional network. Frequent dining and networking events.
"""
    profile, _conf = _heuristic_extract(persona_healthy)
    assert profile["health_vulnerability_level"] == "low", \
        f"Expected low, got {profile['health_vulnerability_level']}"
    assert profile["expected_mobility_level"] == "high"
    assert len(profile["known_warning_signals"]) == 0


def test_cache_write_and_read():
    """Cache should persist and be reusable."""
    import tempfile
    import json

    cfg.LLM_ENABLED = False
    cfg.ENABLE_PERSONA_LLM = False

    from llm.persona_extractor import extract_persona_profiles

    # Use a temp cache file
    original_cache = cfg.PERSONA_CACHE_FILE
    tmp = Path(tempfile.mktemp(suffix=".json"))
    cfg.PERSONA_CACHE_FILE = tmp

    try:
        personas = {"TEST001": "## TEST001\n**Mobility:** Low.\n**Health behavior:** Stable.\n**Social pattern:** Active."}

        # First call — should create cache
        result1 = extract_persona_profiles(personas)
        assert "TEST001" in result1
        assert tmp.exists()

        # Read cache directly
        cached = json.loads(tmp.read_text())
        assert "TEST001" in cached

        # Second call — should hit cache
        result2 = extract_persona_profiles(personas)
        assert result2["TEST001"] == result1["TEST001"]
    finally:
        cfg.PERSONA_CACHE_FILE = original_cache
        if tmp.exists():
            tmp.unlink()


def test_llm_disabled_full_pipeline():
    """Full persona extraction with LLM disabled should work end-to-end."""
    cfg.LLM_ENABLED = False
    cfg.ENABLE_PERSONA_LLM = False

    from data.loaders import load_personas
    from llm.persona_extractor import extract_persona_profiles

    DATA_DIR = Path(__file__).resolve().parent.parent / "public_lev_1"
    personas = load_personas(DATA_DIR / "personas.md")
    profiles = extract_persona_profiles(personas)

    assert len(profiles) == 5
    # WNACROYX should have higher vulnerability than RFLFWVQA
    assert profiles["WNACROYX"]["health_vulnerability_level"] in ("moderate", "high")


if __name__ == "__main__":
    test_heuristic_fallback()
    test_heuristic_healthy_citizen()
    test_cache_write_and_read()
    test_llm_disabled_full_pipeline()
    print("All persona extractor tests passed!")
