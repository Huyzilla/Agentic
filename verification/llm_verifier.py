"""
LLM-assisted verifier for borderline cases.
Only called for cases the deterministic engine could not decide with confidence.

Merge policy:
  - deterministic high-confidence → KEEP (LLM not called)
  - borderline → LLM recommendation merged with configurable trust
  - LLM failure → fall back to deterministic decision + warning log
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

from schemas.types import RiskScoreResult
from config import (
    LLM_ENABLED,
    ENABLE_LLM_VERIFIER,
    MAX_LLM_CALLS_PER_RUN,
    REASONING_MAX_TOKENS,
    REASONING_MODEL_SEQUENCE,
    REASONING_TEMPERATURE,
    get_logger,
)

from llm import client as llm_client
from llm.prompts import BORDERLINE_VERIFICATION
from llm.schemas import VERIFIER_JSON_SCHEMA

log = get_logger(__name__)


def _parse_llm_response(response: str) -> Optional[dict]:
    """Parse JSON from LLM response, handling markdown fences."""
    text = response.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if "recommendation" not in parsed:
            return None
        return parsed
    except json.JSONDecodeError:
        return None


def verify_borderline_cases(
    borderline_cases: List[Tuple[str, str]],
    decisions: Dict[str, RiskScoreResult],
    summaries: Dict[str, dict],
) -> Dict[str, dict]:
    """
    Send borderline cases to LLM for verification.

    Returns {citizen_id: verifier_result} where verifier_result has:
      - recommendation: "flag" | "no_flag"
      - confidence: str
      - reasoning: str
      - memory_note: str
      - source: "llm_verified" | "fallback"
    """
    if not LLM_ENABLED or not ENABLE_LLM_VERIFIER:
        log.info("LLM verifier disabled — all borderline cases use deterministic decision")
        return {
            cid: {
                "recommendation": "flag" if decisions[cid].flag else "no_flag",
                "confidence": decisions[cid].confidence,
                "reasoning": "LLM verifier disabled",
                "memory_note": "",
                "source": "fallback",
            }
            for cid, _ in borderline_cases
        }

    results: Dict[str, dict] = {}
    calls_made = 0

    for cid, reason in borderline_cases:
        # Hard cap
        if calls_made >= MAX_LLM_CALLS_PER_RUN:
            log.warning("LLM call cap reached (%d), falling back for %s", MAX_LLM_CALLS_PER_RUN, cid)
            results[cid] = {
                "recommendation": "flag" if decisions[cid].flag else "no_flag",
                "confidence": "low",
                "reasoning": "LLM call cap reached, using deterministic",
                "memory_note": "",
                "source": "fallback",
            }
            continue

        summary = summaries.get(cid)
        if not summary:
            results[cid] = _fallback_result(decisions[cid])
            continue

        # Build prompt
        prompt = BORDERLINE_VERIFICATION.format(**summary)

        # Call LLM
        response = llm_client.complete(
            prompt,
            system="You are a clinical decision-support assistant. Return only valid JSON.",
            models=list(REASONING_MODEL_SEQUENCE),
            temperature=REASONING_TEMPERATURE,
            max_tokens=REASONING_MAX_TOKENS,
            trace_name="borderline-verification",
            json_schema=VERIFIER_JSON_SCHEMA,
        )
        calls_made += 1

        if response is None:
            log.warning("LLM call failed for %s, using fallback", cid)
            results[cid] = _fallback_result(decisions[cid])
            continue

        parsed = _parse_llm_response(response)
        if parsed is None:
            log.warning("LLM returned unparseable response for %s, using fallback", cid)
            results[cid] = _fallback_result(decisions[cid])
            continue

        # Normalize recommendation
        rec = parsed.get("recommendation", "").lower().strip()
        if rec not in ("flag", "no_flag"):
            rec = "flag" if decisions[cid].flag else "no_flag"

        results[cid] = {
            "recommendation": rec,
            "confidence": parsed.get("confidence", "low"),
            "reasoning": parsed.get("reasoning", ""),
            "memory_note": parsed.get("memory_note", ""),
            "source": "llm_verified",
        }
        log.info("LLM verifier for %s: %s (conf=%s) — %s",
                 cid, rec, parsed.get("confidence"), parsed.get("reasoning", ""))

    log.info("LLM verification complete: %d cases, %d LLM calls", len(results), calls_made)
    return results


def _fallback_result(decision: RiskScoreResult) -> dict:
    return {
        "recommendation": "flag" if decision.flag else "no_flag",
        "confidence": decision.confidence,
        "reasoning": "LLM unavailable, using deterministic decision",
        "memory_note": "",
        "source": "fallback",
    }


def merge_verifier_decisions(
    decisions: Dict[str, RiskScoreResult],
    verifier_results: Dict[str, dict],
) -> Dict[str, RiskScoreResult]:
    """
    Apply LLM verifier results to modify borderline decisions.

    Merge policy:
      - high-confidence deterministic → NOT modified
      - borderline → LLM can upgrade or downgrade
      - result annotated with source
    """
    for cid, vr in verifier_results.items():
        if cid not in decisions:
            continue

        d = decisions[cid]

        # Only modify if original was NOT high-confidence hard-rule
        if d.hard_rule_triggered and d.confidence == "high":
            d.reasons.append(f"[LLM-VERIFY] skipped (hard rule override)")
            continue

        rec = vr["recommendation"]
        old_flag = d.flag

        if rec == "flag" and not d.flag:
            d.flag = True
            d.confidence = vr["confidence"]
            d.reasons.append(f"[LLM-VERIFY] upgraded to flag: {vr['reasoning']}")
            log.info("Merge: %s upgraded to FLAG by LLM verifier", cid)
        elif rec == "no_flag" and d.flag:
            d.flag = False
            d.confidence = vr["confidence"]
            d.reasons.append(f"[LLM-VERIFY] downgraded to no_flag: {vr['reasoning']}")
            log.info("Merge: %s downgraded to NO_FLAG by LLM verifier", cid)
        else:
            d.reasons.append(f"[LLM-VERIFY] confirmed {rec}: {vr['reasoning']}")

    return decisions
