"""
LLM verification for borderline fraud candidates (reuses llm/client).
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from config import (
    LLM_ENABLED,
    MAX_LLM_CALLS_PER_RUN,
    REASONING_MAX_TOKENS,
    REASONING_MODEL_SEQUENCE,
    REASONING_TEMPERATURE,
    get_logger,
)

from llm import client as llm_client
from fraud.schemas import Citizen, Transaction

log = get_logger(__name__)

FRAUD_VERIFIER_JSON_SCHEMA: dict[str, Any] = {
    "name": "fraud_txn_verdict",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "is_fraud": {"type": "boolean"},
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
            },
            "reasoning": {"type": "string"},
        },
        "required": ["is_fraud", "confidence", "reasoning"],
        "additionalProperties": False,
    },
}


def _parse_json_response(response: str) -> Optional[dict[str, Any]]:
    text = response.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def build_txn_summary(
    txn: Transaction,
    citizen: Citizen,
    feature_row: Dict[str, float],
    hard_reasons: List[str],
    composite_reasons: List[str],
) -> str:
    return json.dumps(
        {
            "transaction": {
                "id": txn.txn_id,
                "type": txn.txn_type,
                "amount": txn.amount,
                "location": txn.location,
                "description": txn.description[:400],
                "timestamp": txn.timestamp,
                "recipient_id": txn.recipient_id,
                "payment_method": txn.payment_method,
            },
            "citizen": {
                "name": f"{citizen.first_name} {citizen.last_name}",
                "city": citizen.city,
                "job": citizen.job,
                "annual_salary": citizen.salary,
                "phishing_susceptibility": citizen.phishing_susceptibility,
            },
            "scores": feature_row,
            "rules": hard_reasons,
            "composite_reasons": composite_reasons,
        },
        indent=2,
    )


def verify_borderline_transactions(
    cases: List[tuple[Transaction, Citizen, Dict[str, float], List[str], List[str]]],
    *,
    max_calls: Optional[int] = None,
) -> Dict[str, dict[str, Any]]:
    """
    For each borderline case, ask the LLM whether the transaction is fraudulent.

    Returns txn_id -> {is_fraud, confidence, reasoning, source}.
    """
    cap = max_calls if max_calls is not None else MAX_LLM_CALLS_PER_RUN
    results: Dict[str, dict[str, Any]] = {}
    if not LLM_ENABLED or not cases:
        for txn, _, _, _, _ in cases:
            results[txn.txn_id] = {
                "is_fraud": False,
                "confidence": "low",
                "reasoning": "LLM disabled or no cases",
                "source": "fallback",
            }
        return results

    total = len(cases)
    calls = 0
    for idx, (txn, citizen, feats, hard_r, comp_r) in enumerate(cases, 1):
        log.info("LLM verify %d/%d  txn=%s", idx, total, txn.txn_id[:11])
        if calls >= cap:
            log.warning("LLM fraud verify cap reached (%d)", cap)
            results[txn.txn_id] = {
                "is_fraud": False,
                "confidence": "low",
                "reasoning": "call cap",
                "source": "fallback",
            }
            continue

        summary = build_txn_summary(txn, citizen, feats, hard_r, comp_r)
        prompt = f"""You are a financial fraud analyst for a retail bank (year 2087).
Based on the JSON context, decide if this single transaction is likely FRAUD (stolen credentials, scam, account takeover) vs legitimate.

Return JSON only matching the schema. Be conservative: flag only when evidence suggests fraud.

CONTEXT:
{summary}
"""
        resp = llm_client.complete(
            prompt,
            system="You are an expert fraud investigator. Answer using structured JSON only.",
            models=list(REASONING_MODEL_SEQUENCE),
            temperature=REASONING_TEMPERATURE,
            max_tokens=REASONING_MAX_TOKENS,
            trace_name="fraud-borderline-verify",
            json_schema=FRAUD_VERIFIER_JSON_SCHEMA,
        )
        calls += 1

        if resp is None:
            results[txn.txn_id] = {
                "is_fraud": False,
                "confidence": "low",
                "reasoning": "LLM call failed",
                "source": "fallback",
            }
            continue

        parsed = _parse_json_response(resp)
        if not parsed or "is_fraud" not in parsed:
            results[txn.txn_id] = {
                "is_fraud": False,
                "confidence": "low",
                "reasoning": "unparseable LLM response",
                "source": "fallback",
            }
            continue

        results[txn.txn_id] = {
            "is_fraud": bool(parsed.get("is_fraud")),
            "confidence": str(parsed.get("confidence") or "medium"),
            "reasoning": str(parsed.get("reasoning") or ""),
            "source": "llm_verified",
        }

    return results
