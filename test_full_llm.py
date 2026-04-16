"""
Full-LLM fraud pipeline for Deus Ex - train.

Instead of hard rules + borderline-only LLM, this sends EVERY transaction
to the LLM for fraud verdict. Uses batching (multiple txns per prompt) to
reduce API calls.

Usage:
    conda activate agent
    python test_full_llm.py [--batch-size 10] [--output outputs/full_llm_submission.txt]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import config as cfg
from config import OUTPUTS_DIR, get_logger

from llm.langfuse_tracing import flush as flush_traces, init_session
from llm import client as llm_client

from fraud.loaders import (
    load_citizens, load_locations, load_mails, load_sms, load_transactions,
)
from fraud.features import (
    build_transaction_features, citizen_for_transaction, parse_ts,
)
from fraud.comms_analyzer import (
    analyze_mails_list, analyze_sms_list,
    exposure_score_by_biotag, phishing_events_by_biotag,
)
from fraud.schemas import Citizen, Transaction

log = get_logger(__name__)

DATA_DIR = Path("data_train/Deus Ex - train")

# ── JSON schema for LLM structured output ──────────────────────────────
BATCH_VERDICT_SCHEMA: dict[str, Any] = {
    "name": "fraud_batch_verdict",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "verdicts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "transaction_id": {"type": "string"},
                        "is_fraud": {"type": "boolean"},
                        "confidence": {
                            "type": "string",
                            "enum": ["high", "medium", "low"],
                        },
                        "reasoning": {"type": "string"},
                    },
                    "required": [
                        "transaction_id",
                        "is_fraud",
                        "confidence",
                        "reasoning",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["verdicts"],
        "additionalProperties": False,
    },
}


def _build_citizen_profile(citizen: Citizen) -> dict:
    return {
        "name": f"{citizen.first_name} {citizen.last_name}",
        "city": citizen.city,
        "job": citizen.job,
        "annual_salary": citizen.salary,
        "age": citizen.age,
        "phishing_susceptibility": round(citizen.phishing_susceptibility, 2),
    }


def _build_txn_context(
    txn: Transaction,
    citizen: Citizen,
    feats: Dict[str, float],
    phishing_count: int,
    exposure: float,
) -> dict:
    return {
        "transaction_id": txn.txn_id,
        "type": txn.txn_type,
        "amount": txn.amount,
        "location": txn.location,
        "description": txn.description[:300] if txn.description else "",
        "timestamp": txn.timestamp,
        "payment_method": txn.payment_method,
        "recipient_id": txn.recipient_id,
        "balance_after": txn.balance_after,
        "citizen": _build_citizen_profile(citizen),
        "features": {
            "ratio_monthly_salary": round(feats.get("ratio_monthly_salary", 0), 3),
            "z_amount_vs_user": round(feats.get("z_amount_vs_user", 0), 2),
            "hours_since_phishing": round(feats.get("hours_since_phishing", 9000), 1),
            "phishing_count_7d_before": feats.get("phishing_count_7d_before", 0),
            "first_time_recipient": feats.get("first_time_recipient", 0),
            "recipient_freq": feats.get("recipient_freq", 0),
            "same_day_txn_count": feats.get("same_day_txn_count", 0),
            "min_km_to_recent_pings": round(feats.get("min_km_to_recent_pings", 0), 1),
            "is_salary_inbound": feats.get("is_salary_inbound", 0),
        },
        "phishing_msgs_for_citizen": phishing_count,
        "exposure_score": round(exposure, 3),
    }


SYSTEM_PROMPT = """\
You are an expert financial fraud analyst at a retail bank (year 2087).
You will receive a batch of transactions for analysis. For EACH transaction,
decide if it is FRAUD (stolen credentials, scam, phishing-induced, account takeover)
or LEGITIMATE.

Key signals to consider:
- Amount relative to citizen salary and spending history
- Transaction shortly after phishing message → higher risk
- First-time recipient + unusual amount → higher risk
- In-person payment far from home WITHOUT location pings nearby → suspicious
- E-commerce burst (many same-day purchases) → suspicious
- Salary inbound (sender=EMP*) → always legitimate
- Normal recurring payments to known recipients → likely legitimate

Be balanced: do NOT over-flag. Only flag transactions where evidence genuinely
suggests fraud. A transaction with no red flags should NOT be flagged.

Return JSON matching the schema exactly. Include ALL transaction_ids from the batch."""


def _parse_batch_response(resp: str) -> List[dict]:
    """Parse LLM batch response into list of verdicts."""
    text = resp.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        if isinstance(data, dict) and "verdicts" in data:
            return data["verdicts"]
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    return []


def run_full_llm(
    batch_size: int = 10,
    output_path: Optional[Path] = None,
) -> List[str]:
    """Run full-LLM pipeline. Returns list of flagged transaction IDs."""

    session_id = init_session()
    log.info("Full-LLM test session: %s", session_id)

    # ── Load data ──
    transactions = load_transactions(DATA_DIR / "transactions.csv")
    citizens = load_citizens(DATA_DIR / "users.json", transactions)
    locations = load_locations(DATA_DIR / "locations.json")
    sms_raw = load_sms(DATA_DIR / "sms.json")
    mails_raw = load_mails(DATA_DIR / "mails.json")

    log.info(
        "Loaded: %d txns, %d citizens, %d sms, %d mails",
        len(transactions), len(citizens), len(sms_raw), len(mails_raw),
    )

    # ── Comms analysis ──
    sms_parsed = analyze_sms_list(sms_raw, citizens)
    mail_parsed = analyze_mails_list(mails_raw, citizens)
    all_msgs = sms_parsed + mail_parsed
    phish_by_tag = phishing_events_by_biotag(all_msgs)
    exposure = exposure_score_by_biotag(all_msgs)

    phishing_times = {k: list(v) for k, v in phish_by_tag.items()}
    phishing_count_by_tag = {k: len(v) for k, v in phish_by_tag.items()}

    # ── Features ──
    feat_map = build_transaction_features(
        transactions, citizens, locations, phishing_times,
    )

    # ── Prepare all txn contexts ──
    txn_contexts: List[dict] = []
    skipped_salary = 0

    for t in transactions:
        c = citizen_for_transaction(t, citizens)
        if not c:
            continue

        # Auto-pass salary inbound — no need to waste LLM calls
        if str(t.sender_id).startswith("EMP"):
            skipped_salary += 1
            continue

        feats = feat_map.get(t.txn_id, {})
        ph_count = phishing_count_by_tag.get(c.biotag, 0)
        exp_score = exposure.get(c.biotag, 0.0)

        ctx = _build_txn_context(t, c, feats, ph_count, exp_score)
        txn_contexts.append(ctx)

    log.info(
        "Transactions to verify: %d (skipped %d salary inbound)",
        len(txn_contexts), skipped_salary,
    )

    # ── Batch LLM calls ──
    llm_client.reset_call_count()
    all_verdicts: Dict[str, dict] = {}
    total_batches = (len(txn_contexts) + batch_size - 1) // batch_size

    for i in range(0, len(txn_contexts), batch_size):
        batch = txn_contexts[i : i + batch_size]
        batch_num = i // batch_size + 1
        batch_ids = [b["transaction_id"][:12] for b in batch]

        log.info(
            "Batch %d/%d (%d txns): %s...",
            batch_num, total_batches, len(batch), batch_ids[:3],
        )

        prompt = f"""Analyze the following {len(batch)} transactions and determine which are FRAUD.

TRANSACTIONS:
{json.dumps(batch, indent=1)}

Return your verdict for ALL {len(batch)} transactions."""

        resp = llm_client.complete(
            prompt,
            system=SYSTEM_PROMPT,
            models=list(cfg.REASONING_MODEL_SEQUENCE),
            temperature=0.1,
            max_tokens=cfg.REASONING_MAX_TOKENS,
            trace_name="fraud-full-llm-batch",
            json_schema=BATCH_VERDICT_SCHEMA,
            use_cache=True,
        )

        if resp is None:
            log.warning("Batch %d: LLM returned None, skipping", batch_num)
            continue

        verdicts = _parse_batch_response(resp)
        for v in verdicts:
            tid = v.get("transaction_id", "")
            all_verdicts[tid] = v

        # Log batch result
        fraud_in_batch = sum(1 for v in verdicts if v.get("is_fraud"))
        log.info(
            "Batch %d: %d verdicts, %d fraud",
            batch_num, len(verdicts), fraud_in_batch,
        )

    # ── Collect flagged ──
    flagged = sorted(
        tid
        for tid, v in all_verdicts.items()
        if v.get("is_fraud") is True
    )

    # Check for missed txns (LLM didn't return verdict)
    expected_ids = {ctx["transaction_id"] for ctx in txn_contexts}
    returned_ids = set(all_verdicts.keys())
    missed = expected_ids - returned_ids
    if missed:
        log.warning("LLM missed %d transactions (no verdict returned)", len(missed))

    log.info(
        "RESULT: %d flagged / %d verified / %d total (calls=%d)",
        len(flagged), len(all_verdicts), len(transactions),
        llm_client.get_call_count(),
    )

    # ── Write output ──
    out = output_path or OUTPUTS_DIR / "full_llm_submission.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for tid in flagged:
            f.write(tid + "\n")
    log.info("Output: %s (%d ids)", out, len(flagged))

    # ── Write detailed verdicts for analysis ──
    detail_path = out.with_suffix(".detail.json")
    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "session_id": session_id,
                "total_transactions": len(transactions),
                "verified_by_llm": len(all_verdicts),
                "flagged_count": len(flagged),
                "missed_count": len(missed),
                "flagged_ids": flagged,
                "verdicts": all_verdicts,
            },
            f, indent=2, ensure_ascii=False,
        )
    log.info("Details: %s", detail_path)

    if cfg.TRACING_ENABLED:
        flush_traces()

    return flagged


def main():
    parser = argparse.ArgumentParser(description="Full-LLM fraud test (Deus Ex)")
    parser.add_argument(
        "--batch-size", type=int, default=10,
        help="Transactions per LLM call (default: 10)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output file path",
    )
    args = parser.parse_args()

    out = Path(args.output) if args.output else OUTPUTS_DIR / "full_llm_submission.txt"
    flagged = run_full_llm(batch_size=args.batch_size, output_path=out)
    print(f"Flagged: {len(flagged)} transactions")


if __name__ == "__main__":
    main()
