"""
Fraud detection pipeline orchestrator (Reply Mirror / The Truman Show).

Steps: LOAD → JOIN → PROFILE (comms) → FEATURES → RULES+SCORE → VERIFY → LLM (borderline) → OUTPUT
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import config as cfg
from config import OUTPUTS_DIR, get_logger

from llm.langfuse_tracing import flush as flush_traces, init_session

from fraud.comms_analyzer import (
    analyze_mails_list,
    analyze_sms_list,
    exposure_score_by_biotag,
    phishing_events_by_biotag,
)
from fraud.features import (
    build_transaction_features,
    citizen_for_transaction,
    parse_ts,
)
from fraud.loaders import (
    load_citizens,
    load_locations,
    load_mails,
    load_sms,
    load_transactions,
)
from fraud.llm_verify import verify_borderline_transactions
from fraud.rules import (
    build_avg_amount_by_iban,
    build_velocity_map,
    burst_ecommerce_same_day,
    evaluate_tier1,
    evaluate_tier2,
)
from fraud.scorer import decide_from_tiered, is_borderline
from fraud.schemas import Citizen, FraudScoreResult, Transaction

log = get_logger(__name__)

STEP_NAMES = [
    "load",
    "join",
    "profile",
    "features",
    "score",
    "verify",
    "llm",
    "output",
]


def _sorted_txns(transactions: List[Transaction]) -> List[Transaction]:
    return sorted(
        transactions,
        key=lambda x: parse_ts(x.timestamp) or datetime.min,
    )


def run_fraud_pipeline(
    data_dir: str | Path,
    *,
    no_llm: bool = False,
    level: int = 8,
    output_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Run full pipeline. Returns dict with results, scores, txids flagged.
    """
    data_dir = Path(data_dir)
    out_path = Path(output_path) if output_path else OUTPUTS_DIR / "fraud_submission.txt"

    max_step = max(1, min(level, 8))
    session_id = init_session()
    log.info(
        "Run session: %s  Tracing: %s",
        session_id,
        "ON" if cfg.TRACING_ENABLED else "OFF",
    )
    state: Dict[str, Any] = {
        "data_dir": str(data_dir),
        "steps": STEP_NAMES[:max_step],
        "session_id": session_id,
    }

    try:
        return _run_fraud_pipeline_steps(
            data_dir,
            out_path,
            max_step,
            state,
            no_llm=no_llm,
        )
    finally:
        if cfg.TRACING_ENABLED:
            flush_traces()
        log.info("All done. Session: %s", session_id)


def _run_fraud_pipeline_steps(
    data_dir: Path,
    out_path: Path,
    max_step: int,
    state: Dict[str, Any],
    *,
    no_llm: bool,
) -> Dict[str, Any]:
    """Inner pipeline steps (session init + flush wrap the caller `run_fraud_pipeline`)."""

    # ------------------------------------------------------------------ 1. LOAD
    if max_step < 1:
        return state
    tx_path = data_dir / "transactions.csv"
    users_path = data_dir / "users.json"
    loc_path = data_dir / "locations.json"
    sms_path = data_dir / "sms.json"
    mails_path = data_dir / "mails.json"

    transactions = load_transactions(tx_path)
    citizens = load_citizens(users_path, transactions)
    locations_by_biotag = load_locations(loc_path)
    sms_raw = load_sms(sms_path)
    mails_raw = load_mails(mails_path)
    state["load"] = {
        "transactions": len(transactions),
        "citizens": len(citizens),
        "biotags": len(locations_by_biotag),
        "sms": len(sms_raw),
        "mails": len(mails_raw),
    }

    if max_step < 2:
        return state

    # ------------------------------------------------------------------ 2. JOIN
    joined = {iban: c.biotag for iban, c in citizens.items()}
    state["join"] = {"iban_to_biotag": joined}

    if max_step < 3:
        return state

    # ------------------------------------------------------------------ 3. PROFILE (comms)
    sms_parsed = analyze_sms_list(sms_raw, citizens)
    mail_parsed = analyze_mails_list(mails_raw, citizens)
    all_messages = sms_parsed + mail_parsed
    phish_by_tag = phishing_events_by_biotag(all_messages)
    exposure = exposure_score_by_biotag(all_messages)
    state["profile"] = {
        "phishing_messages": sum(1 for m in all_messages if m.is_phishing),
        "exposure_by_biotag": exposure,
    }

    if max_step < 4:
        return state

    # ------------------------------------------------------------------ 4. FEATURES
    phishing_times_by_biotag: Dict[str, List[datetime]] = {
        k: list(v) for k, v in phish_by_tag.items()
    }
    feat_map = build_transaction_features(
        transactions,
        citizens,
        locations_by_biotag,
        phishing_times_by_biotag,
    )
    state["features"] = {"count": len(feat_map)}

    if max_step < 5:
        return state

    # ------------------------------------------------------------------ 5. RULES + TIERED SCORE
    burst_map = burst_ecommerce_same_day(transactions, citizens)
    velocity_map = build_velocity_map(transactions, citizens)
    avg_amount = build_avg_amount_by_iban(transactions, citizens)
    known_ibans = set(citizens.keys())
    ordered = _sorted_txns(transactions)
    seen_recipients: Dict[str, set] = defaultdict(set)
    results: Dict[str, FraudScoreResult] = {}

    for t in ordered:
        c = citizen_for_transaction(t, citizens)

        # R1 — IBAN mismatch: outgoing txn from unknown sender IBAN
        if not c and not str(t.sender_id).startswith("EMP"):
            if t.sender_iban and t.sender_iban not in known_ibans:
                results[t.txn_id] = FraudScoreResult(
                    txn_id=t.txn_id,
                    fraud_score=1.0,
                    flag=True,
                    confidence="high",
                    hard_rule=True,
                    reasons=[f"[R1] sender IBAN {t.sender_iban[:15]}.. not in users.json"],
                )
                continue

        if not c:
            continue

        prior = sorted(seen_recipients[c.iban])
        ph_times = phishing_times_by_biotag.get(c.biotag, [])
        pings = locations_by_biotag.get(c.biotag, [])

        # Tier 1 — auto-flag
        tier1 = evaluate_tier1(t, c, known_ibans)

        # Tier 2 — suspicious patterns
        tier2 = evaluate_tier2(
            t, c, ph_times, prior,
            velocity_map, avg_amount, pings,
        )

        # E-commerce burst adds a Tier-2 signal
        if burst_map.get(t.txn_id):
            tier2.append("[R5b] same-day e-commerce burst (2+ purchases)")

        # Tier 3 context: phishing within 48h?
        ts = parse_ts(t.timestamp)
        phishing_48h = False
        if ts and ph_times:
            last_ph = max((p for p in ph_times if p <= ts), default=None)
            if last_ph and (ts - last_ph).total_seconds() <= 48 * 3600:
                phishing_48h = True

        res = decide_from_tiered(
            t.txn_id,
            tier1,
            tier2,
            phishing_48h,
            c.phishing_susceptibility,
        )
        results[t.txn_id] = res
        seen_recipients[c.iban].add(t.recipient_id)

    state["score"] = {"scored": len(results)}

    if max_step < 6:
        state["decisions"] = results
        return state

    # ------------------------------------------------------------------ 6. VERIFY (merge signals — already in decide_from_score)
    state["verify"] = {"note": "hard rules + composite merged in scorer"}

    if max_step < 7:
        state["decisions"] = results
        return state

    # ------------------------------------------------------------------ 7. LLM borderline
    borderline_cases: List[
        Tuple[Transaction, Citizen, Dict[str, float], List[str], List[str]]
    ] = []
    txn_by_id = {t.txn_id: t for t in transactions}
    for tid, r in results.items():
        if r.hard_rule:
            continue  # LLM only for borderline, not hard-flagged
        if not is_borderline(r.fraud_score):
            continue
        t = txn_by_id.get(tid)
        c = citizen_for_transaction(t, citizens) if t else None
        if not t or not c:
            continue
        feats = feat_map.get(tid, {})
        borderline_cases.append(
            (
                t,
                c,
                feats,
                [x for x in r.reasons if "[HARD" not in x],
                r.reasons,
            )
        )

    llm_out: Dict[str, Any] = {}
    if not no_llm and borderline_cases:
        from llm.client import reset_call_count

        reset_call_count()
        llm_out = verify_borderline_transactions(borderline_cases)
        for tid, verdict in llm_out.items():
            if verdict.get("source") == "llm_verified" and verdict.get("is_fraud"):
                results[tid].flag = True
                results[tid].confidence = verdict.get("confidence", "medium")
                results[tid].reasons.append(
                    f"[LLM] {verdict.get('reasoning', '')[:200]}"
                )
    state["llm"] = {"borderline_count": len(borderline_cases), "verdicts": llm_out}

    if max_step < 8:
        state["decisions"] = results
        return state

    # ------------------------------------------------------------------ 8. OUTPUT
    flagged: List[str] = sorted(
        tid for tid, r in results.items() if r.flag
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for tid in flagged:
            f.write(tid + "\n")

    state["output"] = {
        "path": str(out_path),
        "fraud_count": len(flagged),
        "transaction_ids": flagged,
    }
    state["decisions"] = results
    log.info(
        "Fraud pipeline: wrote %d ids to %s",
        len(flagged),
        out_path,
    )
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description="Reply Mirror fraud pipeline")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="The Truman Show - train",
        help="Directory containing transactions.csv, users.json, locations.json, sms.json, mails.json",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM borderline verification",
    )
    parser.add_argument(
        "--level",
        type=int,
        default=8,
        help="Run steps 1..N (max 8). Default 8 = full pipeline.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=f"Output file (default: {OUTPUTS_DIR}/fraud_submission.txt)",
    )
    args = parser.parse_args()
    data_path = Path(args.data_dir)
    if not data_path.is_dir():
        raise SystemExit(f"Data directory not found: {data_path}")

    state = run_fraud_pipeline(
        data_path,
        no_llm=args.no_llm,
        level=args.level,
        output_path=args.output,
    )
    print(state["session_id"])


if __name__ == "__main__":
    main()
