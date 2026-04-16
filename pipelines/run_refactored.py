"""
Refactored fraud detection pipeline — feature-centric, tabular approach.

Architecture:
  1. Load all data sources
  2. Parse SMS/emails into structured features
  3. Link messages to users via biotag
  4. Build per-user baselines
  5. For each transaction, compute:
     - user baseline features
     - temporal message evidence
     - geo consistency features
     - drift / novelty features
     - graph features
  6. Score with deterministic weighted scorer
  7. Optionally verify borderline cases with LLM
  8. Output flagged transaction IDs + full decision objects
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Feature modules
from features.text_features import extract_all_message_features, MessageFeatures
from features.temporal_linker import compute_temporal_evidence
from features.user_baseline import build_user_baselines, compute_user_features_for_txn
from features.geo_features import compute_geo_features
from features.drift_graph import compute_drift_features, build_graph_features
from features.fraud_scorer import compute_fraud_score, build_decision, rank_transactions


def _parse_ts(ts_str: str) -> Optional[datetime]:
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(ts_str, fmt)
        except (ValueError, TypeError):
            pass
    return None


# ---------------------------------------------------------------------------
# Biotag resolution (link users ↔ transactions ↔ messages)
# ---------------------------------------------------------------------------

def _derive_biotag(sender_id: str) -> str:
    """Check if sender_id looks like a biotag (XXXX-XXXX-XXX-XXX-X)."""
    if re.match(r"^[A-Z]{4}-[A-Z]{4}-[A-Z0-9]{2,3}-[A-Z]{3}-\d$", sender_id):
        return sender_id
    return ""


def _build_iban_to_user(users: list) -> Dict[str, dict]:
    return {u["iban"]: u for u in users if u.get("iban")}


def _build_biotag_to_iban(transactions: list, users: list) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Build biotag↔iban mappings from transactions + users."""
    iban_to_biotag: Dict[str, str] = {}
    biotag_to_iban: Dict[str, str] = {}
    iban_set = {u["iban"] for u in users if u.get("iban")}

    for t in transactions:
        sid = t.get("sender_id", "")
        siban = t.get("sender_iban", "")
        bio = _derive_biotag(sid)
        if bio and siban and siban in iban_set:
            iban_to_biotag[siban] = bio
            biotag_to_iban[bio] = siban

    return iban_to_biotag, biotag_to_iban


def _infer_biotag_from_text(text: str, users: list) -> str:
    """Match user names in text to find biotag."""
    if not text:
        return ""
    low = text.lower()
    scored: List[Tuple[int, str, str]] = []  # (match_len, name, iban)
    for u in users:
        fn = u.get("first_name", "").lower()
        ln = u.get("last_name", "").lower()
        iban = u.get("iban", "")
        # Try full name
        full = f"{fn} {ln}"
        if len(full) >= 5 and full in low:
            scored.append((len(full), full, iban))
        if len(ln) >= 3 and ln in low:
            scored.append((len(ln), ln, iban))
        if len(fn) >= 3 and fn in low:
            scored.append((len(fn), fn, iban))
    if not scored:
        return ""
    scored.sort(key=lambda x: -x[0])
    return scored[0][2]  # return iban


def _extract_phishing_susceptibility(description: str) -> float:
    """Extract phishing susceptibility from user narrative."""
    if not description:
        return 0.3
    m = re.search(r"(\d{1,3})\s*%", description)
    if m:
        return min(1.0, max(0.0, int(m.group(1)) / 100.0))
    low = description.lower()
    if any(w in low for w in ["highly susceptible", "very vulnerable", "easily deceived"]):
        return 0.7
    if any(w in low for w in ["susceptible", "vulnerable", "gullible"]):
        return 0.5
    return 0.3


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    data_dir: str,
    output_path: str = "outputs/fraud_results.txt",
    threshold: float = 0.50,
    no_llm: bool = True,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Run the full fraud detection pipeline.

    Returns dict with decisions, stats, and flagged IDs.
    """
    data_dir = Path(data_dir)
    log = print if verbose else lambda *a, **k: None
    session_id = f"VNBrain2-{uuid.uuid4().hex[:24].upper()}"
    log(f"Session ID: {session_id}")

    # ===================================================================
    # STEP 1: LOAD
    # ===================================================================
    log("[1/8] Loading data...")

    with open(data_dir / "transactions.csv", encoding="utf-8") as f:
        transactions = list(csv.DictReader(f))
    with open(data_dir / "users.json", encoding="utf-8") as f:
        users = json.load(f)
    with open(data_dir / "locations.json", encoding="utf-8") as f:
        locations = json.load(f)
    with open(data_dir / "sms.json", encoding="utf-8") as f:
        sms_raw = json.load(f)
    with open(data_dir / "mails.json", encoding="utf-8") as f:
        mails_raw = json.load(f)

    log(f"  Loaded: {len(transactions)} txns, {len(users)} users, "
        f"{len(sms_raw)} sms, {len(mails_raw)} mails, {len(locations)} locs")

    # ===================================================================
    # STEP 2: PARSE MESSAGES
    # ===================================================================
    log("[2/8] Parsing messages into structured features...")

    all_msgs = extract_all_message_features(sms_raw, mails_raw)
    phishing_count = sum(1 for m in all_msgs if m.is_phishing)
    legit_count = sum(1 for m in all_msgs if m.is_legit_confirmation)
    log(f"  {len(all_msgs)} messages: {phishing_count} phishing, {legit_count} legit confirmations")

    # ===================================================================
    # STEP 3: LINK MESSAGES → USERS
    # ===================================================================
    log("[3/8] Linking messages to users...")

    iban_to_user = _build_iban_to_user(users)
    iban_to_biotag, biotag_to_iban = _build_biotag_to_iban(transactions, users)

    # Build message timeline per IBAN
    msg_timeline_by_iban: Dict[str, List[Tuple[datetime, MessageFeatures]]] = defaultdict(list)

    for mf in all_msgs:
        # Try to link message to a user
        user_iban = _infer_biotag_from_text(mf.raw_text, users)
        if not user_iban:
            continue
        ts = _parse_ts(mf.timestamp) if mf.timestamp else None
        if not ts:
            # Try parsing from raw text
            m = re.search(r"Date:\s*(.+?)(?:\n|$)", mf.raw_text)
            if m:
                ts = _parse_ts(m.group(1).strip())
        if ts:
            msg_timeline_by_iban[user_iban].append((ts, mf))

    # Sort timelines
    for iban in msg_timeline_by_iban:
        msg_timeline_by_iban[iban].sort(key=lambda x: x[0])

    linked_users = sum(1 for v in msg_timeline_by_iban.values() if v)
    log(f"  Linked messages to {linked_users} users")

    # ===================================================================
    # STEP 4: BUILD USER BASELINES
    # ===================================================================
    log("[4/8] Building user baselines...")

    baselines = build_user_baselines(transactions, users)
    log(f"  Baselines for {len(baselines)} users")

    # Location pings by IBAN
    locs_by_iban: Dict[str, List[dict]] = defaultdict(list)
    for loc in locations:
        bio = loc.get("biotag", "")
        iban = biotag_to_iban.get(bio, "")
        if iban:
            locs_by_iban[iban].append(loc)
        else:
            # Store by biotag too, we'll resolve later
            locs_by_iban[bio].append(loc)
    for k in locs_by_iban:
        locs_by_iban[k].sort(key=lambda x: x.get("timestamp", ""))

    # ===================================================================
    # STEP 5: BUILD GRAPH FEATURES
    # ===================================================================
    log("[5/8] Building graph features...")

    graph_feats = build_graph_features(transactions)

    # ===================================================================
    # STEP 6: COMPUTE PER-TRANSACTION FEATURES + SCORE
    # ===================================================================
    log("[6/8] Computing features and scoring...")

    # Sort transactions by time
    sorted_txns = sorted(transactions, key=lambda t: t.get("timestamp", ""))

    # Track prior txns per sender
    prior_txns_by_sender: Dict[str, List[dict]] = defaultdict(list)

    # Known IBANs
    known_ibans = {u["iban"] for u in users if u.get("iban")}

    # User susceptibility
    user_susceptibility = {
        u["iban"]: _extract_phishing_susceptibility(u.get("description", ""))
        for u in users if u.get("iban")
    }

    decisions: List[Dict[str, Any]] = []
    all_features: Dict[str, Dict[str, float]] = {}

    for txn in sorted_txns:
        tid = txn.get("transaction_id", "")
        sender_iban = txn.get("sender_iban", "")
        sender_id = txn.get("sender_id", "")
        txn_ts = _parse_ts(txn.get("timestamp", ""))

        # Skip salary inbound (EMP* senders)
        is_salary = sender_id.startswith("EMP")

        features: Dict[str, float] = {}

        # --- Unknown sender IBAN ---
        if sender_iban and sender_iban not in known_ibans and not is_salary:
            features["unknown_sender_iban"] = 1.0

        # --- User baseline features ---
        user = iban_to_user.get(sender_iban, {})
        baseline = baselines.get(sender_iban, {})

        if baseline:
            user_feats = compute_user_features_for_txn(txn, baseline)
            features.update(user_feats)
        else:
            # No baseline — use raw transaction features
            amt = float(txn.get("amount", 0))
            features["amount"] = amt
            features["log_amount"] = math.log1p(amt)
            features["amount_vs_salary_ratio"] = 0.0
            features["amount_vs_user_mean"] = 0.0
            features["amount_zscore"] = 0.0
            if txn_ts:
                features["hour_of_day"] = float(txn_ts.hour)
                features["is_night"] = float(txn_ts.hour < 6 or txn_ts.hour >= 23)

        # --- Temporal message evidence ---
        timeline = msg_timeline_by_iban.get(sender_iban, [])
        if timeline and txn_ts:
            temp_feats = compute_temporal_evidence(timeline, txn_ts)
            features.update(temp_feats)

        # --- Geo features ---
        if user:
            pings = locs_by_iban.get(sender_iban, [])
            bio = iban_to_biotag.get(sender_iban, "")
            if not pings and bio:
                pings = locs_by_iban.get(bio, [])
            prior = prior_txns_by_sender[sender_iban]
            prev_txn = prior[-1] if prior else None
            geo_feats = compute_geo_features(txn, user, pings, prev_txn)
            features.update(geo_feats)

        # --- Drift features ---
        prior = prior_txns_by_sender[sender_iban]
        drift_feats = compute_drift_features(txn, prior, baseline)
        features.update(drift_feats)

        # --- Graph features ---
        gf = graph_feats.get(tid, {})
        features.update(gf)

        # --- Transaction type encoding ---
        tt = txn.get("transaction_type", "")
        features["is_transfer"] = float(tt == "transfer")
        features["is_ecommerce"] = float(tt == "e-commerce")
        features["is_withdrawal"] = float(tt == "withdrawal")
        features["is_inperson"] = float(tt == "in-person payment")
        features["is_direct_debit"] = float(tt == "direct debit")

        # --- User susceptibility modifier ---
        susceptibility = user_susceptibility.get(sender_iban, 0.3)
        features["user_susceptibility"] = susceptibility

        # --- Phishing susceptibility × message signals interaction ---
        susp_msg = features.get("suspicious_msg_24h", 0)
        if susp_msg > 0 and susceptibility > 0.4:
            features["susp_x_phishing"] = susp_msg * susceptibility
        else:
            features["susp_x_phishing"] = 0.0

        # --- Score ---
        risk_score, reason_codes = compute_fraud_score(features)

        # --- Build decision ---
        decision = build_decision(
            txn_id=tid,
            user_id=sender_iban or sender_id,
            risk_score=risk_score,
            reason_codes=reason_codes,
            features=features,
            threshold=threshold,
        )
        decisions.append(decision)
        all_features[tid] = features

        # Track for drift
        prior_txns_by_sender[sender_iban].append(txn)

    # ===================================================================
    # STEP 7: LLM VERIFICATION (optional)
    # ===================================================================
    if not no_llm:
        log("[7/8] LLM borderline verification...")
        try:
            from fraud.llm_verify import verify_borderline_transactions
            from fraud.loaders import load_citizens, load_transactions as load_txns_typed

            typed_txns = load_txns_typed(data_dir / "transactions.csv")
            typed_citizens = load_citizens(data_dir / "users.json", typed_txns)
            txn_by_id = {t.txn_id: t for t in typed_txns}

            borderline = [
                d for d in decisions
                if not d["fraud_prediction"]
                and d["risk_score"] >= threshold * 0.5
                and d["risk_score"] < threshold
            ]
            log(f"  {len(borderline)} borderline cases for LLM review")

            if borderline:
                cases = []
                for d in borderline:
                    tid = d["transaction_id"]
                    txn_obj = txn_by_id.get(tid)
                    if not txn_obj:
                        continue
                    citizen_obj = typed_citizens.get(txn_obj.sender_iban)
                    if not citizen_obj:
                        continue
                    feats = all_features.get(tid, {})
                    reasons = d.get("reason_codes", [])
                    cases.append((txn_obj, citizen_obj, feats, reasons, reasons))

                llm_results = verify_borderline_transactions(cases)
                promoted = 0
                for tid, verdict in llm_results.items():
                    if verdict.get("is_fraud"):
                        for d in decisions:
                            if d["transaction_id"] == tid:
                                d["fraud_prediction"] = True
                                d["risk_level"] = "high"
                                d["recommended_action"] = "hold"
                                d["reason_codes"].append("LLM_VERIFIED")
                                d["explanation"] += f" LLM: {verdict.get('reasoning', '')[:200]}"
                                promoted += 1
                                break
                log(f"  LLM promoted {promoted} / {len(borderline)} borderline → fraud")
        except Exception as e:
            log(f"  LLM verification failed: {e}")
    else:
        log("[7/8] LLM verification skipped (--no-llm)")

    # ===================================================================
    # STEP 8: OUTPUT
    # ===================================================================
    log("[8/8] Writing results...")

    flagged = [d for d in decisions if d["fraud_prediction"]]
    flagged_ids = sorted(d["transaction_id"] for d in flagged)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Write IDs file
    with open(out_path, "w", encoding="utf-8") as f:
        for tid in flagged_ids:
            f.write(tid + "\n")

    # Write detailed JSON
    detail_path = out_path.with_suffix(".detail.json")
    ranked = rank_transactions(decisions)
    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump(ranked, f, indent=2, default=str)

    log(f"\n  Flagged: {len(flagged_ids)} / {len(decisions)} transactions")
    log(f"  Output: {out_path}")
    log(f"  Details: {detail_path}")

    # Stats
    scores = [d["risk_score"] for d in decisions]
    log(f"\n  Score stats: min={min(scores):.3f} max={max(scores):.3f} "
        f"mean={sum(scores)/len(scores):.3f}")

    risk_dist = defaultdict(int)
    for d in decisions:
        risk_dist[d["risk_level"]] += 1
    log(f"  Risk distribution: {dict(risk_dist)}")

    return {
        "session_id": session_id,
        "decisions": decisions,
        "flagged_ids": flagged_ids,
        "features": all_features,
        "stats": {
            "total": len(decisions),
            "flagged": len(flagged_ids),
            "risk_distribution": dict(risk_dist),
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Refactored fraud detection pipeline")
    parser.add_argument("--data-dir", required=True, help="Path to data directory")
    parser.add_argument("--output", default="outputs/fraud_results.txt", help="Output file")
    parser.add_argument("--threshold", type=float, default=0.50, help="Fraud threshold")
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM verification")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    args = parser.parse_args()

    result = run_pipeline(
        data_dir=args.data_dir,
        output_path=args.output,
        threshold=args.threshold,
        no_llm=args.no_llm,
        verbose=True,
    )

    print(f"\nDone. {result['stats']['flagged']} flagged out of {result['stats']['total']}")


if __name__ == "__main__":
    main()
