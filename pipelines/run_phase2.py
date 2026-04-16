"""
Phase 2 Pipeline — Extends baseline with LLM persona extraction, borderline
verification, reflexion-style memory, and Langfuse tracing.

When LLM_ENABLED=false, behaves identically to Phase 1 baseline.

Orchestration (ReWOO-inspired):
  Step 1  OBSERVE   — Load & join data
  Step 2  PROFILE   — Extract persona profiles (LLM or heuristic)
  Step 3  REASON    — Compute features
  Step 4  REMEMBER  — Build citizen memory + load reflections
  Step 5  SCORE     — Deterministic risk scoring
  Step 6  VERIFY-D  — Deterministic verification pass
  Step 7  SELECT    — Identify borderline cases
  Step 8  VERIFY-L  — LLM verification of borderline cases
  Step 9  MERGE     — Merge LLM decisions + update reflections
  Step 10 OUTPUT    — Write submission + flush traces

Usage:
    python -m pipelines.run_phase2                    # all levels, LLM on
    python -m pipelines.run_phase2 --level 1          # single level
    python -m pipelines.run_phase2 --no-llm           # force LLM off
    python -m pipelines.run_phase2 --max-llm-calls 5  # limit LLM calls
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config as cfg
from config import (
    PROJECT_ROOT, OUTPUTS_DIR, MEMORY_DIR, RUNS_DIR,
    get_logger,
)
from data.loaders import load_level
from data.joiner import join_citizen_data
from data.audio_processor import process_and_append_sms
from features.static_features import compute_static_features
from features.temporal_features import compute_temporal_features
from features.mobility_features import compute_mobility_features
from memory.citizen_memory import build_memory, save_all_memories
from memory.reflection_store import (
    load_reflections, save_reflections, add_reflection,
    get_citizen_context, get_reflection_summary,
)
from risk.scorer import compute_risk_score
from verification.verifier import verify_decisions, generate_reflection_report
from verification.borderline_selector import select_borderline_cases
from verification.summary_builder import build_citizen_summary
from verification.llm_verifier import verify_borderline_cases, merge_verifier_decisions
from llm.persona_extractor import extract_persona_profiles
from llm import client as llm_client
from llm.langfuse_tracing import init_session, get_session_id, flush as flush_traces
from schemas.types import CitizenMemory, RiskScoreResult

log = get_logger("pipeline.phase2")


# ─────────────────────────────────────────────────────────────────────────────
# Run metadata
# ─────────────────────────────────────────────────────────────────────────────
def _save_run_metadata(session_id: str, level_name: str, flagged: List[str], total: int) -> None:
    """Save run metadata to outputs/runs/run_metadata.json (append-friendly)."""
    meta_path = RUNS_DIR / "run_metadata.json"
    existing = []
    if meta_path.exists():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(existing, list):
                existing = [existing]
        except (json.JSONDecodeError, OSError):
            existing = []

    entry = {
        "timestamp": datetime.now().isoformat(),
        "session_id": session_id,
        "level": level_name,
        "llm_enabled": cfg.LLM_ENABLED,
        "tracing_enabled": cfg.TRACING_ENABLED,
        "llm_calls": llm_client.get_call_count(),
        "citizens_total": total,
        "citizens_flagged": len(flagged),
        "flagged_ids": flagged,
    }
    existing.append(entry)
    meta_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    log.info("Run metadata saved to %s", meta_path.name)


# ─────────────────────────────────────────────────────────────────────────────
# Core pipeline
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(
    data_dir: str | Path,
    level_name: str = "unknown",
    use_llm: bool = True,
    max_llm_calls: int | None = None,
    session_id: str | None = None,
) -> List[str]:
    """
    Execute full Phase 2 pipeline for one data directory.
    Returns list of citizen IDs flagged for preventive support.
    """
    data_dir = Path(data_dir)

    # Override global LLM settings if requested
    if not use_llm:
        cfg.LLM_ENABLED = False
        cfg.ENABLE_PERSONA_LLM = False
        cfg.ENABLE_LLM_VERIFIER = False
        cfg.TRACING_ENABLED = False
    if max_llm_calls is not None:
        cfg.MAX_LLM_CALLS_PER_RUN = max_llm_calls

    # Reset LLM call counter for this level
    llm_client.reset_call_count()

    # Use provided session_id or current one
    sid = session_id or get_session_id() or "no-session"

    log.info("=" * 70)
    log.info("PHASE 2 PIPELINE — Level: %s  LLM: %s  Tracing: %s  Session: %s",
             level_name,
             "ON" if cfg.LLM_ENABLED else "OFF",
             "ON" if cfg.TRACING_ENABLED else "OFF",
             sid)
    log.info("=" * 70)

    # ── Step 0: AUDIO — Transcribe audio & enrich SMS ─────────────────
    audio_dir = data_dir / "audio"
    if audio_dir.exists():
        log.info("[Step 0] Processing audio files → SMS...")
        n_new = process_and_append_sms(data_dir)
        log.info("  Audio node: %d new SMS entries appended", n_new)

    # ── Step 1: OBSERVE — Load & join data ────────────────────────────
    log.info("[Step 1/10] Loading data...")
    events, users, locations, personas = load_level(data_dir)
    citizens = join_citizen_data(events, users, locations, personas)
    log.info("  Citizens: %d | Events: %d | Locations: %d",
             len(citizens), len(events), len(locations))

    # ── Step 2: PROFILE — Persona extraction (LLM or heuristic) ──────
    log.info("[Step 2/10] Extracting persona profiles...")
    persona_profiles = extract_persona_profiles(personas)

    # ── Step 3: REASON — Feature engineering ──────────────────────────
    log.info("[Step 3/10] Computing features...")
    static_feats: Dict[str, Dict[str, float]] = {}
    temporal_feats: Dict[str, Dict[str, float]] = {}
    mobility_feats: Dict[str, Dict[str, float]] = {}

    for cid, citizen in citizens.items():
        static_feats[cid] = compute_static_features(citizen)
        temporal_feats[cid] = compute_temporal_features(citizen)
        mobility_feats[cid] = compute_mobility_features(citizen)

    # ── Step 4: REMEMBER — Citizen memory + reflections ───────────────
    log.info("[Step 4/10] Building citizen memories + loading reflections...")
    memories: Dict[str, CitizenMemory] = {}
    for cid in citizens:
        persona_risk = citizens[cid].persona_priors.estimated_risk
        memories[cid] = build_memory(cid, temporal_feats[cid], persona_risk)

    reflection_store = load_reflections()
    refl_summary = get_reflection_summary(reflection_store)
    log.info("  Loaded reflections: %d citizen notes, %d global heuristics",
             refl_summary["total_citizen_notes"], refl_summary["global_heuristics"])

    # ── Step 5: SCORE — Deterministic risk assessment ─────────────────
    log.info("[Step 5/10] Scoring risk (deterministic)...")
    decisions: Dict[str, RiskScoreResult] = {}
    for cid in citizens:
        decisions[cid] = compute_risk_score(
            cid, temporal_feats[cid], mobility_feats[cid], static_feats[cid]
        )

    initial_flags = [cid for cid, d in decisions.items() if d.flag]
    log.info("  Initial flags: %d — %s", len(initial_flags), initial_flags)

    # ── Step 6: VERIFY-D — Deterministic consistency check ────────────
    log.info("[Step 6/10] Deterministic verification pass...")
    decisions = verify_decisions(decisions, memories, temporal_feats, static_feats)

    det_flags = sorted([cid for cid, d in decisions.items() if d.flag])
    log.info("  After deterministic verify: %d flags — %s", len(det_flags), det_flags)

    # ── Step 7: SELECT — Identify borderline cases ────────────────────
    log.info("[Step 7/10] Selecting borderline cases...")
    borderline = select_borderline_cases(
        decisions, temporal_feats, static_feats, persona_profiles
    )

    # ── Step 8: VERIFY-L — LLM verification of borderline ────────────
    if borderline and cfg.LLM_ENABLED and cfg.ENABLE_LLM_VERIFIER:
        log.info("[Step 8/10] LLM verification of %d borderline cases...", len(borderline))

        # Build summaries
        summaries: Dict[str, dict] = {}
        for cid, reason in borderline:
            context = get_citizen_context(reflection_store, cid)
            job = citizens[cid].profile.job if cid in citizens else "unknown"
            summary = build_citizen_summary(
                citizen_id=cid,
                temporal=temporal_feats[cid],
                mobility=mobility_feats[cid],
                static=static_feats[cid],
                persona_profile=persona_profiles.get(cid, {}),
                composite_score=decisions[cid].composite_score,
                borderline_reason=reason,
                reflection_context=context,
            )
            summary["job"] = job
            summaries[cid] = summary

        # LLM verify
        verifier_results = verify_borderline_cases(borderline, decisions, summaries)

        # ── Step 9: MERGE — Apply LLM decisions ──────────────────────
        log.info("[Step 9/10] Merging LLM verifier decisions...")
        decisions = merge_verifier_decisions(decisions, verifier_results)

        # Update reflection store
        for cid, vr in verifier_results.items():
            reason_for = dict(borderline).get(cid, "")
            add_reflection(
                store=reflection_store,
                citizen_id=cid,
                decision=vr["recommendation"],
                confidence=vr["confidence"],
                borderline_reason=reason_for,
                reasoning=vr["reasoning"],
                memory_note=vr.get("memory_note", ""),
                source=vr["source"],
                level=level_name,
            )
    else:
        log.info("[Step 8-9/10] Skipped (no borderline cases or LLM disabled)")

    # ── Step 10: OUTPUT ───────────────────────────────────────────────
    flagged_ids = sorted([cid for cid, d in decisions.items() if d.flag])

    log.info("[Step 10/10] Final results for %s:", level_name)
    for cid in flagged_ids:
        d = decisions[cid]
        log.info("  FLAG  %-10s  score=%.3f  conf=%-6s  %s",
                 cid, d.composite_score, d.confidence,
                 "; ".join(d.reasons[-2:]))  # last 2 reasons for brevity

    # Save artifacts
    save_all_memories(memories)
    save_reflections(reflection_store)

    # Save level-specific reflection report
    level_report = generate_reflection_report(decisions, level_name)
    refl_path = MEMORY_DIR / "reflections" / f"{level_name}.json"
    refl_path.parent.mkdir(parents=True, exist_ok=True)
    refl_path.write_text(json.dumps(level_report, indent=2), encoding="utf-8")

    # Save verifier decisions for debugging
    verifier_log_path = OUTPUTS_DIR / "cache" / f"{level_name}_verifier_log.json"
    verifier_log = {
        cid: {
            "flag": d.flag,
            "confidence": d.confidence,
            "composite_score": d.composite_score,
            "hard_rule": d.hard_rule_triggered,
            "reasons": d.reasons,
        }
        for cid, d in decisions.items()
    }
    verifier_log_path.write_text(json.dumps(verifier_log, indent=2), encoding="utf-8")

    # Save run metadata
    _save_run_metadata(sid, level_name, flagged_ids, len(citizens))

    log.info("PIPELINE DONE — %s: %d/%d flagged  LLM calls: %d",
             level_name, len(flagged_ids), len(citizens), llm_client.get_call_count())
    return flagged_ids


def write_submission(flagged_ids: List[str], output_path: Path) -> None:
    """Write submission file: one citizen ID per line."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(flagged_ids) + "\n" if flagged_ids else "", encoding="utf-8"
    )
    log.info("Submission written to %s (%d IDs)", output_path, len(flagged_ids))


def main():
    parser = argparse.ArgumentParser(
        description="MirrorLife — Phase 2 Pipeline (LLM-assisted + Langfuse tracing)"
    )
    parser.add_argument(
        "--level", type=int, choices=[1, 2, 3],
        help="Run a single level. Default: run all.",
    )
    parser.add_argument(
        "--no-llm", action="store_true",
        help="Disable all LLM calls (pure deterministic mode).",
    )
    parser.add_argument(
        "--max-llm-calls", type=int, default=None,
        help="Override max LLM calls per run.",
    )
    parser.add_argument(
        "--data-dir", type=str,
        help="Custom data directory.",
    )
    parser.add_argument(
        "--output", type=str,
        help="Custom output file path.",
    )
    args = parser.parse_args()

    use_llm = not args.no_llm

    # ── Initialize tracing session (one per run, shared across levels) ──
    session_id = init_session()
    log.info("Run session: %s  Tracing: %s",
             session_id, "ON" if cfg.TRACING_ENABLED else "OFF")

    try:
        if args.data_dir:
            flagged = run_pipeline(args.data_dir, "custom",
                                   use_llm=use_llm, max_llm_calls=args.max_llm_calls,
                                   session_id=session_id)
            out = Path(args.output) if args.output else OUTPUTS_DIR / "custom_submission.txt"
            write_submission(flagged, out)
        else:
            levels = [args.level] if args.level else [1, 2, 3]
            for lv in levels:
                data_dir = PROJECT_ROOT / f"public_lev_{lv}"
                if not data_dir.exists():
                    log.warning("Data directory %s not found, skipping", data_dir)
                    continue
                flagged = run_pipeline(data_dir, f"level_{lv}",
                                       use_llm=use_llm, max_llm_calls=args.max_llm_calls,
                                       session_id=session_id)
                out = OUTPUTS_DIR / f"level_{lv}_submission.txt"
                write_submission(flagged, out)
    finally:
        # ── Flush Langfuse traces at end of run ──
        if cfg.TRACING_ENABLED:
            flush_traces()

    log.info("All done. Session: %s", session_id)


if __name__ == "__main__":
    main()
