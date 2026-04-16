"""
MVP Baseline Pipeline — End-to-end execution.

Orchestration inspired by ReWOO (plan → observe → reason → verify):
  Step 1  OBSERVE   — Load & join all data sources
  Step 2  REASON    — Compute features (static, temporal, mobility)
  Step 3  REMEMBER  — Build citizen memory from features
  Step 4  SCORE     — Apply risk rules + composite scoring
  Step 5  VERIFY    — Consistency check + generate reflection
  Step 6  OUTPUT    — Write submission file

Usage:
    conda activate agent
    python -m pipelines.run_baseline                       # all levels
    python -m pipelines.run_baseline --level 1             # single level
    python -m pipelines.run_baseline --data-dir path/to/data --output out.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

# Ensure project root is on sys.path so imports work when run as module
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config import PROJECT_ROOT, OUTPUTS_DIR, MEMORY_DIR, get_logger
from data.loaders import load_level
from data.joiner import join_citizen_data
from data.audio_processor import process_and_append_sms
from features.static_features import compute_static_features
from features.temporal_features import compute_temporal_features
from features.mobility_features import compute_mobility_features
from memory.citizen_memory import build_memory, save_all_memories
from risk.scorer import compute_risk_score
from verification.verifier import verify_decisions, generate_reflection_report
from schemas.types import CitizenMemory, RiskScoreResult

log = get_logger("pipeline")


# ─────────────────────────────────────────────────────────────────────────────
# Core pipeline
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(data_dir: str | Path, level_name: str = "unknown") -> List[str]:
    """
    Execute full baseline pipeline for one data directory.
    Returns list of citizen IDs that should receive preventive support.
    """
    data_dir = Path(data_dir)
    log.info("=" * 60)
    log.info("PIPELINE START — Level: %s  Data: %s", level_name, data_dir)
    log.info("=" * 60)

    # ── Step 0: AUDIO — Transcribe audio & enrich SMS ─────────────────
    audio_dir = data_dir / "audio"
    if audio_dir.exists():
        log.info("[Step 0] Processing audio files → SMS...")
        n_new = process_and_append_sms(data_dir)
        log.info("  Audio node: %d new SMS entries appended", n_new)

    # ── Step 1: OBSERVE — Load & join data ────────────────────────────
    log.info("[Step 1/6] Loading data...")
    events, users, locations, personas = load_level(data_dir)
    citizens = join_citizen_data(events, users, locations, personas)
    log.info("  Citizens: %d | Events: %d | Locations: %d | Personas: %d",
             len(citizens), len(events), len(locations), len(personas))

    # ── Step 2: REASON — Feature engineering ──────────────────────────
    log.info("[Step 2/6] Computing features...")
    static_feats: Dict[str, Dict[str, float]] = {}
    temporal_feats: Dict[str, Dict[str, float]] = {}
    mobility_feats: Dict[str, Dict[str, float]] = {}

    for cid, citizen in citizens.items():
        static_feats[cid] = compute_static_features(citizen)
        temporal_feats[cid] = compute_temporal_features(citizen)
        mobility_feats[cid] = compute_mobility_features(citizen)

    log.info("  Features computed for %d citizens", len(citizens))

    # ── Step 3: REMEMBER — Build citizen memory ───────────────────────
    log.info("[Step 3/6] Building citizen memories...")
    memories: Dict[str, CitizenMemory] = {}
    for cid in citizens:
        persona_risk = citizens[cid].persona_priors.estimated_risk
        memories[cid] = build_memory(cid, temporal_feats[cid], persona_risk)

    # ── Step 4: SCORE — Risk assessment ───────────────────────────────
    log.info("[Step 4/6] Scoring risk...")
    decisions: Dict[str, RiskScoreResult] = {}
    for cid in citizens:
        decisions[cid] = compute_risk_score(
            cid, temporal_feats[cid], mobility_feats[cid], static_feats[cid]
        )

    # Log initial scoring summary
    initial_flags = [cid for cid, d in decisions.items() if d.flag]
    log.info("  Initial flags: %d — %s", len(initial_flags), initial_flags)

    # ── Step 5: VERIFY — Consistency check ────────────────────────────
    log.info("[Step 5/6] Verifying decisions...")
    decisions = verify_decisions(decisions, memories, temporal_feats, static_feats)

    # ── Step 6: OUTPUT ────────────────────────────────────────────────
    flagged_ids = sorted([cid for cid, d in decisions.items() if d.flag])

    log.info("[Step 6/6] Results for %s:", level_name)
    for cid in flagged_ids:
        d = decisions[cid]
        log.info("  FLAG  %-10s  score=%.3f  conf=%-6s  %s",
                 cid, d.composite_score, d.confidence, "; ".join(d.reasons))

    not_flagged = [cid for cid in citizens if cid not in flagged_ids]
    for cid in sorted(not_flagged):
        d = decisions[cid]
        log.debug("  OK    %-10s  score=%.3f  %s",
                  cid, d.composite_score, "; ".join(d.reasons))

    # Save memory to disk
    save_all_memories(memories)

    # Save reflection
    reflection = generate_reflection_report(decisions, level_name)
    refl_path = MEMORY_DIR / "reflections" / f"{level_name}.json"
    refl_path.parent.mkdir(parents=True, exist_ok=True)
    refl_path.write_text(json.dumps(reflection, indent=2), encoding="utf-8")
    log.info("Reflection saved to %s", refl_path)

    log.info("PIPELINE DONE — %s: %d/%d citizens flagged",
             level_name, len(flagged_ids), len(citizens))
    return flagged_ids


# ─────────────────────────────────────────────────────────────────────────────
# Write submission file
# ─────────────────────────────────────────────────────────────────────────────
def write_submission(flagged_ids: List[str], output_path: Path) -> None:
    """Write submission file: one citizen ID per line."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(flagged_ids) + "\n" if flagged_ids else "", encoding="utf-8")
    log.info("Submission written to %s (%d IDs)", output_path, len(flagged_ids))


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="MirrorLife Preventive Support — Baseline Pipeline"
    )
    parser.add_argument(
        "--level", type=int, choices=[1, 2, 3],
        help="Run a single level (1, 2, or 3). Default: run all.",
    )
    parser.add_argument(
        "--data-dir", type=str,
        help="Custom data directory (overrides --level).",
    )
    parser.add_argument(
        "--output", type=str,
        help="Custom output file path.",
    )
    args = parser.parse_args()

    if args.data_dir:
        # Custom single run
        flagged = run_pipeline(args.data_dir, "custom")
        out = Path(args.output) if args.output else OUTPUTS_DIR / "custom_submission.txt"
        write_submission(flagged, out)
    else:
        # Run levels
        levels = [args.level] if args.level else [1, 2, 3]
        for lv in levels:
            data_dir = PROJECT_ROOT / f"public_lev_{lv}"
            if not data_dir.exists():
                log.warning("Data directory %s not found, skipping level %d", data_dir, lv)
                continue
            flagged = run_pipeline(data_dir, f"level_{lv}")
            out = OUTPUTS_DIR / f"level_{lv}_submission.txt"
            write_submission(flagged, out)

    log.info("All done.")


if __name__ == "__main__":
    main()
