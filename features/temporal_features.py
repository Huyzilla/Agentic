"""
Temporal / longitudinal features computed from the status event timeline.
Core of the deterministic risk detection — no LLM needed.
"""
from __future__ import annotations
import numpy as np
from typing import Dict, List

from schemas.types import CitizenRecord, StatusEvent
from config import BASELINE_RATIO, RECENT_RATIO, ROLLING_WINDOW

# Event types that signal escalation (not in the base 3)
ESCALATION_TYPES = frozenset([
    "emergency visit",
    "specialist consultation",
    "follow-up assessment",
])

BASE_EVENT_TYPES = frozenset([
    "routine check-up",
    "preventive screening",
    "lifestyle coaching session",
])


def _slope(values: np.ndarray) -> float:
    """Compute linear-regression slope over an index sequence."""
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    # Slope = cov(x,y) / var(x)
    x_mean = x.mean()
    y_mean = values.mean()
    denom = ((x - x_mean) ** 2).sum()
    if denom == 0:
        return 0.0
    return float(((x - x_mean) * (values - y_mean)).sum() / denom)


def _safe_mean(arr: np.ndarray) -> float:
    return float(arr.mean()) if len(arr) > 0 else 0.0


def _safe_std(arr: np.ndarray) -> float:
    return float(arr.std()) if len(arr) > 1 else 0.0


def _event_intervals_days(events: List[StatusEvent]) -> np.ndarray:
    """Compute intervals between consecutive events in days."""
    if len(events) < 2:
        return np.array([])
    from datetime import datetime
    timestamps = []
    for e in events:
        try:
            timestamps.append(datetime.fromisoformat(e.timestamp))
        except ValueError:
            timestamps.append(datetime.strptime(e.timestamp, "%Y-%m-%dT%H:%M:%S"))
    intervals = []
    for i in range(1, len(timestamps)):
        delta = (timestamps[i] - timestamps[i - 1]).total_seconds() / 86400.0
        intervals.append(delta)
    return np.array(intervals)


def compute_temporal_features(citizen: CitizenRecord) -> Dict[str, float]:
    """Compute all temporal features for a citizen's event timeline."""
    events = citizen.events
    n = len(events)
    if n == 0:
        return _empty_temporal()

    activity = np.array([e.physical_activity for e in events])
    sleep = np.array([e.sleep_quality for e in events])
    env = np.array([e.env_exposure for e in events])

    # --- Baseline vs recent split ---
    baseline_end = max(1, int(n * BASELINE_RATIO))
    recent_start = max(baseline_end, n - max(1, int(n * RECENT_RATIO)))

    baseline_activity = _safe_mean(activity[:baseline_end])
    baseline_sleep = _safe_mean(sleep[:baseline_end])
    baseline_env = _safe_mean(env[:baseline_end])

    recent_activity = _safe_mean(activity[recent_start:])
    recent_sleep = _safe_mean(sleep[recent_start:])
    recent_env = _safe_mean(env[recent_start:])

    # --- Rolling features (last ROLLING_WINDOW events) ---
    rw = min(ROLLING_WINDOW, n)
    rolling_activity_mean = _safe_mean(activity[-rw:])
    rolling_sleep_mean = _safe_mean(sleep[-rw:])
    rolling_activity_std = _safe_std(activity[-rw:])

    # --- Deltas ---
    activity_delta_last = float(activity[-1] - activity[-2]) if n >= 2 else 0.0
    sleep_delta_last = float(sleep[-1] - sleep[-2]) if n >= 2 else 0.0

    # --- Slopes (linear trend over full timeline) ---
    activity_slope = _slope(activity)
    sleep_slope = _slope(sleep)
    env_slope = _slope(env)

    # --- Min / max in recent window ---
    recent_activity_min = float(activity[recent_start:].min()) if n > 0 else 0.0
    recent_sleep_min = float(sleep[recent_start:].min()) if n > 0 else 0.0

    # --- Event type escalation ---
    event_types = [e.event_type for e in events]
    escalation_count = sum(1 for et in event_types if et in ESCALATION_TYPES)
    has_escalation = escalation_count > 0
    escalation_ratio = escalation_count / n if n > 0 else 0.0

    # Position of first escalation in timeline (0=start, 1=end)
    first_escalation_pos = 1.0
    for i, et in enumerate(event_types):
        if et in ESCALATION_TYPES:
            first_escalation_pos = i / max(n - 1, 1)
            break

    # Same-day events (multiple events on exact same date = crisis)
    dates = [e.timestamp[:10] for e in events]
    from collections import Counter
    date_counts = Counter(dates)
    same_day_max = max(date_counts.values()) if date_counts else 1

    # --- Event interval features ---
    intervals = _event_intervals_days(events)
    interval_mean = _safe_mean(intervals)
    interval_std = _safe_std(intervals)
    interval_last = float(intervals[-1]) if len(intervals) > 0 else 0.0
    interval_slope = _slope(intervals) if len(intervals) >= 2 else 0.0

    # --- Composite well-being ---
    # Normalize to 0-1 rough scale (activity and sleep are 0-100 ish)
    wellbeing_slope = 0.4 * activity_slope + 0.3 * sleep_slope - 0.3 * env_slope

    return {
        # Baselines
        "baseline_activity": baseline_activity,
        "baseline_sleep": baseline_sleep,
        "baseline_env": baseline_env,
        # Recent
        "recent_activity": recent_activity,
        "recent_sleep": recent_sleep,
        "recent_env": recent_env,
        # Drifts
        "activity_drift": recent_activity - baseline_activity,
        "sleep_drift": recent_sleep - baseline_sleep,
        "env_drift": recent_env - baseline_env,
        # Rolling
        "rolling_activity_mean": rolling_activity_mean,
        "rolling_sleep_mean": rolling_sleep_mean,
        "rolling_activity_std": rolling_activity_std,
        # Deltas
        "activity_delta_last": activity_delta_last,
        "sleep_delta_last": sleep_delta_last,
        # Slopes
        "activity_slope": activity_slope,
        "sleep_slope": sleep_slope,
        "env_slope": env_slope,
        "wellbeing_slope": wellbeing_slope,
        # Recent extremes
        "recent_activity_min": recent_activity_min,
        "recent_sleep_min": recent_sleep_min,
        "last_activity": float(activity[-1]),
        "last_sleep": float(sleep[-1]),
        "last_env": float(env[-1]),
        # Escalation
        "escalation_count": float(escalation_count),
        "has_escalation": float(has_escalation),
        "escalation_ratio": escalation_ratio,
        "first_escalation_pos": first_escalation_pos,
        "same_day_max_events": float(same_day_max),
        # Intervals
        "event_interval_mean": interval_mean,
        "event_interval_std": interval_std,
        "event_interval_last": interval_last,
        "event_interval_slope": interval_slope,
        # Meta
        "total_events": float(n),
    }


def _empty_temporal() -> Dict[str, float]:
    """Return a zeroed-out feature dict when citizen has no events."""
    keys = [
        "baseline_activity", "baseline_sleep", "baseline_env",
        "recent_activity", "recent_sleep", "recent_env",
        "activity_drift", "sleep_drift", "env_drift",
        "rolling_activity_mean", "rolling_sleep_mean", "rolling_activity_std",
        "activity_delta_last", "sleep_delta_last",
        "activity_slope", "sleep_slope", "env_slope", "wellbeing_slope",
        "recent_activity_min", "recent_sleep_min",
        "last_activity", "last_sleep", "last_env",
        "escalation_count", "has_escalation", "escalation_ratio",
        "first_escalation_pos", "same_day_max_events",
        "event_interval_mean", "event_interval_std",
        "event_interval_last", "event_interval_slope",
        "total_events",
    ]
    return {k: 0.0 for k in keys}
