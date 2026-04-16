"""
Geo consistency feature computation.

For each transaction:
- distance from user home
- distance from nearest location ping
- impossible travel detection
- city mismatch
- known trip window context
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple


def _parse_ts(ts_str: str) -> Optional[datetime]:
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(ts_str, fmt)
        except (ValueError, TypeError):
            pass
    return None


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance in km."""
    R = 6371.0
    rlat1, rlng1, rlat2, rlng2 = map(math.radians, [lat1, lng1, lat2, lng2])
    dlat = rlat2 - rlat1
    dlng = rlng2 - rlng1
    a = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlng / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# Speed threshold: above ~900 km/h is impossible (no supersonic commercial flights)
_MAX_TRAVEL_SPEED_KMH = 900.0


def compute_geo_features(
    txn: dict,
    user: dict,
    location_pings: List[dict],
    prev_txn: Optional[dict] = None,
) -> Dict[str, float]:
    """
    Compute geo features for a single transaction.

    Args:
        txn: transaction dict
        user: user dict with residence.lat, residence.lng, residence.city
        location_pings: list of location ping dicts for this user, sorted by time
        prev_txn: previous transaction from same user (for travel speed)
    """
    feats: Dict[str, float] = {}
    residence = user.get("residence", {})
    home_lat = float(residence.get("lat", 0))
    home_lng = float(residence.get("lng", 0))
    home_city = residence.get("city", "").lower().strip()

    txn_ts = _parse_ts(txn.get("timestamp", ""))

    # --- Try to get transaction location ---
    txn_lat, txn_lng = _extract_txn_coords(txn, location_pings, txn_ts)

    if txn_lat is not None and txn_lng is not None:
        # Distance from home
        dist_home = haversine_km(home_lat, home_lng, txn_lat, txn_lng)
        feats["distance_from_home_km"] = dist_home
        feats["log_distance_from_home"] = math.log1p(dist_home)
        feats["far_from_home_100km"] = float(dist_home > 100)
        feats["far_from_home_500km"] = float(dist_home > 500)

        # Nearest location ping
        dist_ping, time_to_ping = _nearest_ping_distance(
            txn_lat, txn_lng, txn_ts, location_pings
        )
        feats["distance_from_nearest_ping_km"] = dist_ping
        feats["time_to_nearest_ping_min"] = time_to_ping

        # Geo consistency score: lower = more suspicious
        if dist_home < 50:
            feats["geo_consistency_score"] = 1.0
        elif dist_home < 200:
            feats["geo_consistency_score"] = 0.7
        elif dist_home < 500:
            feats["geo_consistency_score"] = 0.4
        else:
            feats["geo_consistency_score"] = 0.1

        # If nearby ping exists, boost consistency
        if dist_ping < 50 and time_to_ping < 360:  # within 50km & 6h
            feats["geo_consistency_score"] = min(1.0, feats["geo_consistency_score"] + 0.3)
    else:
        # No geo data available
        feats["distance_from_home_km"] = 0.0
        feats["log_distance_from_home"] = 0.0
        feats["far_from_home_100km"] = 0.0
        feats["far_from_home_500km"] = 0.0
        feats["distance_from_nearest_ping_km"] = 0.0
        feats["time_to_nearest_ping_min"] = 0.0
        feats["geo_consistency_score"] = 0.5  # unknown = neutral

    # City mismatch
    txn_location = txn.get("location", "").lower().strip()
    feats["city_mismatch"] = float(
        txn_location != "" and home_city != "" and txn_location != home_city
    )

    # Possible trip context: user has location pings in different city recently
    feats["possible_trip_context"] = float(
        _has_travel_pings(location_pings, home_city, txn_ts, window_days=7)
    )

    # Impossible travel check vs previous transaction
    if prev_txn and txn_ts:
        feats["impossible_travel"] = float(
            _check_impossible_travel(txn, prev_txn, txn_ts)
        )
    else:
        feats["impossible_travel"] = 0.0

    # Location ping density around txn time (activity indicator)
    if txn_ts:
        feats["ping_density_24h"] = _count_pings_in_window(location_pings, txn_ts, 24)
    else:
        feats["ping_density_24h"] = 0.0

    return feats


def _extract_txn_coords(
    txn: dict,
    location_pings: List[dict],
    txn_ts: Optional[datetime],
) -> Tuple[Optional[float], Optional[float]]:
    """Try to get coordinates for transaction location."""
    # Some txns have lat/lng directly (rare)
    if txn.get("lat") and txn.get("lng"):
        return float(txn["lat"]), float(txn["lng"])

    # Try to match txn location city to nearby ping
    txn_loc = txn.get("location", "").lower().strip()
    if txn_loc and location_pings:
        for ping in location_pings:
            if ping.get("city", "").lower().strip() == txn_loc:
                return float(ping["lat"]), float(ping["lng"])

    # Fall back to nearest-time ping
    if txn_ts and location_pings:
        best_ping = None
        best_delta = float("inf")
        for ping in location_pings:
            pts = _parse_ts(ping.get("timestamp", ""))
            if pts:
                delta = abs((pts - txn_ts).total_seconds())
                if delta < best_delta and delta < 86400:  # within 24h
                    best_delta = delta
                    best_ping = ping
        if best_ping:
            return float(best_ping["lat"]), float(best_ping["lng"])

    return None, None


def _nearest_ping_distance(
    lat: float,
    lng: float,
    txn_ts: Optional[datetime],
    pings: List[dict],
) -> Tuple[float, float]:
    """Find nearest ping by distance, return (dist_km, time_diff_minutes)."""
    best_dist = 9999.0
    best_time = 9999.0

    for ping in pings:
        try:
            plat = float(ping["lat"])
            plng = float(ping["lng"])
        except (KeyError, ValueError):
            continue
        d = haversine_km(lat, lng, plat, plng)
        if d < best_dist:
            best_dist = d
            pts = _parse_ts(ping.get("timestamp", ""))
            if pts and txn_ts:
                best_time = abs((pts - txn_ts).total_seconds()) / 60.0

    return best_dist, best_time


def _has_travel_pings(
    pings: List[dict],
    home_city: str,
    txn_ts: Optional[datetime],
    window_days: int = 7,
) -> bool:
    """Check if user has pings in non-home city within window."""
    if not txn_ts or not pings:
        return False
    cutoff = txn_ts - timedelta(days=window_days)
    for ping in pings:
        pts = _parse_ts(ping.get("timestamp", ""))
        city = ping.get("city", "").lower().strip()
        if pts and cutoff <= pts <= txn_ts and city and city != home_city:
            return True
    return False


def _check_impossible_travel(
    txn: dict,
    prev_txn: dict,
    txn_ts: datetime,
) -> bool:
    """Check if travel between two transactions is physically impossible."""
    prev_ts = _parse_ts(prev_txn.get("timestamp", ""))
    if not prev_ts:
        return False

    time_diff_h = abs((txn_ts - prev_ts).total_seconds()) / 3600.0
    if time_diff_h < 0.01:  # same second
        return False

    # Need locations for both (use location field as city name proxy)
    loc1 = txn.get("location", "").strip()
    loc2 = prev_txn.get("location", "").strip()
    if not loc1 or not loc2 or loc1.lower() == loc2.lower():
        return False

    # Rough check: different cities in < 1 hour is suspicious
    # Without exact coords, we can't compute speed precisely
    return time_diff_h < 1.0


def _count_pings_in_window(
    pings: List[dict],
    txn_ts: datetime,
    hours: float,
) -> float:
    """Count location pings within hours before transaction."""
    cutoff = txn_ts - timedelta(hours=hours)
    count = 0
    for ping in pings:
        pts = _parse_ts(ping.get("timestamp", ""))
        if pts and cutoff <= pts <= txn_ts:
            count += 1
    return float(count)
