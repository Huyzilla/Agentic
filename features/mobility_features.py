"""
Mobility / geo-spatial features computed from location pings.
Lightweight — only uses math + numpy, no heavy geo libraries.
"""
from __future__ import annotations
import math
import numpy as np
from typing import Dict, List
from collections import Counter

from schemas.types import CitizenRecord, LocationPing


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance between two points in km."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlng / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def compute_mobility_features(citizen: CitizenRecord) -> Dict[str, float]:
    """Compute geospatial mobility features for one citizen."""
    locs = citizen.locations
    home_lat = citizen.profile.lat
    home_lng = citizen.profile.lng

    if not locs:
        return _empty_mobility()

    n = len(locs)

    # --- Distances from home ---
    distances = [_haversine_km(home_lat, home_lng, loc.lat, loc.lng) for loc in locs]
    dist_arr = np.array(distances)

    mean_dist = float(dist_arr.mean())
    max_dist = float(dist_arr.max())
    std_dist = float(dist_arr.std()) if n > 1 else 0.0

    # --- Radius of gyration ---
    lats = np.array([loc.lat for loc in locs])
    lngs = np.array([loc.lng for loc in locs])
    center_lat = lats.mean()
    center_lng = lngs.mean()
    rog_distances = [_haversine_km(center_lat, center_lng, lat, lng) for lat, lng in zip(lats, lngs)]
    radius_of_gyration = float(np.sqrt(np.mean(np.array(rog_distances) ** 2)))

    # --- City diversity ---
    cities = [loc.city for loc in locs if loc.city]
    city_counts = Counter(cities)
    unique_cities = len(city_counts)
    home_city = citizen.profile.city
    home_city_pings = sum(1 for c in cities if c.lower() == home_city.lower())
    home_city_ratio = home_city_pings / n if n > 0 else 1.0

    # --- Temporal mobility trend (first half vs second half) ---
    mid = n // 2
    if mid > 0 and n - mid > 0:
        early_distances = dist_arr[:mid]
        late_distances = dist_arr[mid:]
        mobility_early = float(early_distances.mean())
        mobility_late = float(late_distances.mean())
        mobility_trend = mobility_late - mobility_early  # negative = contracting
    else:
        mobility_early = mean_dist
        mobility_late = mean_dist
        mobility_trend = 0.0

    # --- Entropy of location clusters (binned lat/lng) ---
    # Simple approach: discretize to 0.01 degree (~1km) grid
    grid_cells = [(round(loc.lat, 2), round(loc.lng, 2)) for loc in locs]
    cell_counts = Counter(grid_cells)
    total = sum(cell_counts.values())
    entropy = 0.0
    for count in cell_counts.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log2(p)

    return {
        "location_count": float(n),
        "mean_distance_from_home": mean_dist,
        "max_distance_from_home": max_dist,
        "std_distance_from_home": std_dist,
        "radius_of_gyration": radius_of_gyration,
        "unique_cities": float(unique_cities),
        "home_city_ratio": home_city_ratio,
        "mobility_early": mobility_early,
        "mobility_late": mobility_late,
        "mobility_trend": mobility_trend,
        "location_entropy": entropy,
    }


def _empty_mobility() -> Dict[str, float]:
    keys = [
        "location_count", "mean_distance_from_home", "max_distance_from_home",
        "std_distance_from_home", "radius_of_gyration", "unique_cities",
        "home_city_ratio", "mobility_early", "mobility_late",
        "mobility_trend", "location_entropy",
    ]
    return {k: 0.0 for k in keys}
