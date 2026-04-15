"""
Data loaders for status.csv, users.json, locations.json, personas.md.
Returns typed lists of domain objects.
"""
from __future__ import annotations
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

from schemas.types import StatusEvent, UserProfile, LocationPing

from config import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# status.csv
# ---------------------------------------------------------------------------
def load_status(path: Path) -> List[StatusEvent]:
    """Load status events from CSV."""
    events: List[StatusEvent] = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            events.append(StatusEvent(
                event_id=int(row["EventID"]),
                citizen_id=row["CitizenID"].strip(),
                event_type=row["EventType"].strip(),
                physical_activity=float(row["PhysicalActivityIndex"]),
                sleep_quality=float(row["SleepQualityIndex"]),
                env_exposure=float(row["EnvironmentalExposureLevel"]),
                timestamp=row["Timestamp"].strip(),
            ))
    log.info("Loaded %d status events from %s", len(events), path.name)
    return events


# ---------------------------------------------------------------------------
# users.json
# ---------------------------------------------------------------------------
def load_users(path: Path) -> List[UserProfile]:
    """Load user profiles from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    users: List[UserProfile] = []
    for u in raw:
        res = u.get("residence", {})
        users.append(UserProfile(
            user_id=u["user_id"].strip(),
            first_name=u.get("first_name", ""),
            last_name=u.get("last_name", ""),
            birth_year=int(u["birth_year"]),
            job=u.get("job", ""),
            city=res.get("city", ""),
            lat=float(res.get("lat", 0)),
            lng=float(res.get("lng", 0)),
        ))
    log.info("Loaded %d users from %s", len(users), path.name)
    return users


# ---------------------------------------------------------------------------
# locations.json
# ---------------------------------------------------------------------------
def load_locations(path: Path) -> List[LocationPing]:
    """Load location pings from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    pings: List[LocationPing] = []
    for loc in raw:
        pings.append(LocationPing(
            user_id=loc["user_id"].strip(),
            timestamp=loc["timestamp"].strip(),
            lat=float(loc["lat"]),
            lng=float(loc["lng"]),
            city=loc.get("city", ""),
        ))
    log.info("Loaded %d location pings from %s", len(pings), path.name)
    return pings


# ---------------------------------------------------------------------------
# personas.md
# ---------------------------------------------------------------------------
def load_personas(path: Path) -> Dict[str, str]:
    """Parse personas markdown into {citizen_id: raw_text_block} mapping."""
    text = path.read_text(encoding="utf-8")
    # Split on "## CITIZEN_ID" headers
    sections = re.split(r"(?=^## [A-Z]{8}\b)", text, flags=re.MULTILINE)
    persona_map: Dict[str, str] = {}
    for section in sections:
        match = re.match(r"^## ([A-Z]{8})\b", section.strip())
        if match:
            cid = match.group(1)
            persona_map[cid] = section.strip()
    log.info("Parsed %d personas from %s", len(persona_map), path.name)
    return persona_map


# ---------------------------------------------------------------------------
# Convenience: load everything from a level directory
# ---------------------------------------------------------------------------
def load_level(data_dir: str | Path) -> Tuple[
    List[StatusEvent], List[UserProfile], List[LocationPing], Dict[str, str]
]:
    """Load all data sources for a given level directory."""
    d = Path(data_dir)
    events = load_status(d / "status.csv")
    users = load_users(d / "users.json")
    locations = load_locations(d / "locations.json")
    personas = load_personas(d / "personas.md")
    return events, users, locations, personas
