"""Tests for data loaders."""
import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loaders import load_status, load_users, load_locations, load_personas

DATA_DIR = Path(__file__).resolve().parent.parent / "public_lev_1"


def test_load_status():
    events = load_status(DATA_DIR / "status.csv")
    assert len(events) > 0
    e = events[0]
    assert e.citizen_id == "IAFGUHCK"
    assert e.event_type == "routine check-up"
    assert isinstance(e.physical_activity, float)


def test_load_users():
    users = load_users(DATA_DIR / "users.json")
    assert len(users) == 5
    u = users[0]
    assert u.user_id == "IAFGUHCK"
    assert u.age == 82


def test_load_locations():
    pings = load_locations(DATA_DIR / "locations.json")
    assert len(pings) > 100
    p = pings[0]
    assert p.user_id == "IAFGUHCK"
    assert isinstance(p.lat, float)


def test_load_personas():
    personas = load_personas(DATA_DIR / "personas.md")
    assert len(personas) == 5
    assert "IAFGUHCK" in personas
    assert "WNACROYX" in personas
    assert "Christiane" in personas["IAFGUHCK"]


if __name__ == "__main__":
    test_load_status()
    test_load_users()
    test_load_locations()
    test_load_personas()
    print("All loader tests passed!")
