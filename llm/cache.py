"""
Simple file-based LLM response cache.
Keyed by hash of (prompt, system, model) → stored as JSON files.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Optional

from config import LLM_CACHE_DIR, LLM_CACHE_ENABLED

_CACHE_DIR = Path(LLM_CACHE_DIR)


def _cache_key(prompt: str, system: str, model: str) -> str:
    raw = f"{model}|{system}|{prompt}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def get_cached(prompt: str, system: str, model: str) -> Optional[str]:
    if not LLM_CACHE_ENABLED:
        return None
    key = _cache_key(prompt, system, model)
    path = _CACHE_DIR / f"{key}.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("response")
    return None


def set_cached(prompt: str, system: str, model: str, response: str) -> None:
    if not LLM_CACHE_ENABLED:
        return
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = _cache_key(prompt, system, model)
    path = _CACHE_DIR / f"{key}.json"
    data = {
        "model": model,
        "prompt_hash": key,
        "response": response,
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
