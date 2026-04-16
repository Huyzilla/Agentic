"""
Audio processing node — Transcribes audio files using OpenAI GPT-4o,
parses transcripts into SMS entries, and appends them to sms.json.

Usage (standalone):
    python -m data.audio_processor "data_train/Deus Ex - train"

Usage (from pipeline):
    from data.audio_processor import process_and_append_sms
    new_count = process_and_append_sms(data_dir)
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_client() -> OpenAI:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set in environment / .env")
    return OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )


def parse_audio_filename(filename: str) -> tuple[str | None, str | None]:
    """Extract datetime string and person name from filename.

    Expected format: ``YYYYMMDD_HHMMSS-person_name.mp3``
    Returns *(timestamp, person_name)* or *(None, None)*.
    """
    stem = Path(filename).stem
    m = re.match(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})-(.+)", stem)
    if not m:
        return None, None
    y, mo, d, h, mi, s, raw_name = m.groups()
    timestamp = f"{y}-{mo}-{d} {h}:{mi}:{s}"
    # Normalise underscores → spaces, title-case
    person_name = raw_name.replace("_", " ").title()
    return timestamp, person_name


def build_name_phone_map(sms_path: Path) -> dict[str, str]:
    """Scan existing sms.json to map first-name → phone number."""
    if not sms_path.exists():
        return {}
    with open(sms_path, encoding="utf-8") as f:
        data = json.load(f)
    mapping: dict[str, str] = {}
    for entry in data:
        text = entry.get("sms", "")
        to_m = re.search(r"To:\s*(\+\d+)", text)
        name_m = re.search(
            r"(?:Hi|Dear|Hello|Bonjour|Ciao|Hallo|Cher|Chère|Lieber|Liebe)\s+(\w+)",
            text,
        )
        if to_m and name_m:
            mapping.setdefault(name_m.group(1), to_m.group(1))
    return mapping


# ─────────────────────────────────────────────────────────────────────────────
# Core: transcribe + parse
# ─────────────────────────────────────────────────────────────────────────────

def transcribe_audio(client: OpenAI, audio_path: Path) -> str:
    """Transcribe a single audio file via Gemini on OpenRouter (supports audio)."""
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

    data_uri = f"data:audio/mpeg;base64,{audio_b64}"

    resp = client.chat.completions.create(
        model="google/gemini-2.5-flash",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": data_uri},
                    },
                    {
                        "type": "text",
                        "text": (
                            "Transcribe this audio faithfully in the original language. "
                            "Output ONLY the transcript text, nothing else."
                        ),
                    },
                ],
            }
        ],
        temperature=0.0,
    )
    return resp.choices[0].message.content.strip()


def parse_transcript_to_sms(
    client: OpenAI,
    transcript: str,
    person_name: str,
    timestamp: str,
    phone: str,
) -> list[dict]:
    """Use GPT-4o to convert a voice transcript into structured SMS entries."""
    system_prompt = (
        "You are a data parser. Given an audio transcript of a phone call or "
        "voice message, convert it into one or more SMS text messages that "
        "faithfully represent the conversation content.\n\n"
        "Output valid JSON with a single key \"messages\" containing a list of "
        "objects. Each object MUST have exactly these keys:\n"
        "  \"From\" — sender name or organisation\n"
        "  \"To\"   — recipient phone number or name\n"
        "  \"Date\" — in YYYY-MM-DD HH:MM:SS format\n"
        "  \"Message\" — the SMS body text\n\n"
        "Rules:\n"
        "- Keep the ORIGINAL language of the transcript (do NOT translate).\n"
        f"- The main person in this audio is **{person_name}** (phone: {phone}).\n"
        f"- Base date/time is {timestamp}. Offset Date slightly (+1 min) for "
        "consecutive messages in the same transcript.\n"
        "- If the transcript is a two-way conversation, create separate SMS "
        "entries for each speaker.\n"
        "- Preserve all factual details.\n"
    )

    resp = client.chat.completions.create(
        model="openai/gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Transcript:\n{transcript}"},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )

    data = json.loads(resp.choices[0].message.content)
    return data.get("messages", [])


def _format_sms_entry(msg: dict) -> dict:
    """Convert a parsed message dict to the sms.json entry format."""
    text = (
        f"From: {msg['From']}\n"
        f"To: {msg['To']}\n"
        f"Date: {msg['Date']}\n"
        f"Message: {msg['Message']}\n"
    )
    return {"sms": text}


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def process_audio_folder(data_dir: str | Path) -> list[dict]:
    """Transcribe + parse all audio files. Returns new SMS entries (not yet saved)."""
    data_dir = Path(data_dir)
    audio_dir = data_dir / "audio"
    sms_path = data_dir / "sms.json"

    if not audio_dir.exists():
        log.info("No audio/ directory in %s — skipping audio processing.", data_dir)
        return []

    audio_files = sorted(audio_dir.glob("*.mp3"))
    if not audio_files:
        log.info("No MP3 files in %s", audio_dir)
        return []

    client = _get_client()
    name_phone = build_name_phone_map(sms_path)
    log.info("Audio node: %d files to process, %d name→phone mappings",
             len(audio_files), len(name_phone))

    new_entries: list[dict] = []

    for audio_file in audio_files:
        ts, person = parse_audio_filename(audio_file.name)
        if not ts or not person:
            log.warning("Skipping unparseable filename: %s", audio_file.name)
            continue

        first_name = person.split()[0]
        phone = name_phone.get(first_name, "+10000000000")

        log.info("  [transcribe] %s", audio_file.name)
        transcript = transcribe_audio(client, audio_file)

        log.info("  [parse]      %s → SMS (%d chars transcript)", person, len(transcript))
        messages = parse_transcript_to_sms(client, transcript, person, ts, phone)

        for msg in messages:
            new_entries.append(_format_sms_entry(msg))

    log.info("Audio node: generated %d new SMS entries", len(new_entries))
    return new_entries


def process_and_append_sms(data_dir: str | Path) -> int:
    """High-level: process audio files and append results to sms.json.

    Returns the number of new SMS entries added.
    Skips if audio was already processed (marker file exists).
    """
    data_dir = Path(data_dir)
    sms_path = data_dir / "sms.json"
    marker_path = data_dir / "audio" / ".audio_processed"

    # Skip if already processed
    if marker_path.exists():
        log.info("Audio already processed (marker found). Skipping.")
        return 0

    # Load existing
    if sms_path.exists():
        with open(sms_path, encoding="utf-8") as f:
            existing = json.load(f)
    else:
        existing = []

    new_entries = process_audio_folder(data_dir)

    if new_entries:
        existing.extend(new_entries)
        with open(sms_path, "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)
        log.info("Appended %d SMS entries to %s", len(new_entries), sms_path)

        # Write marker to prevent re-processing
        marker_path.write_text(f"Processed {len(new_entries)} entries", encoding="utf-8")

    return len(new_entries)


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(name)-28s  %(levelname)-7s  %(message)s",
    )
    folder = sys.argv[1] if len(sys.argv) > 1 else "data_train/Deus Ex - train"
    _PROJECT_ROOT = Path(__file__).resolve().parent.parent
    target = _PROJECT_ROOT / folder
    n = process_and_append_sms(target)
    print(f"Done — {n} SMS entries added to {target / 'sms.json'}")
