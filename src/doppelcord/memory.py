"""Local JSON memory bank providing per-user context"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from doppelcord.models import ChannelKind, ChatTurn

logger = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class MemoryEntry:
    """Stored context notes associated with a single Discord user"""

    notes: tuple[str, ...]
    label: str = ""


def _coerce_note_list(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        text = raw.strip()
        return (text,) if text else ()
    if isinstance(raw, list):
        return tuple(str(item).strip() for item in raw if str(item).strip())
    return ()


def _parse_notes(raw: Any) -> MemoryEntry | None:
    if isinstance(raw, (str, list)):
        notes = _coerce_note_list(raw)
        return MemoryEntry(notes=notes) if notes else None

    if isinstance(raw, dict):
        label = str(raw.get("name") or raw.get("label") or "").strip()
        raw_notes = raw.get("notes")
        if raw_notes is None:
            raw_notes = raw.get("facts")
        notes = _coerce_note_list(raw_notes)
        if not notes and not label:
            return None
        return MemoryEntry(notes=notes, label=label)

    return None


def _load_entries(path: Path) -> dict[str, MemoryEntry]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load memory file %s: %s", path, exc)
        return {}

    if not isinstance(payload, dict):
        logger.warning("Memory file %s must be a JSON object at top level.", path)
        return {}

    entries: dict[int, MemoryEntry] = {}
    for key, value in payload.items():
        key_str = str(key).strip()
        if not key_str or key_str.startswith("_"):
            continue
        if not key_str.isdigit():
            logger.warning("Ignoring non-numeric memory key %r; keys must be user IDs.", key)
            continue
        entry = _parse_notes(value)
        if entry is not None:
            entries[int(key_str)] = entry
    return entries


class MemoryBank:
    """Reads per-user notes from a local JSON file once at startup"""

    def __init__(self, path: Path) -> None:
        self._entries = _load_entries(path)

    def lookup(self, author_id: int) -> MemoryEntry | None:
        """Look up memory notes by Discord user ID."""
        return self._entries.get(author_id)

    def format_participant_context(
        self,
        *,
        turns: list[ChatTurn],
        channel_kind: ChannelKind,
        latest_sender_id: int | None = None,
    ) -> str:
        """Build a system-prompt section identifying non-self participants and their notes"""
        participants: dict[int, ChatTurn] = {}
        for turn in turns:
            if turn.is_self:
                continue
            participants[turn.author_id] = turn

        if not participants:
            return ""

        lines: list[str] = []
        has_any_notes = False
        for author_id, turn in participants.items():
            handle = f" (@{turn.author_username})" if turn.author_username else ""
            marker = (
                " [latest message]"
                if latest_sender_id is not None and author_id == latest_sender_id
                else ""
            )
            entry = self.lookup(author_id)
            extra_label = (
                f" (aka {entry.label})"
                if entry and entry.label and entry.label.lower() != turn.author_name.lower()
                else ""
            )
            lines.append(f"- {turn.author_name}{handle}{extra_label}{marker}")
            if entry and entry.notes:
                has_any_notes = True
                for note in entry.notes:
                    lines.append(f"  - {note}")

        header = (
            "Participants in this group DM:"
            if channel_kind == "group_dm"
            else "You are replying to:"
        )
        result = header + "\n" + "\n".join(lines)
        if has_any_notes:
            result += "\nKeep each note matched strictly to the right person."
        return result
