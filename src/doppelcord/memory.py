"""Local JSON memory bank providing per-user context notes for drafting replies."""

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
    """Stored context notes associated with a single Discord user."""

    notes: tuple[str, ...]
    label: str = ""


def _normalize_handle(value: str) -> str:
    return value.strip().lstrip("@").lower()


def _parse_notes(raw: Any) -> MemoryEntry | None:
    if isinstance(raw, str):
        text = raw.strip()
        return MemoryEntry(notes=(text,)) if text else None

    if isinstance(raw, list):
        notes = tuple(str(item).strip() for item in raw if str(item).strip())
        return MemoryEntry(notes=notes) if notes else None

    if isinstance(raw, dict):
        label = str(raw.get("name") or raw.get("label") or "").strip()
        raw_notes = raw.get("notes")
        if raw_notes is None:
            raw_notes = raw.get("facts")
        if isinstance(raw_notes, str):
            notes = (raw_notes.strip(),) if raw_notes.strip() else ()
        elif isinstance(raw_notes, list):
            notes = tuple(str(item).strip() for item in raw_notes if str(item).strip())
        else:
            notes = ()
        if not notes and not label:
            return None
        return MemoryEntry(notes=notes, label=label)

    return None


class MemoryBank:
    """Reads per-user notes from a local JSON file with automatic reload on change."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._last_mtime_ns: int | None = None
        self._entries: dict[str, MemoryEntry] = {}

    def _reload_if_changed(self) -> None:
        try:
            stat = self._path.stat()
        except FileNotFoundError:
            self._last_mtime_ns = None
            self._entries = {}
            return
        except OSError as exc:
            logger.warning("Could not stat memory file %s: %s", self._path, exc)
            return

        if self._last_mtime_ns == stat.st_mtime_ns:
            return

        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load memory file %s: %s", self._path, exc)
            self._last_mtime_ns = stat.st_mtime_ns
            return

        if not isinstance(payload, dict):
            logger.warning("Memory file %s must be a JSON object at top level.", self._path)
            self._last_mtime_ns = stat.st_mtime_ns
            return

        entries: dict[str, MemoryEntry] = {}
        for key, value in payload.items():
            key_str = str(key).strip()
            if not key_str or key_str.startswith("_"):
                continue
            entry = _parse_notes(value)
            if entry is not None:
                entries[_normalize_handle(key_str)] = entry

        self._entries = entries
        self._last_mtime_ns = stat.st_mtime_ns

    def lookup(
        self,
        *,
        author_id: int,
        username: str = "",
        display_name: str = "",
    ) -> MemoryEntry | None:
        """Look up memory notes by user ID first, then @username, then display name."""
        self._reload_if_changed()
        if not self._entries:
            return None

        for candidate in (str(author_id), username, display_name):
            if not candidate:
                continue
            entry = self._entries.get(_normalize_handle(candidate))
            if entry is not None:
                return entry
        return None

    def format_participant_context(
        self,
        *,
        turns: list[ChatTurn],
        channel_kind: ChannelKind,
        latest_sender_id: int | None = None,
    ) -> str:
        """Build a system-prompt section identifying non-self participants and their notes."""
        participants: dict[int, ChatTurn] = {}
        for turn in turns:
            if turn.is_self:
                continue
            # Keep the most recent turn per user so display name / username stay fresh.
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
            entry = self.lookup(
                author_id=author_id,
                username=turn.author_username,
                display_name=turn.author_name,
            )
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
