"""Pure message filtering and normalization helpers."""

from __future__ import annotations

from collections.abc import Iterable

from doppelcord.models import ChannelKind


def format_message_content(content: str, attachment_names: Iterable[str] = ()) -> str:
    """Combine message text and attachment placeholders cleanly."""
    parts: list[str] = []
    cleaned = content.strip()
    if cleaned:
        parts.append(cleaned)
    for name in attachment_names:
        if name:
            parts.append(f"[attachment: {name}]")
    return "\n".join(parts)


def should_handle_message(
    *,
    channel_id: int,
    channel_kind: ChannelKind | None,
    author_id: int,
    self_user_id: int,
    allowed_channel_ids: frozenset[int],
    ignored_user_ids: frozenset[int],
    normalized_content: str,
) -> bool:
    """Return True only for eligible messages inside configured DM / Group DM channels.

    Fail-closed: if `allowed_channel_ids` is empty, nothing is processed.
    """
    if not allowed_channel_ids or channel_id not in allowed_channel_ids:
        return False
    if author_id == self_user_id:
        return False
    if author_id in ignored_user_ids:
        return False
    if not normalized_content.strip():
        return False
    return channel_kind in {"dm", "group_dm"}
