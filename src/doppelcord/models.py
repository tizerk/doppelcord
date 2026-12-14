"""Core domain models decoupled from Discord and HTTP transports."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

ChannelKind = Literal["dm", "group_dm"]
DraftStatus = Literal["pending", "sent", "discarded"]


@dataclass(slots=True, frozen=True)
class ImageInput:
    """Encoded image attachment passed to a vision-capable local LLM."""

    filename: str
    mime_type: str
    data_url: str


@dataclass(slots=True, frozen=True)
class ChatTurn:
    """Single message in recent conversation context."""

    author_id: int
    author_name: str
    content: str
    is_self: bool
    timestamp: datetime
    author_username: str = ""
    images: tuple[ImageInput, ...] = ()


@dataclass(slots=True, frozen=True)
class IncomingEvent:
    """Normalized incoming message event emitted by the Discord adapter."""

    channel_id: int
    channel_label: str
    channel_kind: ChannelKind
    message_id: int
    author_id: int
    author_name: str
    content: str


@dataclass(slots=True)
class DraftItem:
    """Draft reply awaiting human approval in the terminal queue."""

    draft_id: int
    channel_id: int
    channel_label: str
    channel_kind: ChannelKind
    trigger_message_id: int
    sender_name: str
    incoming_text: str
    context_turns: list[ChatTurn]
    draft_text: str
    model: str
    sender_id: int = 0
    image_count: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    stale: bool = False
    status: DraftStatus = "pending"
