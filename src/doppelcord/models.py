"""Core domain models decoupled from Discord and HTTP transports."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

ChannelKind = Literal["dm", "group_dm"]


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


@dataclass(slots=True, frozen=True)
class SentReply:
    """Details of a generated response delivered to Discord."""

    channel_label: str
    channel_kind: ChannelKind
    sender_name: str
    incoming_text: str
    chunks: list[str]
    model: str
    image_count: int = 0
    reply_threaded: bool = False
