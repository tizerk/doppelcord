"""discord.py-self adapter scoped strictly to configured private DMs and Group DMs."""

from __future__ import annotations

import base64
import logging
from collections import deque
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import Any

import discord

from doppelcord.config import Settings
from doppelcord.debouncer import MessageDebouncer
from doppelcord.filters import format_message_content, should_handle_message
from doppelcord.llm import LlamaClient, LlamaError
from doppelcord.memory import MemoryBank
from doppelcord.models import ChannelKind, ChatTurn, DraftItem, ImageInput, IncomingEvent
from doppelcord.queue import DraftQueue

logger = logging.getLogger(__name__)

DISCORD_MAX_MESSAGE_LEN = 2000
SUPPORTED_IMAGE_MIME_TYPES = frozenset(
    {"image/png", "image/jpeg", "image/webp", "image/gif"}
)
_EXTENSION_TO_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def resolve_image_mime_type(content_type: str | None, filename: str) -> str | None:
    """Return a supported image MIME type, or None for non-image / unsupported files."""
    if content_type:
        mime = content_type.split(";", 1)[0].strip().lower()
        if mime == "image/jpg":
            mime = "image/jpeg"
        if mime in SUPPORTED_IMAGE_MIME_TYPES:
            return mime
        return None

    ext = PurePosixPath(filename.split("?", 1)[0]).suffix.lower()
    return _EXTENSION_TO_MIME.get(ext)


def encode_image_data_url(raw_bytes: bytes, mime_type: str) -> str:
    """Encode raw image bytes as an inline base64 data URL."""
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def split_for_discord(text: str, limit: int = DISCORD_MAX_MESSAGE_LEN) -> list[str]:
    """Split text into chunks no longer than `limit` characters."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= limit:
        return [cleaned]

    chunks: list[str] = []
    remaining = cleaned
    while len(remaining) > limit:
        split_at = remaining.rfind("\n", 0, limit + 1)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, limit + 1)
        if split_at <= 0:
            split_at = limit
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


def classify_channel(channel: Any) -> tuple[ChannelKind | None, str]:
    """Return `(kind, label)` for DM / Group DM channels, or `(None, '')`."""
    if isinstance(channel, discord.DMChannel):
        recipient = channel.recipient
        label = recipient.display_name if recipient is not None else f"DM {channel.id}"
        return "dm", label
    if isinstance(channel, discord.GroupChannel):
        if channel.name:
            label = channel.name
        elif channel.recipients:
            label = ", ".join(user.display_name for user in channel.recipients[:4])
            if len(channel.recipients) > 4:
                label += f" +{len(channel.recipients) - 4}"
        else:
            label = f"Group DM {channel.id}"
        return "group_dm", label
    return None, ""


class DoppelcordClient(discord.Client):
    """Listens on configured DMs / Group DMs and queues local LLM reply drafts."""

    def __init__(
        self,
        *,
        settings: Settings,
        system_prompt: str,
        llm_client: LlamaClient,
        draft_queue: DraftQueue,
        on_auto_sent: Callable[[DraftItem, list[str]], None] | None = None,
    ) -> None:
        super().__init__()
        self._settings = settings
        self._system_prompt = system_prompt
        self._llm = llm_client
        self._queue = draft_queue
        self._memory = MemoryBank(settings.memory_file)
        self._on_auto_sent = on_auto_sent
        self._channel_versions: dict[int, int] = {}
        self._sent_message_ids: deque[int] = deque(maxlen=100)
        self._debouncer = MessageDebouncer(
            delay_seconds=settings.debounce_seconds,
            on_flush=self._handle_burst_flush,
        )

    async def _resolve_channel(self, channel_id: int) -> Any:
        channel = self.get_channel(channel_id)
        if channel is None:
            channel = await self.fetch_channel(channel_id)
        return channel

    async def on_ready(self) -> None:
        assert self.user is not None
        logger.info("Logged in to Discord as %s (ID: %s)", self.user, self.user.id)

        allowed = self._settings.allowed_channel_ids
        if not allowed:
            logger.warning("ALLOWED_CHANNEL_IDS is empty; no channels will be monitored.")
            return

        for channel_id in sorted(allowed):
            try:
                channel = await self._resolve_channel(channel_id)
            except discord.HTTPException as exc:
                logger.warning("Could not fetch allowed channel %s: %s", channel_id, exc)
                continue

            kind, label = classify_channel(channel)
            if kind == "dm":
                logger.info("Monitoring DM %s (%s)", channel_id, label)
            elif kind == "group_dm":
                logger.info("Monitoring Group DM %s (%s)", channel_id, label)
            else:
                logger.warning(
                    "Ignoring non-DM channel %s (%s)", channel_id, type(channel).__name__
                )

    async def on_message(self, message: discord.Message) -> None:
        if self.user is None:
            return

        if message.id in self._sent_message_ids:
            return

        allowed = self._settings.allowed_channel_ids
        # If you manually reply in an allowlisted channel, flag queued drafts as stale.
        if message.channel.id in allowed and message.author.id == self.user.id:
            self._channel_versions[message.channel.id] = (
                self._channel_versions.get(message.channel.id, 0) + 1
            )
            self._queue.mark_channel_stale(message.channel.id)
            return

        kind, label = classify_channel(message.channel)
        normalized = format_message_content(
            message.content or "",
            [att.filename for att in message.attachments],
        )
        if not should_handle_message(
            channel_id=message.channel.id,
            channel_kind=kind,
            author_id=message.author.id,
            self_user_id=self.user.id,
            allowed_channel_ids=allowed,
            ignored_user_ids=self._settings.ignored_user_ids,
            normalized_content=normalized,
        ):
            return

        assert kind is not None
        self._channel_versions[message.channel.id] = (
            self._channel_versions.get(message.channel.id, 0) + 1
        )
        self._queue.mark_channel_stale(message.channel.id)
        event = IncomingEvent(
            channel_id=message.channel.id,
            channel_label=label,
            channel_kind=kind,
            message_id=message.id,
            author_id=message.author.id,
            author_name=message.author.display_name,
            content=normalized,
        )
        self._debouncer.push(event)

    async def _fetch_context_turns(self, channel_id: int) -> list[ChatTurn]:
        assert self.user is not None
        channel = await self._resolve_channel(channel_id)

        messages = [
            msg async for msg in channel.history(limit=self._settings.context_message_limit)
        ]
        messages.reverse()

        turns: list[ChatTurn] = []
        candidates: list[tuple[int, Any, str]] = []
        for msg in messages:
            is_self = msg.author.id == self.user.id
            text = format_message_content(
                msg.content or "",
                [att.filename for att in msg.attachments],
            )
            if not text:
                continue
            turn_index = len(turns)
            turns.append(
                ChatTurn(
                    author_id=msg.author.id,
                    author_name=msg.author.display_name,
                    content=text,
                    is_self=is_self,
                    timestamp=msg.created_at,
                    author_username=getattr(msg.author, "name", "") or "",
                )
            )
            if is_self or not self._settings.llama_enable_vision:
                continue
            for att in msg.attachments:
                mime = resolve_image_mime_type(att.content_type, att.filename)
                if mime is None:
                    continue
                if att.size > self._settings.max_image_bytes:
                    logger.warning(
                        "Skipping image %s (%d bytes exceeds MAX_IMAGE_BYTES=%d)",
                        att.filename,
                        att.size,
                        self._settings.max_image_bytes,
                    )
                    continue
                candidates.append((turn_index, att, mime))

        max_images = self._settings.max_images_per_request
        if max_images > 0 and candidates:
            selected = candidates[-max_images:]
            images_by_turn: dict[int, list[ImageInput]] = {}
            for turn_index, att, mime in selected:
                try:
                    raw = await att.read()
                except (discord.HTTPException, OSError) as exc:
                    logger.warning("Failed to download image %s: %s", att.filename, exc)
                    continue
                if len(raw) > self._settings.max_image_bytes:
                    logger.warning(
                        "Skipping downloaded image %s (%d bytes exceeds MAX_IMAGE_BYTES=%d)",
                        att.filename,
                        len(raw),
                        self._settings.max_image_bytes,
                    )
                    continue
                images_by_turn.setdefault(turn_index, []).append(
                    ImageInput(
                        filename=att.filename,
                        mime_type=mime,
                        data_url=encode_image_data_url(raw, mime),
                    )
                )

            for turn_index, imgs in images_by_turn.items():
                old = turns[turn_index]
                turns[turn_index] = ChatTurn(
                    author_id=old.author_id,
                    author_name=old.author_name,
                    content=old.content,
                    is_self=old.is_self,
                    timestamp=old.timestamp,
                    author_username=old.author_username,
                    images=tuple(imgs),
                )

        return turns

    async def _generate_for_channel(
        self,
        *,
        channel_id: int,
        channel_kind: ChannelKind,
        latest_sender_id: int | None,
        guidance: str | None = None,
    ) -> tuple[list[ChatTurn], str, str]:
        turns = await self._fetch_context_turns(channel_id)
        participant_context = self._memory.format_participant_context(
            turns=turns,
            channel_kind=channel_kind,
            latest_sender_id=latest_sender_id,
        )
        draft_text, model_id = await self._llm.generate_draft(
            system_prompt=self._system_prompt,
            turns=turns,
            channel_kind=channel_kind,
            participant_context=participant_context,
            guidance=guidance,
        )
        return turns, draft_text, model_id

    async def _handle_burst_flush(self, latest: IncomingEvent, combined_text: str) -> None:
        version = self._channel_versions.get(latest.channel_id, 0)
        try:
            turns, draft_text, model_id = await self._generate_for_channel(
                channel_id=latest.channel_id,
                channel_kind=latest.channel_kind,
                latest_sender_id=latest.author_id,
            )
        except (discord.HTTPException, LlamaError) as exc:
            logger.error(
                "Failed to draft reply for %s (%s): %s",
                latest.channel_label,
                latest.channel_id,
                exc,
            )
            return
        except Exception:
            logger.exception(
                "Unexpected error drafting reply for %s (%s)",
                latest.channel_label,
                latest.channel_id,
            )
            return

        image_count = sum(len(turn.images) for turn in turns)
        if not self._settings.auto_send:
            self._queue.enqueue(
                event=latest,
                incoming_text=combined_text,
                context_turns=turns,
                draft_text=draft_text,
                model=model_id,
                image_count=image_count,
            )
            return

        if self._channel_versions.get(latest.channel_id, 0) != version:
            logger.info(
                "Skipping auto-send for %s (%s): newer message arrived during generation",
                latest.channel_label,
                latest.channel_id,
            )
            return

        draft = DraftItem(
            draft_id=0,
            channel_id=latest.channel_id,
            channel_label=latest.channel_label,
            channel_kind=latest.channel_kind,
            trigger_message_id=latest.message_id,
            sender_id=latest.author_id,
            sender_name=latest.author_name,
            incoming_text=combined_text,
            context_turns=turns,
            draft_text=draft_text,
            model=model_id,
            image_count=image_count,
        )
        try:
            chunks = await self.send_draft(
                draft, reply_threaded=self._settings.auto_send_reply
            )
        except (ValueError, discord.HTTPException) as exc:
            logger.error(
                "Auto-send failed for %s (%s): %s",
                latest.channel_label,
                latest.channel_id,
                exc,
            )
            return

        draft.status = "sent"
        if self._on_auto_sent is not None:
            self._on_auto_sent(draft, chunks)
        else:
            logger.info("Auto-sent %d chunk(s) to %s", len(chunks), draft.channel_label)

    async def regenerate_draft(self, draft: DraftItem, guidance: str | None = None) -> DraftItem:
        """Refresh conversation context and generate a replacement draft text."""
        turns, draft_text, model_id = await self._generate_for_channel(
            channel_id=draft.channel_id,
            channel_kind=draft.channel_kind,
            latest_sender_id=draft.sender_id or None,
            guidance=guidance,
        )
        draft.context_turns = turns
        draft.draft_text = draft_text
        draft.model = model_id
        draft.image_count = sum(len(turn.images) for turn in turns)
        draft.stale = False
        return draft

    async def send_draft(self, draft: DraftItem, *, reply_threaded: bool) -> list[str]:
        """Deliver a draft reply to Discord, splitting only if it exceeds 2,000 characters."""
        chunks = split_for_discord(draft.draft_text, limit=DISCORD_MAX_MESSAGE_LEN)
        if not chunks:
            raise ValueError("Cannot send an empty draft.")

        channel = await self._resolve_channel(draft.channel_id)

        first, *rest = chunks
        if reply_threaded:
            target = await channel.fetch_message(draft.trigger_message_id)
            sent = await target.reply(first, mention_author=False)
        else:
            sent = await channel.send(first)
        if sent is not None and hasattr(sent, "id"):
            self._sent_message_ids.append(sent.id)

        for chunk in rest:
            follow = await channel.send(chunk)
            if follow is not None and hasattr(follow, "id"):
                self._sent_message_ids.append(follow.id)

        return chunks

    async def close(self) -> None:
        await self._debouncer.cancel_all()
        await super().close()
