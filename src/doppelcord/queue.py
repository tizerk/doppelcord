"""Async FIFO queue for pending draft replies with stale-draft tracking."""

from __future__ import annotations

import asyncio
from collections import deque

from doppelcord.models import ChatTurn, DraftItem, IncomingEvent


class DraftQueue:
    """Stores drafts awaiting human review and flags superseded drafts as stale."""

    def __init__(self) -> None:
        self._next_id = 1
        self._items: deque[DraftItem] = deque()
        self._active: DraftItem | None = None
        self._available = asyncio.Event()

    def __len__(self) -> int:
        return len(self._items)

    def enqueue(
        self,
        *,
        event: IncomingEvent,
        incoming_text: str,
        context_turns: list[ChatTurn],
        draft_text: str,
        model: str,
        image_count: int = 0,
    ) -> DraftItem:
        """Mark older pending/active drafts for the same channel stale and append the new draft."""
        self.mark_channel_stale(event.channel_id)

        item = DraftItem(
            draft_id=self._next_id,
            channel_id=event.channel_id,
            channel_label=event.channel_label,
            channel_kind=event.channel_kind,
            trigger_message_id=event.message_id,
            sender_id=event.author_id,
            sender_name=event.author_name,
            incoming_text=incoming_text,
            context_turns=context_turns,
            draft_text=draft_text,
            model=model,
            image_count=image_count,
        )
        self._next_id += 1
        self._items.append(item)
        self._available.set()
        return item

    def mark_channel_stale(self, channel_id: int) -> None:
        """Flag pending and active drafts for `channel_id` as stale."""
        if (
            self._active is not None
            and self._active.channel_id == channel_id
            and self._active.status == "pending"
        ):
            self._active.stale = True
        for existing in self._items:
            if existing.channel_id == channel_id and existing.status == "pending":
                existing.stale = True

    def finish_active(self) -> None:
        """Clear the currently displayed draft after it is sent or discarded."""
        self._active = None

    async def get_next(self, stop_event: asyncio.Event) -> DraftItem | None:
        """Wait for the next pending draft, or return None if `stop_event` fires."""
        while not stop_event.is_set():
            if self._items:
                item = self._items.popleft()
                self._active = item
                if not self._items:
                    self._available.clear()
                return item

            available_task = asyncio.create_task(self._available.wait())
            stop_task = asyncio.create_task(stop_event.wait())
            done, pending = await asyncio.wait(
                {available_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

            if stop_task in done and not self._items:
                return None

        return None
