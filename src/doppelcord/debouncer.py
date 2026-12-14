"""Per-channel async debouncer to coalesce rapid bursts of incoming DMs."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from doppelcord.models import IncomingEvent

FlushCallback = Callable[[IncomingEvent, str], Awaitable[None]]


@dataclass(slots=True)
class _PendingBurst:
    events: list[IncomingEvent]
    task: asyncio.Task[None] | None = None


class MessageDebouncer:
    """Waits `delay_seconds` after the last message in a channel before flushing."""

    def __init__(self, delay_seconds: float, on_flush: FlushCallback) -> None:
        self._delay_seconds = delay_seconds
        self._on_flush = on_flush
        self._pending: dict[int, _PendingBurst] = {}
        self._background_tasks: set[asyncio.Task[None]] = set()

    def push(self, event: IncomingEvent) -> None:
        """Record an incoming message and reset that channel's debounce timer."""
        burst = self._pending.get(event.channel_id)
        if burst is None:
            burst = _PendingBurst(events=[event])
            self._pending[event.channel_id] = burst
        else:
            burst.events.append(event)
            if burst.task is not None and not burst.task.done():
                burst.task.cancel()

        burst.task = asyncio.create_task(self._wait_and_flush(event.channel_id))
        self._background_tasks.add(burst.task)
        burst.task.add_done_callback(self._background_tasks.discard)

    async def _wait_and_flush(self, channel_id: int) -> None:
        try:
            if self._delay_seconds > 0:
                await asyncio.sleep(self._delay_seconds)
        except asyncio.CancelledError:
            return

        burst = self._pending.pop(channel_id, None)
        if not burst or not burst.events:
            return

        latest = burst.events[-1]
        if latest.channel_kind == "group_dm":
            lines = [f"{ev.author_name}: {ev.content}" for ev in burst.events]
        else:
            lines = [ev.content for ev in burst.events]
        combined_text = "\n".join(lines)
        await self._on_flush(latest, combined_text)

    async def cancel_all(self) -> None:
        """Cancel all pending timers cleanly during shutdown."""
        tasks = list(self._background_tasks)
        self._pending.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
