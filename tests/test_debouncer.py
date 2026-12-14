import asyncio

from doppelcord.debouncer import MessageDebouncer
from doppelcord.models import IncomingEvent


def _event(channel_id: int, msg_id: int, content: str, kind: str = "dm") -> IncomingEvent:
    return IncomingEvent(
        channel_id=channel_id,
        channel_label="Test",
        channel_kind=kind,  # type: ignore[arg-type]
        message_id=msg_id,
        author_id=200,
        author_name="Alex",
        content=content,
    )


async def test_debouncer_coalesces_burst() -> None:
    flushed: list[tuple[IncomingEvent, str]] = []

    async def on_flush(latest: IncomingEvent, combined: str) -> None:
        flushed.append((latest, combined))

    debouncer = MessageDebouncer(delay_seconds=0.05, on_flush=on_flush)
    debouncer.push(_event(10, 1, "hey"))
    await asyncio.sleep(0.01)
    debouncer.push(_event(10, 2, "are you free"))
    await asyncio.sleep(0.01)
    debouncer.push(_event(10, 3, "tonight?"))

    await asyncio.sleep(0.12)
    assert len(flushed) == 1
    assert flushed[0][0].message_id == 3
    assert flushed[0][1] == "hey\nare you free\ntonight?"


async def test_debouncer_isolates_channels_and_prefixes_group_dm() -> None:
    flushed: dict[int, str] = {}

    async def on_flush(latest: IncomingEvent, combined: str) -> None:
        flushed[latest.channel_id] = combined

    debouncer = MessageDebouncer(delay_seconds=0.03, on_flush=on_flush)
    debouncer.push(_event(1, 10, "dm text", kind="dm"))
    debouncer.push(_event(2, 20, "group text", kind="group_dm"))

    await asyncio.sleep(0.1)
    assert flushed == {1: "dm text", 2: "Alex: group text"}


async def test_debouncer_cancel_all() -> None:
    flushed: list[str] = []

    async def on_flush(latest: IncomingEvent, combined: str) -> None:
        flushed.append(combined)

    debouncer = MessageDebouncer(delay_seconds=0.2, on_flush=on_flush)
    debouncer.push(_event(1, 1, "should not flush"))
    await debouncer.cancel_all()
    await asyncio.sleep(0.25)
    assert flushed == []
