import asyncio

from doppelcord.models import IncomingEvent
from doppelcord.queue import DraftQueue


def _ev(channel_id: int, msg_id: int) -> IncomingEvent:
    return IncomingEvent(
        channel_id=channel_id,
        channel_label=f"ch-{channel_id}",
        channel_kind="dm",
        message_id=msg_id,
        author_id=200,
        author_name="Alex",
        content="hi",
    )


async def test_queue_marks_pending_and_active_drafts_stale() -> None:
    q = DraftQueue()
    stop = asyncio.Event()

    d1 = q.enqueue(
        event=_ev(1, 10), incoming_text="a", context_turns=[], draft_text="r1", model="m"
    )
    d2 = q.enqueue(
        event=_ev(2, 20), incoming_text="b", context_turns=[], draft_text="r2", model="m"
    )
    assert d1.stale is False
    assert d2.stale is False

    # Pop d1 as active; a new draft on channel 1 must mark active d1 stale.
    active = await q.get_next(stop)
    assert active is d1
    d3 = q.enqueue(
        event=_ev(1, 11), incoming_text="c", context_turns=[], draft_text="r3", model="m"
    )
    assert d1.stale is True
    assert d2.stale is False
    assert d3.stale is False

    q.finish_active()
    q.mark_channel_stale(2)
    assert d2.stale is True
    assert d3.stale is False


async def test_queue_get_next_respects_stop_event() -> None:
    q = DraftQueue()
    stop = asyncio.Event()
    stop.set()
    assert await q.get_next(stop) is None
