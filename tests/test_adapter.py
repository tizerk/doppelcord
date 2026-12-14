from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import discord

from doppelcord.config import Settings
from doppelcord.discord_adapter import (
    DoppelcordClient,
    encode_image_data_url,
    resolve_image_mime_type,
    split_for_discord,
)
from doppelcord.llm import LlamaClient
from doppelcord.models import ChatTurn, DraftItem, IncomingEvent
from doppelcord.queue import DraftQueue


def _draft(text: str = "sounds good") -> DraftItem:
    return DraftItem(
        draft_id=1,
        channel_id=12345,
        channel_label="Alex",
        channel_kind="dm",
        trigger_message_id=999,
        sender_name="Alex",
        incoming_text="u free?",
        context_turns=[],
        draft_text=text,
        model="ggml-org/gemma-4-E4B-it-GGUF:Q8_0",
    )


def test_split_for_discord() -> None:
    assert split_for_discord("") == []
    assert split_for_discord("hello", limit=10) == ["hello"]
    parts = split_for_discord("one two three four five", limit=9)
    assert all(len(p) <= 9 for p in parts)
    assert " ".join(parts) == "one two three four five"


async def test_send_draft_routes_plain_and_threaded_reply() -> None:
    settings = Settings(_env_file=None)
    llm = LlamaClient(base_url="http://localhost:9931/v1")
    client = DoppelcordClient(
        settings=settings,
        system_prompt="sys",
        llm_client=llm,
        draft_queue=DraftQueue(),
    )

    fake_message = MagicMock()
    fake_message.reply = AsyncMock(return_value=MagicMock(id=5001))
    fake_channel = MagicMock()
    fake_channel.send = AsyncMock(return_value=MagicMock(id=5002))
    fake_channel.fetch_message = AsyncMock(return_value=fake_message)
    client.get_channel = MagicMock(return_value=fake_channel)

    try:
        await client.send_draft(_draft("first reply"), reply_threaded=False)
        fake_channel.send.assert_awaited_once_with("first reply")

        await client.send_draft(_draft("threaded"), reply_threaded=True)
        fake_channel.fetch_message.assert_awaited_once_with(999)
        fake_message.reply.assert_awaited_once_with("threaded", mention_author=False)
        assert 5002 in client._sent_message_ids
        assert 5001 in client._sent_message_ids
    finally:
        await llm.aclose()


async def test_auto_send_delivers_without_enqueueing() -> None:
    settings = Settings(
        _env_file=None,
        auto_send=True,
        auto_send_reply=True,
    )
    llm = MagicMock(spec=LlamaClient)
    llm.generate_draft = AsyncMock(return_value=("auto reply", "gemma-4"))
    queue = DraftQueue()
    sent_events: list[tuple[DraftItem, list[str]]] = []
    client = DoppelcordClient(
        settings=settings,
        system_prompt="sys",
        llm_client=llm,
        draft_queue=queue,
        on_auto_sent=lambda d, c: sent_events.append((d, c)),
    )
    client._fetch_context_turns = AsyncMock(
        return_value=[ChatTurn(2, "Sam", "hey", False, datetime.now(UTC))]
    )
    client.send_draft = AsyncMock(return_value=["auto reply"])

    event = IncomingEvent(12345, "Sam", "dm", 999, 2, "Sam", "hey")
    await client._handle_burst_flush(event, "hey")
    assert len(queue) == 0
    client.send_draft.assert_awaited_once()
    assert client.send_draft.call_args.kwargs == {"reply_threaded": True}
    assert len(sent_events) == 1


async def test_auto_send_skips_when_newer_message_arrives_during_generation() -> None:
    settings = Settings(
        _env_file=None,
        auto_send=True,
    )
    llm = MagicMock(spec=LlamaClient)
    queue = DraftQueue()
    client = DoppelcordClient(
        settings=settings,
        system_prompt="sys",
        llm_client=llm,
        draft_queue=queue,
    )
    client._fetch_context_turns = AsyncMock(return_value=[])
    client.send_draft = AsyncMock(return_value=["stale"])

    async def slow_generate(**_kwargs):
        # Simulate a newer message arriving in the same channel mid-generation.
        client._channel_versions[12345] = client._channel_versions.get(12345, 0) + 1
        return ("stale reply", "gemma-4")

    llm.generate_draft = AsyncMock(side_effect=slow_generate)
    event = IncomingEvent(12345, "Sam", "dm", 999, 2, "Sam", "hey")
    await client._handle_burst_flush(event, "hey")
    client.send_draft.assert_not_awaited()
    assert len(queue) == 0


async def test_on_message_ignores_echo_of_own_sent_message() -> None:
    settings = Settings(_env_file=None, allowed_channel_ids_raw="12345", auto_send=True)
    llm = LlamaClient(base_url="http://localhost:9931/v1")
    queue = DraftQueue()
    client = DoppelcordClient(
        settings=settings,
        system_prompt="sys",
        llm_client=llm,
        draft_queue=queue,
    )
    fake_user = MagicMock()
    fake_user.id = 1
    client._connection.user = fake_user
    client._sent_message_ids.append(777)

    msg = MagicMock()
    msg.id = 777
    msg.channel.id = 12345
    msg.author.id = 1

    try:
        await client.on_message(msg)
        assert client._channel_versions == {}
    finally:
        await llm.aclose()


def test_resolve_image_mime_type_and_encode() -> None:
    assert resolve_image_mime_type("image/png; charset=utf-8", "pic") == "image/png"
    assert resolve_image_mime_type("image/jpg", "pic") == "image/jpeg"
    assert resolve_image_mime_type(None, "photo.WEBP?size=large") == "image/webp"
    assert resolve_image_mime_type("application/pdf", "doc.pdf") is None
    assert resolve_image_mime_type("video/mp4", "clip.mp4") is None
    assert encode_image_data_url(b"abc", "image/png") == "data:image/png;base64,YWJj"


def _fake_att(filename: str, content_type: str | None, data: bytes, size: int | None = None):
    att = MagicMock()
    att.filename = filename
    att.content_type = content_type
    att.size = len(data) if size is None else size
    att.read = AsyncMock(return_value=data)
    return att


def _fake_msg(author_id: int, name: str, content: str, attachments: list[MagicMock]):
    msg = MagicMock()
    msg.author.id = author_id
    msg.author.display_name = name
    msg.content = content
    msg.attachments = attachments
    msg.created_at = datetime.now(UTC)
    return msg


async def test_fetch_context_turns_selects_latest_user_images_and_skips_errors() -> None:
    settings = Settings(
        _env_file=None,
        llama_enable_vision=True,
        max_images_per_request=2,
        max_image_bytes=100_000,
    )
    llm = LlamaClient(base_url="http://localhost:9931/v1")
    client = DoppelcordClient(
        settings=settings,
        system_prompt="sys",
        llm_client=llm,
        draft_queue=DraftQueue(),
    )
    fake_user = MagicMock()
    fake_user.id = 1
    client._connection.user = fake_user

    old_img = _fake_att("old.png", "image/png", b"old")
    self_img = _fake_att("mine.png", "image/png", b"mine")
    big_img = _fake_att("big.png", "image/png", b"big", size=200_000)
    broken_img = _fake_att("broken.png", "image/png", b"x")
    broken_img.read = AsyncMock(side_effect=discord.HTTPException(MagicMock(status=404), "gone"))
    latest_img = _fake_att("new.jpg", "image/jpeg", b"new")

    # Discord history() yields newest-first.
    history_items = [
        _fake_msg(2, "Sam", "latest", [latest_img]),
        _fake_msg(2, "Sam", "broken", [broken_img]),
        _fake_msg(2, "Sam", "too big", [big_img]),
        _fake_msg(1, "Me", "my pic", [self_img]),
        _fake_msg(2, "Sam", "older", [old_img]),
    ]

    async def fake_history(limit: int):
        for item in history_items[:limit]:
            yield item

    fake_channel = MagicMock()
    fake_channel.history = fake_history
    client.get_channel = MagicMock(return_value=fake_channel)

    try:
        turns = await client._fetch_context_turns(12345)
        old_img.read.assert_not_awaited()
        self_img.read.assert_not_awaited()
        big_img.read.assert_not_awaited()
        broken_img.read.assert_awaited_once()
        latest_img.read.assert_awaited_once()

        all_images = [img for turn in turns for img in turn.images]
        assert len(all_images) == 1
        assert all_images[0].filename == "new.jpg"
        assert all_images[0].data_url == encode_image_data_url(b"new", "image/jpeg")
    finally:
        await llm.aclose()
