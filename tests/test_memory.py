import json
from datetime import UTC, datetime
from pathlib import Path

from doppelcord.memory import MemoryBank
from doppelcord.models import ChatTurn


def _turn(
    author_id: int,
    display_name: str,
    text: str,
    *,
    username: str = "",
    is_self: bool = False,
) -> ChatTurn:
    return ChatTurn(
        author_id=author_id,
        author_name=display_name,
        author_username=username,
        content=text,
        is_self=is_self,
        timestamp=datetime.now(UTC),
    )


def test_memory_bank_matches_user_id_and_formats_context(tmp_path: Path) -> None:
    mem_path = tmp_path / "memories.json"
    mem_path.write_text(
        json.dumps(
            {
                "_comment": "ignored",
                "200": {
                    "name": "Sammy",
                    "notes": ["always late", "blames lag"],
                },
                "300": ["pineapple pizza fan"],
                "400": "single string note",
                "@ignored_handle": ["should not load"],
            }
        ),
        encoding="utf-8",
    )

    bank = MemoryBank(mem_path)
    assert bank.lookup(200) is not None
    assert bank.lookup(999) is None

    turns = [
        _turn(1, "Me", "yo", username="me", is_self=True),
        _turn(200, "xXSamXx", "on my way", username="sam_real"),
        _turn(300, "Maya", "order pizza?", username="maya_handle"),
        _turn(400, "Dave", "hi", username="dave99"),
    ]
    ctx = bank.format_participant_context(
        turns=turns,
        channel_kind="group_dm",
        latest_sender_id=200,
    )
    assert "Participants in this group DM:" in ctx
    assert "- xXSamXx (@sam_real) (aka Sammy) [latest message]" in ctx
    assert "  - always late" in ctx
    assert "  - blames lag" in ctx
    assert "- Maya (@maya_handle)" in ctx
    assert "  - pineapple pizza fan" in ctx
    assert "- Dave (@dave99)" in ctx
    assert "  - single string note" in ctx
    assert "should not load" not in ctx
    assert "Me (@me)" not in ctx


def test_memory_bank_missing_and_invalid_and_dm_header(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    bank = MemoryBank(missing)
    turns = [_turn(200, "Sam", "hey", username="sam_real")]
    dm_ctx = bank.format_participant_context(turns=turns, channel_kind="dm", latest_sender_id=200)
    assert dm_ctx == "You are replying to:\n- Sam (@sam_real) [latest message]"

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    bad_bank = MemoryBank(bad)
    assert bad_bank.lookup(200) is None
