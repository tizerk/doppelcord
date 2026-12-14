from doppelcord.filters import format_message_content, should_handle_message

SELF_ID = 100
FRIEND_ID = 200
OTHER_ID = 300
DM_ID = 1000
GROUP_ID = 2000


def test_format_message_content() -> None:
    assert format_message_content("  hello  ") == "hello"
    assert format_message_content("", ["pic.png"]) == "[attachment: pic.png]"
    assert format_message_content("look", ["a.png", "b.pdf"]) == (
        "look\n[attachment: a.png]\n[attachment: b.pdf]"
    )


def test_empty_allowlist_is_fail_closed() -> None:
    assert not should_handle_message(
        channel_id=DM_ID,
        channel_kind="dm",
        author_id=FRIEND_ID,
        self_user_id=SELF_ID,
        allowed_channel_ids=frozenset(),
        ignored_user_ids=frozenset(),
        normalized_content="hi",
    )


def test_allows_configured_dm_and_group_dm() -> None:
    allowed = frozenset({DM_ID, GROUP_ID})
    assert should_handle_message(
        channel_id=DM_ID,
        channel_kind="dm",
        author_id=FRIEND_ID,
        self_user_id=SELF_ID,
        allowed_channel_ids=allowed,
        ignored_user_ids=frozenset(),
        normalized_content="yo",
    )
    assert should_handle_message(
        channel_id=GROUP_ID,
        channel_kind="group_dm",
        author_id=FRIEND_ID,
        self_user_id=SELF_ID,
        allowed_channel_ids=allowed,
        ignored_user_ids=frozenset(),
        normalized_content="yo group",
    )


def test_rejects_non_dm_self_ignored_unlisted_and_empty() -> None:
    allowed = frozenset({DM_ID, GROUP_ID})
    base = dict(
        channel_id=GROUP_ID,
        channel_kind="group_dm",
        author_id=FRIEND_ID,
        self_user_id=SELF_ID,
        allowed_channel_ids=allowed,
        ignored_user_ids=frozenset({OTHER_ID}),
        normalized_content="hey",
    )
    assert not should_handle_message(**{**base, "channel_kind": None})
    assert not should_handle_message(**{**base, "author_id": SELF_ID})
    assert not should_handle_message(**{**base, "author_id": OTHER_ID})
    assert not should_handle_message(**{**base, "normalized_content": "   "})
    assert not should_handle_message(**{**base, "channel_id": 9999})
