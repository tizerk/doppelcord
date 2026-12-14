from pathlib import Path

import pytest

from doppelcord.config import DEFAULT_SYSTEM_PROMPT, Settings, parse_id_set


def test_parse_id_set_valid() -> None:
    assert parse_id_set("") == frozenset()
    assert parse_id_set("  , , ") == frozenset()
    assert parse_id_set("123, 456,789") == frozenset({123, 456, 789})


def test_parse_id_set_rejects_non_numeric() -> None:
    with pytest.raises(ValueError, match="Invalid numeric Discord ID"):
        parse_id_set("123,abc")


def test_settings_load_system_prompt_precedence(tmp_path: Path) -> None:
    prompt_file = tmp_path / "persona.txt"
    prompt_file.write_text("# comment line\nKeep it casual.\n\n# another\nNo emojis.", "utf-8")

    s = Settings(_env_file=None, system_prompt_file=prompt_file, system_prompt="")
    assert s.load_system_prompt() == "Keep it casual.\n\nNo emojis."

    s_inline = Settings(
        _env_file=None,
        system_prompt_file=prompt_file,
        system_prompt="Inline override",
    )
    assert s_inline.load_system_prompt() == "Inline override"

    s_missing = Settings(
        _env_file=None,
        system_prompt_file=tmp_path / "missing.txt",
        system_prompt="",
    )
    assert s_missing.load_system_prompt() == DEFAULT_SYSTEM_PROMPT
