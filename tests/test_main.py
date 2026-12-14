import asyncio
from unittest.mock import MagicMock

import pytest

from doppelcord import main as main_mod


def test_cli_uses_selector_event_loop_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(coro, *, loop_factory=None):
        coro.close()
        captured["loop_factory"] = loop_factory
        return 0

    monkeypatch.setattr(main_mod.sys, "platform", "win32")
    monkeypatch.setattr(main_mod, "Settings", MagicMock())
    monkeypatch.setattr(main_mod.asyncio, "run", fake_run)

    with pytest.raises(SystemExit) as exc_info:
        main_mod.cli()

    assert exc_info.value.code == 0
    assert captured["loop_factory"] is asyncio.SelectorEventLoop
