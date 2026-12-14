"""CLI entrypoint wiring Settings, llama.app, discord.py-self, and the terminal UI."""

from __future__ import annotations

import asyncio
import logging
import sys

from rich.console import Console

from doppelcord.config import Settings
from doppelcord.discord_adapter import DoppelcordClient
from doppelcord.llm import LlamaClient, LlamaError
from doppelcord.queue import DraftQueue
from doppelcord.ui import render_auto_sent, run_approval_loop


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Keep HTTPX / discord gateway chatter quiet so the terminal approval UI stays readable.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("discord").setLevel(logging.WARNING)


async def run_app(settings: Settings) -> int:
    console = Console()
    token = settings.discord_token.strip()
    if not token:
        console.print(
            "[bold red]DISCORD_TOKEN is not set.[/bold red] "
            "Copy .env.example to .env and configure DISCORD_TOKEN and ALLOWED_CHANNEL_IDS."
        )
        return 1

    if not settings.allowed_channel_ids:
        console.print(
            "[bold yellow]Warning:[/bold yellow] ALLOWED_CHANNEL_IDS is empty. "
            "No channels will be monitored until you configure one or more DM / Group DM IDs."
        )

    system_prompt = settings.load_system_prompt()
    draft_queue = DraftQueue()
    stop_event = asyncio.Event()

    async with LlamaClient(
        base_url=settings.normalized_llama_base_url,
        model=settings.llama_model,
        temperature=settings.llama_temperature,
        max_tokens=settings.llama_max_tokens,
        timeout_seconds=settings.llama_timeout_seconds,
        enable_thinking=settings.llama_enable_thinking,
    ) as llm_client:
        try:
            active_model, available = await llm_client.health_check()
            console.print(
                f"[green]llama.app ready:[/green] {active_model} "
                f"({len(available)} model(s) at {settings.normalized_llama_base_url})"
            )
        except LlamaError as exc:
            console.print(f"[bold yellow]llama.app check warning:[/bold yellow] {exc}")

        on_auto_sent = None
        if settings.auto_send:
            mode = "threaded replies" if settings.auto_send_reply else "messages"
            console.print(
                f"[bold green]AUTO_SEND=true[/bold green] — generating and sending {mode} "
                "automatically. Press Ctrl+C to stop."
            )

            def on_auto_sent(draft, chunks):
                render_auto_sent(
                    console,
                    draft,
                    chunks,
                    reply_threaded=settings.auto_send_reply,
                )

        client = DoppelcordClient(
            settings=settings,
            system_prompt=system_prompt,
            llm_client=llm_client,
            draft_queue=draft_queue,
            on_auto_sent=on_auto_sent,
        )

        discord_task = asyncio.create_task(client.start(token), name="discord-client")
        stop_task = asyncio.create_task(stop_event.wait(), name="stop-waiter")
        tasks = [discord_task, stop_task]

        if not settings.auto_send:
            ui_task = asyncio.create_task(
                run_approval_loop(
                    console=console,
                    client=client,
                    draft_queue=draft_queue,
                    stop_event=stop_event,
                ),
                name="approval-ui",
            )
            tasks.append(ui_task)

        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if discord_task in done and discord_task.exception() is not None:
                exc = discord_task.exception()
                console.print(f"[bold red]Discord client stopped with error:[/bold red] {exc}")
                return 1
            return 0
        finally:
            stop_event.set()
            if not client.is_closed():
                await client.close()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def cli() -> None:
    _configure_logging()
    settings = Settings()
    # SelectorEventLoop avoids Proactor WinError 10054 teardowns and satisfies curl_cffi directly.
    loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    try:
        exit_code = asyncio.run(run_app(settings), loop_factory=loop_factory)
    except KeyboardInterrupt:
        exit_code = 0
    sys.exit(exit_code)
