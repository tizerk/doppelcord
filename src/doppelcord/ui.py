"""Interactive terminal approval queue powered by Rich."""

from __future__ import annotations

import asyncio

import discord
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from doppelcord.discord_adapter import DISCORD_MAX_MESSAGE_LEN, DoppelcordClient
from doppelcord.llm import LlamaError
from doppelcord.models import DraftItem
from doppelcord.queue import DraftQueue


async def _prompt_line(prompt: str) -> str:
    return await asyncio.to_thread(input, prompt)


def _format_image_meta(image_count: int) -> str:
    if image_count == 1:
        return ", 1 image"
    if image_count > 1:
        return f", {image_count} images"
    return ""


def render_draft(
    console: Console,
    draft: DraftItem,
    *,
    pending_count: int,
) -> None:
    """Render a draft card with recent context and status badges."""
    kind_label = "DM" if draft.channel_kind == "dm" else "Group DM"
    header = Text()
    header.append(f"Draft #{draft.draft_id}  ", style="bold cyan")
    header.append(f"{kind_label}: {draft.channel_label}", style="bold white")
    if draft.stale:
        header.append("  [STALE - newer message in channel]", style="bold red")
    if pending_count > 0:
        header.append(f"  (+{pending_count} waiting)", style="dim")

    body = Text()
    recent = draft.context_turns[-5:]
    if recent:
        body.append("Recent context:\n", style="dim bold")
        for turn in recent:
            prefix = "You" if turn.is_self else turn.author_name
            style = "dim green" if turn.is_self else "dim"
            body.append(f"  {prefix}: {turn.content}\n", style=style)
        body.append("\n")

    body.append(f"Trigger ({draft.sender_name}):\n", style="bold magenta")
    body.append(f"  {draft.incoming_text}\n\n", style="white")
    img_meta = _format_image_meta(draft.image_count)
    body.append(
        f"Draft ({draft.model}{img_meta}, {len(draft.draft_text)} chars):\n",
        style="bold green",
    )
    body.append(draft.draft_text, style="bright_white")

    if len(draft.draft_text) > DISCORD_MAX_MESSAGE_LEN:
        body.append(
            f"\n\n[Note: exceeds {DISCORD_MAX_MESSAGE_LEN} chars; will be split on send.]",
            style="yellow",
        )

    console.print()
    console.print(Panel(body, title=header, border_style="yellow" if draft.stale else "cyan"))


def render_auto_sent(
    console: Console,
    draft: DraftItem,
    chunks: list[str],
    *,
    reply_threaded: bool,
) -> None:
    """Print a compact confirmation panel when auto-send delivers a reply."""
    kind_label = "DM" if draft.channel_kind == "dm" else "Group DM"
    mode = "reply" if reply_threaded else "message"
    img_meta = _format_image_meta(draft.image_count)

    header = Text()
    header.append("AUTO-SENT  ", style="bold green")
    header.append(f"{kind_label}: {draft.channel_label}", style="bold white")

    body = Text()
    body.append(f"Trigger ({draft.sender_name}): ", style="bold magenta")
    body.append(f"{draft.incoming_text}\n", style="dim white")
    body.append(f"Sent {len(chunks)} {mode} chunk(s) ({draft.model}{img_meta}):\n", style="green")
    body.append("\n---\n".join(chunks), style="bright_white")

    console.print()
    console.print(Panel(body, title=header, border_style="green"))


async def run_approval_loop(
    *,
    console: Console,
    client: DoppelcordClient,
    draft_queue: DraftQueue,
    stop_event: asyncio.Event,
) -> None:
    """Continuously display pending drafts and wait for human approval actions."""
    console.print(
        "[dim]Waiting for incoming messages in allowlisted DMs / Group DMs...[/dim]"
    )

    while not stop_event.is_set():
        draft = await draft_queue.get_next(stop_event)
        if draft is None:
            break

        try:
            await _review_single_draft(
                console=console,
                client=client,
                draft=draft,
                draft_queue=draft_queue,
                stop_event=stop_event,
            )
        finally:
            draft_queue.finish_active()


async def _review_single_draft(
    *,
    console: Console,
    client: DoppelcordClient,
    draft: DraftItem,
    draft_queue: DraftQueue,
    stop_event: asyncio.Event,
) -> None:
    render_draft(console, draft, pending_count=len(draft_queue))

    while not stop_event.is_set():
        try:
            raw_choice = await _prompt_line(
                "Action [s]end / [r]eply / [g]enerate / [d]iscard / [q]uit: "
            )
        except (EOFError, KeyboardInterrupt):
            stop_event.set()
            return

        choice = raw_choice.strip().lower()
        if choice in {"s", "send", "r", "reply"}:
            reply_threaded = choice in {"r", "reply"}
            if draft.stale:
                try:
                    confirm = await _prompt_line(
                        "A newer message arrived in this channel. Send anyway? [y/N]: "
                    )
                except (EOFError, KeyboardInterrupt):
                    stop_event.set()
                    return
                if confirm.strip().lower() not in {"y", "yes"}:
                    console.print("[dim]Send cancelled.[/dim]")
                    continue

            try:
                chunks = await client.send_draft(draft, reply_threaded=reply_threaded)
            except (ValueError, discord.HTTPException) as exc:
                console.print(f"[bold red]Send failed:[/bold red] {exc}")
                continue

            draft.status = "sent"
            mode = "reply" if reply_threaded else "message"
            console.print(
                f"[bold green]Sent[/bold green] {len(chunks)} {mode} chunk(s) "
                f"to {draft.channel_label}."
            )
            return

        if choice in {"g", "generate", "regen"}:
            try:
                guidance = await _prompt_line("Guidance (Enter for fresh draft): ")
            except (EOFError, KeyboardInterrupt):
                stop_event.set()
                return

            console.print("[dim]Regenerating draft via llama.app...[/dim]")
            try:
                await client.regenerate_draft(draft, guidance=guidance.strip() or None)
            except (discord.HTTPException, LlamaError) as exc:
                console.print(f"[bold red]Regenerate failed:[/bold red] {exc}")
                continue

            render_draft(console, draft, pending_count=len(draft_queue))
            continue

        if choice in {"d", "discard", "skip"}:
            draft.status = "discarded"
            console.print(f"[dim]Discarded draft #{draft.draft_id}.[/dim]")
            return

        if choice in {"q", "quit", "exit"}:
            console.print("[dim]Shutting down...[/dim]")
            stop_event.set()
            return

        console.print("[yellow]Unknown choice. Enter s, r, g, d, or q.[/yellow]")
