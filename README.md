# Doppelcord

Local, human-in-the-loop Discord DM reply drafter built with Python, `discord.py-self`, and your local `llama.app` OpenAI-compatible server.

> **Warning:** Automating a personal Discord user account via `discord.py-self` violates Discord's Terms of Service and carries a risk of account termination. Keep your `DISCORD_TOKEN` private and never commit `.env`.

## How It Works

1. Monitors only the channel IDs listed in `ALLOWED_CHANNEL_IDS` (fail-closed if empty), verifying each is a 1:1 DM or Group DM.
2. Debounces rapid bursts of messages into a single draft trigger.
3. Fetches recent channel context (including up to `MAX_IMAGES_PER_REQUEST` recent PNG/JPEG/WebP/GIF attachments when `LLAMA_ENABLE_VISION=true`) and asks `llama.app` (`http://localhost:9931/v1`) to draft a reply using `persona.txt`.
4. Either queues drafts in an interactive terminal UI (`AUTO_SEND=false`) for your approval, or sends generated replies automatically (`AUTO_SEND=true`, with stale-reply guards).

## Setup (Windows PowerShell)

```powershell
uv sync
Copy-Item .env.example .env
```

Edit `.env`:
- Set `DISCORD_TOKEN` to your account token.
- Set `ALLOWED_CHANNEL_IDS` to one or more comma-separated DM / Group DM channel IDs (enable Discord *Developer Mode* → right-click DM → *Copy Channel ID*).
- Customize `persona.txt` with your tone instructions (and optional inline few-shot examples).
- Add per-user notes in `memories.json` (gitignored; see `memories.example.json` for format). Key entries by Discord user ID (recommended) or `@username`—changes reload automatically on the next draft without restarting.
- Set `AUTO_SEND=false` (default) to review/approve drafts in the terminal, or `AUTO_SEND=true` to generate and send replies automatically (optional: `AUTO_SEND_REPLY=true`).

Ensure `llama.app` is running with your model loaded (e.g. `ggml-org/gemma-4-E4B-it-GGUF:Q8_0`), then run:

```powershell
uv run python run.py
```

## Terminal Controls

When a draft is ready:
- `s` — Send as a normal message
- `r` — Send as a reply to the triggering message (`mention_author=False`)
- `g` — Regenerate the draft (with optional guidance, e.g. `shorter` or `politely decline`)
- `d` — Discard the draft
- `q` — Quit cleanly

## Development Checks

```powershell
uv run pytest -v
uv run ruff check --no-cache src tests run.py
```
