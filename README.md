# Doppelcord

Local Discord DM responder built with Python, `discord.py-self`, and your local `llama.app` OpenAI-compatible server.

> **Warning:** Automating a personal Discord user account via `discord.py-self` violates Discord's Terms of Service and carries a risk of account termination. Keep your `DISCORD_TOKEN` private and never commit `.env`.

## How It Works

1. Monitors only the channel IDs listed in `ALLOWED_CHANNEL_IDS` (fail-closed if empty), verifying each is a 1:1 DM or Group DM.
2. Debounces rapid bursts of messages into a single response trigger.
3. Fetches recent channel context (including up to `MAX_IMAGES_PER_REQUEST` recent PNG/JPEG/WebP/GIF attachments when `LLAMA_ENABLE_VISION=true`), injects matching per-user notes from `memories.json`, and asks `llama.app` (`http://localhost:9931/v1`) to generate a response using `persona.txt`.
4. Sends the generated response back to Discord (as a threaded inline reply when `REPLY=true`, or a normal message when `REPLY=false`), skipping if a newer message arrived mid-generation.

## Setup (Windows PowerShell)

```powershell
uv sync
Copy-Item .env.example .env
```

Edit `.env`:
- Set `DISCORD_TOKEN` to your account token.
- Set `ALLOWED_CHANNEL_IDS` to one or more comma-separated DM / Group DM channel IDs (enable Discord *Developer Mode* → right-click DM → *Copy Channel ID*).
- Set `REPLY=true` to send inline replies (`mention_author=False`), or `REPLY=false` for standalone messages.
- Customize `persona.txt` with your tone instructions (and optional inline few-shot examples).
- Add per-user notes in `memories.json` (gitignored; see `memories.example.json` for format). Key entries by Discord user ID (recommended) or `@username`—changes reload automatically on the next response without restarting.

Ensure `llama.app` is running with your model loaded (e.g. `ggml-org/gemma-4-E4B-it-GGUF:Q8_0`), then run:

```powershell
uv run python run.py
```

Press `Ctrl+C` to stop.

## Development Checks

```powershell
uv run pytest -v
uv run ruff check --no-cache src tests run.py
```
