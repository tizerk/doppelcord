# Doppelcord

Aren't you tired of replying to your DMs? With Doppelcord, you don't have to!

Built with Python, `discord.py-self`, and `llama.app`.

> **Warning:** Automating your Discord user account with `discord.py-self` violates Discord's Terms of Service and can lead to account termination. Use Doppelcord at your own discretion.

## How It Works

1. Monitors the channels listed in `ALLOWED_CHANNEL_IDS` (only DMs)
2. Fetches recent channel context, injects per-user notes from `memories.json`, and asks `llama.app` (`http://localhost:9931/v1`) to generate a response using `persona.txt`.
3. Sends the generated response back to Discord (as a reply when `REPLY=true`, or a regular message when `REPLY=false`).

## Setup (Windows PowerShell)

```powershell
uv sync
Copy-Item .env.example .env
```

Edit `.env`:
- Set `DISCORD_TOKEN` to your account token.
- Set `ALLOWED_CHANNEL_IDS` to one or more comma-separated DM / Group DM channel IDs (enable Discord *Developer Mode* → right-click DM → *Copy Channel ID*).
- Set `REPLY=true` to use Discord's reply messages, or `REPLY=false` for regular messages.
- Customize `persona.txt` with your system prompt (I recommend adding a few examples for better results).
- Add notes for different users in `memories.json` (see `memories.example.json` for reference). Entries are keyed by user ID.

Ensure `llama.app` is running with your model loaded (e.g. `ggml-org/gemma-4-E4B-it-GGUF:Q8_0`), then run:

```powershell
uv run python run.py
```

Press `Ctrl+C` to stop.

## Development Tests

```powershell
uv run pytest -v
uv run ruff check --no-cache src tests run.py
```
