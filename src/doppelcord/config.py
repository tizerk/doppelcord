"""Typed application settings loaded from environment / .env."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_SYSTEM_PROMPT = (
    "You are drafting a Discord DM reply on my behalf. "
    "Write a natural reply that matches the conversation context. "
    "Output ONLY the message text I should send—no quotation marks, no preamble, "
    "and no meta-commentary."
)


def parse_id_set(raw: str) -> frozenset[int]:
    """Parse a comma-separated string of numeric Discord snowflake IDs."""
    ids: set[int] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if not token.isdigit():
            raise ValueError(f"Invalid numeric Discord ID: {token!r}")
        ids.add(int(token))
    return frozenset(ids)


class Settings(BaseSettings):
    """Runtime configuration for Doppelcord."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    discord_token: str = ""
    allowed_channel_ids_raw: str = Field(default="", alias="ALLOWED_CHANNEL_IDS")
    ignored_user_ids_raw: str = Field(default="", alias="IGNORED_USER_IDS")

    debounce_seconds: float = Field(default=3.0, ge=0.0)
    context_message_limit: int = Field(default=12, ge=1, le=50)
    auto_send: bool = False
    auto_send_reply: bool = False

    llama_base_url: str = "http://localhost:9931/v1"
    llama_model: str = ""
    llama_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    llama_max_tokens: int = Field(default=512, ge=16, le=4096)
    llama_timeout_seconds: float = Field(default=90.0, gt=0.0)
    llama_enable_thinking: bool = False
    llama_enable_vision: bool = True
    max_images_per_request: int = Field(default=4, ge=0, le=16)
    max_image_bytes: int = Field(default=5 * 1024 * 1024, ge=65_536)

    system_prompt_file: Path = Path("persona.txt")
    system_prompt: str = ""
    memory_file: Path = Path("memories.json")

    @property
    def allowed_channel_ids(self) -> frozenset[int]:
        """Allowlisted DM / Group DM channel IDs (empty = none monitored)."""
        return parse_id_set(self.allowed_channel_ids_raw)

    @property
    def ignored_user_ids(self) -> frozenset[int]:
        """User IDs ignored even inside allowlisted channels."""
        return parse_id_set(self.ignored_user_ids_raw)

    @property
    def normalized_llama_base_url(self) -> str:
        """Base URL without trailing slash."""
        return self.llama_base_url.rstrip("/")

    def load_system_prompt(self) -> str:
        """Resolve the system prompt from inline override or file."""
        inline = self.system_prompt.strip()
        if inline:
            return inline

        if self.system_prompt_file.is_file():
            content = self.system_prompt_file.read_text(encoding="utf-8")
            lines = [
                line for line in content.splitlines() if not line.lstrip().startswith("#")
            ]
            resolved = "\n".join(lines).strip()
            if resolved:
                return resolved

        return DEFAULT_SYSTEM_PROMPT
