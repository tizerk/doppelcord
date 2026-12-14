"""Async HTTP client for the local llama.app OpenAI-compatible server."""

from __future__ import annotations

import logging
import re
from types import TracebackType
from typing import Any

import httpx

from doppelcord.models import ChannelKind, ChatTurn

logger = logging.getLogger(__name__)

_THOUGHT_TAG_RE = re.compile(
    r"<(?:thought|think)>.*?</(?:thought|think)>",
    flags=re.DOTALL | re.IGNORECASE,
)
_GEMMA_CHANNEL_RE = re.compile(
    r"<\|channel>thought.*?<channel\|>",
    flags=re.DOTALL,
)


class LlamaError(RuntimeError):
    """Raised when llama.app cannot be reached or returns an invalid completion."""


def build_chat_messages(
    *,
    system_prompt: str,
    turns: list[ChatTurn],
    channel_kind: ChannelKind,
    participant_context: str | None = None,
    guidance: str | None = None,
) -> list[dict[str, Any]]:
    """Build alternating OpenAI-format messages compatible with strict Jinja templates."""
    has_images = any(turn.images for turn in turns if not turn.is_self)
    sys_parts = [system_prompt.strip()]
    if channel_kind == "group_dm":
        sys_parts.append(
            "This is a group DM. Other participants' lines are prefixed with their name."
        )
    if participant_context and participant_context.strip():
        sys_parts.append(participant_context.strip())
    if has_images:
        sys_parts.append("If images are attached, react naturally to what is shown.")
    if guidance and guidance.strip():
        sys_parts.append(f"Additional guidance for this draft: {guidance.strip()}")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "\n\n".join(p for p in sys_parts if p)}
    ]

    grouped: list[tuple[str, list[str], list[str]]] = []
    for turn in turns:
        text = turn.content.strip()
        turn_images = [img.data_url for img in turn.images] if not turn.is_self else []
        if not text and not turn_images:
            continue

        if turn.is_self:
            role = "assistant"
            content = text
        else:
            role = "user"
            content = (
                f"{turn.author_name}: {text}"
                if channel_kind == "group_dm" and text
                else text
            )

        if grouped and grouped[-1][0] == role:
            if content:
                grouped[-1][1].append(content)
            grouped[-1][2].extend(turn_images)
        else:
            grouped.append((role, [content] if content else [], list(turn_images)))

    # Strict chat templates (including Gemma) expect the first non-system turn to be `user`.
    while grouped and grouped[0][0] == "assistant":
        grouped.pop(0)

    if not grouped:
        grouped.append(
            ("user", ["Draft a brief reply to start or continue the chat."], [])
        )
    elif grouped[-1][0] == "assistant":
        grouped.append(
            ("user", ["Draft a brief follow-up reply to the chat above."], [])
        )

    for role, texts, image_urls in grouped:
        joined_text = "\n".join(texts)
        if image_urls and role == "user":
            parts: list[dict[str, Any]] = []
            if joined_text:
                parts.append({"type": "text", "text": joined_text})
            parts.extend(
                {"type": "image_url", "image_url": {"url": url}} for url in image_urls
            )
            messages.append({"role": role, "content": parts})
        else:
            messages.append({"role": role, "content": joined_text})

    return messages


def clean_draft_text(raw: str) -> str:
    """Strip reasoning tags, normalize newlines, and unwrap stray surrounding quotes."""
    cleaned = _THOUGHT_TAG_RE.sub("", raw)
    cleaned = _GEMMA_CHANNEL_RE.sub("", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").strip()
    if (
        len(cleaned) >= 2
        and cleaned[0] == '"'
        and cleaned[-1] == '"'
        and cleaned.count('"') == 2
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned


class LlamaClient:
    """Lightweight async client targeting `llama.app`'s `/v1` HTTP endpoints."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str = "",
        temperature: float = 0.7,
        max_tokens: int = 512,
        timeout_seconds: float = 90.0,
        enable_thinking: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._configured_model = model.strip()
        self._active_model = self._configured_model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._enable_thinking = enable_thinking
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout_seconds),
            limits=httpx.Limits(max_keepalive_connections=0),
            transport=transport,
        )

    @property
    def active_model(self) -> str:
        return self._active_model

    async def __aenter__(self) -> LlamaClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def health_check(self) -> tuple[str, list[str]]:
        """Query `/models`, resolve the active model, and return `(active_model, all_models)`."""
        try:
            response = await self._client.get("/models")
        except httpx.HTTPError as exc:
            raise LlamaError(
                f"Could not reach llama.app at {self._base_url}/models ({exc}). "
                "Is llama.app running with a model loaded?"
            ) from exc

        if response.status_code != 200:
            raise LlamaError(
                f"llama.app returned HTTP {response.status_code} from /models: "
                f"{response.text[:200]}"
            )

        payload = response.json()
        models = [str(item["id"]) for item in payload.get("data", []) if "id" in item]
        if not models:
            raise LlamaError(
                f"llama.app responded at {self._base_url}, but no models are available."
            )

        if self._configured_model:
            if self._configured_model not in models:
                raise LlamaError(
                    f"Configured LLAMA_MODEL={self._configured_model!r} not found. "
                    f"Available models: {', '.join(models)}"
                )
            self._active_model = self._configured_model
        else:
            self._active_model = models[0]

        return self._active_model, models

    async def _post_completion(self, body: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._client.post("/chat/completions", json=body)
        except httpx.HTTPError as exc:
            raise LlamaError(f"llama.app request failed: {exc}") from exc

        if response.status_code != 200:
            raise LlamaError(
                f"llama.app returned HTTP {response.status_code}: {response.text[:300]}"
            )
        return dict(response.json())

    async def generate_draft(
        self,
        *,
        system_prompt: str,
        turns: list[ChatTurn],
        channel_kind: ChannelKind,
        participant_context: str | None = None,
        guidance: str | None = None,
    ) -> tuple[str, str]:
        """Generate a draft reply and return `(draft_text, model_id)`."""
        if not self._active_model:
            await self.health_check()

        messages = build_chat_messages(
            system_prompt=system_prompt,
            turns=turns,
            channel_kind=channel_kind,
            participant_context=participant_context,
            guidance=guidance,
        )
        body: dict[str, Any] = {
            "model": self._active_model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "chat_template_kwargs": {"enable_thinking": self._enable_thinking},
        }

        data = await self._post_completion(body)
        choices = data.get("choices") or []
        if not choices:
            raise LlamaError("llama.app returned no completion choices.")

        message = choices[0].get("message") or {}
        draft = clean_draft_text(str(message.get("content") or ""))
        if not draft and self._enable_thinking and message.get("reasoning_content"):
            logger.warning(
                "Thinking exhausted LLAMA_MAX_TOKENS=%d; retrying without thinking.",
                self._max_tokens,
            )
            fallback_body = {
                **body,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            data = await self._post_completion(fallback_body)
            choices = data.get("choices") or []
            if choices:
                message = choices[0].get("message") or {}
                draft = clean_draft_text(str(message.get("content") or ""))

        if not draft:
            raise LlamaError(
                "llama.app returned an empty draft. If thinking mode is enabled, "
                "try increasing LLAMA_MAX_TOKENS or setting LLAMA_ENABLE_THINKING=false."
            )

        model_used = str(data.get("model") or self._active_model)
        return draft, model_used
