import json
from datetime import UTC, datetime

import httpx
import pytest

from doppelcord.llm import LlamaClient, LlamaError, build_chat_messages, clean_draft_text
from doppelcord.models import ChatTurn, ImageInput


def _turn(author_id: int, name: str, text: str, is_self: bool = False) -> ChatTurn:
    return ChatTurn(
        author_id=author_id,
        author_name=name,
        content=text,
        is_self=is_self,
        timestamp=datetime.now(UTC),
    )


def test_build_chat_messages_merges_and_alternates() -> None:
    turns = [
        _turn(1, "Me", "older self message", is_self=True),
        _turn(2, "Sam", "hey"),
        _turn(2, "Sam", "u around?"),
        _turn(1, "Me", "yeah what's up", is_self=True),
        _turn(2, "Sam", "want to game?"),
    ]
    msgs = build_chat_messages(
        system_prompt="Be casual.",
        turns=turns,
        channel_kind="dm",
        participant_context="You are replying to:\n- Sam (@sam_real)",
        guidance="say maybe in an hour",
    )
    assert msgs[0]["role"] == "system"
    assert "Sam (@sam_real)" in msgs[0]["content"]
    assert "say maybe in an hour" in msgs[0]["content"]
    assert [m["role"] for m in msgs[1:]] == ["user", "assistant", "user"]
    assert msgs[1]["content"] == "hey\nu around?"
    assert msgs[3]["content"] == "want to game?"


def test_build_chat_messages_group_dm_prefixes_names() -> None:
    turns = [
        _turn(2, "Sam", "dinner?"),
        _turn(3, "Maya", "i'm in"),
    ]
    msgs = build_chat_messages(system_prompt="Be casual.", turns=turns, channel_kind="group_dm")
    assert msgs[1] == {"role": "user", "content": "Sam: dinner?\nMaya: i'm in"}


def test_build_chat_messages_includes_images_on_user_turns_only() -> None:
    img1 = ImageInput("a.png", "image/png", "data:image/png;base64,AAA")
    img2 = ImageInput("b.jpg", "image/jpeg", "data:image/jpeg;base64,BBB")
    self_img = ImageInput("s.png", "image/png", "data:image/png;base64,SSS")

    turns = [
        ChatTurn(2, "Sam", "look", False, datetime.now(UTC), images=(img1,)),
        ChatTurn(2, "Sam", "and this", False, datetime.now(UTC), images=(img2,)),
        ChatTurn(1, "Me", "nice", True, datetime.now(UTC), images=(self_img,)),
        ChatTurn(2, "Sam", "thoughts?", False, datetime.now(UTC)),
    ]
    msgs = build_chat_messages(system_prompt="Be casual.", turns=turns, channel_kind="dm")
    assert "images are attached" in msgs[0]["content"]
    assert msgs[1] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "look\nand this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BBB"}},
        ],
    }
    assert msgs[2] == {"role": "assistant", "content": "nice"}
    assert msgs[3] == {"role": "user", "content": "thoughts?"}


def test_clean_draft_text() -> None:
    assert clean_draft_text('<thought>plan reply</thought>\n"sounds good!"') == "sounds good!"
    assert clean_draft_text("<|channel>thought\nhmm<channel|>yeah sure") == "yeah sure"
    assert clean_draft_text('"a" and "b"') == '"a" and "b"'


async def test_llama_client_auto_selects_model_and_generates() -> None:
    captured_body: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "ggml-org/gemma-4-E4B-it-GGUF:Q8_0"}]},
            )
        if request.url.path == "/v1/chat/completions":
            captured_body.update(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "model": "ggml-org/gemma-4-E4B-it-GGUF:Q8_0",
                    "choices": [{"message": {"content": "yeah sounds good"}}],
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with LlamaClient(base_url="http://localhost:9931/v1", transport=transport) as client:
        model, models = await client.health_check()
        assert model == "ggml-org/gemma-4-E4B-it-GGUF:Q8_0"
        assert models == [model]

        text, used = await client.generate_draft(
            system_prompt="Casual tone.",
            turns=[_turn(2, "Sam", "want food?")],
            channel_kind="dm",
        )
        assert text == "yeah sounds good"
        assert used == model
        assert captured_body["chat_template_kwargs"] == {"enable_thinking": False}


async def test_llama_client_raises_on_missing_model_and_empty_draft() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "other-model"}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "   "}}]})

    transport = httpx.MockTransport(handler)
    async with LlamaClient(
        base_url="http://localhost:9931/v1",
        model="requested-model",
        transport=transport,
    ) as client:
        with pytest.raises(LlamaError, match="not found"):
            await client.health_check()

    async with LlamaClient(
        base_url="http://localhost:9931/v1",
        model="other-model",
        transport=transport,
    ) as client:
        with pytest.raises(LlamaError, match="empty draft"):
            await client.generate_draft(
                system_prompt="sys",
                turns=[_turn(2, "Sam", "hi")],
                channel_kind="dm",
            )


async def test_llama_client_falls_back_when_thinking_exhausts_tokens() -> None:
    seen_thinking_flags: list[bool] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        enable_thinking = bool(body["chat_template_kwargs"]["enable_thinking"])
        seen_thinking_flags.append(enable_thinking)
        if enable_thinking:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {"content": "", "reasoning_content": "still thinking..."},
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "fallback reply"}}]},
        )

    transport = httpx.MockTransport(handler)
    async with LlamaClient(
        base_url="http://localhost:9931/v1",
        model="gemma-4",
        enable_thinking=True,
        transport=transport,
    ) as client:
        draft, _ = await client.generate_draft(
            system_prompt="sys",
            turns=[_turn(2, "Sam", "hi")],
            channel_kind="dm",
        )
        assert draft == "fallback reply"
        assert seen_thinking_flags == [True, False]
