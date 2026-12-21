"""The baseline bridge's questions carry their images to every backend."""

from __future__ import annotations

import base64
import io

from a11.sdk import llm
from a11.sdk.openai import interact_with_gpt
from PIL import Image

from baselines import container


def _question() -> llm.Interaction:
    out = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 10, 10)).save(out, format="PNG")
    url = "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()
    return container.question([
        {"role": "system", "content": "prompt"},
        {"role": "user", "content": [
            {"type": "text", "text": "which snapshot?"},
            {"type": "image_url", "image_url": {"url": url}},
        ]},
    ])


def test_an_openai_chat_request_carries_the_image() -> None:
    conversation = interact_with_gpt.chat.Conversation(llm.Backend.GPT)
    conversation.feed_next_interaction(_question())

    parts = conversation.messages[-1]["content"]

    assert [part["type"] for part in parts] == ["text", "image_url"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_the_normalised_question_carries_the_image_for_codex_and_claude() -> None:
    parts = llm.normalize_interaction(_question()).parts

    assert [part.type for part in parts] == [
        llm.NormalizedContentType.TEXT, llm.NormalizedContentType.IMAGE,
    ]
