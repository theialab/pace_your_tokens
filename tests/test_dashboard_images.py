"""`EpisodeStore.dashboard` sends each conversation image small, and keeps the record as is."""

from __future__ import annotations

import io

from a11.sdk import presentation
from PIL import Image

from agent.records import store


def _png(side: int) -> bytes:
    out = io.BytesIO()
    Image.effect_noise((side, side), 64).convert("RGB").save(out, format="PNG")
    return out.getvalue()


def test_a_large_image_is_sent_as_a_small_jpeg() -> None:
    block = presentation.PresentationBlock(
        kind=presentation.BlockKind.IMAGE, mime_type="image/png", data=_png(512),
    )

    sent = store._dashboard_image(block)

    assert sent.mime_type == "image/jpeg" and len(sent.data) < len(block.data)
    assert max(Image.open(io.BytesIO(sent.data)).size) == store.DASHBOARD_IMAGE_SIDE
    assert block.mime_type == "image/png"


def test_a_text_block_and_an_unreadable_image_are_sent_as_recorded() -> None:
    text = presentation.PresentationBlock(kind=presentation.BlockKind.TEXT, text="hello")
    broken = presentation.PresentationBlock(
        kind=presentation.BlockKind.IMAGE, mime_type="image/png", data=b"not an image",
    )

    assert store._dashboard_image(text) is text
    assert store._dashboard_image(broken) is broken
